"""Field-first SLIM design: the potential between two boards for a
PRESCRIBED surface potential, in closed form, flown as a 3-D model.

A planar device is two boards facing each other across a gap. Whatever
copper pattern is etched on them, the potential in the gap is fixed by
the potential on the two board surfaces. This module skips the copper:
each "electrode" is a surface map on the boards, an ideal electrode with
infinitely fine segmentation, and its per-volt basis is the exact
solution of Laplace's equation between the two planes. The result goes
into the same 3-D runner, cache, channel composer and flyer as a solved
geometry (build_stl3d.build_stl3d_run with the bases_fn provider), so a
field-first candidate and a tiled candidate are compared on the same
code path.

Frame (the one slim_tw3d_from_slice uses): x lateral, y across the gap,
z the transport axis. The channel axis is x = width/2; y = 0 is the
bottom of the stored grid; the gap midline is at y_mid = clearance +
board_t + gap/2; z runs from 0.

A map is a sum of MODES. One mode on a board is

    V(x, z) = amp * X(k_x (x - x_c)) * Z(k_z z),  X, Z in {cos, sin}

with its own amplitude on the top and the bottom board (the boards need
not mirror). Between the plates, with y' measured from the midline and
k = hypot(k_x, k_z) > 0,

    phi = [ (T + B)/2 * cosh(k y')/cosh(k g/2)
          + (T - B)/2 * sinh(k y')/sinh(k g/2) ] * X * Z

and for k = 0 (a uniform offset) phi = (T + B)/2 + (T - B)/2 * y'/(g/2).
Each term satisfies Laplace's equation and takes the value T on the top
surface and B on the bottom one. Inside a board (and in the clearance
behind it) the basis is held at that board's surface value: metal is an
equipotential, and the region behind a board is outside the device.

Two limits a user must keep in mind. The solution is for boards infinite
in x and z; the domain's x walls and z ends are where ions are lost,
not surfaces the field knows about. And a map with wavenumber k decays
toward the midline as about exp(-k g/2), so a feature finer than the
gap at the boards is invisible to an ion on the axis, which is the
physics that makes tiles possible at all.

Masks: the two boards are the metal the flyer can hit. The label grid
partitions each board's nodes by the pattern whose |map|, normalised to
that pattern's own peak, is largest there, and each pattern owns the
node of its own peak outright (a display and hit-test partition only;
the physics is the bases). A board no pattern touches is refused, and
so is a pattern that ends up owning no node.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional

import numpy as np

from ion_gym.io.sim_spec import _StrictAttrs

__all__ = ["SlabMode", "SlabPattern", "SampledPattern", "SlabFieldSpec",
           "DriveState", "DriveModel", "ChannelFrame", "TargetSet", "evaluate_states",
           "pixel_centres", "plane_transfer", "grid_lookup", "path_points", "profile_along",
           "tw_quadrature_groups", "tw_slanted_patterns"]

CACHE_TAG = "slab-analytic-v1"
_PROFILES = ("cos", "sin")
_RELATIONS = ("mirror", "antimirror", "top_only")


def pixel_centres(sf, px_mm):
    """(x, z) pixel-centre axes of a board on a px_mm grid: x from the
    board centre line, z from 0 (mm). The one pixel convention of the
    raster route (mosaic_raster) and of the channel and target maps."""
    nx = int(round(sf.width_mm / px_mm))
    nz = int(round(sf.depth_mm / px_mm))
    if abs(nx * px_mm - sf.width_mm) > 1e-9 or abs(nz * px_mm - sf.depth_mm) > 1e-9:
        raise ValueError(f"px_mm {px_mm} must divide width {sf.width_mm} and "
                         f"depth {sf.depth_mm}")
    x = (np.arange(nx) + 0.5) * px_mm - 0.5 * sf.width_mm
    z = (np.arange(nz) + 0.5) * px_mm
    return x, z


def plane_transfer(K, y, gap):
    """(even, odd) transfer of a surface mode of wavenumber K to the plane
    y between two boards a gap apart (y from the midline, |y| <= gap/2):
    cosh(K y)/cosh(K g/2) and sinh(K y)/sinh(K g/2), and 1 and y/(g/2) at
    K = 0. Written with decaying exponentials so no mode overflows."""
    K = np.asarray(K, float)
    h = 0.5 * gap
    if abs(y) > h + 1e-12:
        raise ValueError(f"plane y {y} mm is outside the gap (|y| <= {h} mm)")
    a = np.abs(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        e1 = np.exp(K * (a - h))
        e2 = np.exp(-K * (a + h))
        eg = np.exp(-K * gap)
        even = np.where(K > 0, (e1 + e2) / (1.0 + eg), 1.0)
        odd = np.where(K > 0, np.sign(y) * (e1 - e2) / np.where(K > 0, 1.0 - eg, 1.0),
                       y / h)
    return even, odd


def grid_lookup(arr, x_axis, z_axis, x, z):
    """arr (on the regular grid x_axis by z_axis) at the points (x[i],
    z[j]): bilinear where all four neighbours are finite, else the nearest
    node (so NaN-masked maps keep their edges); points beyond the grid
    take the edge value."""
    x = np.asarray(x, float)
    z = np.asarray(z, float)
    dx = x_axis[1] - x_axis[0]
    dz = z_axis[1] - z_axis[0]
    fx = np.clip((x - x_axis[0]) / dx, 0.0, len(x_axis) - 1.0)
    fz = np.clip((z - z_axis[0]) / dz, 0.0, len(z_axis) - 1.0)
    i0 = np.minimum(np.floor(fx).astype(int), len(x_axis) - 2)
    j0 = np.minimum(np.floor(fz).astype(int), len(z_axis) - 2)
    tx = (fx - i0)[:, None]
    tz = (fz - j0)[None, :]
    I0, J0 = i0[:, None], j0[None, :]
    c00, c10 = arr[I0, J0], arr[I0 + 1, J0]
    c01, c11 = arr[I0, J0 + 1], arr[I0 + 1, J0 + 1]
    bil = (c00 * (1 - tx) * (1 - tz) + c10 * tx * (1 - tz)
           + c01 * (1 - tx) * tz + c11 * tx * tz)
    near = arr[np.rint(fx).astype(int)[:, None], np.rint(fz).astype(int)[None, :]]
    return np.where(np.isfinite(bil), bil, near)


@dataclass
class SlabMode(_StrictAttrs):
    """One Fourier mode of a surface map. k in rad/mm (0 = uniform along
    that axis); top_v and bottom_v are the per-volt amplitudes on the two
    boards (1, 1 = mirrored; 1, 0 = top board only; 1, -1 = antisymmetric)."""
    kx_rad_mm: float = 0.0
    kz_rad_mm: float = 0.0
    top_v: float = 1.0
    bottom_v: float = 1.0
    x_profile: str = "cos"
    z_profile: str = "cos"

    def validate(self, prefix=""):
        if self.kx_rad_mm < 0 or self.kz_rad_mm < 0:
            raise ValueError(f"{prefix}: wavenumbers must be >= 0, got "
                             f"kx {self.kx_rad_mm}, kz {self.kz_rad_mm}")
        for nm in (self.x_profile, self.z_profile):
            if nm not in _PROFILES:
                raise ValueError(f"{prefix}: profile {nm!r} is not one of "
                                 f"{_PROFILES}")
        if self.top_v == 0.0 and self.bottom_v == 0.0:
            raise ValueError(f"{prefix}: a mode with zero amplitude on "
                             f"both boards contributes nothing; remove it")


@dataclass
class SlabPattern(_StrictAttrs):
    """A named surface map = one ion_gym electrode: its modes, DC bias and
    drive-group memberships (RFGroupSpec names on the SimSpec)."""
    name: str
    modes: List[SlabMode] = field(default_factory=list)
    dc: float = 0.0
    rf_groups: List[str] = field(default_factory=list)
    color: List[int] = field(default_factory=lambda: [200, 60, 60])

    def validate(self):
        if not self.modes:
            raise ValueError(f"pattern {self.name!r} has no modes")
        for i, m in enumerate(self.modes):
            m.validate(prefix=f"pattern {self.name!r} mode {i}")


@dataclass
class SampledPattern(_StrictAttrs):
    """A surface map given as a function f(x, z) -> array (x measured from
    the channel axis, z from 0, both in mm, broadcastable grids) for each
    board. Its per-volt basis is built by a 2-D Fourier transform of the
    sampled map on the board rectangle (periodic extension in x and z),
    each mode solved in closed form as SlabMode is. This is exact for the
    periodic extension of the map, under which the two board edges are
    neighbours through the wrap; SlabFieldSpec.x_pad_mm > 0 sets the map
    inside a grounded margin of that width on each side first, so they
    are not.
    Callables are not serializable: the deck of record for a sampled
    pattern is the generator script that built it, named in `source`."""
    name: str
    top_fn: object = None            # callable or None (no copper on that board)
    bottom_fn: object = None
    dc: float = 0.0
    rf_groups: List[str] = field(default_factory=list)
    color: List[int] = field(default_factory=lambda: [200, 60, 60])
    source: str = ""

    def validate(self):
        if self.top_fn is None and self.bottom_fn is None:
            raise ValueError(f"sampled pattern {self.name!r} has no map on either board")
        for fn, nm in ((self.top_fn, "top_fn"), (self.bottom_fn, "bottom_fn")):
            if fn is not None and not callable(fn):
                raise ValueError(f"sampled pattern {self.name!r}: {nm} is not callable")
        if not self.source:
            raise ValueError(f"sampled pattern {self.name!r} must name its "
                             f"source (the script that defines its maps)")


@dataclass
class SlabFieldSpec(_StrictAttrs):
    """The field-first device: two boards, a gap, the patterns on them,
    and the drive groups, source, gas and integration the SimSpec needs."""
    gap_mm: float
    board_t_mm: float
    width_mm: float
    depth_mm: float
    h_mm: float
    patterns: List[object] = field(default_factory=list)   # SlabPattern | SampledPattern
    rf_groups: List[dict] = field(default_factory=list)   # RFGroupSpec dicts
    clearance_mm: float = 0.0
    # lateral margin (mm) added at EACH side of the board before a sampled
    # map is transformed, held at 0 V (grounded surroundings). 0 keeps the
    # periodic extension, under which the two board edges are neighbours
    # through the wrap and an edge rail on one side leaks to the other.
    x_pad_mm: float = 0.0
    # the same at EACH z end (grounded surroundings beyond the board ends);
    # 0 keeps the periodic extension along z, under which the two board
    # ends are neighbours through the wrap
    z_pad_mm: float = 0.0
    source: Optional[dict] = None
    collisions: Optional[dict] = None
    integration: Optional[dict] = None
    name: str = "field-first two-board slab"

    # ------------------------------------------------------------ checks
    def validate(self):
        if self.gap_mm <= 0 or self.board_t_mm <= 0 or self.h_mm <= 0:
            raise ValueError(f"gap {self.gap_mm}, board_t {self.board_t_mm} "
                             f"and h {self.h_mm} must all be positive (mm)")
        if self.width_mm <= 0 or self.depth_mm <= 0:
            raise ValueError(f"width {self.width_mm} and depth "
                             f"{self.depth_mm} must be positive (mm)")
        if self.x_pad_mm < 0 or self.z_pad_mm < 0:
            raise ValueError(f"x_pad_mm {self.x_pad_mm} and z_pad_mm {self.z_pad_mm} "
                             f"must be >= 0")
        if self.clearance_mm < 0:
            raise ValueError(f"clearance_mm must be >= 0, got "
                             f"{self.clearance_mm}")
        if self.board_t_mm < 2 * self.h_mm:
            raise ValueError(
                f"board_t_mm {self.board_t_mm} is under two nodes at h "
                f"{self.h_mm} mm; the 3-D hit test sees no metal one node "
                f"thick (make the board >= {2 * self.h_mm:g} mm or refine h)")
        if not self.patterns:
            raise ValueError("no patterns: nothing to fly")
        names = [p.name for p in self.patterns]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate pattern names: {names}")
        for p in self.patterns:
            p.validate()
        group_names = {g["name"] for g in self.rf_groups}
        for p in self.patterns:
            unknown = sorted(set(p.rf_groups) - group_names)
            if unknown:
                raise ValueError(f"pattern {p.name!r} names drive group(s) "
                                 f"{unknown} the spec does not define "
                                 f"({sorted(group_names)})")

    # ------------------------------------------------------------ frame
    @property
    def height_mm(self) -> float:
        """Conforming stored height: clearance + board + gap + board +
        clearance, covered up to whole cells."""
        from ion_gym.io.lattice import cover_extent_mm
        raw = self.gap_mm + 2 * self.board_t_mm + 2 * self.clearance_mm
        return cover_extent_mm(raw, self.h_mm)

    @property
    def y_mid_mm(self) -> float:
        """The gap midline in the stored frame (the cover-up slack is
        split evenly, so the midline stays midway between the boards)."""
        raw = self.gap_mm + 2 * self.board_t_mm + 2 * self.clearance_mm
        return 0.5 * (self.height_mm - raw) + self.clearance_mm \
            + self.board_t_mm + 0.5 * self.gap_mm

    def board_faces_mm(self) -> tuple:
        """(bottom board lo, bottom board hi, top board lo, top board hi)
        in stored y, the hi of the bottom board being its inner face."""
        ym, g, t = self.y_mid_mm, self.gap_mm, self.board_t_mm
        return (ym - g / 2 - t, ym - g / 2, ym + g / 2, ym + g / 2 + t)

    # ------------------------------------------------------------ maps
    def _axes(self, nx, ny, nz):
        h = self.h_mm
        x = np.arange(nx) * h - 0.5 * self.width_mm
        y = np.arange(ny) * h - self.y_mid_mm
        z = np.arange(nz) * h
        return x, y, z

    @staticmethod
    def _profile(kind, k, s):
        if kind == "cos":
            return np.cos(k * s)
        if kind == "sin":
            return np.sin(k * s)
        raise ValueError(f"profile {kind!r} is not one of {_PROFILES}")

    def mode_basis(self, mode: SlabMode, x, y, z) -> np.ndarray:
        """The (nx, ny, nz) per-volt potential of one mode; y is measured
        from the gap midline. Exact between the plates; clamped to the
        surface value inside and behind each board."""
        g = self.gap_mm
        yc = np.clip(y, -g / 2, g / 2)
        k = float(np.hypot(mode.kx_rad_mm, mode.kz_rad_mm))
        even = 0.5 * (mode.top_v + mode.bottom_v)
        odd = 0.5 * (mode.top_v - mode.bottom_v)
        if k > 0.0:
            # plane_transfer's decaying-exponential form: the cosh and
            # sinh ratios written out overflow to inf/inf = NaN for a
            # short mode (k g/2 past about 710)
            prof = np.empty(len(yc))
            for j, yy in enumerate(yc):
                pe, po = plane_transfer(k, float(yy), g)
                prof[j] = even * pe + odd * po
        else:
            prof = even + odd * yc / (g / 2)
        X = self._profile(mode.x_profile, mode.kx_rad_mm, x)
        Z = self._profile(mode.z_profile, mode.kz_rad_mm, z)
        return X[:, None, None] * prof[None, :, None] * Z[None, None, :]

    def surface_map(self, pattern, x, z, board: str):
        """The pattern's per-volt map on one board surface ('top' or
        'bottom'), shape (nx, nz), for a SlabPattern or a SampledPattern."""
        if board not in ("top", "bottom"):
            raise ValueError(f"board must be 'top' or 'bottom', got {board!r}")
        x = np.asarray(x, float)
        z = np.asarray(z, float)
        if isinstance(pattern, SampledPattern):
            fn = pattern.top_fn if board == "top" else pattern.bottom_fn
            if fn is None:
                return np.zeros((len(x), len(z)))
            out = np.asarray(fn(x[:, None], z[None, :]), float)
            if out.shape != (len(x), len(z)):
                raise ValueError(f"sampled pattern {pattern.name!r} {board} map "
                                 f"returned shape {out.shape}, expected "
                                 f"{(len(x), len(z))}")
            return out
        out = np.zeros((len(x), len(z)))
        for m in pattern.modes:
            amp = m.top_v if board == "top" else m.bottom_v
            X = self._profile(m.x_profile, m.kx_rad_mm, x)
            Z = self._profile(m.z_profile, m.kz_rad_mm, z)
            out += amp * X[:, None] * Z[None, :]
        return out

    def sampled_basis(self, pattern: SampledPattern, x, y, z) -> np.ndarray:
        """(nx, ny, nz) per-volt potential of a sampled pattern: rfft2 of
        the top and bottom maps on the (nx, nz) grid, each (kx, kz) mode
        given the SlabMode profile across y (even part cosh, odd part
        sinh, uniform part linear), inverse transform per y plane. The
        grid's last node along x and z is the wrap node of the periodic
        extension, so the maps are sampled on nx-1 and nz-1 points of
        period width and depth and the wrap node repeats the first."""
        nx, ny, nz = len(x), len(y), len(z)
        W, D = (nx - 1) * self.h_mm, (nz - 1) * self.h_mm
        npad = self._npad(self.h_mm)
        npz = self._npad(self.h_mm, axis="z")
        # with a margin on an axis the wrap node at the board's far edge is
        # board (the board spans all its nodes) and the margin is grounded;
        # without one the last node is the wrap node and repeats the first
        xs = x if npad else x[:-1]
        zs = z if npz else z[:-1]
        pad = ((npad, max(npad - 1, 0)), (npz, max(npz - 1, 0)))
        top = np.pad(self.surface_map(pattern, xs, zs, "top"), pad)
        bot = np.pad(self.surface_map(pattern, xs, zs, "bottom"), pad)
        mx, mz = top.shape
        Ft = np.fft.rfft2(top)
        Fb = np.fft.rfft2(bot)
        K = self._wavenumbers(mx, mz, self.h_mm)
        g = self.gap_mm
        yc = np.clip(y, -g / 2, g / 2)
        even = 0.5 * (Ft + Fb)
        odd = 0.5 * (Ft - Fb)
        out = np.zeros((nx, ny, nz))
        ox = slice(0, nx) if npad else slice(0, nx - 1)
        oz = slice(0, nz) if npz else slice(0, nz - 1)
        for j, yy in enumerate(yc):
            pe, po = plane_transfer(K, float(yy), g)
            plane = np.fft.irfft2(even * pe + odd * po, s=(mx, mz))
            out[ox, j, oz] = plane[npad:npad + len(xs), npz:npz + len(zs)]
        if not npad:
            out[-1, :, :] = out[0, :, :]
        if not npz:
            out[:, :, -1] = out[:, :, 0]
        if not np.all(np.isfinite(out)):
            raise ValueError(f"sampled pattern {pattern.name!r}: non-finite basis "
                             f"(a mode overflowed cosh at W {W:g} x D {D:g} mm)")
        return out

    # ------------------------------------------------------------ planes
    def _npad(self, px_mm, axis="x"):
        pad = self.x_pad_mm if axis == "x" else self.z_pad_mm
        npad = int(round(pad / px_mm))
        if npad < 0 or abs(npad * px_mm - pad) > 1e-9:
            raise ValueError(f"{axis}_pad_mm {pad} must be >= 0 and a whole "
                             f"number of steps at {px_mm} mm")
        return npad

    def _wavenumbers(self, mx, nz, px_mm):
        kx = 2 * np.pi * np.fft.fftfreq(mx, d=px_mm)
        kz = 2 * np.pi * np.fft.rfftfreq(nz, d=px_mm)
        return np.hypot(kx[:, None], kz[None, :])

    def plane_from_faces(self, top, bottom, px_mm, y_mm):
        """The potential on the plane y_mm (from the midline) between the
        boards, given each board's face potential (V) on the px_mm pixel
        grid (pixel_centres). Closed form per Fourier mode (plane_transfer),
        with x_pad_mm of grounded margin each side of the board and z_pad_mm
        beyond each end (periodic along an axis whose margin is 0), as in
        sampled_basis. Returns (nx, nz) on the same pixels."""
        x, z = pixel_centres(self, px_mm)
        top, bottom = np.asarray(top, float), np.asarray(bottom, float)
        for nm, m in (("top", top), ("bottom", bottom)):
            if m.shape != (len(x), len(z)):
                raise ValueError(f"{nm} face map has shape {m.shape}, expected "
                                 f"{(len(x), len(z))} at {px_mm} mm")
            if not np.all(np.isfinite(m)):
                raise ValueError(f"{nm} face map has non-finite values")
        npad, npz = self._npad(px_mm), self._npad(px_mm, axis="z")
        T = np.pad(top, ((npad, npad), (npz, npz)))
        B = np.pad(bottom, ((npad, npad), (npz, npz)))
        K = self._wavenumbers(T.shape[0], T.shape[1], px_mm)
        pe, po = plane_transfer(K, float(y_mm), self.gap_mm)
        Ft, Fb = np.fft.rfft2(T), np.fft.rfft2(B)
        plane = np.fft.irfft2(0.5 * (Ft + Fb) * pe + 0.5 * (Ft - Fb) * po, s=T.shape)
        return plane[npad:npad + len(x), npz:npz + len(z)]

    def invert_plane(self, target_fn, px_mm, y_mm, *, relation, regularisation,
                     mask=None):
        """Face potentials that put target_fn(x, z) (V; x from the centre
        line, broadcast grids (n, 1) and (1, m)) on the plane y_mm.
        One plane fixes one combination of the boards, so the relation
        is stated: 'mirror' (top = bottom), 'antimirror' (top = -bottom)
        or 'top_only' (bottom held at 0). The inversion is ill-posed (a
        mode of wavenumber K reaches the plane with transfer T(K) < 1, so
        fine detail needs huge face amplitudes); it is regularised as
        Tikhonov, S = T M / (T^2 + lambda), with lambda = regularisation
        > 0 required. The target is evaluated on the padded pixel grid
        (into the grounded margins, x and z, which the solved faces cannot use and
        which is dropped), and the faces are then put back through
        plane_from_faces, so the report is the TRUE residual of what can
        be built: rms and max of (plane - target) over `mask` (bool (nx,
        nz), default the whole board), the peak face potential, and the
        cutoff wavelength where T^2 = lambda.
        Returns (top, bottom, report)."""
        if relation not in _RELATIONS:
            raise ValueError(f"relation {relation!r} is not one of {_RELATIONS}")
        if regularisation is None or not regularisation > 0:
            raise ValueError(f"regularisation must be a stated lambda > 0 (the "
                             f"inversion of an interior plane is ill-posed), got "
                             f"{regularisation!r}")
        x, z = pixel_centres(self, px_mm)
        npad, npz = self._npad(px_mm), self._npad(px_mm, axis="z")
        xp = (np.arange(-npad, len(x) + npad) + 0.5) * px_mm - 0.5 * self.width_mm
        zp = (np.arange(-npz, len(z) + npz) + 0.5) * px_mm
        M = np.asarray(target_fn(xp[:, None], zp[None, :]), float)
        if M.shape != (len(xp), len(zp)):
            raise ValueError(f"target returned shape {M.shape}, expected "
                             f"{(len(xp), len(zp))} (padded grid)")
        if not np.all(np.isfinite(M)):
            raise ValueError("target has non-finite values on the padded grid")
        K = self._wavenumbers(len(xp), len(zp), px_mm)
        pe, po = plane_transfer(K, float(y_mm), self.gap_mm)
        Tk = dict(mirror=pe, antimirror=po, top_only=0.5 * (pe + po))[relation]
        if not np.any(np.abs(Tk) > 0):
            raise ValueError(f"relation {relation!r} puts nothing on the plane y = "
                             f"{y_mm} mm (an antimirror pair is zero on the midplane)")
        S = np.fft.irfft2(np.fft.rfft2(M) * Tk / (Tk ** 2 + regularisation), s=M.shape)
        face = S[npad:npad + len(x), npz:npz + len(z)]
        top = face
        bottom = dict(mirror=face, antimirror=-face, top_only=np.zeros_like(face))[relation]
        plane = self.plane_from_faces(top, bottom, px_mm, y_mm)
        sel = np.ones(plane.shape, bool) if mask is None else np.asarray(mask, bool)
        if sel.shape != plane.shape or not sel.any():
            raise ValueError(f"mask must be a non-empty bool array of shape {plane.shape}")
        Mb = M[npad:npad + len(x), npz:npz + len(z)]
        resid = (plane - Mb)[sel]
        # cutoff: the smallest K on the grid where T^2 falls below lambda
        k1 = np.linspace(0.0, float(K.max()), 4096)
        e1, o1 = plane_transfer(k1, float(y_mm), self.gap_mm)
        t1 = dict(mirror=e1, antimirror=o1, top_only=0.5 * (e1 + o1))[relation]
        below = np.nonzero(t1 ** 2 < regularisation)[0]
        if len(below) and below[0] == 0:
            raise ValueError(f"regularisation {regularisation} is above T(0)^2 = "
                             f"{t1[0] ** 2:.3g} for {relation!r} at y = {y_mm} mm: "
                             f"every mode would be suppressed")
        # None: T^2 stays above lambda up to the grid's Nyquist wavenumber
        cutoff = float(2 * np.pi / k1[below[0]]) if len(below) else None
        report = dict(relation=relation, y_mm=float(y_mm), regularisation=float(regularisation),
                      px_mm=float(px_mm), x_pad_mm=float(self.x_pad_mm),
                      residual_rms_v=float(np.sqrt(np.mean(resid ** 2))),
                      residual_max_v=float(np.abs(resid).max()),
                      target_rms_v=float(np.sqrt(np.mean(Mb[sel] ** 2))),
                      face_peak_v=float(np.abs(face).max()),
                      cutoff_wavelength_mm=cutoff)
        return top, bottom, report

    # ------------------------------------------------------------ SimSpec
    def to_simspec(self):
        """The SimSpec the 3-D runner flies: one electrode per pattern,
        each with the two board plates as its shapes (the plates are what
        the hit test sees; the bases come from bases_fn, not from the
        shapes), the drive groups, and the source/gas/integration dicts.
        The geometry alone could NOT reproduce the field: a reload of this
        SimSpec through build_run would rasterize and SOLVE the plates as
        plain metal. Keep the SlabFieldSpec beside any saved run."""
        from ion_gym.io.sim_spec import (SimSpec, GeometrySpec, ElectrodeSpec,
                                         ShapeSpec, SourceSpec, CollisionSpec,
                                         IntegrationSpec, RFGroupSpec)
        from ion_gym.io.lattice import cover_extent_mm
        self.validate()
        h = self.h_mm
        W = cover_extent_mm(self.width_mm, h)
        D = cover_extent_mm(self.depth_mm, h)
        if W != self.width_mm or D != self.depth_mm:
            raise ValueError(
                f"width_mm {self.width_mm} and depth_mm {self.depth_mm} must "
                f"be whole cells at h {h} mm (nearest conforming: {W}, {D})")
        b_lo, b_hi, t_lo, t_hi = self.board_faces_mm()

        def plate(y0):
            return ShapeSpec.from_dict(dict(
                type="rect", x_mm=0.0, y_mm=y0, width_mm=W,
                height_mm=self.board_t_mm,
                extrude=dict(axis="z", lo_mm=0.0, hi_mm=D)))

        els = []
        for p in self.patterns:
            els.append(ElectrodeSpec(name=p.name, dc=float(p.dc),
                                     rf_groups=list(p.rf_groups),
                                     color=list(p.color),
                                     shapes=[plate(b_lo), plate(t_lo)]))
        geom = GeometrySpec(width_mm=W, height_mm=self.height_mm, depth_mm=D,
                            mm_per_gu=h, electrodes=els,
                            rf_groups=[RFGroupSpec.from_dict(dict(g))
                                       for g in self.rf_groups])
        spec = SimSpec(
            name=self.name, geometry=geom,
            source=SourceSpec.from_dict(dict(self.source or {})),
            collisions=CollisionSpec.from_dict(dict(self.collisions or {})),
            integration=IntegrationSpec.from_dict(
                dict(self.integration or {})))
        spec.validate()
        return spec

    # ------------------------------------------------------------ providers
    def masks_fn(self, spec, verbose=False):
        """{electrode index: (nx, ny, nz) bool}: each board's nodes
        labelled by the pattern with the largest |map| there."""
        from ion_gym.physics.build_stl3d import _grid_from_spec
        nx, ny, nz, h = _grid_from_spec(spec)
        x, y, z = self._axes(nx, ny, nz)
        b_lo, b_hi, t_lo, t_hi = self.board_faces_mm()
        ys = y + self.y_mid_mm
        in_bottom = (ys >= b_lo - 1e-9) & (ys <= b_hi + 1e-9)
        in_top = (ys >= t_lo - 1e-9) & (ys <= t_hi + 1e-9)
        masks = {i: np.zeros((nx, ny, nz), bool)
                 for i in range(1, len(self.patterns) + 1)}
        for board, rows in (("bottom", in_bottom), ("top", in_top)):
            stack = np.stack([np.abs(self.surface_map(p, x, z, board))
                              for p in self.patterns])          # (P, nx, nz)
            if not np.any(stack > 0):
                raise ValueError(f"no pattern has any amplitude on the "
                                 f"{board} board; a board without a map "
                                 f"is a floating plate the solution does "
                                 f"not describe")
            # partition by each map normalised to its own peak, so a
            # weak pattern (a 1 V/V wave under a 3 V/V RF envelope) still
            # owns the nodes where it is relatively strongest; a pattern
            # is also given the node of its own peak outright, so every
            # pattern with a map on this board owns at least one node
            peak = stack.reshape(len(self.patterns), -1).max(axis=1)
            norm = np.where(peak[:, None, None] > 0,
                            stack / np.where(peak[:, None, None] > 0, peak[:, None, None], 1.0),
                            -1.0)
            owner = np.argmax(norm, axis=0)                       # (nx, nz)
            reserved = np.zeros(stack.shape[1:], bool)
            for i in range(len(self.patterns)):
                if peak[i] > 0:
                    cand = np.where(reserved, -1.0, stack[i])   # best unreserved node
                    flat = int(np.argmax(cand))
                    owner.flat[flat] = i
                    reserved.flat[flat] = True
            for i in range(len(self.patterns)):
                sel = owner == i                                  # (nx, nz)
                masks[i + 1][:, rows, :] |= sel[:, None, :]
        for i, p in enumerate(self.patterns, start=1):
            if not masks[i].any():
                raise ValueError(f"slab_field: pattern {p.name!r} owns no board "
                                 f"node (its map is never the largest on either "
                                 f"board); a pattern that draws nothing is a "
                                 f"zero electrode, remove it or give it a map")
            if verbose:
                print(f"  slab_field: {p.name!r} owns {int(masks[i].sum())} "
                      f"board nodes")
        return masks

    def bases_fn(self, spec, masks, mirror_axes, verbose=False):
        """{electrode index: float32 basis} from the closed form. A
        declared mirror is refused: the solution already covers the whole
        gap and the two boards may differ."""
        if any(mirror_axes):
            raise ValueError(f"slab_field: declared mirror axes "
                             f"{mirror_axes} are not supported; the closed "
                             f"form covers the full gap (unmirrored boards)")
        shape = next(iter(masks.values())).shape
        x, y, z = self._axes(*shape)
        bases = {}
        for i, p in enumerate(self.patterns, start=1):
            if isinstance(p, SampledPattern):
                b = self.sampled_basis(p, x, y, z)
            else:
                b = np.zeros(shape)
                for m in p.modes:
                    b += self.mode_basis(m, x, y, z)
            bases[i] = b.astype(np.float32)
            if verbose:
                print(f"  slab_field: basis {p.name!r} range "
                      f"[{b.min():.3f}, {b.max():.3f}] V/V")
        return bases

    def geom_bytes(self, spec) -> bytes:
        """Cache-key material: the whole field-first description (every
        mode, amplitude and frame number changes the bases)."""
        import hashlib
        import json
        plain = [asdict(p) if isinstance(p, SlabPattern) else None for p in self.patterns]
        h = hashlib.sha256(json.dumps(dict(
            gap=self.gap_mm, t=self.board_t_mm, w=self.width_mm, d=self.depth_mm,
            h=self.h_mm, clr=self.clearance_mm, xpad=self.x_pad_mm, zpad=self.z_pad_mm, patterns=plain,
            groups=self.rf_groups), sort_keys=True).encode())
        nx = int(round(self.width_mm / self.h_mm)) + 1
        nz = int(round(self.depth_mm / self.h_mm)) + 1
        x = np.arange(nx) * self.h_mm - 0.5 * self.width_mm
        z = np.arange(nz) * self.h_mm
        for p in self.patterns:
            if isinstance(p, SampledPattern):
                h.update(p.name.encode())
                for board in ("top", "bottom"):
                    h.update(np.ascontiguousarray(
                        self.surface_map(p, x, z, board), dtype=np.float64).tobytes())
                h.update(json.dumps(dict(dc=p.dc, g=p.rf_groups)).encode())
        return h.digest()

    def build_run(self, verbose=False):
        """(model, fly_fn, col_names, births) through the 3-D runner."""
        from ion_gym.physics.build_stl3d import build_stl3d_run
        spec = self.to_simspec()
        return spec, build_stl3d_run(
            spec, verbose=verbose, masks_fn=self.masks_fn,
            geom_bytes=self.geom_bytes, tag=CACHE_TAG, bases_fn=self.bases_fn)


@dataclass
class DriveState(_StrictAttrs):
    """One quasi-static state of the slow drive: the voltage (V) each slow
    group holds in it. A state is a snapshot, so fast groups (RF) are not
    stated; they are averaged into the pseudopotential instead. t_us is
    the instant the state was sampled at (DriveModel.from_groups), or
    None for a state written by hand."""
    name: str
    group_v: dict = field(default_factory=dict)
    t_us: Optional[float] = None


@dataclass
class DriveModel(_StrictAttrs):
    """The drive a board is designed for: every group the deck carries
    (RFGroupSpec dicts), which of them are SLOW (stated per state), and
    the states. A net is a set of group memberships plus a DC level, so
    its voltage in state s is dc + the sum of its slow groups' voltages in
    s; that state vector is what the net assigner matches against a
    target (mosaic_raster.MatchChannel with metric 'correlation').

    Build the states with from_groups, which samples the groups' own
    waveforms (build_planar.drive_voltage, the integrator's mirror), so
    the states cannot drift from the drive that is flown."""
    groups: List[dict] = field(default_factory=list)
    slow: List[str] = field(default_factory=list)
    states: List[DriveState] = field(default_factory=list)

    def validate(self):
        names = [g["name"] for g in self.groups]
        if len(set(names)) != len(names):
            raise ValueError(f"DriveModel: duplicate group names {names}")
        unknown = sorted(set(self.slow) - set(names))
        if unknown:
            raise ValueError(f"DriveModel: slow group(s) {unknown} are not "
                             f"among the groups {names}")
        for st in self.states:
            missing = sorted(set(self.slow) - set(st.group_v))
            extra = sorted(set(st.group_v) - set(self.slow))
            if missing or extra:
                raise ValueError(f"DriveModel: state {st.name!r} must state "
                                 f"exactly the slow groups; missing {missing}, "
                                 f"not slow {extra}")

    @classmethod
    def from_groups(cls, groups, slow, n_states: int) -> "DriveModel":
        """States sampled from the slow groups' waveforms at the centres of
        n_states equal steps of one period, t_s = (s + 1/2) / (n_states f).
        Sampling at step centres keeps a square drive whose phases are
        multiples of 360 / n_states off its edges. Every slow group must
        share one frequency (a state is a phase of ONE period). Each state
        is named by the slow groups it holds below their offset, in group
        order ('low TW1,TW2,TW3,TW4'), computed, never assumed."""
        from ion_gym.io.sim_spec import RFGroupSpec
        from ion_gym.physics.build_planar import drive_voltage
        if n_states < 2:
            raise ValueError(f"n_states must be >= 2, got {n_states}")
        by_name = {g["name"]: g for g in groups}
        unknown = sorted(set(slow) - set(by_name))
        if unknown:
            raise ValueError(f"slow group(s) {unknown} are not among the "
                             f"groups {sorted(by_name)}")
        if not slow:
            raise ValueError("no slow groups: a drive with no slow groups has "
                             "one state and nothing to match across states")
        freqs = sorted({float(by_name[n]["frequency_hz"]) for n in slow})
        if len(freqs) != 1 or freqs[0] <= 0:
            raise ValueError(f"slow groups must share one positive frequency, "
                             f"got {freqs} Hz")
        period_us = 1e6 / freqs[0]
        t_us = (np.arange(n_states) + 0.5) * period_us / n_states
        specs = {n: RFGroupSpec.from_dict(dict(by_name[n])) for n in slow}
        volts = {n: drive_voltage(specs[n], t_us) for n in slow}
        states = []
        for s in range(n_states):
            gv = {n: float(volts[n][s]) for n in slow}
            low = [n for n in slow
                   if gv[n] < float(getattr(specs[n], "offset_v", 0.0))]
            states.append(DriveState(name="low " + ",".join(low) if low else "none low",
                                     group_v=gv, t_us=float(t_us[s])))
        dm = cls(groups=[dict(g) for g in groups], slow=list(slow), states=states)
        dm.validate()
        return dm

    def state_vector(self, rf_groups, dc: float = 0.0) -> np.ndarray:
        """(n_states,) voltage of a net with these group memberships and
        this DC level in each state; fast groups contribute nothing."""
        known = {g["name"] for g in self.groups}
        unknown = sorted(set(rf_groups) - known)
        if unknown:
            raise ValueError(f"state_vector: group(s) {unknown} are not in the "
                             f"drive model ({sorted(known)})")
        slow = [g for g in rf_groups if g in self.slow]
        return np.array([float(dc) + sum(st.group_v[g] for g in slow)
                         for st in self.states])


@dataclass
class ChannelFrame:
    """Channel coordinates in the board plane, on a pixel grid whose
    centres are those of mosaic_raster (x from the board centre line,
    z from 0, both mm):
      psi  (mm)  along the channel, from the inlet;
      chi  (0-1) across the channel, 0 on wall A and 1 on wall B;
      dist_a_mm, dist_b_mm  the distance (mm) from each pixel centre to
                 the nearest point of wall A and of wall B;
      inside     the pixels in the channel (all four are NaN outside).
    chi follows the flow (in a bend its lines crowd toward the inner
    wall); a wall distance keeps a constant offset from that wall (in a
    square bend its lines are nested squares round the corner). Which one
    a layout follows is the caller's choice.
    A map written in (psi, chi) follows the channel round any bend, so a
    wave k psi has its fronts across the channel and a stripe chi = c runs
    along it. On a straight board psi = z and chi = (x + W/2) / W
    exactly (ChannelFrame.straight; from_outline reproduces them)."""
    px_mm: float
    x_mm: np.ndarray
    z_mm: np.ndarray
    inside: np.ndarray
    psi: np.ndarray
    chi: np.ndarray
    dist_a_mm: np.ndarray
    dist_b_mm: np.ndarray
    width_mm: float
    length_mm: float
    note: str = ""
    ports: Optional[np.ndarray] = None
    s_mm: Optional[np.ndarray] = None
    n_mm: Optional[np.ndarray] = None
    path_length_mm: Optional[float] = None
    path_note: str = ""

    @staticmethod
    def _pixels(sf, px_mm):
        x, z = pixel_centres(sf, px_mm)
        if len(x) < 2 or len(z) < 2:
            raise ValueError(f"px_mm {px_mm} leaves {len(x)} x {len(z)} pixels; a "
                             f"channel frame needs at least 2 along each axis")
        return x, z

    @classmethod
    def straight(cls, sf, px_mm) -> "ChannelFrame":
        """The whole board as a straight channel along +z: no solve."""
        x, z = cls._pixels(sf, px_mm)
        X, Z = np.meshgrid(x, z, indexing="ij")
        ports = np.zeros(X.shape, bool)
        ports[:, 0] = ports[:, -1] = True
        return cls(px_mm=px_mm, x_mm=x, z_mm=z, inside=np.ones(X.shape, bool), ports=ports,
                   psi=Z.copy(), chi=(X + 0.5 * sf.width_mm) / sf.width_mm,
                   dist_a_mm=X + 0.5 * sf.width_mm, dist_b_mm=0.5 * sf.width_mm - X,
                   width_mm=float(sf.width_mm), length_mm=float(sf.depth_mm),
                   note="straight board: psi = z, chi = (x + W/2) / W, wall A at x = -W/2")

    @classmethod
    def from_outline(cls, sf, px_mm, outline, *, inlet_edge: int,
                     outlet_edge: int, n_parallel: int = 2) -> "ChannelFrame":
        """Potential flow through a channel outline (a polygon of (x, z)
        vertices, x from the board centre line). Edge i runs from vertex
        i to vertex i + 1; inlet_edge and outlet_edge are the ports, and
        the two chains of edges between them are wall A (after the inlet)
        and wall B (after the outlet).

        Two Laplace solves (solver2d.solve_laplace on the channel's pixels
        as the active domain, walls and ports mirror-Neumann where not
        fixed), run concurrently through candidate_pool.pooled_map (the
        sparse LU releases the GIL):
          psi01: 0 on the inlet pixels, 1 on the outlet pixels, Neumann on
                 the walls (flow lines follow the walls);
          chi01: 0 on wall A pixels, 1 on wall B pixels, Neumann at the
                 ports (the conjugate, constant along each wall).
        A pixel whose centre is within one pixel of a port or a wall is
        fixed on it; a corner pixel is fixed in both solves, and one
        within a pixel of both ports (or both walls) is refused. Scaling,
        stated: psi = d_in + psi01 S, with d_in the mean distance of the
        inlet pixels from the inlet line and S = (inlet width) / E, E the
        Dirichlet energy of psi01 (its flux through the channel, the sum
        of squared steps between neighbouring channel pixels). S is the
        flow-resistance length between the port pixel lines, so psi = z
        in every straight section of uniform width (the straight arms of
        a bent channel included) and psi through a bend is its equivalent
        straight length; length_mm = d_in + S + d_out;
        chi = (a + chi01 (w - a - b)) / w with w the inlet width and a, b
        the mean wall-pixel distances. On a straight board these are
        exactly z and (x + W/2) / W."""
        from ion_gym.physics.raster2d import _polygon_mask
        from ion_gym.physics.solver2d import solve_laplace
        from ion_gym.physics.candidate_pool import pooled_map
        pts = np.asarray(outline, float)
        if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 3:
            raise ValueError(f"outline needs >= 3 (x, z) vertices, got shape {pts.shape}")
        n_e = len(pts)
        if not (0 <= inlet_edge < n_e and 0 <= outlet_edge < n_e) or inlet_edge == outlet_edge:
            raise ValueError(f"inlet_edge {inlet_edge} and outlet_edge {outlet_edge} must "
                             f"be distinct edge indices in 0..{n_e - 1}")
        wall_a = [(inlet_edge + j) % n_e for j in range(1, (outlet_edge - inlet_edge) % n_e)]
        wall_b = [(outlet_edge + j) % n_e for j in range(1, (inlet_edge - outlet_edge) % n_e)]
        if not wall_a or not wall_b:
            raise ValueError(f"the ports (edges {inlet_edge}, {outlet_edge}) are adjacent: "
                             f"one wall has no edge")
        x, z = cls._pixels(sf, px_mm)
        X, Z = np.meshgrid(x, z, indexing="ij")
        inside = _polygon_mask(X, Z, {"points_mm": pts.tolist()})
        if not inside.any():
            raise ValueError("the outline contains no pixel center")
        # distance of every pixel centre to every edge
        a, b = pts, np.roll(pts, -1, axis=0)
        d = np.empty((n_e,) + X.shape)
        for i in range(n_e):
            e = b[i] - a[i]
            L2 = float(e @ e)
            if L2 == 0.0:
                raise ValueError(f"outline edge {i} has zero length")
            t = np.clip(((X - a[i, 0]) * e[0] + (Z - a[i, 1]) * e[1]) / L2, 0.0, 1.0)
            d[i] = np.hypot(X - (a[i, 0] + t * e[0]), Z - (a[i, 1] + t * e[1]))
        # a boundary pixel is one within a pixel of a boundary part; a
        # corner pixel lies on a port AND a wall and is fixed in both solves
        d_of = dict(inlet=d[inlet_edge], outlet=d[outlet_edge],
                    wall_a=d[wall_a].min(axis=0), wall_b=d[wall_b].min(axis=0))
        sets = {nm: inside & (dd <= px_mm + 1e-12) for nm, dd in d_of.items()}
        for nm, m in sets.items():
            if not m.any():
                raise ValueError(f"no pixel within {px_mm} mm of the {nm.replace('_', ' ')}; "
                                 f"refine px_mm or check the edge indices")
        for lo, hi in (("inlet", "outlet"), ("wall_a", "wall_b")):
            both = sets[lo] & sets[hi]
            if both.any():
                raise ValueError(f"{int(both.sum())} pixel(s) lie within {px_mm} mm of both "
                                 f"the {lo} and the {hi}: the channel is too short or "
                                 f"narrow for this pixel; refine px_mm")
        dist = {nm: float(d_of[nm][m].mean()) for nm, m in sets.items()}

        def job(pair):
            lo, hi = pair
            fixed = sets[lo] | sets[hi]
            val = np.where(sets[hi], 1.0, 0.0)
            return solve_laplace(fixed, val, px_mm, symmetry="planar", active=inside)

        psi01, chi01 = pooled_map(job, [("inlet", "outlet"), ("wall_a", "wall_b")],
                                  n_parallel=n_parallel)
        w_in = float(np.hypot(*(b[inlet_edge] - a[inlet_edge])))
        w_out = float(np.hypot(*(b[outlet_edge] - a[outlet_edge])))
        # Dirichlet energy over neighbouring channel pixel pairs (both axes)
        energy = 0.0
        for ax in (0, 1):
            a_ = np.take(psi01, range(psi01.shape[ax] - 1), axis=ax)
            b_ = np.take(psi01, range(1, psi01.shape[ax]), axis=ax)
            both = (np.take(inside, range(inside.shape[ax] - 1), axis=ax)
                    & np.take(inside, range(1, inside.shape[ax]), axis=ax))
            energy += float(np.sum((b_ - a_)[both] ** 2))
        if not energy > 0:
            raise ValueError("psi solve has no gradient through the channel")
        span = w_in / energy
        length = dist["inlet"] + span + dist["outlet"]
        psi = dist["inlet"] + psi01 * span
        chi = (dist["wall_a"] + chi01 * (w_in - dist["wall_a"] - dist["wall_b"])) / w_in
        psi = np.where(inside, psi, np.nan)
        chi = np.where(inside, chi, np.nan)
        dist_a = np.where(inside, d_of["wall_a"], np.nan)
        dist_b = np.where(inside, d_of["wall_b"], np.nan)
        return cls(px_mm=px_mm, x_mm=x, z_mm=z, inside=inside, psi=psi, chi=chi,
                   dist_a_mm=dist_a, dist_b_mm=dist_b, ports=sets["inlet"] | sets["outlet"],
                   width_mm=w_in, length_mm=length,
                   note=(f"potential flow over a {n_e}-vertex outline at {px_mm:g} mm: "
                         f"inlet {w_in:.3f} mm wide, outlet {w_out:.3f} mm, equivalent "
                         f"straight length {length:.3f} mm (flow resistance)"))

    def _lookup(self, arr, x, z):
        """arr at points (x[i], z[j]) through grid_lookup (bilinear inside
        the channel, nearest pixel at its edge)."""
        return grid_lookup(arr, self.x_mm, self.z_mm, x, z)

    _COORDS = ("psi", "chi", "dist_a_mm", "dist_b_mm", "s_mm", "n_mm")

    def centre_path(self, pieces, *, fronts: str, tie_mm: Optional[float] = None,
                    band_px: float = 0.75) -> "ChannelFrame":
        """A copy of this frame with s_mm and n_mm set from a centre path.

        pieces: the path from the inlet to the outlet, in order, each a dict
          {'line': ((x0, z0), (x1, z1))} or
          {'arc': {'centre': (cx, cz), 'radius': r, 'start_deg': a0,
                   'end_deg': a1}} (angles in the board plane from +x
                   toward +z; the arc runs from a0 to a1, |a1 - a0| < 360),
          x from the board centre line, z from 0, mm. Each piece must start
          where the previous one ends (refused otherwise).
        s_mm: arc length (mm) along the path, from its start;
        n_mm: signed distance (mm) from the nearest point of the path,
          positive on the left of the direction of travel (x drawn to the
          right, z up). n_mm is the nearest-point distance under either
          front rule.
        fronts 'nearest': s_mm is the arc length of the nearest point of the
          path, so the fronts are normal to the path (radial in an arc). It
          is exact and needs no solve. It is defined only where the nearest
          point is unique: a pixel at which the distance along the path has
          two local minima within tie_mm of each other (and more than
          tie_mm apart in s) is ambiguous, and the method refuses, naming
          the count and the first such pixel. The inner side of a sharp
          corner is the case this catches. Outside a sharp corner every
          pixel projects onto the vertex, so s_mm is constant there; a path
          with sharp corners belongs to the harmonic rule.
        fronts 'harmonic': s_mm is fixed to its nearest-point value on the
          pixels within band_px pixels of the path and on the port pixels,
          and is the solution of Laplace's equation everywhere else in the
          channel (solver2d.solve_laplace with the channel as the active
          domain, so the walls are mirror Neumann and the fronts meet them
          at right angles). On the path itself s_mm is the arc length under
          both rules.
        tie_mm defaults to the frame's pixel. On a straight frame with the
        centre line as the path, either rule gives s_mm = z and n_mm = -x
        (left of +z travel is -x) exactly."""
        if fronts not in ("nearest", "harmonic"):
            raise ValueError(f"fronts must be 'nearest' or 'harmonic', got {fronts!r}")
        tie = float(self.px_mm if tie_mm is None else tie_mm)
        if not tie > 0:
            raise ValueError(f"tie_mm must be > 0, got {tie_mm!r}")
        segs = _path_pieces(pieces)
        X, Z = np.meshgrid(self.x_mm, self.z_mm, indexing="ij")
        ins = self.inside
        s_all, n_all, d_all, amb = _nearest_on_path(segs, X[ins], Z[ins], tie)
        total = segs[-1]["s0"] + segs[-1]["length"]
        s_map = np.full(X.shape, np.nan)
        n_map = np.full(X.shape, np.nan)
        n_map[ins] = n_all
        if fronts == "nearest":
            if amb.any():
                k = int(np.argmax(amb))
                raise ValueError(
                    f"centre_path(fronts='nearest'): {int(amb.sum())} channel pixel(s) have two "
                    f"nearest points on the path within {tie:g} mm of each other (first at x "
                    f"{X[ins][k]:.3f} z {Z[ins][k]:.3f} mm, {d_all[k]:.3f} mm from the path); "
                    f"the nearest-point arc length jumps there. Round the path's corners or "
                    f"use fronts='harmonic'")
            s_map[ins] = s_all
            how = "nearest-point arc length (fronts normal to the path)"
        else:
            from ion_gym.physics.solver2d import solve_laplace
            if self.ports is None:
                raise ValueError("centre_path(fronts='harmonic') needs the frame's port pixels; "
                                 "this frame has none (build it with straight or from_outline)")
            near = np.zeros(X.shape, bool)
            near[ins] = d_all <= band_px * self.px_mm
            if not near.any():
                raise ValueError(f"no channel pixel within {band_px} pixels of the path")
            fixed = ins & (near | self.ports)
            val = np.zeros(X.shape)
            val[ins] = s_all
            sol = solve_laplace(fixed, val, self.px_mm, symmetry="planar", active=ins)
            s_map[ins] = sol[ins]
            how = (f"harmonic between the path ({band_px:g} px band) and the ports, Neumann "
                   f"at the walls")
        import dataclasses
        return dataclasses.replace(
            self, s_mm=s_map, n_mm=n_map, path_length_mm=float(total),
            path_note=f"center path of {len(segs)} pieces, {total:.3f} mm; s_mm by {how}")

    def valley_path(self, u_map, x_axis, z_axis, *, max_offset_mm: float,
                    smooth_mm: float) -> list:
        """Centre-path pieces (lines) along the valley of a plane map u_map
        (e.g. mosaic_raster.effective_potential_plane's u_v) on the grid
        (x_axis, z_axis): for every px_mm bin of this frame's s_mm, the
        channel pixel with the lowest u among those with |n_mm| <=
        max_offset_mm; the points are then averaged along s over a moving
        window of smooth_mm (shrinking at the ends), and the first and
        last points are extended by half a bin along the path so that the
        new path starts and ends on the port lines. Needs centre_path."""
        if self.s_mm is None:
            raise ValueError("valley_path needs s_mm and n_mm: call centre_path first")
        if not max_offset_mm > 0 or not smooth_mm >= 0:
            raise ValueError(f"max_offset_mm > 0 and smooth_mm >= 0 needed, got "
                             f"{max_offset_mm}, {smooth_mm}")
        u = grid_lookup(np.asarray(u_map, float), x_axis, z_axis, self.x_mm, self.z_mm)
        X, Z = np.meshgrid(self.x_mm, self.z_mm, indexing="ij")
        ok = self.inside & (np.abs(self.n_mm) <= max_offset_mm) & np.isfinite(u)
        b = np.floor(self.s_mm[ok] / self.px_mm).astype(int)
        uu, xx, zz = u[ok], X[ok], Z[ok]
        order = np.lexsort((uu, b))
        b, first = np.unique(b[order], return_index=True)
        pts = np.stack([xx[order][first], zz[order][first]], axis=1)
        if len(pts) < 3:
            raise ValueError(f"valley_path found {len(pts)} bins; the path is too short")
        if np.any(np.diff(b) != 1):
            raise ValueError(f"valley_path: s bins {int(np.sum(np.diff(b) != 1))} gap(s) with "
                             f"no pixel within {max_offset_mm} mm of the path")
        k = int(round(0.5 * smooth_mm / self.px_mm))
        if k > 0:
            cs = np.concatenate([[[0.0, 0.0]], np.cumsum(pts, axis=0)])
            i = np.arange(len(pts))
            lo, hi = np.maximum(i - k, 0), np.minimum(i + k + 1, len(pts))
            lo, hi = np.maximum(lo, 2 * i - hi + 1), np.minimum(hi, 2 * i - lo + 1)
            pts = (cs[hi] - cs[lo]) / (hi - lo)[:, None]
        for end, nxt in ((0, 1), (-1, -2)):
            d = pts[end] - pts[nxt]
            pts[end] = pts[end] + 0.5 * self.px_mm * d / np.hypot(*d)
        keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-9])
        pts = pts[keep]
        return [{"line": (tuple(a), tuple(b_))} for a, b_ in zip(pts[:-1], pts[1:])]

    def sample(self, fn, x, z, outside: float, coords=("psi", "chi")):
        """fn(*arrays) on the (len(x), len(z)) grid of points, the arrays
        being the named channel coordinates in the order given (any of
        psi, chi, dist_a_mm, dist_b_mm, and s_mm, n_mm once centre_path
        has set them); points outside the channel take `outside` (a
        stated value, not a default)."""
        bad = [c for c in coords if c not in self._COORDS]
        if bad or not coords:
            raise ValueError(f"coords {list(coords)}: each must be one of {self._COORDS}")
        unset = [c for c in coords if getattr(self, c) is None]
        if unset:
            raise ValueError(f"coords {unset} are not set on this frame (call centre_path)")
        vals = [self._lookup(getattr(self, c), x, z) for c in coords]
        ok = np.logical_and.reduce([np.isfinite(v) for v in vals])
        out = np.full(vals[0].shape, float(outside))
        if ok.any():
            got = np.asarray(fn(*[v[ok] for v in vals]), float)
            if got.shape != vals[0][ok].shape:
                raise ValueError(f"channel map returned shape {got.shape}, expected "
                                 f"{vals[0][ok].shape}")
            out[ok] = got
        return out

    def as_map(self, fn, outside: float, coords=("psi", "chi")):
        """A SampledPattern map callable: f(xg, zg) with xg (n, 1) and zg
        (1, m), as slab_field evaluates sampled maps; fn takes the named
        coordinates (see sample)."""
        def f(xg, zg):
            xg, zg = np.asarray(xg), np.asarray(zg)
            if xg.ndim != 2 or zg.ndim != 2 or xg.shape[1] != 1 or zg.shape[0] != 1:
                raise ValueError(f"channel map needs grids of shape (n, 1) and (1, m), "
                                 f"got {xg.shape} and {zg.shape}")
            return self.sample(fn, xg[:, 0], zg[0, :], outside, coords=coords)
        return f


def _path_pieces(pieces):
    """Validated centre-path pieces with their arc-length offsets: each a
    dict with kind, geometry, length, s0, start and end points."""
    if not pieces:
        raise ValueError("center path has no pieces")
    out, s0, prev_end = [], 0.0, None
    for i, pc in enumerate(pieces):
        if not isinstance(pc, dict) or len(pc) != 1 or next(iter(pc)) not in ("line", "arc"):
            raise ValueError(f"path piece {i} must be {{'line': ...}} or {{'arc': ...}}, got {pc!r}")
        kind, g = next(iter(pc.items()))
        if kind == "line":
            a, b = np.asarray(g[0], float), np.asarray(g[1], float)
            L = float(np.hypot(*(b - a)))
            if L <= 0:
                raise ValueError(f"path piece {i}: zero-length line")
            seg = dict(kind="line", a=a, b=b, length=L, start=a, end=b)
        else:
            c = np.asarray(g["centre"], float)
            r = float(g["radius"])
            a0, a1 = np.radians(float(g["start_deg"])), np.radians(float(g["end_deg"]))
            span = abs(a1 - a0)
            if not r > 0 or not 0 < span < 2 * np.pi:
                raise ValueError(f"path piece {i}: arc needs radius > 0 and 0 < |end - start| "
                                 f"< 360 deg, got r {r}, {g['start_deg']} to {g['end_deg']}")
            seg = dict(kind="arc", c=c, r=r, a0=a0, dir=float(np.sign(a1 - a0)), span=span,
                       length=r * span, start=c + r * np.array([np.cos(a0), np.sin(a0)]),
                       end=c + r * np.array([np.cos(a1), np.sin(a1)]))
        if prev_end is not None and np.hypot(*(seg["start"] - prev_end)) > 1e-9:
            raise ValueError(f"path piece {i} starts at {seg['start'].round(6).tolist()}, not at "
                             f"the previous end {prev_end.round(6).tolist()}")
        seg["s0"] = s0
        s0 += seg["length"]
        prev_end = seg["end"]
        out.append(seg)
    return out


def path_segments(pieces) -> list:
    """The centre path as ChannelFrame.centre_path reads it: validated
    pieces, each a dict with kind ('line' or 'arc'), its geometry, length,
    s0 (arc length at its start) and start and end points. Geometry built
    on the same path (offsets, fronts, fab copper) reads it through this
    function, so the copper and the frame's (s, n) coordinates come from
    one parse of one path."""
    return _path_pieces(pieces)


def _piece_nearest(seg, px, pz):
    """(t, d, n, where) for points on one piece: arc length to the nearest
    point, distance, signed distance (left of travel positive) and where
    the nearest point lies (0 start, 1 interior, 2 end). The distance
    along a line or an arc has one minimum, so this is the piece's only
    local minimum."""
    if seg["kind"] == "line":
        a, e = seg["a"], (seg["b"] - seg["a"]) / seg["length"]
        t = np.clip((px - a[0]) * e[0] + (pz - a[1]) * e[1], 0.0, seg["length"])
        fx, fz = a[0] + t * e[0], a[1] + t * e[1]
        tx, tz = np.full(px.shape, e[0]), np.full(px.shape, e[1])
    else:
        c, r, a0, dr, span = seg["c"], seg["r"], seg["a0"], seg["dir"], seg["span"]
        u = np.mod((np.arctan2(pz - c[1], px - c[0]) - a0) * dr, 2 * np.pi)
        d_s = np.hypot(px - seg["start"][0], pz - seg["start"][1])
        d_e = np.hypot(px - seg["end"][0], pz - seg["end"][1])
        u = np.where(u <= span, u, np.where(d_s <= d_e, 0.0, span))
        ang = a0 + dr * u
        t = r * u
        fx, fz = c[0] + r * np.cos(ang), c[1] + r * np.sin(ang)
        tx, tz = -dr * np.sin(ang), dr * np.cos(ang)
    wx, wz = px - fx, pz - fz
    d = np.hypot(wx, wz)
    n = np.sign(tx * wz - tz * wx) * d
    eps = 1e-12 * max(1.0, seg["length"])
    where = np.where(t <= eps, 0, np.where(t >= seg["length"] - eps, 2, 1))
    return t, d, n, where


def _nearest_on_path(segs, px, pz, tie):
    """(s, n, d, ambiguous) at points (px, pz): arc length and signed
    distance of the nearest point of the path, its distance, and whether
    the distance along the path has a second local minimum within tie of
    the first and more than tie away in s. Local minima of the whole path:
    a piece's interior minimum; a joint where the earlier piece's minimum
    is at its end and the later piece's at its start (counted once); the
    path's own two ends."""
    P = len(segs)
    T, D, N, W = [], [], [], []
    for seg in segs:
        t, d, n, w = _piece_nearest(seg, px, pz)
        T.append(seg["s0"] + t)
        D.append(d)
        N.append(n)
        W.append(w)
    T, D, N, W = map(np.array, (T, D, N, W))
    is_min = W == 1
    is_min[0] |= W[0] == 0
    is_min[-1] |= W[-1] == 2
    for k in range(1, P):
        is_min[k] |= (W[k] == 0) & (W[k - 1] == 2)
    k_best = np.argmin(D, axis=0)
    cols = np.arange(px.size)
    s, n, d = T[k_best, cols], N[k_best, cols], D[k_best, cols]
    rival = is_min & (D <= d[None, :] + tie) & (np.abs(T - s[None, :]) > tie)
    return s, n, d, rival.any(axis=0)


def path_points(pieces, step_mm: float) -> np.ndarray:
    """(m, 2) points (x, z) along a centre path (as ChannelFrame.centre_path
    takes it) at most step_mm apart, for drawing the path on a map."""
    if not step_mm > 0:
        raise ValueError(f"step_mm must be > 0, got {step_mm!r}")
    pts = []
    for seg in _path_pieces(pieces):
        m = max(2, int(np.ceil(seg["length"] / step_mm)) + 1)
        t = np.linspace(0.0, seg["length"], m)
        if seg["kind"] == "line":
            e = (seg["b"] - seg["a"]) / seg["length"]
            pts.append(seg["a"][None, :] + t[:, None] * e[None, :])
        else:
            ang = seg["a0"] + seg["dir"] * t / seg["r"]
            pts.append(seg["c"][None, :] + seg["r"] * np.stack([np.cos(ang), np.sin(ang)], 1))
    return np.concatenate(pts)


def _grid_map_fn(arr, x_axis, z_axis):
    """A SampledPattern map callable over a map held on a pixel grid."""
    arr = np.asarray(arr, float)

    def f(xg, zg):
        xg, zg = np.asarray(xg), np.asarray(zg)
        if xg.ndim != 2 or zg.ndim != 2 or xg.shape[1] != 1 or zg.shape[0] != 1:
            raise ValueError(f"grid map needs grids of shape (n, 1) and (1, m), "
                             f"got {xg.shape} and {zg.shape}")
        return grid_lookup(arr, x_axis, z_axis, xg[:, 0], zg[0, :])
    return f


@dataclass
class TargetSet:
    """What the field should be in each drive state, turned into board
    surface maps the net assigner can match (mosaic_raster: a channel
    whose components are these maps, one per state, against the nets'
    state vectors from DriveModel.state_vector).

    kind 'surface': targets[state] = (top_fn, bottom_fn), the face
        potentials themselves (either may be None for no map).
    kind 'plane': targets[state] = fn, the potential wanted on the
        interior plane y_mm (from the midline), inverted to faces by
        SlabFieldSpec.invert_plane under the stated relation and
        regularisation (both required for this kind).
    Map callables take broadcast grids x (n, 1) from the board centre
    line and z (1, m), mm, and return volts. Callables are not
    serializable, so `source` names the script that defines them."""
    kind: str
    targets: dict
    source: str
    y_mm: float = 0.0
    relation: Optional[str] = None
    regularisation: Optional[float] = None

    def validate(self):
        if self.kind not in ("surface", "plane"):
            raise ValueError(f"TargetSet kind {self.kind!r} is not 'surface' or 'plane'")
        if not self.targets:
            raise ValueError("TargetSet has no targets")
        if not self.source:
            raise ValueError("TargetSet must name its source (the script that defines "
                             "its maps)")
        for st, t in self.targets.items():
            if self.kind == "surface":
                if not (isinstance(t, tuple) and len(t) == 2) or all(f is None for f in t):
                    raise ValueError(f"surface target {st!r} must be (top_fn, bottom_fn) "
                                     f"with at least one map")
            elif not callable(t):
                raise ValueError(f"plane target {st!r} is not callable")
        if self.kind == "plane":
            if self.relation not in _RELATIONS:
                raise ValueError(f"plane targets need relation in {_RELATIONS}, got "
                                 f"{self.relation!r}")
            if self.regularisation is None or not self.regularisation > 0:
                raise ValueError(f"plane targets need a stated regularisation > 0, got "
                                 f"{self.regularisation!r}")

    def check_states(self, drive: "DriveModel"):
        """Refuse unless the targets name exactly the drive's states, in
        the drive's order (the state vectors are matched by position)."""
        want = [st.name for st in drive.states]
        have = list(self.targets)
        if have != want:
            raise ValueError(f"targets name states {have}; the drive model's states "
                             f"are {want} (same names, same order)")

    def surface_patterns(self, sf, px_mm, *, prefix, mask=None):
        """([SampledPattern], report): one pattern per state, named
        f'{prefix}s{i}' in state order (i from 1), carrying that state's
        face maps; report[name] holds the state name and, for 'plane'
        targets, invert_plane's report (residual over mask, face peak,
        cutoff wavelength)."""
        self.validate()
        x, z = pixel_centres(sf, px_mm)
        pats, report = [], {}
        for i, (st, t) in enumerate(self.targets.items(), start=1):
            name = f"{prefix}s{i}"
            if self.kind == "surface":
                top_fn, bottom_fn = t
                rep = dict(state=st, kind="surface")
            else:
                top, bottom, inv = sf.invert_plane(t, px_mm, self.y_mm,
                                                   relation=self.relation,
                                                   regularisation=self.regularisation,
                                                   mask=mask)
                top_fn = _grid_map_fn(top, x, z)
                bottom_fn = None if self.relation == "top_only" else _grid_map_fn(bottom, x, z)
                rep = dict(state=st, kind="plane", **inv)
            pats.append(SampledPattern(name=name, top_fn=top_fn, bottom_fn=bottom_fn,
                                       source=self.source))
            report[name] = rep
        return pats, report


PLATEAU_TOL_V = 1e-9   # profile bins closer than this are one level (rounding on a
#                        mirror-symmetric board; far below any physical feature)


def _profile_minima(u, tol=PLATEAU_TOL_V):
    """Indices of the local minima of a profile u (NaN = no data): each
    run of consecutive finite bins equal to within tol whose neighbours
    on both sides are finite and higher by more than tol gives one
    minimum, at the run's middle bin (a single bin is the strict-minimum
    case). A run touching the profile's end or a NaN is not a minimum."""
    u = np.asarray(u, float)
    out, n, i = [], len(u), 0
    while i < n:                          # i advances past each run: ends in n steps
        if not np.isfinite(u[i]):
            i += 1
            continue
        j = i
        while j + 1 < n and np.isfinite(u[j + 1]) and abs(u[j + 1] - u[i]) <= tol:
            j += 1
        if (i > 0 and j < n - 1 and np.isfinite(u[i - 1]) and np.isfinite(u[j + 1])
                and u[i - 1] > u[i] + tol and u[j + 1] > u[i] + tol):
            out.append((i + j) // 2)
        i = j + 1
    return np.asarray(out, int)


def _well_shape(u, centres, i):
    """(width_mm, depth, centre_mm) of the well at profile bin i of u (a strict local
    minimum). depth is the well's prominence: on each side, the highest u
    met walking outward before a value lower by more than PLATEAU_TOL_V
    (a flat floor is one level) or the end of the finite
    profile); the depth runs from u[i] to the lower of the two. width is
    between the first bins on each side where u reaches half that depth,
    linearly interpolated; None if a side leaves the finite profile first
    (the well is cut by the profile's end or a gap). centre_mm is the
    midpoint of the two half-depth crossings (None with width None)."""
    def climb(step):
        j, top = i, u[i]
        # a bin within PLATEAU_TOL_V below u[i] is the same level (a flat floor
        # found by _profile_minima), not a lower value that ends the climb
        while (0 <= j + step < len(u) and np.isfinite(u[j + step])
               and u[j + step] >= u[i] - PLATEAU_TOL_V):
            j += step
            top = max(top, u[j])
        return top
    depth = float(min(climb(-1), climb(+1)) - u[i])
    if not depth > 0:
        return None, depth, None
    half = u[i] + 0.5 * depth
    xs = []
    for step in (-1, +1):
        j = i
        while 0 <= j + step < len(u) and np.isfinite(u[j + step]) and u[j + step] < half:
            j += step
        k = j + step
        if not (0 <= k < len(u)) or not np.isfinite(u[k]):
            return None, depth, None
        xs.append(centres[j] + (half - u[j]) / (u[k] - u[j]) * (centres[k] - centres[j]))
    return float(abs(xs[1] - xs[0])), depth, float(0.5 * (xs[0] + xs[1]))


def _frame_bins(frame, x, z, along, across, across_centre, band, px_mm):
    """(inside, mid, centres, which) on the (x, z) pixel grid: channel
    pixels, those with |across - across_centre| <= band, the bin centres
    along `along` at px_mm from 0, and each mid pixel's bin."""
    for nm in (along, across):
        if nm not in ChannelFrame._COORDS or getattr(frame, nm) is None:
            raise ValueError(f"frame coordinate {nm!r} is not set (one of "
                             f"{ChannelFrame._COORDS}; s_mm and n_mm need centre_path)")
    a_map = grid_lookup(getattr(frame, along), frame.x_mm, frame.z_mm, x, z)
    c_map = grid_lookup(getattr(frame, across), frame.x_mm, frame.z_mm, x, z)
    inside = np.isfinite(a_map) & np.isfinite(c_map)
    mid = inside & (np.abs(c_map - across_centre) <= band)
    if not mid.any():
        raise ValueError(f"no pixel within {band} of {across} = {across_centre}")
    top = float(np.nanmax(a_map[inside]))
    edges = np.arange(0.0, top + 2 * px_mm, px_mm)
    centres = 0.5 * (edges[:-1] + edges[1:])
    which = np.digitize(a_map[mid], edges) - 1
    return inside, mid, centres, which


def _binned(plane, mid, which, n):
    """Mean of plane[mid] in each of n bins (NaN for an empty bin)."""
    vals = plane[mid]
    cnt = np.bincount(which, minlength=n)[:n]
    tot = np.bincount(which, weights=vals, minlength=n)[:n]
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)


def profile_along(sf, frame, plane, px_mm, *, along="s_mm", across="n_mm",
                  across_centre=0.0, band):
    """(centres_mm, profile): any plane map on the board's px_mm pixel grid
    averaged over |across - across_centre| <= band and binned along
    `along` at px_mm (the binning evaluate_states uses)."""
    x, z = pixel_centres(sf, px_mm)
    plane = np.asarray(plane, float)
    if plane.shape != (len(x), len(z)):
        raise ValueError(f"plane shape {plane.shape} is not the grid's {(len(x), len(z))}")
    _, mid, centres, which = _frame_bins(frame, x, z, along, across, across_centre, band, px_mm)
    return centres, _binned(plane, mid, which, len(centres))


def evaluate_states(sf, faces: dict, px_mm: float, y_mm: float, *, targets=None,
                    frame: Optional["ChannelFrame"] = None, mask=None,
                    charge_sign: int = +1, along: str = "psi", across: str = "chi",
                    across_centre: float = 0.5, band: float = 0.05,
                    min_depth_v: float = 0.0, locate: str = "minimum") -> dict:
    """Forward evaluation of drawn copper, state by state.

    faces: {state name: {'bottom': V, 'top': V}} on the px_mm pixel grid
    (mosaic_raster.face_maps). Each state's faces go through
    plane_from_faces to the plane y_mm (from the midline). Report:
      states[name]['plane']: the plane potential (V);
      with targets ({state: fn(x, z)} for that plane, or a 'plane'
        TargetSet at the same y_mm): residual rms and max over mask
        (default: the channel when a frame is given, else the board);
      with a frame: the profile of the plane potential along the frame
        coordinate `along` (psi, or s_mm once centre_path has set it),
        averaged over the pixels with |across - across_centre| <= band
        (across one of the frame's coordinates: chi with centre 0.5 is the
        middle streamline, n_mm with centre 0 the centre path) and binned
        at px_mm; the wells, the local minima of charge_sign x profile
        (mm along; a run of bins equal to within PLATEAU_TOL_V with
        higher finite bins on both sides is one minimum at the run's
        middle bin, so the floor a mirror-symmetric board puts at its
        symmetry line is not lost to a tie), each with its depth (V, its prominence: the
        climb to the lower of the two highest points met on either side
        before a lower value) and its full width at half that depth (mm,
        None where the well runs off the profile); minima shallower than
        min_depth_v (default 0: every minimum) are not wells, and
        their count is reported as shallow_minima; locate 'minimum'
        places a well at its lowest bin, 'half_depth_centre' at the middle
        of its half-depth crossings (a flat-floored well, e.g. one group
        high and the rest low, has no well-defined lowest bin; a well
        without both crossings keeps its lowest bin);
      advance[i]: from state i to state i + 1, the median signed distance
        along from each well to the nearest well of the next state (a
        travelling wave of wavelength L over n states advances L/n).
    Nothing is clipped or smoothed; a profile bin with no pixel is NaN
    and is not a well."""
    if charge_sign not in (+1, -1):
        raise ValueError(f"charge_sign must be +1 or -1, got {charge_sign!r}")
    if locate not in ("minimum", "half_depth_centre"):
        raise ValueError(f"locate must be 'minimum' or 'half_depth_centre', got {locate!r}")
    if not faces:
        raise ValueError("evaluate_states: no states")
    x, z = pixel_centres(sf, px_mm)
    if targets is not None and isinstance(targets, TargetSet):
        if targets.kind != "plane" or abs(targets.y_mm - y_mm) > 1e-12:
            raise ValueError(f"TargetSet is kind {targets.kind!r} at y {targets.y_mm} mm; "
                             f"evaluate_states compares the plane y = {y_mm} mm")
        targets = targets.targets
    if targets is not None:
        missing = sorted(set(faces) - set(targets))
        if missing:
            raise ValueError(f"no target for state(s) {missing}")
    if frame is not None:
        inside, mid, centres, which = _frame_bins(frame, x, z, along, across,
                                                  across_centre, band, px_mm)
    if mask is None:
        sel = inside if frame is not None else np.ones((len(x), len(z)), bool)
    else:
        sel = np.asarray(mask, bool)
        if sel.shape != (len(x), len(z)) or not sel.any():
            raise ValueError(f"mask must be a non-empty bool array of shape {(len(x), len(z))}")
    out, order = {}, list(faces)
    for name in order:
        f = faces[name]
        plane = sf.plane_from_faces(f["top"], f["bottom"], px_mm, y_mm)
        rep = dict(plane=plane)
        if targets is not None:
            t = np.asarray(targets[name](x[:, None], z[None, :]), float)
            if t.shape != plane.shape:
                raise ValueError(f"target for {name!r} returned shape {t.shape}, "
                                 f"expected {plane.shape}")
            r = (plane - t)[sel]
            rep.update(residual_rms_v=float(np.sqrt(np.mean(r ** 2))),
                       residual_max_v=float(np.abs(r).max()),
                       target_rms_v=float(np.sqrt(np.mean(t[sel] ** 2))))
        if frame is not None:
            prof = _binned(plane, mid, which, len(centres))
            u = charge_sign * prof
            idx = _profile_minima(u)
            shapes = [_well_shape(u, centres, i) for i in idx]
            deep = [k for k, (_, dp, _c) in enumerate(shapes) if dp >= min_depth_v]
            n_shallow = len(idx) - len(deep)
            idx = idx[deep]
            shapes = [shapes[k] for k in deep]
            pos = [float(centres[i]) if (locate == "minimum" or cen is None) else cen
                   for i, (_, _, cen) in zip(idx, shapes)]
            rep.update(profile_mm=centres, profile_v=prof, wells_mm=pos,
                       wells_width_mm=[w for w, _, _ in shapes],
                       wells_depth_v=[dp for _, dp, _ in shapes], shallow_minima=n_shallow)
        out[name] = rep
    advance = []
    if frame is not None:
        for a, b in zip(order[:-1], order[1:]):
            wa, wb = np.asarray(out[a]["wells_mm"]), np.asarray(out[b]["wells_mm"])
            if len(wa) == 0 or len(wb) == 0:
                advance.append(None)
                continue
            d = wb[None, :] - wa[:, None]
            advance.append(float(np.median(d[np.arange(len(wa)), np.argmin(np.abs(d), axis=1)])))
    return dict(states=out, advance_mm=advance, y_mm=float(y_mm), px_mm=float(px_mm),
                charge_sign=charge_sign, along=along, across=across,
                across_centre=float(across_centre), band=float(band),
                min_depth_v=float(min_depth_v), locate=locate)


def tw_quadrature_groups(name_cos: str, name_sin: str, *, f_hz: float,
                         amplitude_v: float, direction: int = +1) -> list:
    """The two sinusoidal drive groups that make a sinusoidal travelling
    wave V cos(k z - w t) from a cos(kz) map and a sin(kz) map:
    cos(kz - wt) = cos(kz) cos(wt) + sin(kz) sin(wt). Every ion_gym drive
    is sin(w t + phase), so the cos map takes phase 90 and the sin map
    phase 0 for a wave toward +z; toward -z the sin map takes 180."""
    if direction not in (+1, -1):
        raise ValueError(f"direction must be +1 or -1, got {direction!r}")
    # pe_mode "instant": a travelling wave at kHz rates is the slow drive
    # the ions surf, not one they average; the adiabatic (Dehmelt)
    # envelope the sin default would draw scales as 1/omega^2 and is
    # meaningless for it (RFGroupSpec.pe_mode). Display only; the flight
    # integrates the real waveform either way.
    return [dict(name=name_cos, frequency_hz=f_hz, amplitude_v=amplitude_v,
                 phase_deg=90.0, waveform="sin", pe_mode="instant"),
            dict(name=name_sin, frequency_hz=f_hz, amplitude_v=amplitude_v,
                 phase_deg=0.0 if direction == +1 else 180.0,
                 waveform="sin", pe_mode="instant")]


def tw_slanted_patterns(name_cos: str, name_sin: str, *, kz_rad_mm: float,
                        kx_rad_mm: float, slant: str = "same",
                        top_v: float = 1.0, bottom_v: float = 1.0,
                        color_cos=(220, 140, 40), color_sin=(40, 160, 80)):
    """The two quadrature patterns of a travelling wave whose phase front
    is slanted across the channel: phase = k_z z + s k_x x with s = +1 on
    the top board and, for slant 'same' +1, 'opposite' -1, 'top_only' 0
    on the bottom board (x measured from the channel axis). Expanded on
    the module's product modes:
        cos(kz z + s kx x) = cos kz z cos kx x - s sin kz z sin kx x
        sin(kz z + s kx x) = sin kz z cos kx x + s cos kz z sin kx x
    so a per-board sign of s is a per-board amplitude on the second
    mode. With kx = 0 this is the straight wave of tw_quadrature_groups.
    At the gap midline an 'opposite' pair sums to a wave with a standing
    lateral modulation and no net lateral sweep; off the midline the
    nearer board's slant dominates, so an ion riding one wall is swept
    one way and an ion on the other wall the other way."""
    s_bot = {"same": 1.0, "opposite": -1.0, "top_only": 0.0}.get(slant)
    if s_bot is None:
        raise ValueError(f"slant must be same, opposite or top_only, got {slant!r}")
    if kz_rad_mm <= 0 or kx_rad_mm < 0:
        raise ValueError(f"kz {kz_rad_mm} must be > 0 and kx {kx_rad_mm} >= 0")
    cos_modes = [SlabMode(kx_rad_mm=kx_rad_mm, kz_rad_mm=kz_rad_mm, x_profile="cos",
                          z_profile="cos", top_v=top_v, bottom_v=bottom_v)]
    sin_modes = [SlabMode(kx_rad_mm=kx_rad_mm, kz_rad_mm=kz_rad_mm, x_profile="cos",
                          z_profile="sin", top_v=top_v, bottom_v=bottom_v)]
    if kx_rad_mm > 0:
        cos_modes.append(SlabMode(kx_rad_mm=kx_rad_mm, kz_rad_mm=kz_rad_mm,
                                  x_profile="sin", z_profile="sin",
                                  top_v=-top_v, bottom_v=-s_bot * bottom_v))
        sin_modes.append(SlabMode(kx_rad_mm=kx_rad_mm, kz_rad_mm=kz_rad_mm,
                                  x_profile="sin", z_profile="cos",
                                  top_v=top_v, bottom_v=s_bot * bottom_v))
    return [SlabPattern(name_cos, cos_modes, rf_groups=[name_cos], color=list(color_cos)),
            SlabPattern(name_sin, sin_modes, rf_groups=[name_sin], color=list(color_sin))]
