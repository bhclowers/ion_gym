"""
ion_gym.build_planar
--------------------
The first FULLY INDEPENDENT builder: a SimSpec with planar symmetry and
inline shapes -> rasterized electrode masks -> natively-solved fast-adjust
bases (solver3d, no node-centred grid anywhere) -> a field model + fly_fn.

This is the einzel path, and the proof that "spec -> solve -> fly" needs
no external tool to RUN (an external solve stays available only for optional
cross-checks). Geometry is a 2-D cartesian slice in the x-y plane; the
solve is a single-slab 3-D solve (nz=1) so it reuses the validated
solver3d kernel and its pinned conventions directly.

Shape semantics match the earlier 2-D scene format exactly (rect top-left
+ w/h in mm; ellipse cx/cy/rx/ry; cutout subtracts) so an einzel scene in
that format and this builder rasterize identically.
"""

import math

import numpy as np
from numba import njit

from ion_gym.io.sim_spec import SimSpec
# 2-D raster substrate lives in raster2d — import
# from the owner (no re-exports).
from ion_gym.physics.raster2d import (
    plane_grid_views,
    electrode_mask,
    refuse_empty_mask,
    refuse_shared_nodes,
    nodes_from_bases,
    el_masks_from_labels,
    planar_fold_axes,
    _fold_crop,
    _fold_reflect,
    anchored_grid,
    _metal_nn,
    refuse_birth_in_metal,
    BirthInMetal)
from ion_gym.io.sim_spec import BASE_CHANNELS
from ion_gym.physics.sim_build import generate_births
from ion_gym.physics.symmetry import (verify_symmetry, verify_symmetry_shapes, reduction_summary)
from ion_gym.physics.collision3d import (E_CHG, KG_AMU, hs_collision_step)
from ion_gym.physics import sds as _sds_mod
from ion_gym.physics.sds import sds_coefficients, sds_midpoint, sds_step
from ion_gym.physics.numba_rng import call_rng_preserved
from ion_gym.physics.kinematics import ke_ev

# The kernel's KE channels are the package's one conversion, compiled from
# the same Python source (kinematics stays free of numba for io and viz).
_ke_ev = njit(cache=True, inline="always")(ke_ev)




# ------------------------------------------------------- drive waveforms
# THE waveform (kinds, the unit evaluator, a deck group's value) lives in
# physics.waveform; the kernel below and every display evaluate through
# it. The names are kept here for this module's callers.
from ion_gym.physics.waveform import (  # noqa: E402,F401
    K_COS, K_SIN, K_SQUARE, K_TAB_HOLD, K_TAB_LIN)
from ion_gym.physics.waveform import group_wave as _wave_py  # noqa: E402
from ion_gym.physics.waveform import wave_unit as _wave_eval  # noqa: E402


def drive_voltage(g, t_us):
    """Applied voltage of one drive group at lab times t_us (array, us):
    V(t) = amplitude_v * w(t) + offset_v, the sim_spec contract, with w(t)
    from physics.waveform, the evaluator the kernels fly.
    For plots of the voltages the integrator applies; returns an array
    shaped like t_us."""
    t = np.asarray(t_us, float)
    w = np.array([_wave_py(g, float(tt)) for tt in t.ravel()]).reshape(t.shape)
    return float(g.amplitude_v) * w + float(getattr(g, "offset_v", 0.0))

# ------------------------------------------------------------- field model
# The excitation the bases are SOLVED at (solver3d / multigrid3d v_basis).
# It lived as a default kwarg in two solvers and as a bare `/ 1e4` here: three
# copies of one number, so moving the solver default would have silently
# rescaled every composed field with nothing going red.  ONE definition; it is
# passed to the solver explicitly and divided out explicitly.
V_BASIS = 1e4


class PlanarModel:

    """Planar field model: A (static) + N drive CHANNELS, all on the x-y
    grid, plus the electrode mask. Mirrors the shared r-z model plotting surface
    API so the viewer is shared.

    DRIVE CHANNELS (the reference-scripting equivalent): the field is linear
    in electrode voltages, so any state-independent drive program is
        E(x, t) = E_A(x) + sum_k w_k(t) * E_k(x)
    with precomposed basis fields E_k and scalar waveforms w_k. Sin groups
    sharing a frequency collapse to ONE quadrature pair per frequency
    (sum_g sin(wt+phi_g) B_g = sin(wt) Bs + cos(wt) Bc), so an 8-phase TW
    costs two channels; square/table groups get one channel each. Multi-
    frequency drives (SLIM: ~40 kHz TW + ~MHz RF rungs) are just more
    channels — the v61 single-frequency refusal is lifted.

    The SIMULATION always integrates these real time-varying fields.
    The pseudopotential exists only in pe_surface (visualization)."""
    # Which principal planes this model HAS.  Declared, never sniffed.
    # A planar solve has NO z: xz/yz would be a fabricated third dimension.
    PLANES = ('xy',)
    # What potential_image() returns with NO argument. Declared, never
    # sniffed. This model's image
    # is ALREADY the static field plus every drive at its peak, so the
    # peak is the no-argument call and a phase is refused. NOTE: this model
    # DOES carry chan_phi (its drive-channel list) -- sniffing chan_phi as
    # an "accepts a snapshot phase" marker is exactly what broke the RF
    # planar field view.
    POTENTIAL_IMAGE_DEFAULT = "peak"

    def __init__(self, A, Bk, ele, Ex, Ey, mm_per_gu, spec, el_bands=None,
                 drives=None, bases=None, anchor_mm=(0.0, 0.0), fixed=None):
        # `fixed`: the nodes the solve held fixed (every electrode, grids
        # and a grounded frame included), the mask _grad2d reads at the
        # grid edges; the drive channels below use it as Ex/Ey did
        self.fixed = fixed
        # Sub-cell grid anchor: node i sits at i*h + anchor. (0,0)
        # for every undeclaring spec. THE frame authority — extent(),
        # bands, and the fly boundary all map through it, so displayed
        # coordinates equal the user's spec frame exactly.
        self.anchor_mm = (float(anchor_mm[0]), float(anchor_mm[1]))
        self.A = A
        # Named by the deck's own electrode names, so a shape
        # in a figure can be matched to an entry in the spec.
        self.el_masks = el_masks_from_labels(
            ele, getattr(spec.geometry, 'electrodes', None))
        # PER-ELECTRODE BASES, kept (a reference; they are already in memory
        # and in the cache).  The field is linear in electrode voltages, so
        # basis_i / 1e4 IS the dimensionless response phi/V_i with every other
        # electrode grounded -- which is what a coupling coefficient (an axial
        # penetration alpha, a pickup fraction, a divider ratio) is DEFINED as.
        #
        # Kept because the alternative is what the Q3 report actually did: it
        # built a SECOND SimSpec with the probe electrode at 1 V and everything
        # else at 0, and solved it again, to read a number the solver had
        # already computed and thrown away.  A viewer that has to re-solve the
        # model to draw it is not showing you the model.  Keys are 1-based,
        # matching the int16 labels in `ele`.
        self.Bk = Bk                 # sin groups as (B, freq_hz, phase_deg)
        self.ele = ele
        self.ExA, self.EyA = Ex, Ey
        self.mm_per_gu = mm_per_gu
        self.spec = spec
        # per-electrode transverse extents (x_lo,x_hi,y_lo,y_hi) in mm,
        # for drawing rod bands in the transport (xz/yz) views. The 2-D
        # solve is a cross-section; electrodes are translationally
        # invariant along the transport axis, so each projects to a band.
        self.el_bands = el_bands or []
        self.bases = bases if bases is not None else {}

        # drives: list of (B_phi, RFGroupSpec). Back-compat: callers that
        # only pass Bk (sin tuples) get synthesized sin drives.
        if drives is None:
            from ion_gym.io.sim_spec import RFGroupSpec
            drives = [(B0, RFGroupSpec(name=f"_bk{i}", frequency_hz=f0,
                                       amplitude_v=1.0, phase_deg=ph0))
                      for i, (B0, f0, ph0) in enumerate(Bk)]
        self.drives = drives

        # ---- compose channels ------------------------------------------
        # sin groups -> per-frequency quadrature pairs, in first-appearance
        # order (so the single-frequency case reproduces the v61 kernel's
        # A + sin*Bs + cos*Bc arithmetic bit-for-bit). square/table groups
        # append one channel each, in spec order.
        sin_by_f = {}
        others = []
        for B0, g in drives:
            g.validate()
            if g.waveform == "sin":
                key = round(g.frequency_hz, 6)
                ent = sin_by_f.setdefault(
                    key, [np.zeros_like(A), np.zeros_like(A)])
                ent[0] += math.cos(math.radians(g.phase_deg)) * B0
                ent[1] += math.sin(math.radians(g.phase_deg)) * B0
            else:
                others.append((B0, g))

        chan_phi, kinds, oms, phs, duties, tabs = [], [], [], [], [], []
        for f0, (Bs, Bc) in sin_by_f.items():
            om = f0 * 1e-6 * 2 * math.pi                 # rad/us
            chan_phi += [Bs, Bc]
            kinds += [K_SIN, K_COS]
            oms += [om, om]
            phs += [0.0, 0.0]                            # folded into Bs/Bc
            duties += [0.5, 0.5]                         # unused by sin/cos
            tabs += [([], []), ([], [])]
        for B0, g in others:
            om = g.frequency_hz * 1e-6 * 2 * math.pi
            chan_phi.append(B0)
            oms.append(om)
            phs.append(math.radians(g.phase_deg))
            if g.waveform == "square":
                kinds.append(K_SQUARE)
                duties.append(float(g.duty))
                tabs.append(([], []))
            else:
                kinds.append(K_TAB_HOLD if g.interp == "hold" else K_TAB_LIN)
                duties.append(0.5)                       # unused by tables
                tabs.append((list(g.table_t_us), list(g.table_v)))

        self.chan_phi = chan_phi
        Kn = len(chan_phi)
        if Kn:
            ExK, EyK = [], []
            for P in chan_phi:
                ex, ey = _grad2d(np.ascontiguousarray(P), mm_per_gu,
                                 fixed=fixed)
                ExK.append(ex)
                EyK.append(ey)
            self.ExK = np.ascontiguousarray(np.stack(ExK))
            self.EyK = np.ascontiguousarray(np.stack(EyK))
        else:
            self.ExK = np.zeros((0,) + A.shape)
            self.EyK = np.zeros((0,) + A.shape)
        self.ch_kind = np.array(kinds, np.int64)
        self.ch_om = np.array(oms, np.float64)
        self.ch_ph = np.array(phs, np.float64)
        self.ch_duty = np.array(duties, np.float64)
        off = [0]
        tt, tv = [], []
        for (a, b) in tabs:
            tt += list(a)
            tv += list(b)
            off.append(len(tt))
        self.tab_t = np.array(tt, np.float64)
        self.tab_v = np.array(tv, np.float64)
        self.tab_off = np.array(off, np.int64)

        # ---- legacy attributes (pe_view, older tests): the FIRST sin
        # frequency's quadrature pair, zeros if none. ------------------
        if sin_by_f:
            f1, (Bs1, Bc1) = next(iter(sin_by_f.items()))
            self.ExB, self.EyB = self.ExK[0], self.EyK[0]
            self.ExBc, self.EyBc = self.ExK[1], self.EyK[1]
            self.rf_om = f1 * 1e-6 * 2 * math.pi
        else:
            z = np.zeros_like(A)
            self.ExB, self.EyB = z, z
            self.ExBc, self.EyBc = z, z
            self.rf_om = 0.0
        self.rf_phase0 = 0.0

    def phi_at(self, t_us):
        """Instantaneous potential on the grid at LAB time t_us:
        A + sum_g w_g(t) B_g over every drive group. This is what the
        tracer integrates (the real field), and the honest picture of a
        slow travelling wave."""
        P = self.A.copy()
        for B0, g in self.drives:
            P = P + _wave_py(g, t_us) * B0
        return P

    def extent(self):
        nx, ny = self.A.shape
        ax, ay = self.anchor_mm
        return (np.arange(nx) * self.mm_per_gu + ax,
                np.arange(ny) * self.mm_per_gu + ay)

    def pe_surface(self, mz=None, charge=1, t_us=0.0, plane="xy"):
        """Effective potential-energy landscape in eV — VISUALIZATION
        ONLY (the tracer always integrates the real time-varying field).

        Per drive group, by its resolved pe_mode:
          'pseudo'  (fast confinement RF): Dehmelt envelope
                        V = q |E0|^2 / (4 m Omega^2)
                    summed per frequency (sin groups quadrature-compose
                    per frequency; valid for well-separated frequencies
                    and the adiabatic regime, Mathieu q <~ 0.4). Square
                    drives (digital trap) carry the harmonic-sum factor
                    pi^2/6 (sum over odd n of (4/n pi)^2 / n^2).
          'instant' (slow TW the ions SURF, not average): the real
                    instantaneous potential w(t_us) * B at view time
                    t_us. This is the physical picture for a ~40 kHz
                    travelling wave — the adiabatic average does not
                    exist for it.
        Defaults: sin -> pseudo, square/table -> instant (overridable per
        group via RFGroupSpec.pe_mode). Returns (x, y, PE_eV, ele).

        The surface is dc_surface (the mass-independent part) plus the
        pseudopotential of mass `mz`; with mz=None it IS dc_surface, on
        every route."""
        x, y, pe, ele = self.dc_surface(charge=charge, t_us=t_us,
                                        plane=plane)
        if mz is None:
            return x, y, pe, ele
        from ion_gym.physics.pseudopotential import (PseudoChannel,
                                                     compose_pseudo_ev)
        h = self.mm_per_gu
        # the planar fields are potentials (amplitude baked into B0): the
        # composition sums them with their phases, then E0^2 is the
        # squared gradient of each composed part (the gradient is linear)
        channels = [PseudoChannel(
            name=g.name, waveform=g.waveform,
            omega=round(g.frequency_hz, 6) * 2 * math.pi,
            phase=math.radians(g.phase_deg), weight=1.0, fields=(B0,),
            duty=float(g.duty))
            for B0, g in self.drives if g.resolved_pe_mode() == "pseudo"]

        def e0_sq(parts):
            out = None
            for (P,) in parts:
                ex, ey = _grad2d(np.ascontiguousarray(P), h,
                                 fixed=self.fixed)
                out = ex ** 2 + ey ** 2 if out is None \
                    else out + ex ** 2 + ey ** 2
            return out                                    # (V/m)^2

        u = compose_pseudo_ev(channels, e0_sq, mz, charge)
        return x, y, (pe if u is None else pe + u), ele

    def dc_surface(self, charge=1, t_us=0.0, plane="xy"):
        """The mass-independent potential energy in eV: charge * phi_DC
        (channel offsets folded in) plus every 'instant' drive's real
        potential at lab time t_us. No pseudopotential: that term needs
        the ion's mass and is pe_surface's. Returns (x, y, PE_eV, ele)."""
        if plane not in self.PLANES:
            raise ValueError(
                f"{type(self).__name__} has no {plane!r} plane; it has "
                f"{self.PLANES}. (Declared capability -- not a signature sniff.)")
        x, y = self.extent()
        pe = charge * self.A.copy()               # DC part: z*phi in eV
        for B0, g in self.drives:
            if g.resolved_pe_mode() == "instant":
                pe = pe + charge * _wave_py(g, t_us) * B0
        return x, y, pe, self.ele

    def has_drive(self):
        """True if this model carries any time-dependent drive. Declared
        by the model from its OWN data, never sniffed from outside. `drives` is always set:
        __init__ synthesizes it from Bk when only Bk is passed, so it is
        the complete answer (a separate Bk check would be redundant)."""
        return bool(self.drives)

    def potential_image(self, rf_phase=None):
        # UNIFORM CONTRACT (all three models accept `rf_phase`).  This model's
        # picture is ALREADY the static field plus every drive group at its
        # peak, so a specific snapshot phase is not representable here -- and
        # silently ignoring it would show a picture that is NOT what was asked
        # for.  Refuse with the pointer instead.  (The old world had two
        # contracts under one name, bridged by an `except TypeError` sniff in
        # sim_app -- the same defect D1 killed three times in pe_view.)
        if rf_phase is not None:
            raise ValueError(
                "PlanarModel.potential_image() already folds every drive at "
                "its PEAK; it cannot render a specific rf_phase snapshot. "
                "For the time-resolved field use phi_at(t_us).")
        x, y = self.extent()
        # show the static field PLUS the drives at the REFERENCE PEAK
        # instant (w t = pi/2): a sin drive contributes
        # A*sin(pi/2 + phi) = A*cos(phi) -- the same cos(phase) fold the
        # kernel's Bs channel and pe_surface's quadrature composition
        # already use, and the composition certified for the 3-D route
        # (E_peak amps = ch_amp*cos(ch_ph)). Summing every group
        # at +1 instead was measured on the analytic
        # quadrupole (RFA 0 deg / RFB 180 deg): the anti-phase pair's
        # quadrupole term cancelled and the "potential" was the constant
        # common mode (241.335 V everywhere, max-min ~ 1e-11), so the
        # contour overlay drew nothing. cos(0) = 1 keeps every
        # single-group phase-0 deck byte-identical. Non-sin drives
        # (square/table) keep their prior full-basis convention: their
        # kinds have no shared "peak instant" with the sin reference,
        # and changing their picture is not this defect.
        # For a DC device (no drives) this is just A, unchanged.
        # For the time-resolved picture use phi_at(t_us).
        # A 0 Hz sin or square drive is the constant it states (sin(phase),
        # or the square's level): drawn at that value, as it is flown.
        from ion_gym.physics.waveform import group_wave
        P = self.A
        for B0, g in self.drives:
            if g.waveform != "table" and float(g.frequency_hz) == 0.0:
                w = group_wave(g, 0.0)
            else:
                w = (math.cos(math.radians(g.phase_deg))
                     if g.waveform == "sin" else 1.0)
            P = P + w * B0
        return x, y, P, self.ele

    def efield_magnitude(self):
        # |E| of the static + peak-instant drive field (matches
        # potential_image): the FOLDED channels weighted by kind --
        # K_SIN (the Bs quadrature term, sin(pi/2) = 1) at +1, K_COS
        # (the Bc term, cos(pi/2) = 0) at 0, square/table channels at
        # +1 (their prior convention, see potential_image). Summing ALL
        # channels at +1 added the Bc quadrature term into a snapshot
        # it is zero in, and composed anti-phase sin pairs as a common
        # mode (the same quadrupole measurement as potential_image).
        # A 0 Hz channel is the constant it states (waveform.zero_hz_static,
        # snapshot_weight's rule): drawn at that value, as it is flown.
        from ion_gym.physics.waveform import zero_hz_static
        ex = self.ExA.copy()
        ey = self.EyA.copy()
        for k in range(self.ExK.shape[0]):
            w = zero_hz_static(self.ch_kind[k], self.ch_om[k],
                               self.ch_ph[k], self.ch_duty[k])
            if w is None:
                w = (1.0 if self.ch_kind[k] != K_COS else 0.0)
            ex = ex + w * self.ExK[k]
            ey = ey + w * self.EyK[k]
        return np.hypot(ex, ey)

    # ---- the field at a drive snapshot, on the stored grid (the field
    # layer of the views; physics.waveform.snapshot_weight)
    # The deck axis that is axial. A planar solve has no z: its field has
    # no axial component (efield_at_drive leaves 'z' out).
    AXIAL_AXIS = "z"

    def _snapshot_weights(self, snapshot):
        from ion_gym.physics.waveform import snapshot_weight
        # a channel's drive group: the sin groups of one frequency fold
        # into a quadrature pair (named by the first), the others in order
        by_f = {}
        for _B, g in self.drives:
            if g.waveform == "sin":
                by_f.setdefault(round(g.frequency_hz, 6), g.name)
        names = [n for n in by_f.values() for _ in (0, 1)]
        names += [g.name for _B, g in self.drives if g.waveform != "sin"]
        return [snapshot_weight(self.ch_kind[k], self.ch_om[k],
                                self.ch_ph[k], self.ch_duty[k], snapshot,
                                names[k])
                for k in range(len(self.chan_phi))]

    def potential_at_drive(self, snapshot):
        """The potential (V) on the stored grid (nx, ny) at a drive
        snapshot: A (DC and every group's offset) plus each channel's
        potential (amplitude baked in) at its snapshot weight; at 'rf_peak'
        this is potential_image's picture for sin drives."""
        phi = np.asarray(self.A, float).copy()
        for w, P in zip(self._snapshot_weights(snapshot), self.chan_phi):
            if w:
                phi = phi + w * P
        return phi

    def efield_at_drive(self, snapshot):
        """{deck axis: E component} in V/mm on the stored grid at a drive
        snapshot: the fields the kernel flies (ExA, EyA and each channel's
        ExK, EyK, V/m), weighted as potential_at_drive weights the
        potentials. 'x' and 'y' only: the 2-D solve has no z component."""
        ex = np.asarray(self.ExA, float).copy()
        ey = np.asarray(self.EyA, float).copy()
        for k, w in enumerate(self._snapshot_weights(snapshot)):
            if w:
                ex = ex + w * self.ExK[k]
                ey = ey + w * self.EyK[k]
        return {"x": ex * 1e-3, "y": ey * 1e-3}


def assemble_drive_groups(spec, bases, v_basis=V_BASIS):
    """A (static) + per-GROUP drive potentials from per-electrode bases.

    THE one 2-D assembly (planar and stl2d call it), so a drive feature
    cannot be honoured on one route and dropped on the other:
      * every electrode contributes el.dc * basis to A;
      * an electrode in SEVERAL groups contributes its basis to each
        (membership order preserved; the old first-group-only read is
        the defect this replaces);
      * a group's offset_v is a STATIC shift of its members
        (V(t) = amplitude_v * w(t) + offset_v, sim_spec contract), so
        offset * basis folds into A exactly, for every waveform kind
        and even when amplitude_v is 0;
      * a group with amplitude_v == 0 gets no drive channel (its offset
        is already in A);
      * frequency 0 is NOT skipped: sin/square at 0 Hz are constants the
        kernel evaluates as such (the old silent skip dropped them).
    Returns (A, drives) with drives = [(B_phi, RFGroupSpec)] in
    first-appearance order; amplitude is baked into B_phi (the kernel's
    w(t) is the UNIT waveform).
    """
    g = spec.geometry
    shape = next(iter(bases.values())).shape
    A = np.zeros(shape)
    gm = {gr.name: gr for gr in (g.rf_groups or [])}
    group_B, group_obj, order = {}, {}, []
    for idx, el in enumerate(g.electrodes, start=1):
        # positional basis keying, exactly as both 2-D builds always did
        # (el.basis remapping is a 3-D/shared-basis concept; changing the
        # 2-D keying here would silently re-map planar decks)
        fa = bases[idx] / v_basis
        # dc_effective, not el.dc: add-mode (float) DC groups contribute
        # here; set-mode ladders were already resolved into el.dc
        A = A + spec.dc_effective(el) * fa
        for gname in el.group_names():
            if gname not in gm:
                raise ValueError(
                    f"electrode {el.name!r} names drive group {gname!r} "
                    f"not in geometry.rf_groups ({sorted(gm)})")
            drv = gm[gname]
            drv.validate()
            off = float(getattr(drv, "offset_v", 0.0))
            if off:
                A = A + off * fa
            if drv.amplitude_v == 0.0:
                continue
            if drv.name not in group_B:
                group_B[drv.name] = np.zeros(shape)
                group_obj[drv.name] = drv
                order.append(drv.name)
            group_B[drv.name] += drv.amplitude_v * fa
    return A, [(group_B[n], group_obj[n]) for n in order]


@njit(cache=True, nogil=True)
def _grad2d_kernel(phi, h, fixed):
    nx, ny = phi.shape
    Ex = np.zeros((nx, ny))
    Ey = np.zeros((nx, ny))
    for i in range(nx):
        for j in range(ny):
            if 0 < i < nx - 1:
                Ex[i, j] = -(phi[i + 1, j] - phi[i - 1, j]) / (2 * h) * 1e3
            elif fixed[i, j]:
                if i == 0:
                    Ex[i, j] = -(phi[1, j] - phi[0, j]) / h * 1e3
                else:
                    Ex[i, j] = -(phi[i, j] - phi[i - 1, j]) / h * 1e3
            if 0 < j < ny - 1:
                Ey[i, j] = -(phi[i, j + 1] - phi[i, j - 1]) / (2 * h) * 1e3
            elif fixed[i, j]:
                if j == 0:
                    Ey[i, j] = -(phi[i, 1] - phi[i, 0]) / h * 1e3
                else:
                    Ey[i, j] = -(phi[i, j] - phi[i, j - 1]) / h * 1e3
    return Ex, Ey       # V/m (h in mm -> 1e3)


def _grad2d(phi, h, fixed=None):
    """E = -grad(phi) in V/m on the node grid (h in mm).

    Interior nodes: central differences. On the four edge rows the
    component ALONG the edge is the same central difference. The component
    NORMAL to the edge follows the boundary the solver applied there: at a
    free node the open edge is an even reflection (ghost = the first
    interior node, solver2d 'mirror' and multigrid3d), so the normal field
    is exactly 0; at a fixed (Dirichlet) node it is the one-sided
    difference into the grid. `fixed` is the bool mask of the nodes the
    solve held fixed; None means no edge node was held (every edge open).
    A corner is on two edges, so both of its components are normal ones.
    """
    phi = np.ascontiguousarray(phi, dtype=np.float64)
    if phi.ndim != 2 or min(phi.shape) < 2:
        raise ValueError(f"_grad2d needs a 2-D grid at least 2 nodes on "
                         f"each axis, got shape {phi.shape}")
    if fixed is None:
        fixed = np.zeros(phi.shape, np.bool_)
    else:
        fixed = np.ascontiguousarray(fixed, dtype=np.bool_)
        if fixed.shape != phi.shape:
            raise ValueError(f"_grad2d: fixed mask shape {fixed.shape} does "
                             f"not match the potential {phi.shape}")
    return _grad2d_kernel(phi, float(h), fixed)


_PLANAR_BASIS_CACHE = {}


def clear_memory_cache():
    """Drop the in-process basis cache (_PLANAR_BASIS_CACHE). The disk
    cache is separate (fa_cache.clear_all). Returns the number
    of entries dropped — a visible, reported clear, not a
    silent wipe."""
    n = len(_PLANAR_BASIS_CACHE)
    _PLANAR_BASIS_CACHE.clear()
    return n


def _freeze(bases, ele):
    """Make cached arrays read-only before they are shared: the
    in-memory cache serves bases/ele BY
    REFERENCE, so every build of the same geometry aliases the same
    arrays — an in-place mutation by any caller silently corrupted every
    subsequent build in-process (proven by G3's mutation harness; the
    basis_cache .astype(bool) hazard class). Zero legitimate writers
    exist (grep-verified: every .ele[/.bases[ site reads), so freezing
    turns silent cross-build corruption into an immediate loud
    ValueError at the mutation site."""
    for b in bases.values():
        b.flags.writeable = False
    ele.flags.writeable = False
    return bases, ele


def _geometry_key(spec):
    """Hash EVERYTHING THE SOLVER SEES (geometry + grid flags + symmetry),
    and NOTHING ELSE -- so a voltage change reuses cached bases (fast-adjust:
    re-weight, no re-solve) while any change that alters the solve or the HIT
    MASK gets its own entry.

    ONE SOURCE OF TRUTH: this delegates to basis_cache.geometry_key_dict, the
    same canonicalisation the on-disk L2 cache keys on.  It used to be a
    separate hand-rolled repr() of name+shapes, which silently omitted
    is_grid, symmetry, depth_mm, stl and basis -- so two specs differing ONLY
    in (say) is_grid collided in the L1 dict and the second one flew the
    FIRST one's hit mask.  Two caches with two different notions of "the same
    geometry" is one cache too many.
    """
    # basis_cache is part of this package: imported, never guarded. An
    # `except ImportError` here fell back to a hand-rolled key -- the second
    # notion of "the same geometry" the docstring above warns about -- so a
    # broken install changed the key instead of failing. A key that throws
    # is a correctness bug, not a cache miss.
    from ion_gym.io import basis_cache
    return basis_cache.key(spec)


def planar_is_cached(spec):
    """True if the planar bases for this geometry are already solved and
    cached (so a rebuild only re-weights — fast). Used by the UI to decide
    whether to show a solving spinner. Checks BOTH tiers: the in-process
    L1 dict and the on-disk L2 basis cache (a warm disk cache means a new
    process rebuilds fast too, so the spinner would be a lie)."""
    if (_geometry_key(spec), "float64") in _PLANAR_BASIS_CACHE:
        return True
    # No handler. `except Exception: return False` here once answered "will
    # this spec need a solve?" with a confident NO whenever anything at all
    # went wrong, and its `except ImportError: return True` successor
    # answered "cached" when ion_gym's own modules failed to import. A
    # question we cannot answer must not be answered with a guess.
    import os
    from ion_gym.io import basis_cache
    from ion_gym.io.paths import cache_root
    return os.path.exists(os.path.join(
        cache_root(), basis_cache.key(spec), "meta.json"))


def _assert_planar_fold_symmetry(bases, fold, h, spec, *, served_from):
    """THE A7 SYMMETRY GATE for the planar route — one body, called from
    BOTH the solve path and the basis-cache-hit path.

    Proves, never assumes, that the arrays ABOUT TO BE USED are
    bit-symmetric about each fold plane and that the E component normal
    to the plane is identically zero on the plane row. Both hold exactly
    when the fold machinery is right (reflection is a permutation; the
    central difference of a symmetric array at its own plane is
    (a-a)/2h).

    WHY THIS RUNS ON CACHE HITS TOO.
    It used to live inside the solve branch, on the reasoning that
    "cached entries re-serve arrays this gate approved when they were
    solved". That reasoning holds only if the cache key is complete, and
    a stale hit from an incomplete key is a defect class this codebase
    has hit before. Measured consequence of the old placement: on a
    warm cache every planar mirrored deck built with its fold UNCHECKED,
    and even on a COLD run a deck whose geometry a sibling variant had
    already banked skipped the gate. Checking
    the SERVED arrays makes the guarantee independent of cache-key
    completeness and makes the planar route match the 3-D route, whose
    gate already runs after channel composition on every build.

    `served_from` names the path in the PASS line and in the refusal
    context, so the operator can tell which guarantee they just got.
    Scoped to FOLDED axes only: a declared mirror that did NOT fold
    solves the full domain and its raster asymmetry is real geometry,
    not a machinery defect.
    """
    if not fold:
        return
    from ion_gym.physics.symmetry import assert_mirror_field_symmetry
    for _ax, _p in sorted(fold.items()):
        _c = "xy"[_ax]
        for _i in sorted(bases):
            if bases[_i].ndim != 2:
                raise ValueError(
                    f"planar A7 symmetry gate ({served_from}): basis "
                    f"{_i} has rank {bases[_i].ndim}, expected a 2-D "
                    f"(nx, ny) array. The gate slices the plane row with "
                    f"np.take on axis {_ax} and cannot state what it "
                    f"proved about an array of another rank.")
        # normal E on the plane row, by the SAME central difference
        # _grad2d applies there (row-sliced: the full-array _grad2d is a
        # Python double loop and the gate needs one row per basis, not
        # nx*ny nodes)
        _normal = []
        for _i in sorted(bases):
            _b = bases[_i]
            _hi = np.take(_b, _p + 1, axis=_ax)
            _lo = np.take(_b, _p - 1, axis=_ax)
            _normal.append((f"E{_c}(basis_{_i}) plane row",
                            -(_hi - _lo) / (2 * h) * 1e3))
        assert_mirror_field_symmetry(
            axis_index=_ax, plane_node=_p,
            potentials=[(f"basis_{_i}", bases[_i]) for _i in sorted(bases)],
            normal_E=_normal,
            context=(f"planar folded build, bases {served_from} "
                     f"({getattr(spec, 'name', None) or 'unnamed spec'})"))
        print(f"planar: A7 symmetry gate PASS ({served_from}): {_c}-fold "
              f"plane on node {_p} — bases bit-symmetric, E_{_c} "
              f"identically zero on the plane row")


def build_planar_model(spec: SimSpec, tol=1e-4, verbose=False,
                       solve_dtype=np.float64):
    """Rasterize + native-solve a planar SimSpec. Returns a PlanarModel.
    No external solver anywhere: masks come from the spec's shapes, bases from
    solver3d. Bases are CACHED by geometry, so re-running with different
    voltages re-weights instantly (the fast-adjust invariant)."""
    g = spec.geometry
    h = g.mm_per_gu
    # NODE-CENTRED GRID: W/h + 1 nodes span [0, W]
    # INCLUSIVE — exactly a node-centred grid. Without the +1, node-centred
    # sampling leaves the domain one cell short of the declared width
    # and the array's mirror plane misses the geometry's (the symmetry
    # checker caught this immediately, 6.5% mismatch on the einzel).
    # Un-anchored: the historical node count (round), byte-identical for
    # every pre-existing spec. Anchored axes RESIZE: a shifted
    # lattice with the old count leaves up to h/2 of the declared extent
    # uncovered AND breaks node symmetry about the plane (measured on the
    # SLIM slice: last node 5.125 < domain 5.15, plane node 52 vs
    # opposite count 51). ceil((extent - d)/h) covers the far edge; for
    # d=0 it equals the historical count on exact-multiple extents.
    xs_g, ys_g, anchor = anchored_grid(spec)
    nx, ny = len(xs_g), len(ys_g)

    # dtype is result-affecting (float32 deltas ~1e-5 rel), so it is
    # part of the IN-MEMORY key; non-float64 solves are EPHEMERAL —
    # never banked persistently (float64-only cache: certified entries
    # can never be served to or from a reduced-precision run).
    _bank64 = np.dtype(solve_dtype) == np.float64
    ckey = (_geometry_key(spec), np.dtype(solve_dtype).name)
    cached = _PLANAR_BASIS_CACHE.get(ckey)
    if cached is None:
        # L2: disk basis cache (basis_cache), keyed on GEOMETRY ONLY, so a
        # voltage change re-weights and a fresh PROCESS does not re-solve.
        # Fail-open: a cache problem must never block a solve (it is an
        # accelerator, not an authority) -- but a CORRUPT entry raises out
        # of fa_cache.load and is not silently flown.
        try:
            from ion_gym.io import basis_cache
            dbases, dele = (basis_cache.load(spec) if _bank64
                            else (None, None))
            if dbases is not None:
                cached = (dbases, dele)
                _PLANAR_BASIS_CACHE[ckey] = _freeze(*cached)
                # Reported unconditionally — a 2-minute
                # solve avoided silently is progress hidden from the
                # operator.
                print(f"planar bases: disk cache hit "
                      f"({basis_cache.key(spec)})")
        except ImportError as e:
            # The cache being unavailable is a REPORTED condition,
            # not a silent one — a cold solve where you expected warm is
            # a diagnosis someone will need.
            print(f"planar bases: basis_cache unavailable ({e}) — "
                  f"solving cold")
    if cached is not None:
        bases, ele = cached
        # ZERO-NODE RULE ON A CACHE HIT. No rasterization runs here, so the
        # rule is checked on the solved bases: each basis is solved with
        # its electrode's nodes held at the basis voltage, so an electrode
        # with no nodes has an identically zero basis. Without this an
        # entry banked by a build that skipped the rule would serve the
        # geometry with that electrode missing -- the refusal must not
        # depend on what the cache happens to hold.
        for _idx, _b in bases.items():
            refuse_empty_mask(g.electrodes[_idx - 1], np.asarray(_b) != 0,
                              route="planar builder (cache hit)", pitch_mm=h)
        # SHARED-NODE RULE ON A CACHE HIT, from the same bases: a node an
        # entry banked by a build without the rule shares between two
        # electrodes is held at the basis voltage in both bases.
        refuse_shared_nodes(nodes_from_bases(bases, V_BASIS), g.electrodes,
                            route="planar builder (cache hit)", pitch_mm=h)
        # A7 GATE ON THE CACHE-HIT PATH — the guarantee is uniform
        # across routes. The fold is
        # RE-DERIVED FROM THE SPEC through planar_fold_axes — the same
        # authority the solve path uses — and deliberately NOT read from
        # the cache entry: a fold description carried in the entry would
        # be trusted exactly as far as the key that served it, which is
        # the thing this gate exists to stop trusting.
        #
        # Cost is paid ONLY by decks that declare a mirror plane: the
        # rasterization below is skipped entirely otherwise, so warm
        # builds of non-mirrored decks are unchanged.
        _sym_hit = spec.geometry.symmetry.normalized()
        if any(_sym_hit.kind(a) == "mirror" for a in ("x", "y")):
            _Xh, _Yh = plane_grid_views(xs_g, ys_g,
                                        what="planar A7 gate (cache hit)")
            _m2h = {}
            for _idx, _el in enumerate(g.electrodes, start=1):
                if not _el.shapes:
                    raise ValueError(
                        f"planar A7 gate (cache hit): electrode "
                        f"{_el.name!r} has no inline shapes, so the fold "
                        f"cannot be re-derived and the served bases "
                        f"cannot be checked. Refusing to fly unverified "
                        f"folded bases.")
                _m2h[_idx] = electrode_mask(_el, _Xh, _Yh)
            _fold_hit = planar_fold_axes(
                _sym_hit, _m2h, xs_g, ys_g,
                {"x": g.width_mm, "y": g.height_mm}, report=False)
            _assert_planar_fold_symmetry(bases, _fold_hit, h, spec,
                                         served_from="cache hit")
    else:
        # KERNEL FRAME (display and geometry must match
        # computation): the fly kernel samples node i at i*h (gx=px/mm,
        # node-centred convention) and the validated CSG rasterizer —
        # already rasterizes at i*h. Sampling at (i+0.5)h here put every
        # NATIVE electrode's effective metal at spec MINUS h/2 in both
        # axes (proven per-edge on the einzel fixture). Cache key is
        # salted ("raster": 2) so no old-frame mask can be served.
        xs, ys = xs_g, ys_g
        if verbose and any(anchor):
            print(f"anchored grid: node lattice shifted by "
                  f"(dx={anchor[0]:+g}, dy={anchor[1]:+g}) mm so the "
                  f"declared plane(s) sit exactly on nodes")
        X, Y = plane_grid_views(xs, ys, what="planar rasterizer")
        # solver3d is now correct at nz=1 (a size-1 z-axis reduces to the
        # exact 2-D Laplace; see test_solver3d_nz1.py), so a single z-plane
        # slab is right and fastest.
        masks = {}
        for idx, el in enumerate(g.electrodes, start=1):
            if not el.shapes:
                raise ValueError(
                    f"planar builder needs inline shapes; electrode "
                    f"{el.name!r} has none (STL planar path not wired)")
            m2 = electrode_mask(el, X, Y)
            # THIN-ELECTRODE REFUSAL, on every grid: an electrode no node
            # lands in would be silently absent from the solve. (It was
            # once scoped to anchored grids only; the release review
            # showed the un-anchored case flies the same wrong geometry.)
            refuse_empty_mask(el, m2, route="planar builder", pitch_mm=h)
            masks[idx] = m2[:, :, None]
        # SHARED-NODE REFUSAL, the 3-D voxelizer's rule: a node two
        # electrodes claim would hold the sum of their voltages.
        refuse_shared_nodes({i: m[:, :, 0] for i, m in masks.items()},
                            g.electrodes, route="planar builder", pitch_mm=h)
        # DECLARE-AND-VERIFY symmetry: prove each declared mirror/
        # translational plane against the actual masks BEFORE using it to
        # reduce the solve. A verified mirror plane becomes a mirror
        # boundary in solver3d (exact + halves the work); an unverified
        # declaration REFUSES loudly rather than folding a false symmetry
        # into a clean-looking wrong field.
        sym = spec.geometry.symmetry.normalized()
        # DECLARE-AND-VERIFY, two tiers. The shape tier proves each
        # declared MIRROR against the CONTINUOUS shapes, exactly — the
        # mask-level check measures the raster, where closed-edge
        # float-noise puts a one-node skin on
        # symmetric rect pairs (4.9% on a mirror's boards at h=0.08),
        # so it refused true symmetries. A failed shape-tier check is a
        # FALSE declaration and refuses loudly, as before.
        ok, report = verify_symmetry_shapes(
            sym, g.electrodes, {"x": g.width_mm, "y": g.height_mm})
        if not ok:
            bad = [d for a, k, o, d, sc in report if not o]
            raise ValueError(
                "declared symmetry not satisfied by the geometry — "
                "refusing to fold a false plane: " + "; ".join(bad)
                + ". Set that axis to 'none' or fix the layout.")
        # Translational declarations have no finite-shape witness; they
        # keep the mask check with its original refuse-on-failure
        # semantics (unchanged behaviour).
        mask2d = {i: m[:, :, 0] for i, m in masks.items()}
        mok_all, mreport = verify_symmetry(sym, mask2d)
        tbad = [f"{a}:{k} (mismatch {f:.1%}, {sc})"
                for a, k, o, f, sc in mreport
                if not o and k == "translational"]
        if tbad:
            raise ValueError(
                "declared symmetry not satisfied by the geometry — "
                "refusing to fold a false plane: " + "; ".join(tbad)
                + ". Set that axis to 'none' or fix the layout.")
        if verbose and report:
            print("symmetry verified:", reduction_summary(sym))
        # FOLD PRECONDITION (Slice 1, field-invariant by construction): a
        # verified mirror is EXPLOITED only under exactly the pre-existing
        # conditions — the DISCRETE masks pass the legacy mask check on
        # that axis AND no plane_mm is declared for it (an explicitly
        # located plane is not yet foldable on the anchored grid).
        # Anything else solves the full domain — the always-correct path,
        # same field, more time — and says so (a skipped optimisation
        # is a reported decision, never a silent branch).
        # THE REAL FOLD (the solver's own mirror flag was shown to be
        # a no-op, so this is the FIRST fold this path has
        # ever had). Authority: planar_fold_axes — shared with sizing so
        # the estimate reports the solve that actually runs. Per axis it
        # requires: declared mirror (shape tier verified above), the
        # plane ON a node of the (anchored) lattice, the domain node-
        # symmetric about that node, and every electrode's discrete mask
        # exactly mirror-equal. Anything short of all four solves the
        # full domain and says why.
        fold = planar_fold_axes(sym, mask2d, xs, ys,
                                {"x": g.width_mm, "y": g.height_mm},
                                report=True)
                                            # the fold happens by cropping
        # ENGINE: planar bases are
        # solved DIRECTLY — one sparse LU factorization per geometry
        # (laplace_factor, the ghost stencil), then one triangular
        # back-substitution per electrode basis. Replaces per-basis
        # multigrid (~10^2 sweeps to tol each): exact instead of
        # tol-approximate, and k bases cost one factorization. Verified
        # against the mg engine at the mg tolerance on the anchors.
        # dtype: float32 is the declared screen-map option (certified
        # paths stay float64).
        from ion_gym.physics.solver2d import laplace_factor
        _factor = {}
        # EVERY EDGE REFLECTS: a fold plane needs the even-reflection
        # ghost (phi_ghost = phi_inner, solver2d 'mirror') -- ghost_linear
        # there halves the transverse second difference (a 38 V y-fold
        # defect) -- and an open outer edge uses the same reflection, the
        # second-order rule the 3-D solvers use, so a folded solve, the
        # full-domain solve and a full-depth 3-D extrusion all agree.
        # (_fold_crop keeps [plane_node:], so a fold plane is the solver's
        # z0 or u0 edge; it needs no rule of its own.)
        _fold_ghost = "mirror"

        def _solve(mm, only=None):
            metal = np.zeros(next(iter(mm.values())).shape[:2], bool)
            for m3 in mm.values():
                metal |= m3[:, :, 0]
            fkey = (metal.shape, int(metal.sum()))
            if fkey not in _factor:
                _factor.clear()          # one geometry per model; a new
                                         # mask set means the fold state
                                         # changed — refactor, loudly
                if verbose:
                    print("planar: LU factorization "
                          f"({metal.shape[0]}x{metal.shape[1]}, "
                          f"dtype {np.dtype(solve_dtype).name})")
                _factor[fkey] = laplace_factor(
                    metal, h=1.0, symmetry="planar",
                    edge_ghost=_fold_ghost, dtype=solve_dtype)
            solve_rhs = _factor[fkey]
            out = {}
            for i in sorted(mm):
                if only is not None and i not in only:
                    continue
                val = np.where(mm[i][:, :, 0], float(V_BASIS), 0.0)
                out[i] = solve_rhs(val)[:, :, None]
            return out
        if fold:
            # THE FOLD: solve the cropped half (plane node at index 0,
            # where the universal even-reflection ghost is the exact
            # mirror BC), reflect bases back to full shape. Everything
            # downstream — cache banking, model, display — sees full
            # arrays; only the WORK halves per folded axis.
            _solve_inner = _solve

            def _solve(mm, only=None):
                cm = {i: _fold_crop(m, fold) for i, m in mm.items()}
                return {i: _fold_reflect(ph, fold)
                        for i, ph in _solve_inner(cm, only=only).items()}
            if verbose:
                print("symmetry: folding solve on " +
                      ", ".join(f"{'xy'[a]} (plane node {p})"
                                for a, p in sorted(fold.items()))
                      + " — work halved per axis; bases reflected back")
        # BANK AS YOU GO: the bankable UNIT is the BASIS. A model
        # whose full basis set outlives the sandbox call limit must resume,
        # so each completed basis is stored IMMEDIATELY under a partial key
        # (geometry key + which basis — can never collide with, or be
        # served as, the complete entry). Partials are re-read on the next
        # attempt and only the missing bases are solved; the complete entry
        # is stored once whole. Leftover partials are orphaned npz (a few
        # MB) — harmless, overwritten by identical geometry, never loaded
        # as complete entries.
        bases3 = {}
        # the caches are part of this package: imported, never guarded
        # (a guarded import silently turned a broken install into "solve
        # everything, bank nothing")
        from ion_gym.io import basis_cache
        from ion_gym.io.fa_cache import load as _pl, store as _ps
        # partial bases are cached fields too: keyed with the solve code
        from ion_gym.io.basis_cache import cache_key_dict as _gkd
        if not _bank64:
            # ephemeral dtype (float32): straight solve, no partial
            # banking — a declared, reported path.
            bases3 = _solve(masks)
        else:
            for idx in sorted(masks):
                pkey = dict(_gkd(spec), __partial_basis__=int(idx))
                arrs, _meta = _pl(pkey)
                if arrs is not None:
                    bases3[idx] = np.ascontiguousarray(arrs["phi"], float)
                    print(f"  basis {idx}: partial disk cache hit")
            missing = [i for i in sorted(masks) if i not in bases3]
            for idx in missing:
                import time as _time
                _t0 = _time.time()
                bases3.update(_solve(masks, only={idx}))
                try:
                    _ps(dict(_gkd(spec), __partial_basis__=int(idx)),
                        {"phi": bases3[idx]})
                    print(f"  [{_time.strftime('%H:%M:%S')}] basis {idx}: "
                          f"banked (partial, solve "
                          f"{_time.time()-_t0:.2f}s)")
                except (OSError, ValueError) as e:
                    # Narrowed (was `except Exception`): the
                    # expected bank failures are disk (OSError) and
                    # serialization (ValueError) -- the same pair the main
                    # store handler below names. Anything else is a bug and
                    # must surface.
                    print(f"  basis {idx}: PARTIAL BANK FAILED ({e!r}); "
                          f"solve unaffected, will re-solve next process")
        bases = {i: b[:, :, 0] for i, b in bases3.items()}
        # A7 SYMMETRY GATE — body in _assert_planar_fold_symmetry above,
        # which is also called on the cache-hit path so both routes and
        # both paths carry the SAME guarantee.
        _assert_planar_fold_symmetry(bases, fold, h, spec,
                                     served_from="solved")
        # HIT MASK vs DIRICHLET MASK -- they are NOT the same thing.
        # Every electrode is a Dirichlet boundary for the SOLVE (that is what
        # `masks` is for, above).  Only a SOLID electrode is something an ion
        # can hit.  An electrode declared is_grid=True is a boundary CONDITION
        # the ion flies through: a mesh, a gridless mirror's entrance plane, a
        # detector face held at potential, or the drift-copper column that
        # pins a region's gauge to zero.  `is_grid` has been in ElectrodeSpec
        # all along and was silently ignored here, which made every such plane
        # a wall -- ions died on a boundary condition.  Root cause fixed:
        # is_grid electrodes are Dirichlet in the solve and TRANSPARENT to the
        # kernel.  (No existing spec sets is_grid, so no cached mask and no
        # certified fly changes -- gated in test_is_grid.py.)
        # `ele` must carry INT16 LABELS, not a boolean OR-fold.
        #
        # It was doing two jobs at once: the kernel's wall mask ("is this node
        # metal?") and the display's label array ("WHICH electrode is this?").
        # As a bool, `ele == 1` is true for EVERY conductor (True == 1) and
        # `ele == 3` is true for none -- so the PE view, the electrode legend
        # and every `ele == i` colour lookup drape all electrodes at electrode
        # #1's voltage. The solve is unaffected (bases come from `masks`), but
        # DISPLAY is wrong, which is precisely what "display must equal solver
        # input" exists to forbid.
        #
        # is_grid electrodes stay OUT (label 0), exactly as before: they are
        # Dirichlet in the solve and TRANSPARENT to the kernel, and relabelling
        # them would resurrect the is_grid-as-wall bug. The kernels test
        # nonzero-ness (`.astype(uint8)` + truthiness; `.astype(float64)` +
        # `> 0.5`), so int16 changes nothing for them.
        ele = np.zeros((nx, ny), np.int16)
        for idx, el in enumerate(g.electrodes, start=1):
            if getattr(el, "is_grid", False):
                continue
            ele[masks[idx][:, :, 0]] = idx
        _PLANAR_BASIS_CACHE[ckey] = _freeze(bases, ele)
        # BANK AS YOU GO: run tools BANK their work as it
        # completes. basis_cache.store had long existed with ZERO
        # callers — the disk cache was read-only from the solve path, so a
        # killed process lost every solve it had finished. basis_cache is
        # imported above, unguarded.
        try:
            if _bank64:
                basis_cache.store(spec, bases, ele)
            import time as _time
            if _bank64:
                print(f"[{_time.strftime('%H:%M:%S')}] planar "
                      f"bases: stored to disk cache "
                      f"({basis_cache.key(spec)})")
        except (OSError, ValueError) as e:
            # LOUD, not fatal. The cache is an accelerator, not an
            # authority — but a silent write failure is a swallow.
            # Narrowed (was `except Exception`): disk +
            # serialization failures are the expected kinds; anything
            # else surfaces.
            # DEDUPED: a near-identical older store block sat
            # directly below this one — the bases were stored TWICE per
            # solve and the two copies had drifted (two owners of one
            # job). This block is the ONE store.
            print(f"planar bases: DISK CACHE STORE FAILED ({e!r}); "
                  f"solve unaffected but NOT banked — this run's work "
                  f"will be repeated next process")

    # assemble A (DC + drive offsets) + per-DRIVE-GROUP bases through
    # the ONE shared 2-D assembly (multi-membership, offset_v, 0 Hz all
    # honoured there — see assemble_drive_groups). A voltage or drive
    # change re-weights cached bases — never re-solves.
    A, drives = assemble_drive_groups(spec, bases)
    # back-compat Bk: the sin drives as (B, freq_hz, phase_deg) tuples
    Bk = [(B, gg.frequency_hz, gg.phase_deg) for B, gg in drives
          if gg.waveform == "sin"]

    # the solve's fixed nodes (every electrode, is_grid included), read
    # from the bases on both paths: a node is fixed in exactly the basis
    # that holds it at V_BASIS. At a fixed edge node the normal field is
    # the one-sided difference; at a free one the open edge makes it 0.
    fixed = np.zeros(A.shape, bool)
    for _m in nodes_from_bases(bases, V_BASIS).values():
        fixed |= _m
    Ex, Ey = _grad2d(np.ascontiguousarray(A), h, fixed=fixed)
    bands = _electrode_bands(bases, len(g.electrodes), h, anchor=anchor)
    return PlanarModel(A, Bk, ele, Ex, Ey, h, spec, el_bands=bands,
                       drives=drives, bases=bases, anchor_mm=anchor,
                       fixed=fixed)


def _electrode_bands(bases, n_el, h, anchor=(0.0, 0.0)):
    """Per-electrode transverse extents (x_lo,x_hi,y_lo,y_hi) in mm from
    the solved bases (electrode i sits where basis_i ~ 1e4 V). None for an
    empty electrode. Used to draw rod bands in the transport (xz/yz)
    views. Node i sits at i*h + anchor — bands are user-frame mm."""
    ax, ay = anchor
    bands = []
    for idx in range(1, n_el + 1):
        b = bases.get(idx)
        if b is None:
            bands.append(None)
            continue
        m = b > 0.99e4
        if not m.any():
            bands.append(None)
            continue
        xi, yi = np.where(m)
        bands.append((xi.min() * h + ax, xi.max() * h + ax,
                      yi.min() * h + ay, yi.max() * h + ay))
    return bands


# --------------------------------------------------------------- tracer
@njit(cache=True, nogil=True)
def _bilin(F, gx, gy, nx, ny):
    i = int(gx)
    j = int(gy)
    if i < 0: i = 0
    if j < 0: j = 0
    if i > nx - 2: i = nx - 2
    if j > ny - 2: j = ny - 2
    # Fraction CLAMPED (index clamp alone = silent linear
    # extrapolation of the edge cell for any out-of-grid sample).
    fx = gx - i
    fy = gy - j
    if fx < 0.0: fx = 0.0
    if fx > 1.0: fx = 1.0
    if fy < 0.0: fy = 0.0
    if fy > 1.0: fy = 1.0
    return (F[i, j] * (1 - fx) * (1 - fy) + F[i + 1, j] * fx * (1 - fy)
            + F[i, j + 1] * (1 - fx) * fy + F[i + 1, j + 1] * fx * fy)


def planar_gas_flow(collisions, where):
    """The declared gas flow for a PLANAR flight: (fx, fy, fz) mm/us from
    collision3d.gas_flow. The planar route's gas is three-dimensional (HS
    collides the full velocity, SDS relaxes all three components), so the
    z component is honoured as on r-z and 3-D. (It was refused while the
    planar gas acted in the x-y plane only; before that, dropped.)
    `where` names the caller in messages."""
    from ion_gym.physics.collision3d import gas_flow
    fx, fy, fz = gas_flow(collisions)
    return fx, fy, fz


@njit(cache=True, nogil=True)
def _fly_planar(x, y, vx, vy, tob, m_ion, ExA, EyA, ExK, EyK,
                ch_kind, ch_om, ch_ph, ch_duty, tab_t, tab_v, tab_off,
                ele, mm, acc, dt, t_max_us, collide_on, T_k, P_pa,
                sigma, c_star, c_bar, sig1d, m_gas, rec, rec_every,
                nch_flags, bnd_on, bnd_val, seed, z0, vz,
                sds_on, sds_damping, sds_mfp, sds_V, sds_logmr, sds_stats,
                pl_col, pl_val, pl_sgn, pl_w, pl_kind, gfx, gfy, gfz):
    """Planar velocity Verlet + optional HS, or the shared SDS step
    (sds.sds_step) under SDS, + N DRIVE CHANNELS, with no FIELD along
    z. The transverse field is
        E(x,y,t) = E_A + sum_k w_k(t) E_k
    with w_k evaluated by _wave_eval on the LAB clock (tob + t) — sin/cos
    quadrature pairs (one per frequency), square waves, and breakpoint
    tables all through the same channel list; this is the
    scripting equivalent for state-independent drive programs. z carries
    no field force, so in vacuum z = z0 + vz*t exactly (ideal-guide
    limit). Records [t,x,y,z,vx,vy,vz] + channels. Returns
    (nrec, kind, ncol).

    The GAS is three-dimensional, as on r-z and 3-D: HS collides the full
    (vx, vy, vz), SDS relaxes all three components and jumps in 3-D, so
    with gas on vz thermalises and z diffuses. (gfx, gfy, gfz): the bulk
    gas velocity (mm/us); velocities are taken RELATIVE to it.

    Under SDS each step reads the field once, at the predicted midpoint
    (sds.sds_midpoint) and t + dt/2, and the recorded field channels are
    read at the recorded position and time."""
    np.random.seed(seed)
    nx, ny = ExA.shape
    t = 0.0
    ncol = 0
    z = z0
    cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, cex, cey, cez, crad, cncol \
        = nch_flags
    # axis for the 'radius' channel = domain centre (transverse axis)
    _AXX = 0.5 * (nx - 1) * mm
    _AXY = 0.5 * (ny - 1) * mm

    K = ch_kind.shape[0]

    def _efield(px, py, tt):
        gx = px / mm
        gy = py / mm
        ex = _bilin(ExA, gx, gy, nx, ny)
        ey = _bilin(EyA, gx, gy, nx, ny)
        for k in range(K):
            w = _wave_eval(ch_kind[k], ch_om[k], ch_ph[k], ch_duty[k],
                           tab_t, tab_v, tab_off[k], tab_off[k + 1], tt)
            ex = ex + w * _bilin(ExK[k], gx, gy, nx, ny)
            ey = ey + w * _bilin(EyK[k], gx, gy, nx, ny)
        return ex, ey

    # row writer inline
    def _row(k, tt, xx, yy, zz, vxx, vyy, exv, eyv, nc):
        rec[k, 0] = tt
        rec[k, 1] = xx
        rec[k, 2] = yy
        rec[k, 3] = zz
        rec[k, 4] = vxx
        rec[k, 5] = vyy
        rec[k, 6] = vz
        c = 7
        sp = math.sqrt(vxx * vxx + vyy * vyy + vz * vz)
        if cs:
            rec[k, c] = sp
            c += 1
        if cke:
            rec[k, c] = _ke_ev(m_ion, vxx * vxx + vyy * vyy + vz * vz)
            c += 1
        # per-axis KE (eV). Same 1/2 m v_i^2 / e as the total, projected
        # onto each component: vxx,vyy are the current velocities, vz is the
        # (ballistic, field-free) z-velocity in this 2-D solve. By
        # construction ke_x+ke_y+ke_z == ke_ev, which the channel test
        # asserts.
        if cke_x:
            rec[k, c] = _ke_ev(m_ion, vxx * vxx)
            c += 1
        if cke_y:
            rec[k, c] = _ke_ev(m_ion, vyy * vyy)
            c += 1
        if cke_z:
            rec[k, c] = _ke_ev(m_ion, vz * vz)
            c += 1
        if cef:
            rec[k, c] = math.sqrt(exv * exv + eyv * eyv)
            c += 1
        if cea:
            rec[k, c] = exv
            c += 1
        if cer:
            rec[k, c] = eyv
            c += 1
        if cex:
            rec[k, c] = exv
            c += 1
        if cey:
            rec[k, c] = eyv
            c += 1
        if cez:
            rec[k, c] = 0.0
            c += 1
        if crad:
            rec[k, c] = math.sqrt((xx - _AXX) ** 2 + (yy - _AXY) ** 2)
            c += 1
        if cncol:
            rec[k, c] = nc
            c += 1

    ex, ey = _efield(x, y, tob)
    # record V/mm per the channel contract; _efield returns the V/m
    # basis (see _grad2d's 1e3), hence the 1e-3 at every record site.
    # fxr/fyr hold the FIELD at the recorded position for the record: the
    # Verlet step's end field, or under SDS the field read at the row's
    # position and time when the row is written.
    fxr = ex
    fyr = ey
    _row(0, tob, x, y, z, vx, vy, fxr * 1e-3, fyr * 1e-3, ncol)
    nrec = 1
    kind = 2
    face = -1                     # terminating bound face, -1 = none
    # the shared SDS step's coefficients: damping and dt are fixed for the
    # flight (sds_coefficients refuses a negative or non-finite damping)
    if sds_on:
        sE, sw, ss = sds_coefficients(sds_damping, dt)
    else:
        # unread: only the SDS branch below uses them
        sE = 0.0
        sw = 0.0
        ss = 0.0
    # True while the last row written holds the current state (row 0, the
    # birth): the final row is written only when it does not, so a flight
    # that ends on a recorded step does not record its last state twice
    last_written = True
    # integer step counter for the record cadence: int(t / dt) drifts (t
    # is a running float sum), which recorded the wrong steps
    step = 0
    while t < t_max_us:
        last_written = False
        # old state for the termination backtrack: every coordinate and
        # velocity component the step integrates (z drifts; under SDS the
        # gas also moves z and changes vz)
        xo = x
        yo = y
        zo = z
        vxo = vx
        vyo = vy
        vzo = vz
        to = t
        if sds_on:
            # THE shared SDS step (sds.sds_step), as on r-z and 3-D: the
            # field read once, at the predicted midpoint and t + dt/2; z
            # carries no FIELD, but the gas relaxes vz toward gfz and the
            # isotropic 3-D jump moves z (its in-plane part gives 4 D dt,
            # its z part 2 D dt). The jump is part of the step, so metal,
            # stations and bounds below are tested over the whole step.
            xm, ym, _zm = sds_midpoint(x, y, z, vx, vy, vz, dt)
            ex, ey = _efield(xm, ym, tob + t + 0.5 * dt)
            x, y, z, vx, vy, vz = sds_step(
                x, y, z, vx, vy, vz, ex * 1e-9 * acc, ey * 1e-9 * acc, 0.0,
                gfx, gfy, gfz, sds_damping, sE, sw, ss, True, sds_stats,
                sds_logmr, sds_V, sds_mfp, dt)
            # NO ncol += 1: a diffusion jump is not a collision (it counted
            # one per step, so n_col equalled the step count); under SDS
            # the builder reports the count as absent
            # (sds.SDS_NO_COLLISION_COUNT).
        else:
            # velocity Verlet (vacuum or HS); z carries no FIELD
            ex, ey = _efield(x, y, tob + t)
            ex *= 1e-9 * acc
            ey *= 1e-9 * acc
            vx += 0.5 * ex * dt
            vy += 0.5 * ey * dt
            x += vx * dt
            y += vy * dt
            z += vz * dt
            ex, ey = _efield(x, y, tob + t + dt)
            fxr = ex
            fyr = ey
            ex *= 1e-9 * acc
            ey *= 1e-9 * acc
            vx += 0.5 * ex * dt
            vy += 0.5 * ey * dt
        t += dt
        step += 1
        # TERMINATION, in the order every flight kernel shares: (a) metal,
        # (b) planes (stations and bounds; the earliest crossing wins),
        # (c) the grid box last, so a station or bound at or within one
        # step of the grid edge wins over the box exit. A step cut short
        # by any of them carries no gas collision (the HS step below runs
        # only on steps that continue).
        if _metal_nn(ele, x / mm, y / mm, nx, ny):
            # bisect back to the impact surface (same 40-step refinement
            # as tracer3d) so the recorded end state sits ON the shell,
            # not up to one full step inside it.
            f0 = 0.0
            f1 = 1.0
            for _bs in range(40):
                fm = 0.5 * (f0 + f1)
                if _metal_nn(ele, (xo + fm * (x - xo)) / mm,
                             (yo + fm * (y - yo)) / mm, nx, ny):
                    f1 = fm
                else:
                    f0 = fm
            x = xo + f1 * (x - xo)
            y = yo + f1 * (y - yo)
            z = zo + f1 * (z - zo)
            vx = vxo + f1 * (vx - vxo)
            vy = vyo + f1 * (vy - vyo)
            vz = vzo + f1 * (vz - vzo)
            t = to + f1 * dt
            kind = 0
            break
        # PLANES: station planes (fate 5 aperture_plate / 6 detect / 7
        # impact_plane; physics.stations.WINDOW_STOPS) and the
        # declared bounds (fate 3), tested over the whole step. Among every
        # plane crossed in this step the SMALLEST chord fraction f wins
        # (ties keep list order: stations in their list order, then the
        # bound faces x_min, x_max, y_min, y_max, z_min, z_max), and the
        # state is interpolated to that crossing. The station list comes
        # from the ONE shared builder (physics.stations.station_planes),
        # already converted into this kernel's anchored frame by the
        # caller. sgn is 0 for a station: it terminates on a crossing in
        # either direction.
        best_f = 2.0                  # > 1: no plane crossed yet
        best_kind = -1
        best_face = -1
        for ip in range(pl_col.shape[0]):
            pcol = pl_col[ip]
            if pcol == 0:
                cn = x
                co = xo
            elif pcol == 1:
                cn = y
                co = yo
            else:
                cn = z
                co = zo
            sgn = pl_sgn[ip]
            val = pl_val[ip]
            if sgn == 0.0:
                crossed = (cn - val) * (co - val) <= 0.0 and cn != co
            else:
                crossed = ((cn - val) * sgn >= 0.0
                           and (co - val) * sgn < 0.0)
            if not crossed:
                continue
            den = cn - co
            if den == 0.0:
                f = 0.0
            else:
                f = (val - co) / den
            if f < 0.0:
                f = 0.0
            if f > 1.0:
                f = 1.0
            if f >= best_f:
                continue              # an earlier crossing already holds
            # the window is judged at the candidate crossing point
            xc = xo + f * (x - xo)
            yc = yo + f * (y - yo)
            zc = zo + f * (z - zo)
            if pcol == 0:
                w1 = yc
                w2 = zc
            elif pcol == 1:
                w1 = xc
                w2 = zc
            else:
                w1 = xc
                w2 = yc
            _ins = (pl_w[ip, 0] <= w1 <= pl_w[ip, 1]
                    and pl_w[ip, 2] <= w2 <= pl_w[ip, 3])
            if pl_kind[ip] == 6 or pl_kind[ip] == 7:
                if not _ins:
                    continue          # detector, impact plane: outside
            elif _ins:                #   passes
                continue              # plate: inside the opening passes
            best_f = f
            best_kind = pl_kind[ip]
            best_face = -1
        # BOUNDS (fate 3). bnd_on: 6 flags [x_min,x_max,y_min,y_max,
        # z_min,z_max]; bnd_val: 6 values. z carries the real axial drift,
        # so z bounds are meaningful (e.g. the transport-axis exit plane
        # at the end of a quad). The kernel REPORTS WHICH face terminated
        # the flight: a bare kind = 3 cannot distinguish "reached the
        # declared seam" from "left through a declared bound", and
        # fly_staged hand-off correctness depends on exactly that
        # distinction. A face is crossed when the step ends past it
        # (strictly); the end state is interpolated to the plane when the
        # step started inside. A step that STARTED past it (an ion born
        # beyond the bound) ends where the step began, f = 0: the birth
        # state, as on the r-z route.
        for kf in range(6):
            if not bnd_on[kf]:
                continue
            if kf < 2:
                cn = x
                co = xo
            elif kf < 4:
                cn = y
                co = yo
            else:
                cn = z
                co = zo
            val = bnd_val[kf]
            if kf % 2 == 0:
                past = cn < val
                past_o = co < val
            else:
                past = cn > val
                past_o = co > val
            if not past:
                continue
            if past_o:
                f = 0.0
            else:
                f = (val - co) / (cn - co)    # cn != co: one side each
                if f < 0.0:
                    f = 0.0
                if f > 1.0:
                    f = 1.0
            if f < best_f:
                best_f = f
                best_kind = 3
                best_face = kf
        if best_kind >= 0:
            f = best_f
            x = xo + f * (x - xo)
            y = yo + f * (y - yo)
            z = zo + f * (z - zo)
            vx = vxo + f * (vx - vxo)
            vy = vyo + f * (vy - vyo)
            vz = vzo + f * (vz - vzo)
            t = to + f * dt
            kind = best_kind
            face = best_face
            break
        # the grid box LAST
        if x < 0 or y < 0 or x / mm > nx - 1 or y / mm > ny - 1:
            kind = 1
            break
        if collide_on and not sds_on:
            # the shared gas-frame HS step (collision3d) with the FULL
            # velocity: a 3-D gas, as on r-z and 3-D. It once passed
            # vz = 0 and dropped the z result (a "2-D gas"), so
            # collisions shared energy over two axes only -- light
            # ions ran cold and drifted fast (m <vy^2>/kT 0.87 for
            # 28 u in N2, 0.50 for 4 u in Ar) -- and vz was never
            # slowed by the gas. It runs after the termination checks
            # (above), so the velocity, KE and collision count of a
            # terminated step are those of the push alone; a continuing
            # flight takes the same draws in the same order.
            vx, vy, vz, _hit = hs_collision_step(
                vx, vy, vz, gfx, gfy, gfz, dt, 1.0, T_k, P_pa, sigma,
                c_star, c_bar, m_ion, m_gas, sig1d)
            if _hit:
                ncol += 1
        # periodic record, after every termination check
        if step % rec_every == 0 and nrec < rec.shape[0] - 1:
            if sds_on:
                # the field at the recorded position and time
                fxr, fyr = _efield(x, y, tob + t)
            _row(nrec, tob + t, x, y, z, vx, vy, fxr * 1e-3,
                 fyr * 1e-3, ncol)
            nrec += 1
            last_written = True
    if not last_written:
        if sds_on:
            fxr, fyr = _efield(x, y, tob + t)
        _row(nrec, tob + t, x, y, z, vx, vy, fxr * 1e-3,
             fyr * 1e-3, ncol)
        nrec += 1
    return nrec, kind, ncol, face


def make_planar_fly_fn(model: PlanarModel, births, spec: SimSpec,
                       verbose=False):
    # PLANAR-SUPPORTED channels, in the KERNEL'S unpack order (the 13
    # flags _fly_planar destructures). REGRESSION GUARD: this list
    # once was `list(OPTIONAL_CHANNELS.keys())`, so every channel added to the
    # global registry for OTHER routes (path_mm / e_axial_tint / ke_tint
    # from the r-z accumulators, wrap_passes from the 3-D transporter)
    # silently grew the flags tuple 13 -> 17 and broke EVERY planar
    # flight with a numba unpack error. The route owns its list; anything
    # requested beyond it refuses BY NAME (same contract the r-z route
    # got this session).
    order = ["speed", "ke_ev", "ke_x", "ke_y", "ke_z", "e_field",
             "e_axial", "e_radial", "e_x", "e_y", "e_z", "radius",
             "n_col"]
    _unsupported = [c for c in spec.integration.record_channels
                    if c not in order]
    if _unsupported:
        raise ValueError(
            f"planar route does not support record channel(s) "
            f"{_unsupported}; supported: {order}. (path_mm/e_axial_tint/"
            f"ke_tint are r-z kernel accumulators; wrap_passes is the 3-D "
            f"transporter's.)")
    if getattr(spec, "transporter", None) is not None:
        raise ValueError("the planar route does not implement the periodic "
                         "transporter; remove the "
                         "'transporter' block or fly a 3-D shapes route")

    chans = spec.integration.record_channels
    flags = np.array([c in chans for c in order], np.bool_)
    col_names = BASE_CHANNELS + [c for c in order if c in chans]
    ncol_total = len(col_names)
    # DESYNC GUARD: col_names is built here from OPTIONAL_CHANNELS order and
    # the _row writer walks the SAME order; both must agree with the spec's
    # promise. A mismatch means a channel was added to one place and not the
    # other (the class of bug that shipped field components under speed's
    # name). Fail loud at build time rather than write mislabelled columns.
    assert col_names == spec.column_names(), (
        f"planar column desync: {col_names} != {spec.column_names()}")
    # (m_ion was read here only to feed a DEAD expression -- the value was
    # computed and discarded; the live acceleration is per-ion acc_i below.)
    # CHARGE STATE: the planar route once hard-coded q = +1e
    # in its acceleration scale, so a spec declaring source.charge = 2 flew
    # a singly charged ion at the declared mass. Same fix and same refusal
    # as the r-z route (build_rz): q/m = charge*e/(mass*amu).
    q_e = int(spec.source.charge)
    if q_e == 0:
        raise ValueError("source.charge = 0: an uncharged ion has no "
                         "electric acceleration; state the charge state.")
    col = spec.collisions
    # GAS through the one authority: the same scalars every
    # route takes. With gas on the values are identical to the old inline
    # derivation; in vacuum they are inert (every use in _fly_planar sits
    # under collide_on), so HS and vacuum flights are bit-identical.
    from ion_gym.physics.collision3d import (gas_kernel_scalars,
                                             resolve_collisions)
    from ion_gym.physics.ccs import ion_sigma_m2   # per-ion sigma
    g = gas_kernel_scalars(col)
    # SDS (diffusion) collision model: the shared jump statistics and
    # per-ion parameters (sds.jump_statistics / sds_ion_params -- the same
    # door r-z, 3-D and staged regions use; sds_active refuses an unknown
    # model).
    sds_on = _sds_mod.sds_active(col)
    _sds_stats = (_sds_mod.jump_statistics() if sds_on
                  else np.zeros((5, 1002)))      # typed placeholder, unread
    # DECLARED GAS FLOW (modelled). HS and
    # SDS act relative to the moving gas in all three axes, as on r-z and
    # 3-D.
    _gfx, _gfy, _gfz = planar_gas_flow(col, "planar route")
    dt = spec.integration.dt_ns * 1e-3
    # Record buffer must hold every recorded step, or the trajectory gets
    # truncated mid-flight and the viewer draws a straight line from the
    # last recorded point to the final impact. Records = steps/rec_every,
    # plus the birth and final rows.
    # THE DECK'S rec_every IS HONOURED AS DECLARED. This used to raise rec_every silently whenever a flight
    # would record more than a hidden 40,000 points, so the run recorded
    # at a spacing nobody asked for. A recording too large to hold is
    # refused at the build door instead, with the arithmetic and the
    # levers: sim_spec.check_recording_capacity (against the deck's
    # max_records) and sizing.record_volume (against memory).
    rec_every = max(1, spec.integration.rec_every)
    n_steps = int(spec.integration.t_max_us / dt) + 2
    max_records = n_steps // rec_every + 8
    nch = tuple(bool(f) for f in flags)
    bflags, bvals = spec.bounds.as_tuple()
    bnd_on = np.array(bflags, np.bool_)
    bnd_val = np.array(bvals, np.float64)
    # ANCHORED FRAME BOUNDARY: the kernel's lattice puts node i at
    # i*h; the model's node i sits at i*h + anchor. Everything the USER
    # states (births, positional bounds) maps INTO the kernel frame here,
    # and everything the kernel records maps back OUT below — records and
    # displayed axes stay in the user's spec frame exactly (display ==
    # computation). anchor == (0,0) for every undeclaring spec, making
    # every mapping the identity.
    _anx, _any = model.anchor_mm
    births_k = births
    if _anx or _any:
        births_k = births.copy()
        births_k[:, 0] -= _anx
        births_k[:, 1] -= _any
        bnd_val = bnd_val.copy()
        bnd_val[0] -= _anx
        bnd_val[1] -= _anx      # x_min, x_max
        bnd_val[2] -= _any
        bnd_val[3] -= _any      # y_min, y_max

    # STATION PLANES for the kernel, from the ONE shared builder. The
    # kernel flies the ANCHORED frame (node i at i*h), so stations —
    # authored in the user frame like bounds and births above — are
    # converted with the same anchor offset; z carries no anchor (the
    # planar route's z is the field-free drift coordinate, recorded
    # as-is), hence the 0.0. This also serves the stl2d route, which
    # flies through this same fly_fn.
    from ion_gym.physics.stations import station_planes as _st_planes
    _AXCOL = {"x": 0, "y": 1, "z": 2}
    _pl = _st_planes(spec, (_anx, _any, 0.0))
    pl_col = np.array([_AXCOL[p[0]] for p in _pl], np.int64)
    pl_val = np.array([p[1] for p in _pl], np.float64)
    pl_sgn = np.array([p[2] for p in _pl], np.float64)
    pl_w = (np.array([list(p[3]) for p in _pl], np.float64)
            if _pl else np.empty((0, 4), np.float64))
    pl_kind = np.array([p[4] for p in _pl], np.int64)

    # DRIFT EXTENSION: residual |E| on each boundary face, ONCE
    # per model. Static A exactly; each drive channel at its worst-case
    # gain -- |w| <= 1 for sin/cos/square waveforms, max|table| for
    # table channels (a documented conservative bound, never a guess).
    from ion_gym.physics.drift_extension import (edge_field_max,
                                                 extend_ballistic
                                                 as _extend)
    _tabmax = float(np.max(np.abs(model.tab_v))) if model.tab_v.size \
        else 1.0
    _chw = [(_tabmax if int(k) in (3, 4) else 1.0)
            for k in model.ch_kind]
    _ex_c = [(model.ExA, 1.0)] + [(model.ExK[i2], _chw[i2])
                                  for i2 in range(model.ExK.shape[0])]
    _ey_c = [(model.EyA, 1.0)] + [(model.EyK[i2], _chw[i2])
                                  for i2 in range(model.EyK.shape[0])]
    # planar basis arrays are V/m (_grad2d); extend_ballistic's contract
    # is V/mm — convert here (see the
    # matching note in build_rz). Each face is read on its own boundary
    # row, where _grad2d carries the field along the edge (the normal
    # component is 0 there at an open edge, as the solve has it).
    _edge_e = {"x_lo": 1e-3 * edge_field_max([_ex_c, _ey_c], 0, "lo"),
               "x_hi": 1e-3 * edge_field_max([_ex_c, _ey_c], 0, "hi"),
               "y_lo": 1e-3 * edge_field_max([_ex_c, _ey_c], 1, "lo"),
               "y_hi": 1e-3 * edge_field_max([_ex_c, _ey_c], 1, "hi")}
    _AXX = 0.5 * (model.ele.shape[0] - 1) * model.mm_per_gu
    _AXY = 0.5 * (model.ele.shape[1] - 1) * model.mm_per_gu
    # seed policy resolved ONCE per run, as the 3-D route does: the births
    # were drawn from this same base, and capturing it here keeps every
    # ion of this model on it even if the spec is built again before the
    # ions are flown
    from ion_gym.physics.ion_envelope import run_seed_base
    _seed_base = run_seed_base(spec, verbose=verbose)

    def fly_fn(i):
        b = births_k[i]
        try:
            from ion_gym.physics.birth_domain import refuse_birth_outside
            refuse_birth_outside(
                model.ele.shape, (b[0] / model.mm_per_gu,
                                  b[1] / model.mm_per_gu),
                ("x", "y"), model.mm_per_gu, f"ion {i} ",
                f"({births[i, 0]:.3f}, {births[i, 1]:.3f}) mm")
            refuse_birth_in_metal(
                model.ele, b[0] / model.mm_per_gu, b[1] / model.mm_per_gu,
                model.mm_per_gu, spec, i,
                f"({births[i, 0]:.3f}, {births[i, 1]:.3f}) mm")
        except BirthInMetal as e:
            # splat at birth + warning; the other ions fly (the one rule,
            # ion_envelope.birth_splat). Recorded in the USER frame.
            from ion_gym.physics.ion_envelope import per_ion, birth_splat
            return birth_splat(e, col_names=col_names, birth=births[i],
                               mz=per_ion(spec, i).mz, label=f"ion {i}")
        # per-ion mass through mz_of, THE single authority:
        # generate_births assigns m/z in CONTIGUOUS BLOCKS
        # (i // n_ions); an older i % len CYCLING here flew
        # most ions of a multi-m/z run with a mass that did not match
        # their birth kinematics. The 3-D route already used mz_of.
        from ion_gym.physics.ion_envelope import per_ion
        env = per_ion(spec, i, seed_base=_seed_base)   # one mass+seed derivation
        mz_i = env.mz
        m_i = mz_i
        acc_i = q_e * E_CHG / (m_i * KG_AMU)          # charge*e/(mass*amu)
        if sds_on:
            _P = _sds_mod.sds_ion_params(col, mz_i, q_e)
            sds_damping = _P["damping"]
            sds_mfp = _P["mfp_mm"]
            sds_V = _P["V_mm_us"]
            sds_logmr = _P["log_mr_ratio"]
        else:
            sds_damping = sds_mfp = sds_V = sds_logmr = 0.0
        rec = np.empty((max_records, ncol_total))
        n, kind, ncol, _bface = call_rng_preserved(_fly_planar,
            b[0], b[1], b[3], b[4], b[6], m_i,
            model.ExA, model.EyA, model.ExK, model.EyK,
            model.ch_kind, model.ch_om, model.ch_ph, model.ch_duty,
            model.tab_t, model.tab_v, model.tab_off,
            model.ele.astype(np.float64),
            model.mm_per_gu, acc_i, dt, spec.integration.t_max_us,
            g["enabled"], g["T_k"], g["P_pa"],
            ion_sigma_m2(resolve_collisions(col), mz_i, q_e), g["c_star"],
            g["c_bar"], g["sig1d"], g["m_gas"], rec, rec_every, nch,
            bnd_on, bnd_val, env.seed, b[2], b[5],
            sds_on, sds_damping, sds_mfp, sds_V, sds_logmr, _sds_stats,
            pl_col, pl_val, pl_sgn, pl_w, pl_kind, _gfx, _gfy, _gfz)
        traj = rec[:n].copy()
        if sds_on:
            # the collision-count rule (sds.SDS_NO_COLLISION_COUNT)
            _sds_mod.blank_collision_channel(traj, col_names)
        from ion_gym.io.records import TrajRecord
        rec_view = TrajRecord(traj, col_names)
        if _anx or _any:
            rec_view["x"] += _anx                    # x back to user frame
            rec_view["y"] += _any                    # y back to user frame
        # Honor declared downstream bounds/stations by exact
        # ballistic algebra when the flight left the solved domain
        # (kind 1). Runs in the USER frame (bounds/stations are stated
        # there); face classification mirrors the kernel's termination
        # test in the kernel frame. The planar radius convention
        # (kernel-frame grid centre) is supplied HERE.
        if kind == 1:
            _xk = float(traj[-1, 1]) - _anx
            _yk = float(traj[-1, 2]) - _any
            if _xk < 0.0:
                _fk, _fn = "x_lo", "x low"
            elif _xk / model.mm_per_gu > model.ele.shape[0] - 1:
                _fk, _fn = "x_hi", "x high"
            elif _yk < 0.0:
                _fk, _fn = "y_lo", "y low"
            else:
                _fk, _fn = "y_hi", "y high"
            # face map, planar convention: bounds axes are the
            # trajectory's own x (0) and y (1).
            _fa, _fs = {"x_lo": (0, "lo"), "x_hi": (0, "hi"),
                        "y_lo": (1, "lo"), "y_hi": (1, "hi")}[_fk]
            traj, kind, _ext = _extend(
                traj, col_names, kind, spec,
                edge_e_vpermm=_edge_e[_fk], face_axis=_fa, face_side=_fs,
                edge_face=_fn,
                derived={"radius": lambda prev, row, idx, dt: math.sqrt(
                    (row[idx["x"]] - _anx - _AXX) ** 2
                    + (row[idx["y"]] - _any - _AXY) ** 2)},
                label=f"ion (seed {env.seed})")
            rec_view = TrajRecord(traj, col_names)
        end = rec_view.row(-1)
        from ion_gym.physics.ion_envelope import make_summary
        summary = make_summary(
            kind=kind, tof=float(end["t"]), mz=env.mz,
            x_end=float(end["x"]), y_end=float(end["y"]),
            z_end=float(end["z"]),
            r_end=float(math.hypot(
                end["x"] - births[:, 0].mean(),
                end["y"] - births[:, 1].mean())),
            n_col=None if sds_on else ncol)
        return traj, summary
    return fly_fn, col_names


def unsupported_drive_features(spec):
    """Declared drive features the PLANAR kernel does NOT apply: NONE.
    assemble_drive_groups honours multi-group
    membership and folds offset_v into the static field; the kernel
    evaluates sin, cos, square (with duty) and table (hold and linear)
    waveforms per channel, and 0 Hz drives are constants, not skips.
    Kept as the route's contract statement for the field export door."""
    return []




def build_planar_run(spec: SimSpec, verbose=False, solve_dtype=None):
    """SimSpec (planar) -> (model, fly_fn, col_names, births). Fully
    independent — no external solver. solve_dtype: None -> float64; float32 is
    the declared screen-map option (bank rows record it)."""
    model = build_planar_model(
        spec, verbose=verbose,
        solve_dtype=np.float64 if solve_dtype is None else solve_dtype)
    births = generate_births(spec)
    fly_fn, cols = make_planar_fly_fn(model, births, spec, verbose=verbose)
    # STAGED-ASSEMBLY PACK. A staged assembly needs to fly an
    # ARBITRARY state through an already-solved region, which `fly_fn`
    # cannot do — it closes over this spec's own births by index.
    #
    # The pack is ROUTE-TAGGED rather than converted. A planar solve is
    # not a degenerate 3-D solve and must not be extruded into one: the
    # geometry is z-invariant by construction, so a 3-D pack spanning the
    # drift would replicate an identical plane thousands of times to
    # express a symmetry the planar kernel already has exactly. The
    # consumer dispatches on `route` instead.
    model.fly_fields = dict(
        route="planar",
        ExA=model.ExA, EyA=model.EyA, ExK=model.ExK, EyK=model.EyK,
        ch_kind=model.ch_kind, ch_om=model.ch_om, ch_ph=model.ch_ph,
        ch_duty=model.ch_duty,
        tab_t=model.tab_t, tab_v=model.tab_v, tab_off=model.tab_off,
        ele=model.ele, h_mm=model.mm_per_gu,
        anchor_mm=tuple(float(v) for v in model.anchor_mm),
    )
    return model, fly_fn, cols, births
