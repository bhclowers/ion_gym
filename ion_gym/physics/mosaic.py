"""Mosaic tiles: quantize a field-first board map (physics.slab_field) onto
PCB copper tiles, check them against fabrication rules, and emit the
tiled device as a SimSpec the 3-D shapes route solves.

The field-first map is an ideal electrode with infinitely fine
segmentation. A board can only hold copper islands, each wired to one of
a few net voltages. The quantizer samples the map at every tile and
assigns the tile the net whose voltage is closest to the map there, so
the tiled board is the piecewise-constant approximation of the map with
the nets the drive electronics can supply:

  * RF: the sign of the RF map picks RF_A or RF_B (the two phases);
  * TW: the wave's phase at the tile, k_z z, rounded to one of n_tw
    stepped phases (the real SLIM drive);
  * DC: a tile where the guard map dominates is a guard tile at the
    guard bias.
  * superposed (the notebook 20 convention): an RF tile also takes the
    TW phase, so its net is (RF phase, TW phase); separate: the tiles
    alternate between RF-only and TW-only nets along z.

Tiles are convex polygons in the board plane (x lateral, z along the
transport axis). Four families ship, each with a stated physical job:

  rect_grid        RF stripes along z cut into TW segments on one grid
                   (notebook 20's rails as tiles; the baseline).
  brick_bond       the same, with the segment cuts of neighbouring
                   stripes offset by half a segment, so an ion that sits
                   between two stripes never crosses two cuts at once and
                   the TW step it feels is halved.
  chevron          segment cuts at an angle to the stripe (parallelogram
                   tiles); uniform shear smears each phase step over the
                   stripe width, herringbone shear (alternating sign) bends
                   the phase front into a V pointing along z so the wave
                   reaches the axis first or last and pushes laterally.
  chamfer_diamond  stripe tiles with 45-degree chamfered corners leaving a
                   diamond at every four-corner junction; the diamonds are
                   isolated DC tiles (one via each), notebook 20's
                   interstitial DC in a form that can be ramped along z
                   (an axial well) or across x without a continuous rail.

check_fab measures every polygon: minimum width (rotating calipers over
the edge normals), interior angles, and the clearance between tiles on
different nets. Tiles sharing a net merge into one ElectrodeSpec, so the
basis count is the NET count, not the tile count.

Frame: the same as slab_field (x lateral from 0, y across the gap, z
transport from 0). The tiled SimSpec puts each tile as a polygon
extruded along y through its board's thickness; EXTRUDE_INPLANE_AXES
makes the in-plane coordinates (z, x) for a y-extrusion, so points are
written (z, x).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ion_gym.io.sim_spec import _StrictAttrs

__all__ = ["FabRules", "Tile", "Tiling", "NetAssigner", "quantize_slab",
           "brick_bond", "chevron", "chamfer_diamond", "check_fab",
           "tiling_to_simspec", "tile_map_scene", "tiling_rects_for_figure"]


@dataclass
class FabRules(_StrictAttrs):
    """PCB fabrication limits, mm and degrees. Defaults describe a
    standard two-layer FR4 process: 0.2 mm trace and gap, 1.6 mm board,
    one via per tile, no corner sharper than 45 degrees."""
    min_trace_mm: float = 0.2
    min_gap_mm: float = 0.2
    min_angle_deg: float = 45.0
    board_t_mm: float = 1.6
    vias_per_tile: int = 1

    def validate(self):
        for nm in ("min_trace_mm", "min_gap_mm", "board_t_mm"):
            if getattr(self, nm) <= 0:
                raise ValueError(f"FabRules.{nm} must be positive, got "
                                 f"{getattr(self, nm)}")
        if not 0 < self.min_angle_deg <= 90:
            raise ValueError(f"FabRules.min_angle_deg must be in (0, 90], "
                             f"got {self.min_angle_deg}")
        if self.vias_per_tile < 0:
            raise ValueError(f"FabRules.vias_per_tile must be >= 0, got "
                             f"{self.vias_per_tile}")


@dataclass
class Tile(_StrictAttrs):
    """One copper island: a convex polygon in the board plane, vertices
    (x, z) in mm in order around the boundary."""
    board: str                 # 'top' | 'bottom'
    points_mm: List[List[float]]
    net: str

    @staticmethod
    def rect(board, x0, x1, z0, z1, net):
        return Tile(board=board, net=net,
                    points_mm=[[x0, z0], [x1, z0], [x1, z1], [x0, z1]])

    @property
    def pts(self) -> np.ndarray:
        return np.asarray(self.points_mm, float)

    @property
    def centre(self):
        c = self.pts.mean(axis=0)
        return float(c[0]), float(c[1])

    @property
    def bbox(self):
        p = self.pts
        return (float(p[:, 0].min()), float(p[:, 0].max()),
                float(p[:, 1].min()), float(p[:, 1].max()))


@dataclass
class Tiling(_StrictAttrs):
    """The tiles plus the net table: net -> dict(rf_groups, dc, color)."""
    tiles: List[Tile] = field(default_factory=list)
    nets: dict = field(default_factory=dict)
    tile_x_mm: float = 0.0
    tile_z_mm: float = 0.0
    gap_mm: float = 0.0
    n_tw: int = 0
    superposed: bool = True
    family: str = "rect_grid"
    note: str = ""

    def net_counts(self) -> dict:
        out = {}
        for t in self.tiles:
            out[t.net] = out.get(t.net, 0) + 1
        return out



def _tile_edges(extent_mm, tile_mm, gap_mm, centre_at=None, offset_mm=0.0):
    """Tile [lo, hi] pairs along one axis at pitch tile_mm + gap_mm.
    centre_at None: tiles from offset_mm with the leftover split as a
    margin at both ends, and when offset_mm > 0 a shortened first tile
    fills the start (brick bond); a trailing remainder under half a
    tile is absorbed into the last tile rather than left as a sliver; centre_at given: one tile centre sits
    exactly there and the others step away from it in both directions,
    as many as fit inside [0, extent_mm] (a tile centre on the RF
    antinode: a grid that straddles the map's nodes samples a sign that
    is numerically zero)."""
    pitch = tile_mm + gap_mm
    if centre_at is None:
        out = []
        if offset_mm - gap_mm > 1e-9:
            # the shortened first tile; an offset no wider than the gap
            # leaves no copper before the first full tile
            out.append((0.0, offset_mm - gap_mm))
        z = offset_mm
        while z + tile_mm <= extent_mm + 1e-9:
            out.append((z, z + tile_mm))
            z += pitch
        rem = extent_mm - z
        if rem >= 0.5 * tile_mm:
            out.append((z, extent_mm))          # a short last tile
        elif rem > gap_mm + 1e-9 and out:
            lo, _ = out[-1]
            out[-1] = (lo, extent_mm)           # too short: the last tile takes it
        if not out:
            raise ValueError(f"no tile of {tile_mm} mm fits in {extent_mm} mm")
        return out
    if not 0 < centre_at < extent_mm:
        raise ValueError(f"centre_at {centre_at} is outside (0, {extent_mm})")
    m_lo = int(np.floor((centre_at - tile_mm / 2) / pitch))
    m_hi = int(np.floor((extent_mm - centre_at - tile_mm / 2) / pitch))
    return [(centre_at + j * pitch - tile_mm / 2, centre_at + j * pitch + tile_mm / 2)
            for j in range(-m_lo, m_hi + 1)]


class NetAssigner:
    """Reads a SlabFieldSpec's maps at a point and names the net a tile
    there belongs to. Shared by every tile family so the rule is written
    once: guard where the guard map >= guard_threshold, otherwise RF_A or
    RF_B by the sign of the RF map, with the TW phase floor(n_tw k_z z /
    2 pi) mod n_tw added when superposed."""

    def __init__(self, sf, *, n_tw, rf_pattern, guard_pattern, tw_pattern_cos,
                 superposed=True, guard_threshold=0.5):
        if n_tw < 2:
            raise ValueError(f"n_tw must be >= 2, got {n_tw}")
        pats = {p.name: p for p in sf.patterns}
        for nm in (rf_pattern, guard_pattern, tw_pattern_cos):
            if nm not in pats:
                raise ValueError(f"pattern {nm!r} is not one of {sorted(pats)}")
        tw_modes = pats[tw_pattern_cos].modes
        if len(tw_modes) != 1 or tw_modes[0].kz_rad_mm <= 0:
            raise ValueError(f"the TW pattern {tw_pattern_cos!r} must be one "
                             f"mode with k_z > 0")
        rf_groups_of = pats[rf_pattern].rf_groups
        if len(rf_groups_of) != 1:
            raise ValueError(f"RF pattern {rf_pattern!r} must belong to one "
                             f"drive group, has {rf_groups_of}")
        self.sf, self.pats, self.n_tw = sf, pats, n_tw
        self.kz = tw_modes[0].kz_rad_mm
        self.rf_pattern, self.guard_pattern = rf_pattern, guard_pattern
        self.rf_group = rf_groups_of[0]
        self.guard_dc = float(pats[guard_pattern].dc)
        self.superposed = superposed
        self.guard_threshold = guard_threshold
        self.nets = {}

    def _map(self, name, xc, zc, board):
        xa = np.array([xc - 0.5 * self.sf.width_mm])
        return float(self.sf.surface_map(self.pats[name], xa, np.array([zc]),
                                         board)[0, 0])

    def is_guard(self, xc, zc, board):
        return self._map(self.guard_pattern, xc, zc, board) >= self.guard_threshold

    def rf_sign(self, xc, zc, board):
        rf = self._map(self.rf_pattern, xc, zc, board)
        if abs(rf) < 1e-6:
            raise ValueError(f"RF map is zero ({rf:.1e}) at x={xc:.3f} "
                             f"z={zc:.3f} mm on the {board} board; move the "
                             f"tile grid off the node")
        return "A" if rf > 0 else "B"

    def tw_phase(self, zc):
        return int(np.floor(self.n_tw * self.kz * zc / (2 * np.pi))) % self.n_tw

    def guard(self):
        self.nets.setdefault("Guard", dict(rf_groups=[], dc=self.guard_dc,
                                           color=[200, 60, 60]))
        return "Guard"

    def dc(self, name, volts, color=(120, 120, 120)):
        """An isolated DC net (interstitial tiles)."""
        self.nets.setdefault(name, dict(rf_groups=[], dc=float(volts),
                                        color=list(color)))
        return name

    def channel(self, xc, zc, board, *, with_tw=True):
        sgn = self.rf_sign(xc, zc, board)
        color = [60, 120, 200] if sgn == "A" else [40, 160, 80]
        if with_tw and self.superposed:
            ph = self.tw_phase(zc) + 1
            net = f"RF_{sgn}_tw{ph}"
            self.nets.setdefault(net, dict(
                rf_groups=[f"{self.rf_group}_{sgn}", f"TW{ph}"], dc=0.0, color=color))
        elif with_tw:
            ph = self.tw_phase(zc) + 1
            net = f"TW{ph}"
            self.nets.setdefault(net, dict(rf_groups=[f"TW{ph}"], dc=0.0,
                                           color=[220, 140, 40]))
        else:
            net = f"RF_{sgn}"
            self.nets.setdefault(net, dict(rf_groups=[f"{self.rf_group}_{sgn}"],
                                           dc=0.0, color=color))
        return net


def _finish(assign, tiles, *, family, tile_x, tile_z, gap, note=""):
    return Tiling(tiles=tiles, nets=assign.nets, tile_x_mm=tile_x,
                  tile_z_mm=tile_z, gap_mm=gap, n_tw=assign.n_tw,
                  superposed=assign.superposed, family=family, note=note)


def quantize_slab(sf, *, tile_x_mm, tile_z_mm, gap_mm, n_tw, rf_pattern,
                  guard_pattern, tw_pattern_cos, superposed=True,
                  guard_threshold=0.5, tw_direction=+1) -> Tiling:
    """rect_grid: RF stripes along z (one tile centre on the channel
    axis, the RF antinode, stepping outward) cut into TW segments from
    z = 0. Superposed: an RF tile's net is (RF phase, TW phase). Separate:
    RF-only and TW-only segments alternate along z. Guard tiles where the
    guard map dominates. Top and bottom boards are tiled alike; the map's
    own top/bottom amplitudes act through the drive groups."""
    if tw_direction not in (+1, -1):
        raise ValueError(f"tw_direction must be +1 or -1, got {tw_direction!r}")
    a = NetAssigner(sf, n_tw=n_tw, rf_pattern=rf_pattern, guard_pattern=guard_pattern,
                    tw_pattern_cos=tw_pattern_cos, superposed=superposed,
                    guard_threshold=guard_threshold)
    xs = _tile_edges(sf.width_mm, tile_x_mm, gap_mm, centre_at=0.5 * sf.width_mm)
    zs = _tile_edges(sf.depth_mm, tile_z_mm, gap_mm)
    tiles = []
    for board in ("bottom", "top"):
        for (x0, x1) in xs:
            for jz, (z0, z1) in enumerate(zs):
                xc, zc = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
                if a.is_guard(xc, zc, board):
                    net = a.guard()
                elif superposed:
                    net = a.channel(xc, zc, board)
                else:
                    net = a.channel(xc, zc, board, with_tw=(jz % 2 == 1))
                tiles.append(Tile.rect(board, x0, x1, z0, z1, net))
    return _finish(a, tiles, family="rect_grid", tile_x=tile_x_mm,
                   tile_z=tile_z_mm, gap=gap_mm)


def brick_bond(sf, *, tile_x_mm, tile_z_mm, gap_mm, n_tw, rf_pattern,
               guard_pattern, tw_pattern_cos, offset_frac=0.5,
               guard_threshold=0.5) -> Tiling:
    """Like rect_grid, but every other stripe has its segment cuts moved
    along z by offset_frac of the segment pitch (a shortened first tile
    fills the start). Guard rows keep the unshifted cuts."""
    if not 0 < offset_frac < 1:
        raise ValueError(f"offset_frac must be in (0, 1), got {offset_frac}")
    a = NetAssigner(sf, n_tw=n_tw, rf_pattern=rf_pattern, guard_pattern=guard_pattern,
                    tw_pattern_cos=tw_pattern_cos, superposed=True,
                    guard_threshold=guard_threshold)
    xs = _tile_edges(sf.width_mm, tile_x_mm, gap_mm, centre_at=0.5 * sf.width_mm)
    pitch = tile_z_mm + gap_mm
    zs_even = _tile_edges(sf.depth_mm, tile_z_mm, gap_mm)
    zs_odd = _tile_edges(sf.depth_mm, tile_z_mm, gap_mm, offset_mm=offset_frac * pitch)
    tiles = []
    for board in ("bottom", "top"):
        for ix, (x0, x1) in enumerate(xs):
            xc = 0.5 * (x0 + x1)
            zs = zs_odd if (ix % 2 == 1) else zs_even
            for (z0, z1) in zs:
                zc = 0.5 * (z0 + z1)
                net = a.guard() if a.is_guard(xc, zc, board) else a.channel(xc, zc, board)
                tiles.append(Tile.rect(board, x0, x1, z0, z1, net))
    return _finish(a, tiles, family="brick_bond", tile_x=tile_x_mm,
                   tile_z=tile_z_mm, gap=gap_mm,
                   note=f"alternate stripes offset by {offset_frac:g} of the segment pitch")


def chevron(sf, *, tile_x_mm, tile_z_mm, gap_mm, n_tw, rf_pattern, guard_pattern,
            tw_pattern_cos, shear_deg=45.0, pattern="herringbone",
            guard_threshold=0.5) -> Tiling:
    """Parallelogram segments: the cut between consecutive TW segments
    runs at shear_deg to the x axis across each stripe. pattern 'uniform'
    shears every stripe the same way; 'herringbone' flips the sign on
    alternate stripes so the cuts meet in a V. The gap between segments
    is gap_mm measured normal to the cut (so gap_mm / cos(shear) along
    z). Guard rows stay rectangular."""
    if not 0 < shear_deg < 90:
        raise ValueError(f"shear_deg must be in (0, 90), got {shear_deg}")
    if pattern not in ("uniform", "herringbone"):
        raise ValueError(f"pattern must be 'uniform' or 'herringbone', got {pattern!r}")
    a = NetAssigner(sf, n_tw=n_tw, rf_pattern=rf_pattern, guard_pattern=guard_pattern,
                    tw_pattern_cos=tw_pattern_cos, superposed=True,
                    guard_threshold=guard_threshold)
    xs = _tile_edges(sf.width_mm, tile_x_mm, gap_mm, centre_at=0.5 * sf.width_mm)
    t = float(np.tan(np.radians(shear_deg)))
    shear = tile_x_mm * t                       # z run of the cut across one stripe
    gz = gap_mm / float(np.cos(np.radians(shear_deg)))   # gap along z for a normal gap
    pitch = tile_z_mm + gz
    tiles = []
    dropped = 0
    for board in ("bottom", "top"):
        for ix, (x0, x1) in enumerate(xs):
            xc = 0.5 * (x0 + x1)
            if a.is_guard(xc, 0.5 * sf.depth_mm, board):
                for (z0, z1) in _tile_edges(sf.depth_mm, tile_z_mm, gap_mm):
                    tiles.append(Tile.rect(board, x0, x1, z0, z1, a.guard()))
                continue
            sgn = 1.0 if (pattern == "uniform" or ix % 2 == 0) else -1.0
            # cut k runs from (x0, zk) to (x1, zk + sgn*shear); tiles are
            # the parallelograms between consecutive cuts, clipped to the
            # board at z = 0 and z = depth
            z_lo_x0 = -abs(shear)
            k = 0
            while True:
                zk = z_lo_x0 + k * pitch
                zk1 = zk + tile_z_mm
                if zk > sf.depth_mm:
                    break
                p = [[x0, zk], [x1, zk + sgn * shear], [x1, zk1 + sgn * shear], [x0, zk1]]
                p = _clip_z(p, 0.0, sf.depth_mm)
                k += 1
                if p is None:
                    continue
                if _poly_width(np.asarray(p)) < 0.5 * min(tile_x_mm, tile_z_mm):
                    dropped += 1          # a clipped sliver at a board end: bare board
                    continue
                pc = np.mean(p, axis=0)
                net = a.channel(float(pc[0]), float(pc[1]), board)
                tiles.append(Tile(board=board, points_mm=[list(map(float, q)) for q in p],
                                  net=net))
    return _finish(a, tiles, family=f"chevron_{pattern}", tile_x=tile_x_mm,
                   tile_z=tile_z_mm, gap=gap_mm,
                   note=f"cuts at {shear_deg:g} deg, {pattern}; {dropped} clipped "
                        f"end slivers left as bare board")


def chamfer_diamond(sf, *, tile_x_mm, tile_z_mm, gap_mm, n_tw, rf_pattern,
                    guard_pattern, tw_pattern_cos, chamfer_mm, dc_volts,
                    dc_per="column", guard_threshold=0.5) -> Tiling:
    """rect_grid with every channel-tile corner chamfered at 45 degrees
    by chamfer_mm, and a diamond DC tile in each four-corner junction
    (its vertices gap_mm clear of the chamfers). dc_per 'column' gives
    one DC net per z junction (an axial ramp is then a voltage list),
    'row' one per x junction, 'all' a single net. A chamfer c at gap g
    leaves a diamond of half-diagonal d = c - g (sqrt2 - 1) and width
    d sqrt2; check_fab refuses one under the minimum trace."""
    if dc_per not in ("column", "row", "all"):
        raise ValueError(f"dc_per must be column, row or all, got {dc_per!r}")
    a = NetAssigner(sf, n_tw=n_tw, rf_pattern=rf_pattern, guard_pattern=guard_pattern,
                    tw_pattern_cos=tw_pattern_cos, superposed=True,
                    guard_threshold=guard_threshold)
    xs = _tile_edges(sf.width_mm, tile_x_mm, gap_mm, centre_at=0.5 * sf.width_mm)
    zs = _tile_edges(sf.depth_mm, tile_z_mm, gap_mm)
    c = chamfer_mm
    if c <= 0 or 2 * c >= min(tile_x_mm, tile_z_mm):
        raise ValueError(f"chamfer {c} must be positive and under half the tile")
    tiles = []
    for board in ("bottom", "top"):
        chan_rows = []
        for ix, (x0, x1) in enumerate(xs):
            xc = 0.5 * (x0 + x1)
            guard_row = a.is_guard(xc, 0.5 * sf.depth_mm, board)
            chan_rows.append(not guard_row)
            for (z0, z1) in zs:
                zc = 0.5 * (z0 + z1)
                if guard_row:
                    tiles.append(Tile.rect(board, x0, x1, z0, z1, a.guard()))
                    continue
                net = a.channel(xc, zc, board)
                pts = [[x0 + c, z0], [x1 - c, z0], [x1, z0 + c], [x1, z1 - c],
                       [x1 - c, z1], [x0 + c, z1], [x0, z1 - c], [x0, z0 + c]]
                tiles.append(Tile(board=board, points_mm=pts, net=net))
        # diamonds at the junctions between two channel rows and two
        # segments. The four chamfer edges around a junction are the
        # lines |x - xj| + |z - zj| = c + g at the corners of the four
        # tiles (g = gap_mm); a diamond |x - xj| + |z - zj| <= d has
        # clearance (c + g - d)/sqrt2 to them, so clearance g needs
        # d = c - g (sqrt2 - 1). Its width (side) is d sqrt2.
        d = c - gap_mm * (np.sqrt(2.0) - 1.0)
        if d <= 0:
            raise ValueError(f"chamfer {c} mm leaves no diamond at a "
                             f"{gap_mm} mm gap (needs c > {gap_mm * (np.sqrt(2.0) - 1.0):.3f})")
        for ix in range(len(xs) - 1):
            if not (chan_rows[ix] and chan_rows[ix + 1]):
                continue
            xj = 0.5 * (xs[ix][1] + xs[ix + 1][0])
            for jz in range(len(zs) - 1):
                zj = 0.5 * (zs[jz][1] + zs[jz + 1][0])
                if dc_per == "column":
                    name, v = f"DC_z{jz + 1}", (dc_volts[jz] if isinstance(dc_volts, (list, tuple)) else dc_volts)
                elif dc_per == "row":
                    name, v = f"DC_x{ix + 1}", (dc_volts[ix] if isinstance(dc_volts, (list, tuple)) else dc_volts)
                else:
                    name, v = "DC_i", dc_volts
                net = a.dc(name, v)
                pts = [[xj - d, zj], [xj, zj + d], [xj + d, zj], [xj, zj - d]]
                tiles.append(Tile(board=board, points_mm=pts, net=net))
    return _finish(a, tiles, family="chamfer_diamond", tile_x=tile_x_mm,
                   tile_z=tile_z_mm, gap=gap_mm,
                   note=f"chamfer {c:g} mm, diamond half-diagonal {d:.3f} mm, DC per {dc_per}")


def _clip_z(poly, z_lo, z_hi):
    """Sutherland-Hodgman clip of a convex polygon [(x, z)] to z in
    [z_lo, z_hi]; None if nothing is left."""
    def clip(pts, keep, inter):
        out = []
        n = len(pts)
        for i in range(n):
            p, q = pts[i], pts[(i + 1) % n]
            kp, kq = keep(p), keep(q)
            if kp:
                out.append(p)
            if kp != kq:
                out.append(inter(p, q))
        return out
    pts = [list(map(float, p)) for p in poly]
    for lo in (True, False):
        bound = z_lo if lo else z_hi
        keep = (lambda p: p[1] >= bound - 1e-12) if lo else (lambda p: p[1] <= bound + 1e-12)

        def inter(p, q, b=bound):
            t = (b - p[1]) / (q[1] - p[1])
            return [p[0] + t * (q[0] - p[0]), b]
        pts = clip(pts, keep, inter)
        if len(pts) < 3:
            return None
    # drop duplicate consecutive points
    out = []
    for p in pts:
        if not out or abs(p[0] - out[-1][0]) > 1e-9 or abs(p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    if len(out) > 1 and abs(out[0][0] - out[-1][0]) < 1e-9 and abs(out[0][1] - out[-1][1]) < 1e-9:
        out.pop()
    return out if len(out) >= 3 else None


# ---------------------------------------------------------------- geometry
def _poly_width(p):
    """Minimum width of a convex polygon: the smallest extent over the
    normals of its edges (rotating calipers)."""
    n = len(p)
    best = float("inf")
    for i in range(n):
        e = p[(i + 1) % n] - p[i]
        L = np.hypot(*e)
        if L < 1e-12:
            continue
        nrm = np.array([-e[1], e[0]]) / L
        proj = p @ nrm
        best = min(best, float(proj.max() - proj.min()))
    return best


def _poly_angles(p):
    n = len(p)
    out = []
    for i in range(n):
        a, b, c = p[i - 1], p[i], p[(i + 1) % n]
        u, v = a - b, c - b
        cosang = np.dot(u, v) / (np.hypot(*u) * np.hypot(*v))
        out.append(float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))))
    return out


def _is_convex(p):
    n = len(p)
    s = 0
    for i in range(n):
        a, b, c = p[i], p[(i + 1) % n], p[(i + 2) % n]
        cr = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cr) < 1e-12:
            continue
        if s == 0:
            s = np.sign(cr)
        elif np.sign(cr) != s:
            return False
    return True


def _seg_dist(p1, p2, q1, q2):
    """Distance between segments p1p2 and q1q2 (2-D)."""
    def pt_seg(p, a, b):
        ab = b - a
        t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-18), 0.0, 1.0)
        return float(np.hypot(*(p - (a + t * ab))))
    # intersection test
    def orient(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    if (orient(p1, p2, q1) * orient(p1, p2, q2) < 0
            and orient(q1, q2, p1) * orient(q1, q2, p2) < 0):
        return 0.0
    return min(pt_seg(p1, q1, q2), pt_seg(p2, q1, q2), pt_seg(q1, p1, p2), pt_seg(q2, p1, p2))


def _poly_dist(p, q):
    best = float("inf")
    n, m = len(p), len(q)
    for i in range(n):
        for j in range(m):
            best = min(best, _seg_dist(p[i], p[(i + 1) % n], q[j], q[(j + 1) % m]))
            if best == 0.0:
                return 0.0
    return best


def check_fab(tiling: Tiling, fab: FabRules, *, h_mm: Optional[float] = None):
    """Refuse, naming the tile, any polygon narrower than min_trace_mm,
    any interior angle under min_angle_deg, any non-convex tile, and any
    pair of tiles on different nets closer than min_gap_mm (same board).
    With h_mm given, also refuse a trace or gap under two grid nodes,
    which the 3-D solve could not resolve. Returns the measured minima."""
    fab.validate()
    tiles = tiling.tiles
    if not tiles:
        raise ValueError("check_fab: no tiles")
    min_trace, min_angle = float("inf"), float("inf")
    polys = [t.pts for t in tiles]
    for i, (t, p) in enumerate(zip(tiles, polys)):
        if len(p) < 3 or not _is_convex(p):
            raise ValueError(f"check_fab: tile {i} ({t.net}, {t.board}) is not a "
                             f"convex polygon ({len(p)} vertices)")
        w = _poly_width(p)
        if w < fab.min_trace_mm - 1e-9:
            raise ValueError(f"check_fab: tile {i} ({t.net}, {t.board}) is "
                             f"{w:.3f} mm wide, under the {fab.min_trace_mm} mm "
                             f"minimum trace")
        ang = min(_poly_angles(p))
        if ang < fab.min_angle_deg - 1e-9:
            raise ValueError(f"check_fab: tile {i} ({t.net}, {t.board}) has a "
                             f"{ang:.1f} degree corner, under {fab.min_angle_deg}")
        min_trace, min_angle = min(min_trace, w), min(min_angle, ang)
    min_gap = float("inf")
    by_board = {}
    for i, t in enumerate(tiles):
        by_board.setdefault(t.board, []).append(i)
    for board, idx in by_board.items():
        bb = np.array([tiles[i].bbox for i in idx])
        for a_, ia in enumerate(idx):
            for b_ in range(a_ + 1, len(idx)):
                ib = idx[b_]
                if tiles[ia].net == tiles[ib].net:
                    continue
                # bbox prefilter
                sep = max(bb[b_, 0] - bb[a_, 1], bb[a_, 0] - bb[b_, 1],
                          bb[b_, 2] - bb[a_, 3], bb[a_, 2] - bb[b_, 3])
                if sep > fab.min_gap_mm and sep >= min_gap:
                    continue
                dmin = _poly_dist(polys[ia], polys[ib])
                if dmin < fab.min_gap_mm - 1e-9:
                    raise ValueError(
                        f"check_fab: tiles {ia} ({tiles[ia].net}) and {ib} "
                        f"({tiles[ib].net}) on the {board} board are {dmin:.3f} "
                        f"mm apart, under the {fab.min_gap_mm} mm minimum gap")
                min_gap = min(min_gap, dmin)
    if h_mm is not None:
        if min_trace < 2 * h_mm - 1e-9 or min_gap < 2 * h_mm - 1e-9:
            raise ValueError(
                f"check_fab: trace {min_trace:.3f} / gap {min_gap:.3f} mm "
                f"under two nodes at h = {h_mm} mm; the solve cannot resolve "
                f"it (use h <= {min(min_trace, min_gap) / 2:.3f} mm)")
    return dict(min_trace_mm=min_trace, min_gap_mm=min_gap,
                min_angle_deg=min_angle, n_tiles=len(tiles),
                n_nets=len(tiling.nets), vias=len(tiles) * fab.vias_per_tile)


def tiling_to_simspec(sf, tiling: Tiling, *, h_mm: float, rf_group_name: str,
                      rf_amplitude_v: float, rf_frequency_hz: float,
                      rf_bottom_ratio: float = 1.0, tw_amplitude_v: float = 0.0,
                      tw_frequency_hz: float = 0.0, tw_waveform: str = "square",
                      tw_direction: int = +1, name: Optional[str] = None):
    """The tiled device as a SimSpec for the 3-D shapes route: one
    electrode per net, each tile a polygon extruded along y through its
    board; drive groups RF_A / RF_B (180 degrees apart) and TW1..TWn
    (stepped phases, order set by tw_direction as in
    slim_tw3d_from_slice: phase_deg = (-tw_direction (p-1) 360/n) mod 360).
    rf_bottom_ratio != 1 needs separate bottom-board groups and is refused
    here (next step), so the first tiled device is mirrored."""
    from ion_gym.io.sim_spec import (SimSpec, GeometrySpec, ElectrodeSpec,
                                     ShapeSpec, SourceSpec, CollisionSpec,
                                     IntegrationSpec, RFGroupSpec)
    from ion_gym.io.lattice import cover_extent_mm
    if rf_bottom_ratio != 1.0:
        raise ValueError("tiling_to_simspec: unequal board RF amplitudes are "
                         "not emitted yet (needs per-board drive groups)")
    if tw_direction not in (+1, -1):
        raise ValueError(f"tw_direction must be +1 or -1, got {tw_direction!r}")
    W = cover_extent_mm(sf.width_mm, h_mm)
    D = cover_extent_mm(sf.depth_mm, h_mm)
    raw = sf.gap_mm + 2 * sf.board_t_mm + 2 * sf.clearance_mm
    H = cover_extent_mm(raw, h_mm)
    y_mid = 0.5 * (H - raw) + sf.clearance_mm + sf.board_t_mm + 0.5 * sf.gap_mm
    faces = dict(bottom=(y_mid - sf.gap_mm / 2 - sf.board_t_mm,
                         y_mid - sf.gap_mm / 2),
                 top=(y_mid + sf.gap_mm / 2, y_mid + sf.gap_mm / 2 + sf.board_t_mm))
    els = []
    for net, info in tiling.nets.items():
        shapes = []
        for t in tiling.tiles:
            if t.net != net:
                continue
            lo, hi = faces[t.board]
            shapes.append(ShapeSpec.from_dict(dict(
                type="polygon",
                points_mm=[[float(z), float(x)] for x, z in t.points_mm],
                extrude=dict(axis="y", lo_mm=lo, hi_mm=hi))))
        els.append(ElectrodeSpec(name=net, dc=float(info["dc"]),
                                 rf_groups=list(info["rf_groups"]),
                                 color=list(info["color"]), shapes=shapes))
    groups = [RFGroupSpec.from_dict(dict(name=rf_group_name + "_A",
                                         frequency_hz=rf_frequency_hz,
                                         amplitude_v=rf_amplitude_v, phase_deg=0.0)),
              RFGroupSpec.from_dict(dict(name=rf_group_name + "_B",
                                         frequency_hz=rf_frequency_hz,
                                         amplitude_v=rf_amplitude_v, phase_deg=180.0))]
    for p in range(1, tiling.n_tw + 1):
        groups.append(RFGroupSpec.from_dict(dict(
            name=f"TW{p}", frequency_hz=tw_frequency_hz,
            amplitude_v=tw_amplitude_v,
            phase_deg=float((-tw_direction * (p - 1) * 360.0 / tiling.n_tw) % 360.0),
            waveform=tw_waveform, pe_mode="instant")))
    geom = GeometrySpec(width_mm=W, height_mm=H, depth_mm=D, mm_per_gu=h_mm,
                        electrodes=els, rf_groups=groups)
    spec = SimSpec(name=name or f"tiled {tiling.family}: {sf.name}", geometry=geom,
                   source=SourceSpec.from_dict(dict(sf.source or {})),
                   collisions=CollisionSpec.from_dict(dict(sf.collisions or {})),
                   integration=IntegrationSpec.from_dict(dict(sf.integration or {})))
    spec.validate()
    return spec


def tiling_rects_for_figure(tiling: Tiling, *, board: str, label_fn, color_fn):
    """[(points (z, x), label, color)] for viz_core.tile_map_figure."""
    out = []
    for t in tiling.tiles:
        if t.board != board:
            continue
        out.append(([(float(z), float(x)) for x, z in t.points_mm],
                    label_fn(t), color_fn(t)))
    return out


def tile_map_scene(tiling: Tiling, sf, *, board: str, title: str):
    """The tile map of one board as a viz_core Scene (xz view, one Body
    per net coloured by the net table), stamped SCHEMATIC: it is the
    layout, not a solve."""
    from ion_gym.viz import viz_core as vc
    bodies = []
    for net, info in tiling.nets.items():
        polys = [np.array([[x, 0.0, z] for x, z in t.points_mm])
                 for t in tiling.tiles if t.net == net and t.board == board]
        if polys:
            bodies.append(vc.Body(name=net, polys=polys, volt=float(info["dc"]),
                                  group=",".join(info["rf_groups"]) or None))
    return vc.scene_from_bodies(
        f"{title}: {board} board", bodies,
        bounds=(0.0, sf.width_mm, -0.5, 0.5, 0.0, sf.depth_mm),
        notes=[f"{tiling.family}: {len(tiling.tiles) // 2} tiles per board, "
               f"{len(tiling.nets)} nets, {tiling.n_tw} TW phases; {tiling.note}"])
