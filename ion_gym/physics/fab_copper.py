"""Board copper as geometry: lines and arcs, flattened only for output.

The field-to-electrode route (slab_field, mosaic_raster) decides copper on
a pixel grid. Pixel outlines are staircases, which a solver tolerates and
a board house does not. This module draws the same copper as exact
shapes built from the layout's own geometry:

  * a centre path of lines and arcs (slab_field.path_segments) and its
    offsets at a signed distance n (a line offsets to a parallel line, an
    arc to a concentric arc);
  * fronts normal to the path at arc length s (radial in an arc);
  * a band pad, the region s0 <= s <= s1, n0 <= n <= n1, with each end
    moved back by an inset along the path's tangent at that end, so two
    pads that share a front are separated by a strip of constant width
    (twice the inset) rather than by a wedge.

Every edge of a pad or rail is one of these lines and arcs, so a gap
drawn at 0.2 mm is 0.2 mm everywhere. A contour is flattened to a polygon
only on the way out (the solver raster, a deck, a KiCad zone), with a
stated largest deviation (chord_mm): no point of the polygon is farther
than chord_mm from the exact outline, and each arc is flattened on its
copper side, so the polygon lies within the exact copper and a flattened
gap is never narrower than the drawn one.

The solver raster is drawn from the same flattened polygons with
raster2d's closed-solid, reflection-exact rule, so fabricated copper and
simulated copper come from one list of shapes. The fab checks (clearance
between nets, the largest circle each piece holds, the largest bare
circle in a region, mirror symmetry) are measured on the flattened
polygons that are exported.
"""
import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

TOL_MM = 1e-9           # two points closer than this are the same point
BISECT_TOL_MM = 1e-12   # arc length tolerance when a pad end is solved on its side
CHORD_MM = 1e-3         # largest sagitta when an arc is flattened (1 um; KiCad's unit is 1 nm)


# ------------------------------------------------------------------ segments
@dataclass(frozen=True)
class Line:
    """Straight edge from p0 to p1 (x, z in mm)."""
    p0: Tuple[float, float]
    p1: Tuple[float, float]

    @property
    def start(self):
        return np.asarray(self.p0, float)

    @property
    def end(self):
        return np.asarray(self.p1, float)

    @property
    def length(self):
        return float(np.hypot(*(self.end - self.start)))

    def flatten(self, chord_mm, outside=False):
        """Vertices from the start up to (not including) the end (a line is
        exact; outside is accepted for a uniform call)."""
        return self.start[None, :]

    def reversed(self):
        return Line(self.p1, self.p0)

    def mirrored_x(self):
        return Line((-self.p0[0], self.p0[1]), (-self.p1[0], self.p1[1]))


@dataclass(frozen=True)
class Arc:
    """Circular edge about centre, radius r, from angle a0 to a1 (radians,
    measured from +x toward +z; a1 > a0 runs counter-clockwise)."""
    centre: Tuple[float, float]
    r: float
    a0: float
    a1: float

    def __post_init__(self):
        if not self.r > 0:
            raise ValueError(f"arc radius must be > 0, got {self.r!r}")
        if not 0 < abs(self.a1 - self.a0) < 2 * math.pi:
            raise ValueError(f"arc sweep must be between 0 and 2 pi, got {self.a1 - self.a0!r}")

    def _pt(self, a):
        return np.array([self.centre[0] + self.r * math.cos(a),
                         self.centre[1] + self.r * math.sin(a)])

    @property
    def start(self):
        return self._pt(self.a0)

    @property
    def end(self):
        return self._pt(self.a1)

    @property
    def length(self):
        return self.r * abs(self.a1 - self.a0)

    def n_chords(self, chord_mm):
        """Fewest equal chords whose sagitta is at most chord_mm."""
        if not chord_mm > 0:
            raise ValueError(f"chord_mm must be > 0, got {chord_mm!r}")
        if chord_mm >= self.r:
            step = math.pi / 2          # a sagitta as large as r allows quarter-circle chords
        else:
            step = 2.0 * math.acos(1.0 - chord_mm / self.r)
        return max(1, int(math.ceil(abs(self.a1 - self.a0) / step - 1e-12)))

    def flatten(self, chord_mm, outside=False):
        """Vertices from the start up to (not including) the end, equal
        angular steps, every point of the polyline within chord_mm of the
        arc. outside False: chords (vertices on the arc, the polyline inside
        the circle). outside True: tangent lines (the start point, then the
        crossings of the tangents at equal steps, at radius r / cos(step /
        2), so the polyline never enters the circle; it still starts and
        ends on the arc). A contour uses the side that keeps the polygon
        within its copper, so a flattened gap is never narrower than the
        exact one. Equal steps keep the vertices of a mirrored arc the
        mirror images of each other."""
        if not outside:
            m = self.n_chords(chord_mm)
            a = self.a0 + (self.a1 - self.a0) * np.arange(m) / m
            return np.stack([self.centre[0] + self.r * np.cos(a),
                             self.centre[1] + self.r * np.sin(a)], axis=1)
        if not chord_mm > 0:
            raise ValueError(f"chord_mm must be > 0, got {chord_mm!r}")
        step = min(2.0 * math.acos(self.r / (self.r + chord_mm)), math.pi / 2)
        sweep = self.a1 - self.a0
        m = max(1, int(math.ceil(abs(sweep) / step - 1e-12)))
        th = sweep / m
        rr = self.r / math.cos(0.5 * th)
        a = self.a0 + th * (np.arange(m) + 0.5)
        mids = np.stack([self.centre[0] + rr * np.cos(a), self.centre[1] + rr * np.sin(a)],
                        axis=1)
        return np.vstack([self.start[None, :], mids])

    def reversed(self):
        return Arc(self.centre, self.r, self.a1, self.a0)

    def mirrored_x(self):
        return Arc((-self.centre[0], self.centre[1]), self.r, math.pi - self.a0, math.pi - self.a1)


def segment_kind(seg):
    """'line' or 'arc'; refuses any other object."""
    if isinstance(seg, Line):
        return "line"
    if isinstance(seg, Arc):
        return "arc"
    raise TypeError(f"not a copper segment: {type(seg).__name__}")


@dataclass(frozen=True)
class Contour:
    """A closed outline: segments in order, each starting where the
    previous one ends, the last ending where the first starts."""
    segs: tuple

    def __post_init__(self):
        if not self.segs:
            raise ValueError("a contour needs at least one segment")
        for s in self.segs:
            segment_kind(s)
        for k, s in enumerate(self.segs):
            nxt = self.segs[(k + 1) % len(self.segs)]
            gap = float(np.hypot(*(s.end - nxt.start)))
            if gap > TOL_MM:
                raise ValueError(f"contour is not closed: segment {k} ends at "
                                 f"{s.end.round(9).tolist()}, segment {(k + 1) % len(self.segs)} "
                                 f"starts at {nxt.start.round(9).tolist()} ({gap:.3g} mm apart)")

    def flatten(self, chord_mm=CHORD_MM, copper_left=False):
        """(m, 2) polygon vertices within chord_mm of the exact outline,
        consecutive duplicates removed. copper_left False: every vertex on
        the outline (chords). copper_left True, for an outline with its
        copper on the left of travel (counter-clockwise): each arc is
        flattened on its copper side (chords where the copper lies inside
        the circle, tangent lines where it lies outside), so the polygon
        lies within the exact copper and no flattened gap is narrower than
        the drawn one."""
        pts = np.concatenate([s.flatten(chord_mm, outside=(copper_left and isinstance(s, Arc)
                                                            and s.a1 < s.a0))
                              for s in self.segs])
        keep = np.ones(len(pts), bool)
        d = np.hypot(*(pts - np.roll(pts, 1, axis=0)).T)
        keep &= d > TOL_MM
        if keep.sum() < 3:
            raise ValueError(f"contour flattens to {int(keep.sum())} distinct vertices")
        return pts[keep]

    def signed_area(self, chord_mm=CHORD_MM):
        p = self.flatten(chord_mm)
        return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

    def reversed(self):
        return Contour(tuple(s.reversed() for s in reversed(self.segs)))

    def ccw(self):
        """The same outline traversed counter-clockwise."""
        return self if self.signed_area() > 0 else self.reversed()

    def mirrored_x(self):
        """The reflection x -> -x, traversed counter-clockwise."""
        return Contour(tuple(s.mirrored_x() for s in self.segs)).ccw()

    def counts(self):
        k = [segment_kind(s) for s in self.segs]
        return {"line": k.count("line"), "arc": k.count("arc")}


@dataclass
class CopperShape:
    """One piece of copper: its net, the boards it is drawn on, its outline
    and what it is (kind: 'pad', 'rail', 'guard', ...; info: free notes
    such as the band and the s range a pad was cut from)."""
    net: str
    boards: tuple
    contour: Contour
    kind: str
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------- centre path
def _seg_at(segs, s):
    total = segs[-1]["s0"] + segs[-1]["length"]
    if s < -TOL_MM or s > total + TOL_MM:
        raise ValueError(f"arc length {s} mm lies outside the path (0 to {total} mm)")
    for k, g in enumerate(segs):
        if s <= g["s0"] + g["length"] + TOL_MM or k == len(segs) - 1:
            return g, min(max(s - g["s0"], 0.0), g["length"])
    raise ValueError(f"arc length {s} mm matched no piece")     # unreachable by the bound above


def path_point(segs, s, n=0.0):
    """(point, tangent, left normal) at arc length s and signed distance n
    (positive on the left of travel, slab_field's n_mm) from a path given
    by slab_field.path_segments."""
    g, t = _seg_at(segs, s)
    if g["kind"] == "line":
        e = (g["b"] - g["a"]) / g["length"]
        tau = e
        p = g["a"] + t * e
    elif g["kind"] == "arc":
        ang = g["a0"] + g["dir"] * t / g["r"]
        tau = np.array([-g["dir"] * math.sin(ang), g["dir"] * math.cos(ang)])
        p = g["c"] + g["r"] * np.array([math.cos(ang), math.sin(ang)])
    else:
        raise ValueError(f"path piece kind {g['kind']!r} is not 'line' or 'arc'")
    nu = np.array([-tau[1], tau[0]])
    return p + n * nu, tau, nu


def path_offset(segs, n, s0, s1):
    """The offset of the path at signed distance n between arc lengths s0
    < s1, as exact segments: a line piece gives a parallel line, an arc
    piece a concentric arc of radius r - dir n. Refuses an offset that
    reaches an arc's centre."""
    if not s1 > s0:
        raise ValueError(f"path_offset needs s1 > s0, got {s0}, {s1}")
    out = []
    for g in segs:
        t0 = max(s0 - g["s0"], 0.0)
        t1 = min(s1 - g["s0"], g["length"])
        if t1 - t0 <= BISECT_TOL_MM:
            continue                        # this piece lies outside [s0, s1]: nothing to draw
        if g["kind"] == "line":
            a, _, _ = path_point(segs, g["s0"] + t0, n)
            b, _, _ = path_point(segs, g["s0"] + t1, n)
            out.append(Line(tuple(a), tuple(b)))
        elif g["kind"] == "arc":
            r = g["r"] - g["dir"] * n
            if not r > TOL_MM:
                raise ValueError(f"offset n = {n} mm reaches the center of an arc of radius "
                                 f"{g['r']} mm (offset radius {r} mm)")
            out.append(Arc(tuple(g["c"]), r, g["a0"] + g["dir"] * t0 / g["r"],
                           g["a0"] + g["dir"] * t1 / g["r"]))
        else:
            raise ValueError(f"path piece kind {g['kind']!r} is not 'line' or 'arc'")
    if not out:
        raise ValueError(f"path_offset: no piece of the path lies between s {s0} and {s1} mm")
    # join the pieces exactly: an offset of tangent-continuous pieces is continuous
    for k in range(1, len(out)):
        gap = float(np.hypot(*(out[k - 1].end - out[k].start)))
        if gap > 1e-7:
            raise ValueError(f"offset at n = {n} mm breaks between pieces {k - 1} and {k} "
                             f"({gap:.3g} mm): the path is not tangent-continuous there")
    return out


def offset_meets_line(segs, n, p, d, s_lo, s_hi):
    """Arc length s in [s_lo, s_hi] where the offset of the path at n
    crosses the line through p along direction d (bisection to
    BISECT_TOL_MM). Refuses when the offset does not cross the line once
    in that range (no sign change of the signed distance)."""
    p, d = np.asarray(p, float), np.asarray(d, float)
    d = d / np.hypot(*d)

    def g(s):
        q, _, _ = path_point(segs, s, n)
        w = q - p
        return d[0] * w[1] - d[1] * w[0]
    a, b = float(s_lo), float(s_hi)
    ga, gb = g(a), g(b)
    if abs(ga) <= TOL_MM:
        return a
    if abs(gb) <= TOL_MM:
        return b
    if np.sign(ga) == np.sign(gb):
        raise ValueError(f"offset n = {n} mm does not cross the line through "
                         f"{p.round(6).tolist()} along {d.round(6).tolist()} between s {a:.6f} and "
                         f"{b:.6f} mm (signed distances {ga:.3g}, {gb:.3g} mm)")
    for _ in range(200):
        m = 0.5 * (a + b)
        gm = g(m)
        if np.sign(gm) == np.sign(ga):
            a, ga = m, gm
        else:
            b = m
        if b - a <= BISECT_TOL_MM:
            return 0.5 * (a + b)
    raise ValueError(f"offset_meets_line did not converge to {BISECT_TOL_MM} mm in 200 halvings "
                     f"(interval {b - a:.3g} mm)")


def band_contour(segs, s0, s1, n0, n1, inset0, inset1):
    """The region s0 <= s <= s1, n0 <= n <= n1 about the path, with its
    start end moved forward by inset0 and its far end back by inset1, each
    along the path's tangent at that end, so the end edges are parallel to
    the fronts at s0 and s1 (radial lines in an arc) and two pads sharing
    a front are separated by a strip of width inset0 + inset1.
    Counter-clockwise: along n0 forward, the far end, along n1 back, the
    start end."""
    if not (s1 > s0 and n1 > n0 and inset0 >= 0 and inset1 >= 0):
        raise ValueError(f"band_contour needs s1 > s0, n1 > n0 and insets >= 0, got s "
                         f"{s0}..{s1}, n {n0}..{n1}, insets {inset0}, {inset1}")
    p0, t0, nu0 = path_point(segs, s0)
    p1, t1, nu1 = path_point(segs, s1)

    def ends(n):
        a = s0 if inset0 == 0 else offset_meets_line(segs, n, p0 + inset0 * t0, nu0, s0, s1)
        b = s1 if inset1 == 0 else offset_meets_line(segs, n, p1 - inset1 * t1, nu1, s0, s1)
        if not b - a > BISECT_TOL_MM:
            raise ValueError(f"band s {s0:.4f}..{s1:.4f} mm, insets {inset0}, {inset1} mm: "
                             f"nothing left at n = {n} mm (ends at s {a:.4f}, {b:.4f})")
        return a, b
    a0, b0 = ends(n0)
    a1, b1 = ends(n1)
    side0 = path_offset(segs, n0, a0, b0)
    side1 = [s.reversed() for s in reversed(path_offset(segs, n1, a1, b1))]
    q_b0 = side0[-1].end
    q_b1 = side1[0].start
    q_a1 = side1[-1].end
    q_a0 = side0[0].start
    segs_out = side0 + [Line(tuple(q_b0), tuple(q_b1))] + side1 + [Line(tuple(q_a1), tuple(q_a0))]
    return Contour(tuple(segs_out))


# ------------------------------------------------------------------ output
def flatten_shapes(shapes, chord_mm=CHORD_MM):
    """[(shape, (m, 2) polygon)], every polygon counter-clockwise and
    flattened on its copper side (Contour.flatten copper_left), so it lies
    within the exact copper and within chord_mm of its outline."""
    out = []
    for sh in shapes:
        p = sh.contour.ccw().flatten(chord_mm, copper_left=True)
        out.append((sh, p))
    return out


def rasterize(shapes, x_axis, z_axis, names, board, chord_mm=CHORD_MM):
    """(nx, nz) net ids (names index + 1, 0 bare) of one board: every grid
    point inside or on a flattened outline takes that shape's net
    (raster2d's closed-solid, reflection-exact rule, the rule the 3-D
    shapes route applies to the same polygons). Refuses a point claimed by
    two different nets and a net of `names` that receives no point."""
    from ion_gym.physics.raster2d import _polygon_mask
    x_axis, z_axis = np.asarray(x_axis, float), np.asarray(z_axis, float)
    ids = np.zeros((len(x_axis), len(z_axis)), int)
    idx = {nm: k + 1 for k, nm in enumerate(names)}
    clash = 0
    for sh, poly in flatten_shapes([s for s in shapes if board in s.boards], chord_mm):
        if sh.net not in idx:
            raise ValueError(f"shape on net {sh.net!r}: not in the net table {list(names)}")
        lo, hi = poly.min(axis=0), poly.max(axis=0)
        ix = np.nonzero((x_axis >= lo[0] - TOL_MM) & (x_axis <= hi[0] + TOL_MM))[0]
        iz = np.nonzero((z_axis >= lo[1] - TOL_MM) & (z_axis <= hi[1] + TOL_MM))[0]
        if not len(ix) or not len(iz):
            continue            # the shape lies between grid points; the empty-net check reports it
        X, Z = np.meshgrid(x_axis[ix], z_axis[iz], indexing="ij")
        m = _polygon_mask(X, Z, {"points_mm": poly.tolist()}).reshape(X.shape)
        sub = ids[np.ix_(ix, iz)]
        bad = m & (sub != 0) & (sub != idx[sh.net])
        clash += int(bad.sum())
        sub[m] = idx[sh.net]
        ids[np.ix_(ix, iz)] = sub
    if clash:
        raise ValueError(f"board {board!r}: {clash} grid point(s) claimed by two different nets; "
                         f"the shapes overlap or touch")
    empty = [nm for nm in names if not (ids == idx[nm]).any()]
    if empty:
        raise ValueError(f"board {board!r}: net(s) {empty} receive no grid point at this pitch")
    return ids


def shapes_to_netraster(shapes, template, *, x_axis, z_axis, chord_mm=CHORD_MM, note=""):
    """A mosaic_raster.NetRaster of the shapes on the grid (x_axis, z_axis)
    (pixel centres, as mosaic_raster.face_maps reads them), with the net
    table (names, nets, n_tw) of `template`. Nothing passes through the
    pixel fab rules: the gaps are drawn, not cut."""
    from ion_gym.physics.mosaic_raster import NetRaster
    x_axis, z_axis = np.asarray(x_axis, float), np.asarray(z_axis, float)
    px = float(x_axis[1] - x_axis[0])
    if abs((z_axis[1] - z_axis[0]) - px) > TOL_MM:
        raise ValueError(f"x and z pitches differ: {px}, {z_axis[1] - z_axis[0]}")
    names = list(template.names)
    unknown = sorted({s.net for s in shapes} - set(names))
    if unknown:
        raise ValueError(f"shapes on nets {unknown} that the template net table lacks")
    ids = {b: rasterize(shapes, x_axis, z_axis, names, b, chord_mm) for b in ("bottom", "top")}
    return NetRaster(px_mm=px, width_mm=len(x_axis) * px, depth_mm=len(z_axis) * px, ids=ids,
                     names=names, nets={k: dict(v) for k, v in template.nets.items()},
                     n_tw=template.n_tw, note=note or "geometric copper (fab_copper)",
                     report=dict(source="fab_copper", chord_mm=chord_mm))


def shape_polygons(shapes, chord_mm=CHORD_MM):
    """{net: [(board, outer polygon, [])]} in the form
    mosaic_raster.polygons_to_simspec writes (no holes: every shape is a
    simple outline)."""
    out = {}
    for sh, poly in flatten_shapes(shapes, chord_mm):
        for b in sh.boards:
            out.setdefault(sh.net, []).append((b, [tuple(v) for v in poly.tolist()], []))
    return out


# --------------------------------------------------------------- fab checks
def _edges(poly):
    return poly, np.roll(poly, -1, axis=0)


def _point_seg_dist(P, A, B):
    """Distance from each point of P (k, 2) to each segment A-B (m, 2): (k, m)."""
    AB = B - A
    L2 = np.maximum(np.sum(AB ** 2, axis=1), 1e-300)
    w = P[:, None, :] - A[None, :, :]
    t = np.clip(np.sum(w * AB[None], axis=2) / L2[None], 0.0, 1.0)
    d = w - t[..., None] * AB[None]
    return np.hypot(d[..., 0], d[..., 1])


def _inside(P, poly):
    """Even-odd inside test of points P against one polygon (strict)."""
    x0, z0 = poly[:, 0], poly[:, 1]
    x1, z1 = np.roll(x0, -1), np.roll(z0, -1)
    ins = np.zeros(len(P), bool)
    for j in range(len(poly)):
        if z0[j] == z1[j]:
            continue                   # a horizontal edge never straddles a ray along +x
        st = (z0[j] > P[:, 1]) != (z1[j] > P[:, 1])
        xi = x0[j] + (P[:, 1] - z0[j]) * (x1[j] - x0[j]) / (z1[j] - z0[j])
        ins ^= st & (P[:, 0] < xi)
    return ins


def _orient(o, a, b):
    """Sign-carrying cross product (a - o) x (b - o), broadcast."""
    return ((a[..., 0] - o[..., 0]) * (b[..., 1] - o[..., 1])
            - (a[..., 1] - o[..., 1]) * (b[..., 0] - o[..., 0]))


def _in_box(p, a, b):
    """p lies in the axis-aligned box of segment a-b (closed), broadcast."""
    return ((np.minimum(a[..., 0], b[..., 0]) <= p[..., 0])
            & (p[..., 0] <= np.maximum(a[..., 0], b[..., 0]))
            & (np.minimum(a[..., 1], b[..., 1]) <= p[..., 1])
            & (p[..., 1] <= np.maximum(a[..., 1], b[..., 1])))


def _edges_meet(pi, pj):
    """(k, l) of the first edge k of polygon pi and edge l of polygon pj
    that share a point (a crossing, or a touch), or None. Two outlines
    that cross need not put a vertex inside each other (a "+" of two
    bars), so the vertex test alone misses them."""
    Ai, Bi = _edges(pi)
    Aj, Bj = _edges(pj)
    P1, P2 = Ai[:, None, :], Bi[:, None, :]
    Q1, Q2 = Aj[None, :, :], Bj[None, :, :]
    d1, d2 = _orient(Q1, Q2, P1), _orient(Q1, Q2, P2)
    d3, d4 = _orient(P1, P2, Q1), _orient(P1, P2, Q2)
    meet = ((((d1 > 0) & (d2 < 0)) | ((d1 < 0) & (d2 > 0)))
            & (((d3 > 0) & (d4 < 0)) | ((d3 < 0) & (d4 > 0))))
    meet |= (d1 == 0) & _in_box(P1, Q1, Q2)
    meet |= (d2 == 0) & _in_box(P2, Q1, Q2)
    meet |= (d3 == 0) & _in_box(Q1, P1, P2)
    meet |= (d4 == 0) & _in_box(Q2, P1, P2)
    if not meet.any():
        return None
    k, l = np.argwhere(meet)[0]
    return int(k), int(l)


def clearance(shapes, board, chord_mm=CHORD_MM, near_mm=1.0):
    """Smallest distance between copper of different nets on one board,
    measured between the flattened outlines (exact for polygons that do
    not overlap: the closest pair of two disjoint polygons includes a
    vertex). Refuses overlapping copper: a vertex of one net inside
    another, or an edge of one crossing or touching an edge of another.
    Pairs whose boxes are farther apart than near_mm are skipped
    (they cannot set the minimum when it is below near_mm, which the
    report states). Returns dict(min_mm, where, nets, pairs)."""
    on_board = [(n, s) for n, s in enumerate(shapes) if board in s.boards]
    fl = flatten_shapes([s for _, s in on_board], chord_mm)
    boxes = np.array([np.r_[p.min(axis=0), p.max(axis=0)] for _, p in fl])
    best = (np.inf, None, None)
    pairs = 0

    def _name(k):
        n, s = on_board[k]
        return f"{s.kind} {n} (net {s.net!r})"
    for i in range(len(fl)):
        for j in range(i + 1, len(fl)):
            si, pi = fl[i]
            sj, pj = fl[j]
            if si.net == sj.net:
                continue
            bi, bj = boxes[i], boxes[j]
            if (bi[0] - bj[2] > near_mm or bj[0] - bi[2] > near_mm
                    or bi[1] - bj[3] > near_mm or bj[1] - bi[3] > near_mm):
                continue
            pairs += 1
            if _inside(pi, pj).any() or _inside(pj, pi).any():
                raise ValueError(f"board {board!r}: copper of {_name(i)} and {_name(j)} "
                                 f"overlaps")
            hit = _edges_meet(pi, pj)
            if hit is not None:
                k, l = hit
                raise ValueError(
                    f"board {board!r}: copper of {_name(i)} and {_name(j)} crosses: "
                    f"edge {pi[k].round(6).tolist()} -> "
                    f"{pi[(k + 1) % len(pi)].round(6).tolist()} meets edge "
                    f"{pj[l].round(6).tolist()} -> {pj[(l + 1) % len(pj)].round(6).tolist()}")
            Ai, Bi = _edges(pi)
            Aj, Bj = _edges(pj)
            d1 = _point_seg_dist(pi, Aj, Bj)
            d2 = _point_seg_dist(pj, Ai, Bi)
            k1, k2 = np.unravel_index(np.argmin(d1), d1.shape), np.unravel_index(np.argmin(d2),
                                                                                 d2.shape)
            for d, pt in ((d1[k1], pi[k1[0]]), (d2[k2], pj[k2[0]])):
                if d < best[0]:
                    best = (float(d), pt.tolist(), (si.net, sj.net))
    return dict(min_mm=best[0], where=best[1], nets=best[2], pairs=pairs, near_mm=near_mm,
                chord_mm=chord_mm)


def largest_circle(contour, chord_mm=CHORD_MM, step_mm=0.01, refine=4):
    """Diameter (mm) of the largest circle inside an outline, as a lower
    bound: the largest exact distance from a grid point inside the
    flattened outline to its edges, on a step_mm grid, then on a grid
    step_mm / refine around the best point. The true value exceeds it by
    at most step_mm / refine (times sqrt(2) / 2)."""
    poly = contour.ccw().flatten(chord_mm, copper_left=True)
    A, B = _edges(poly)
    lo, hi = poly.min(axis=0), poly.max(axis=0)

    def best_on(xs, zs):
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        P = np.stack([X.ravel(), Z.ravel()], axis=1)
        P = P[_inside(P, poly)]
        if not len(P):
            return 0.0, None
        dmin = np.full(len(P), np.inf)
        for k in range(0, len(A), 256):
            dmin = np.minimum(dmin, _point_seg_dist(P, A[k:k + 256], B[k:k + 256]).min(axis=1))
        i = int(np.argmax(dmin))
        return float(dmin[i]), P[i]
    r, c = best_on(np.arange(lo[0], hi[0] + step_mm, step_mm), np.arange(lo[1], hi[1] + step_mm,
                                                                           step_mm))
    if c is None:
        raise ValueError(f"no grid point at {step_mm} mm falls inside the outline (box "
                         f"{lo.round(4).tolist()} to {hi.round(4).tolist()})")
    f = step_mm / refine
    r2, c2 = best_on(c[0] + f * np.arange(-refine, refine + 1), c[1] + f * np.arange(-refine,
                                                                                     refine + 1))
    return 2.0 * max(r, r2)


def pad_centre(poly, *, step_mm=0.01, refine=5, levels=4):
    """A central point of one polygon (k, 2) for a via or an anchor: the
    point farthest from the outline (the centre of the largest circle
    inside), and where that farthest set is a ridge (an elongated pad or a
    rail), the ridge point nearest the ridge's mean, so a pad gets its via
    at mid-length rather than wherever a grid search first lands. Searched
    on a grid anchored at the origin (step_mm, then levels finer grids each
    refine times finer around the result, so the last step is step_mm /
    refine ** levels), so the sites of mirror-image polygons are mirror
    images. Returns (point (2,), distance to the outline mm)."""
    poly = np.asarray(poly, float)
    if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
        raise ValueError(f"pad_centre needs a (k >= 3, 2) polygon, got shape {poly.shape}")
    A, B = _edges(poly)

    def ridge(xs, zs, tol, near):
        X, Z = np.meshgrid(xs, zs, indexing="ij")
        P = np.stack([X.ravel(), Z.ravel()], axis=1)
        P = P[_inside(P, poly)]
        if not len(P):
            return None
        d = np.full(len(P), np.inf)
        for k in range(0, len(A), 256):
            d = np.minimum(d, _point_seg_dist(P, A[k:k + 256], B[k:k + 256]).min(axis=1))
        top = d >= d.max() - tol
        R = P[top]
        target = R.mean(axis=0) if near is None else near
        i = int(np.argmin(np.hypot(*(R - target).T)))
        return R[i], float(d[top][i]), R.mean(axis=0)
    lo, hi = poly.min(axis=0), poly.max(axis=0)
    grid = [np.arange(np.floor(lo[k] / step_mm), np.ceil(hi[k] / step_mm) + 1) * step_mm
            for k in (0, 1)]
    r = ridge(grid[0], grid[1], step_mm, None)
    if r is None:
        raise ValueError(f"no {step_mm} mm grid point falls inside the polygon (box "
                         f"{lo.round(4).tolist()} to {hi.round(4).tolist()})")
    c, d, mean = r
    f = step_mm
    for _ in range(int(levels)):
        f /= refine
        fine = [np.round(c[k] / f) * f + f * np.arange(-refine, refine + 1) for k in (0, 1)]
        r2 = ridge(fine[0], fine[1], f, mean)
        if r2 is None:
            raise ValueError(f"pad_centre: the {f:g} mm refinement grid lost the polygon interior")
        c, d = r2[0], r2[1]
    return c, d


def largest_bare_circle(shapes, board, region, *, step_mm=0.02, chord_mm=CHORD_MM):
    """Diameter (mm) of the largest empty circle centred in `region` (a
    Contour, e.g. the board outline less its keep-outs) on one board,
    measured on a step_mm grid by the distance transform to the nearest
    copper grid point: dict(diam_mm, where, step_mm). Its error is about
    one step."""
    from scipy import ndimage
    from ion_gym.physics.raster2d import _polygon_mask
    rp = region.ccw().flatten(chord_mm)
    lo, hi = rp.min(axis=0), rp.max(axis=0)
    xs = np.arange(lo[0], hi[0] + 0.5 * step_mm, step_mm)
    zs = np.arange(lo[1], hi[1] + 0.5 * step_mm, step_mm)
    names = sorted({s.net for s in shapes if board in s.boards})
    cu = rasterize(shapes, xs, zs, names, board, chord_mm) > 0
    X, Z = np.meshgrid(xs, zs, indexing="ij")
    inreg = _polygon_mask(X, Z, {"points_mm": rp.tolist()}).reshape(X.shape)
    dist = ndimage.distance_transform_edt(~cu, sampling=step_mm)
    dist = np.where(inreg & ~cu, dist, 0.0)
    k = np.unravel_index(int(np.argmax(dist)), dist.shape)
    return dict(diam_mm=2.0 * float(dist[k]), where=(float(xs[k[0]]), float(zs[k[1]])),
                step_mm=step_mm)


def mirror_check(shapes, net_map, chord_mm=CHORD_MM, tol_mm=1e-7):
    """Whether the copper is its own mirror image under x -> -x with nets
    renamed by net_map (net -> the net its mirror carries): every shape's
    reflection must coincide, vertex for vertex within tol_mm, with a
    shape of the mapped net on the same boards. Returns the list of
    shapes (net, info) with no partner (empty when symmetric)."""
    def key(poly):
        q = np.round(poly / tol_mm).astype(np.int64)
        return tuple(sorted(map(tuple, q.tolist())))
    have = {}
    for sh, p in flatten_shapes(shapes, chord_mm):
        have.setdefault((sh.net, sh.boards, key(p)), 0)
        have[(sh.net, sh.boards, key(p))] += 1
    missing = []
    for sh in shapes:
        if sh.net not in net_map:
            raise ValueError(f"net {sh.net!r} has no entry in the mirror net map")
        p = sh.contour.mirrored_x().flatten(chord_mm, copper_left=True)
        if (net_map[sh.net], sh.boards, key(p)) not in have:
            missing.append((sh.net, dict(sh.info)))
    return missing
