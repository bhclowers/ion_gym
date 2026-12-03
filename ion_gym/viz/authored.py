"""The authored layer: a deck's declared shapes as outlines and its STL
meshes where the solver put them, drawn over the solved metal as a
SCHEMATIC overlay.

Two parts, one implementation each:

  * the shape-outline rules (shape_outline, electrode_primitives): how a
    declared shape is outlined (a rect rotated about its center, an
    ellipse sampled at ELLIPSE_SEGMENTS, a polygon's points) and how a
    cutout child becomes a hole, a boolean difference or a reported ghost.
    The viewport uses these; there is no second copy.
  * authored_overlay(spec, grid, views): per view, the outlines in the
    frame the view's label cells use (view_scene.LabelGrid), as runs. STL
    meshes are placed by the STL builders' own transform
    (build_stl.stl_slab_meshes, build_stl3d.stl_grid_meshes: the meshes in
    grid units exactly as the voxelizer reads them, node i at grid unit
    i), so a face draws where the solver put its metal.

CONVENTIONS (measured against the rasterizer):
  * rect rotation_deg rotates the rectangle counterclockwise (+) about the
    SHAPE CENTER: on raster2d._rect_mask a +30 deg rect's occupied cells
    have their principal axis at +29.96 deg, and the +30-rotated corner is
    inside while the -30 one is not.
  * A cutout child becomes a HOLE of a positive shape only when its
    footprint bbox lies inside that shape's bbox and (when extruded) its
    range lies inside the shape's. A child that crosses its host's
    boundary is a boolean difference (manifold3d); anything that cannot be
    assigned ships as a `ghost` with the reason, repeated in `reported`
    (a skipped item is a reported item).
  * An extruded shape's outline is in the extrude axis's cyclic in-plane
    coordinates (x -> (y, z), y -> (z, x), z -> (x, y)); a 3-D shape with
    no extrude descriptor fills the stored depth along
    build_shapes3d.DEFAULT_EXTRUDE_AXIS.

All lengths are mm.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

# ellipse -> polygon sampling for display; display fidelity only (the
# rasterizer keeps using the implicit equation).
ELLIPSE_SEGMENTS = 64

# STL faces meeting at more than this angle draw a feature edge in the
# 3-D view's authored overlay (flat and gently curved faces draw none).
FEATURE_EDGE_DEG = 30.0

_AXIS = {"x": 0, "y": 1, "z": 2}


# --------------------------------------------------------------------------
# single-shape outlines
# --------------------------------------------------------------------------
def shape_outline(shape: dict) -> List[List[float]]:
    """Closed counterclockwise polygon [[x, y], ...] (first point not
    repeated) for one positive shape dict. Refuses unknown types by name
    (a silent default would render an unknown shape as nothing)."""
    t = shape.get("type")
    if t == "rect":
        x0 = float(shape["x_mm"])
        y0 = float(shape["y_mm"])
        w = float(shape["width_mm"])
        h = float(shape["height_mm"])
        rot = float(shape.get("rotation_deg", 0.0) or 0.0)
        cx, cy = x0 + w / 2.0, y0 + h / 2.0
        ca, sa = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        out = []
        for px, py in ((x0, y0), (x0 + w, y0),
                       (x0 + w, y0 + h), (x0, y0 + h)):
            dx, dy = px - cx, py - cy
            out.append([cx + dx * ca - dy * sa, cy + dx * sa + dy * ca])
        return out
    if t == "ellipse":
        cx = float(shape["cx_mm"])
        cy = float(shape["cy_mm"])
        rx = float(shape["rx_mm"])
        ry = float(shape["ry_mm"])
        return [[cx + rx * math.cos(2 * math.pi * k / ELLIPSE_SEGMENTS),
                 cy + ry * math.sin(2 * math.pi * k / ELLIPSE_SEGMENTS)]
                for k in range(ELLIPSE_SEGMENTS)]
    if t == "polygon":
        pts = shape.get("points_mm") or []
        if len(pts) < 3:
            raise ValueError(
                f"polygon with {len(pts)} points_mm cannot be outlined")
        return [[float(p[0]), float(p[1])] for p in pts]
    raise ValueError(
        f"shape type {t!r} has no outline rule — refusing rather than "
        f"rendering it as nothing")


def _bbox(outline: List[List[float]]) -> Tuple[float, float, float, float]:
    xs = [p[0] for p in outline]
    ys = [p[1] for p in outline]
    return min(xs), min(ys), max(xs), max(ys)


def clip_half(outline: List[List[float]],
              axis_idx: int) -> List[List[float]]:
    """Clip a closed polygon to coord[axis_idx] >= 0 — the stored half
    of a declared mirror plane (signed frame: the plane is at zero).

    This is the display-side twin of the rasterizer's clip to the
    stored domain: a shape may legally straddle the plane in the spec
    (the mirror supplies the other half), but the STORED geometry — and
    therefore the drawn solid, and any hole path a viewer must
    triangulate inside it — is the >= 0 half. Sutherland–Hodgman
    against one line; a polygon already inside comes back with its
    vertex list UNCHANGED (no intersections are inserted), so every
    non-straddling deck draws identically. An empty result (shape
    entirely in the mirrored half) is the caller's to report.
    """
    out: List[List[float]] = []
    n = len(outline)
    for i in range(n):
        a, b = outline[i], outline[(i + 1) % n]
        ain, bin_ = a[axis_idx] >= 0.0, b[axis_idx] >= 0.0
        if ain:
            out.append(a)
        if ain != bin_:
            t = a[axis_idx] / (a[axis_idx] - b[axis_idx])
            pt = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
            out.append(pt)
    return out


def _bbox_inside(inner, outer, tol: float = 1e-9) -> bool:
    return (inner[0] >= outer[0] - tol and inner[1] >= outer[1] - tol
            and inner[2] <= outer[2] + tol and inner[3] <= outer[3] + tol)


def _signed_area(poly: List[List[float]]) -> float:
    """Shoelace signed area: > 0 counterclockwise (an outer contour in the
    boolean backend's convention), < 0 clockwise (a hole)."""
    a = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return 0.5 * a


def _point_in_poly(pt, poly: List[List[float]]) -> bool:
    """Ray-cast point-in-polygon (even-odd). Used only to assign a
    subtraction result's holes to their outer contours; the backend
    emits holes strictly interior to their outers, so edge grazing is
    not a live case there."""
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            xi = x0 + (y - y0) * (x1 - x0) / (y1 - y0)
            if x < xi:
                inside = not inside
    return inside


def _manifold():
    """The 2-D boolean backend — an injectable seam so a gate can
    exercise the backend-absent degrade path. manifold3d is a DECLARED
    dependency (requirements.txt: trimesh's boolean backend, 'needed
    for bored plates'), so it is normally present."""
    import manifold3d
    return manifold3d


def _boolean_subtract(host_outline, host_holes, kid_outline):
    """(host outline + holes) minus kid, via manifold3d.CrossSection.

    For a cutout child that CROSSES its host's boundary (an open-sided
    bore: a truncated plate), the true stored cross-section is a boolean
    difference — a hole cannot cross its outline, so the hole model
    structurally cannot express it. Returns (solids, None) with solids =
    [(outline, holes), ...] (several when the kid SPLITS the host), or
    (None, reason) when the subtraction cannot be performed or would be
    a lie — the caller keeps the reported-ghost behavior, loud, never
    silent:
      * backend not importable (named; it is a declared dependency);
      * the kid touches nothing (a no-op subtraction would silently
        vanish the cutout with zero geometric effect);
      * the kid consumes the whole host (nothing stored to draw);
      * a result hole cannot be assigned to an outer contour.
    EvenOdd fill makes contour orientation irrelevant on input (user
    polygons carry no orientation contract); the OUTPUT convention is
    the backend's: counterclockwise outers, clockwise holes — mapped by
    signed area.
    """
    try:
        _m = _manifold()
    except ImportError as e:
        return None, (f"boundary-crossing cutout needs the manifold3d "
                      f"boolean backend (a declared dependency; "
                      f"requirements.txt) — import failed here "
                      f"({e}); drawn as an unassigned ghost instead")
    cs = _m.CrossSection
    host = cs([host_outline] + list(host_holes), _m.FillRule.EvenOdd)
    diff = host - cs([kid_outline], _m.FillRule.EvenOdd)
    if abs(diff.area() - host.area()) < 1e-12:
        return None, ("cutout child overlaps its host's bounding box "
                      "but subtracts no area — drawn as an unassigned "
                      "ghost rather than silently vanishing")
    outers: List[tuple] = []
    holes: List[List[List[float]]] = []
    for p in diff.to_polygons():
        pts = [[float(q[0]), float(q[1])] for q in p]
        if _signed_area(pts) > 0:
            outers.append((pts, []))
        else:
            holes.append(pts)
    if not outers:
        return None, ("cutout child consumes the entire shape — "
                      "nothing stored to draw; reported, not dropped")
    for h in holes:
        for o_pts, o_holes in outers:
            if _point_in_poly(h[0], o_pts):
                o_holes.append(h)
                break
        else:
            # every else produces an outcome: an unassignable hole
            # means the mapping back to outline+holes would be wrong —
            # refuse the whole subtraction to the reported-ghost path.
            return None, ("boolean subtraction produced a hole contour "
                          "not containable in any outer contour — "
                          "unmappable to the outline+holes model; drawn "
                          "as an unassigned ghost")
    return outers, None


def _extrude_of(shape: dict) -> Optional[dict]:
    """A shape's extrusion as {axis, lo_mm, hi_mm}, or None. Any single
    axis: outlines are stored in the extrude axis's cyclic in-plane
    coordinates (the ShapeSpec convention)."""
    ex = shape.get("extrude")
    if ex is None:
        return None
    if not isinstance(ex, dict):
        raise ValueError(f"extrude must be a dict, got "
                         f"{type(ex).__name__}")
    ax = ex.get("axis")
    if ax not in ("x", "y", "z"):
        raise ValueError(
            f"extrude axis {ax!r} is not one of 'x'|'y'|'z' — the "
            f"shape cannot be outlined")
    return {"axis": ax, "lo_mm": float(ex["lo_mm"]),
            "hi_mm": float(ex["hi_mm"])}


# --------------------------------------------------------------------------
# electrode -> solids + ghosts + reports
# --------------------------------------------------------------------------
def electrode_primitives(shapes: List[dict],
                         inplane_clip: Tuple[int, ...] = ()) -> dict:
    """Resolve one electrode's shape list into drawable primitives.

    Returns {"solids": [...], "ghosts": [...], "reported": [...]} where a
    solid is {"shape_index", "outline", "holes", "extrude"} and a ghost
    also carries a "reason". Every non-assignment is reported, never
    dropped.

    `inplane_clip` names the in-plane coordinate indices (0/1) that
    carry a declared mirror plane at zero: outlines are clipped to the
    stored >= 0 half there (clip_half), exactly as the rasterizer
    stores them. Empty clips are reported by name, never silently
    dropped. No clip axes (the default) leaves every outline unchanged.
    """
    def _clipped(outline: List[List[float]], what: str):
        for ax in inplane_clip:
            outline = clip_half(outline, ax)
            if not outline:
                return None, (f"{what} lies entirely in the mirrored "
                              f"half (in-plane coord {ax} < 0): the "
                              f"stored fraction draws nothing of it — "
                              f"reported, not dropped")
        return outline, None

    positives: List[dict] = []
    reported: List[str] = []
    ghosts: List[dict] = []
    cut_children: List[tuple] = []

    for j, sh in enumerate(shapes):
        if sh.get("type") == "cutout":
            kids = sh.get("children") or []
            if not kids:
                reported.append("cutout with no children: nothing to "
                                "subtract (reported, not dropped)")
            cut_children.extend((j, k) for k in kids)
        else:
            _out, _why = _clipped(shape_outline(sh),
                                  f"shape {j} ({sh.get('type')})")
            if _out is None:
                reported.append(_why)
                continue
            positives.append({
                "shape_index": j,           # RAW index for pick-to-select
                "outline": _out,
                "holes": [],
                "extrude": _extrude_of(sh),
            })

    def _extrude_compatible(pe, ke) -> bool:
        """A kid can only bore a host it shares extrusion with: same
        None-ness, same axis, kid range within host range."""
        if (pe is None) != (ke is None):
            return False
        if pe is None:
            return True
        return (ke["axis"] == pe["axis"]
                and ke["lo_mm"] >= pe["lo_mm"] - 1e-9
                and ke["hi_mm"] <= pe["hi_mm"] + 1e-9)

    def _bbox_overlap(a, b) -> bool:
        return not (a[2] < b[0] or b[2] < a[0]
                    or a[3] < b[1] or b[3] < a[1])

    for cut_idx, kid in cut_children:
        k_out, _why = _clipped(shape_outline(kid),
                               f"cutout child ({kid.get('type')})")
        if k_out is None:
            reported.append(_why)
            continue
        k_ex = _extrude_of(kid)
        k_bb = _bbox(k_out)
        host = None
        for pos in positives:
            if not _bbox_inside(k_bb, _bbox(pos["outline"])):
                continue
            if not _extrude_compatible(pos["extrude"], k_ex):
                continue
            host = pos
            break
        if host is not None:
            host["holes"].append(k_out)
            continue
        # BOUNDARY SUBTRACTION: a kid that crosses its host's boundary is
        # a boolean difference of the outline itself — the hole model
        # cannot express it. Candidate = the ONE extrude-compatible
        # positive whose footprint overlaps; ambiguity, a no-op, or a
        # failed mapping keeps the reported-ghost path with the reason
        # named. This path never fires on a deck whose cutouts all host as
        # holes.
        cands = [pos for pos in positives
                 if _extrude_compatible(pos["extrude"], k_ex)
                 and _bbox_overlap(k_bb, _bbox(pos["outline"]))]
        if len(cands) == 1:
            solids, _why2 = _boolean_subtract(
                cands[0]["outline"], cands[0]["holes"], k_out)
            if solids is not None:
                first_o, first_h = solids[0]
                cands[0]["outline"] = first_o
                cands[0]["holes"] = first_h
                for extra_o, extra_h in solids[1:]:
                    # the kid SPLIT the host: each piece is a solid of
                    # the same raw shape (picking either selects it)
                    positives.append({
                        "shape_index": cands[0]["shape_index"],
                        "outline": extra_o, "holes": extra_h,
                        "extrude": cands[0]["extrude"]})
                continue
            reason = (f"cutout child ({kid.get('type')}): {_why2}")
        elif len(cands) > 1:
            reason = (f"cutout child ({kid.get('type')}) overlaps "
                      f"{len(cands)} extrude-compatible shapes — "
                      f"ambiguous subtraction target; drawn as an "
                      f"unassigned ghost, NOT subtracted")
        else:
            reason = (f"cutout child ({kid.get('type')}) not contained "
                      f"in any positive shape footprint/extent — drawn "
                      f"as an unassigned ghost, NOT subtracted")
        reported.append(reason)
        ghosts.append({"shape_index": cut_idx, "outline": k_out,
                       "holes": [], "extrude": k_ex,
                       "reason": reason})

    return {"solids": positives, "ghosts": ghosts, "reported": reported}


# --------------------------------------------------------------------------
# the viewport's authored overlay
# --------------------------------------------------------------------------
NOTE_SHAPES = ("the declared shapes, dashed (SCHEMATIC): the Design "
               "outlines, over the metal the solver saw")
NOTE_STL = ("the STL faces cut by this view, placed by the STL builder's "
            "own transform (SCHEMATIC)")


class _Runs:
    """Runs (polylines) of one view as they accumulate: points, offsets
    and an electrode label per run."""

    def __init__(self, dim):
        self.dim = dim
        self.parts, self.labels = [], []

    def add(self, pts, label):
        p = np.asarray(pts, float).reshape(-1, self.dim)
        if len(p) >= 2:
            self.parts.append(p)
            self.labels.append(int(label))

    def add_segments(self, segs, label):
        """(K, 2, dim) segments, each a run of its two points."""
        for s in np.asarray(segs, float).reshape(-1, 2, self.dim):
            self.add(s, label)

    def __len__(self):
        return len(self.labels)

    def pack(self) -> dict:
        pts = (np.concatenate(self.parts) if self.parts
               else np.zeros((0, self.dim)))
        offs = np.r_[0, np.cumsum([len(p) for p in self.parts])]
        return dict(runs=pts.astype(np.float32),
                    run_offsets=offs.astype(np.int32),
                    run_label=np.asarray(self.labels, np.int16))


def _closed(loop):
    p = np.asarray(loop, float)
    if len(p) and not np.array_equal(p[0], p[-1]):
        p = np.vstack([p, p[:1]])
    return p


def _loops(el, reported):
    """[(closed loop (n, 2), extrude or None)] of an electrode's declared
    shapes: every solid's outline and holes, and every ghost. A shape the
    outline rules refuse is reported by name, not drawn."""
    try:
        prim = electrode_primitives([s.to_dict() for s in el.shapes])
    except ValueError as e:
        reported.append(f"{el.name}: {e}")
        return []
    reported.extend(f"{el.name}: {r}" for r in prim["reported"])
    out = []
    for s in prim["solids"] + prim["ghosts"]:
        for loop in [s["outline"]] + list(s["holes"]):
            out.append((_closed(loop), s["extrude"]))
    return out


def _mirror_planes(spec, grid):
    """{deck axis index: plane (mm)} for each axis a 3-D display unfolds
    (a declared mirror): the plane sits at the middle of the unfolded
    labels, where the stored half's node 0 lands."""
    from ion_gym.physics.build_stl3d import _declared_mirror_axes
    lab, node0 = grid.display_labels()
    h = grid.pitch_mm
    return {a: float(node0[a]) + 0.5 * (lab.shape[a] - 1) * h
            for a, on in enumerate(_declared_mirror_axes(spec)) if on}


def _images(pts, planes, cut_axis=None):
    """pts (n, 3) and its reflections across every subset of the mirror
    planes: [(points, reflected axes)]."""
    out = [(np.asarray(pts, float), ())]
    for a, p in planes.items():
        more = []
        for q, axes in out:
            r = q.copy()
            r[:, a] = 2.0 * p - r[:, a]
            more.append((r, axes + (a,)))
        out += more
    return out


def _prism(loop, ext, depth_mm):
    """(extrusion axis index, in-plane axis indices, lo, hi) of a 3-D
    shape's loop: its extrude descriptor, or the full stored depth along
    build_shapes3d.DEFAULT_EXTRUDE_AXIS."""
    from ion_gym.physics.build_shapes3d import DEFAULT_EXTRUDE_AXIS
    if ext is None:
        a = _AXIS[DEFAULT_EXTRUDE_AXIS]
        lo, hi = 0.0, float(depth_mm[a])
    else:
        a = _AXIS[ext["axis"]]
        lo, hi = float(ext["lo_mm"]), float(ext["hi_mm"])
    return a, ((a + 1) % 3, (a + 2) % 3), lo, hi


def _line_crossings(loops2d, iu, c):
    """Where the line u = c (u the in-plane coordinate iu) crosses the
    loops: the other coordinate of every crossing, sorted. Pairs of them
    are the solid's chords on that line (even-odd)."""
    iw = 1 - iu
    w = []
    for p in loops2d:
        a, b = p[:-1], p[1:]
        lo = np.minimum(a[:, iu], b[:, iu])
        hi = np.maximum(a[:, iu], b[:, iu])
        hit = (lo <= c) & (c < hi)
        t = (c - a[hit, iu]) / (b[hit, iu] - a[hit, iu])
        w.extend(a[hit, iw] + t * (b[hit, iw] - a[hit, iw]))
    return np.sort(np.asarray(w, float))


def _prism_section(loops, a, inplane, lo, hi, cut_axis, c):
    """A prism's section by the plane (deck axis cut_axis) = c, as closed
    loops of 3-D points: the cross-section itself when the plane is
    across the extrusion, rectangles over [lo, hi] when it runs along
    it."""
    out = []
    if cut_axis == a:
        if lo - 1e-9 <= c <= hi + 1e-9:
            for p in loops:
                q = np.zeros((len(p), 3))
                q[:, inplane[0]], q[:, inplane[1]] = p[:, 0], p[:, 1]
                q[:, a] = c
                out.append(q)
        return out
    iu = inplane.index(cut_axis)
    w = _line_crossings(loops, iu, c)
    iw_axis = inplane[1 - iu]
    for w0, w1 in zip(w[0::2], w[1::2]):
        q = np.zeros((5, 3))
        q[:, cut_axis] = c
        q[:, iw_axis] = [w0, w1, w1, w0, w0]
        q[:, a] = [lo, lo, hi, hi, lo]
        out.append(q)
    return out


def _volume_items(spec, grid, reported):
    """A 3-D deck's authored items: ('prism', label, loops, axis, inplane,
    lo, hi) per shapes electrode, ('mesh', label, mesh in mm) per STL
    electrode placed by the STL builder's transform."""
    g = spec.geometry
    depth = (float(g.width_mm), float(g.height_mm), float(g.depth_mm))
    items = []
    stl = [i for i, el in enumerate(g.electrodes, start=1) if el.stl]
    meshes = {}
    if stl:
        from ion_gym.physics.build_stl3d import stl_grid_meshes
        planes = _mirror_planes(spec, grid)
        lab, node0 = grid.display_labels()
        base = np.array([planes.get(a, float(node0[a])) for a in range(3)])
        gu_meshes, _grid = stl_grid_meshes(spec)
        for i in stl:
            m = gu_meshes[i].copy()
            m.apply_scale(grid.pitch_mm)
            m.apply_translation(base)
            meshes[i] = m
    for i, el in enumerate(g.electrodes, start=1):
        if i in meshes:
            items.append(("mesh", i, meshes[i]))
            continue
        if not el.shapes:
            reported.append(f"{el.name}: no declared shapes or STL mesh to "
                            f"outline (the route builds it otherwise)")
            continue
        by_prism = {}
        for loop, ext in _loops(el, reported):
            key = _prism(loop, ext, depth)
            by_prism.setdefault(key, []).append(loop)
        for (a, inplane, lo, hi), loops in by_prism.items():
            items.append(("prism", i, loops, a, inplane, lo, hi))
    return items


def _mesh_section(mesh, axis, at):
    """(K, 2, 3) segments where the plane (deck axis) = at cuts a mesh."""
    from trimesh.intersections import mesh_plane
    n = np.zeros(3)
    n[axis] = 1.0
    o = np.zeros(3)
    o[axis] = at
    return np.asarray(mesh_plane(mesh, n, o), float).reshape(-1, 2, 3)


def _mesh_features(mesh):
    """(K, 2, 3) segments: the mesh's edges where faces meet at more than
    FEATURE_EDGE_DEG."""
    sharp = mesh.face_adjacency_angles > math.radians(FEATURE_EDGE_DEG)
    e = mesh.face_adjacency_edges[sharp]
    return mesh.vertices[e]


def _volume_view(items, planes, view, runs3d=None):
    """One section (or, with runs3d, the 3-D view) of a 3-D deck's items,
    with the images the display unfolds."""
    if runs3d is not None:
        for it in items:
            if it[0] == "prism":
                _k, label, loops, a, inplane, lo, hi = it
                for p in loops:
                    for at in (lo, hi):
                        q = np.zeros((len(p), 3))
                        q[:, inplane[0]], q[:, inplane[1]] = p[:, 0], p[:, 1]
                        q[:, a] = at
                        for r, _ax in _images(q, planes):
                            runs3d.add(r, label)
            else:
                _k, label, mesh = it
                segs = _mesh_features(mesh).reshape(-1, 3)
                for r, _ax in _images(segs, planes):
                    runs3d.add_segments(r.reshape(-1, 2, 3), label)
        return runs3d
    out = _Runs(2)
    ha = _AXIS[view["h_axis"]["deck_axis"]]
    va = _AXIS[view["v_axis"]["deck_axis"]]
    ca = _AXIS[view["cut"]["axis"]]
    c = float(view["cut"]["at_mm"])
    subsets = _images(np.zeros((1, 3)), planes)
    for _p0, axes in subsets:
        # the image across `axes` meets the plane at c where the original
        # meets it at the reflected position
        cc = 2.0 * planes[ca] - c if ca in axes else c
        for it in items:
            if it[0] == "prism":
                _k, label, loops, a, inplane, lo, hi = it
                pieces = _prism_section(loops, a, inplane, lo, hi, ca, cc)
            else:
                _k, label, mesh = it
                pieces = list(_mesh_section(mesh, ca, cc))
            for q in pieces:
                q = np.array(q, float)
                for ax in axes:
                    q[:, ax] = 2.0 * planes[ax] - q[:, ax]
                out.add(q[:, [ha, va]], label)
    return out


def _planar_stl_runs(spec, grid, reported):
    """A planar STL deck's x-y outlines: each mesh of the route's own slab
    (build_stl.stl_slab_meshes) cut at the node row the route keeps, in
    grid units, placed node0 + gu x pitch as the labels are: (K, 2, 2)
    segments per electrode label."""
    from ion_gym.physics.build_stl import stl_slab_meshes
    meshes, _nz, kmid = stl_slab_meshes(spec)
    node0 = np.asarray(grid.node0_mm[:2], float)
    out = {}
    for i, m in meshes.items():
        segs = _mesh_section(m, 2, float(kmid))[:, :, :2]
        out[i] = node0 + segs * grid.pitch_mm
        if not len(segs):
            el = spec.geometry.electrodes[i - 1]
            reported.append(f"{el.name}: its mesh does not reach the slab's "
                            f"middle row, so the x-y section cuts no face")
    return out


def authored_overlay(spec, grid, views) -> dict:
    """The authored overlay of each drawn view, in the frame its label
    cells use: {"views": {view id: {runs, run_offsets, run_label (as
    view_scene.outline_runs; 2-D views (P, 2) [h, v] points, the 3-D view
    (P, 3) deck-frame points; an STL section's segments are runs of two
    points), stamp SCHEMATIC, note, reported} or {reason}}, "reason": why
    no view draws one, or None}.

      r-z     the z-r section: each shape's outline and its image across
              the axis (the display's mirror rule); the 3-D view: the
              outlines on the two cut faces of the cutaway; end-on: none
              (a projection of the revolved section).
      planar  the x-y section: the outlines (shapes) or the STL meshes cut
              at the route's slab row; the 3-D view: the same at both ends
              of the declared axial extent; the axial views: none (the
              section extruded).
      3-D     each section: the shapes' prisms and the STL meshes cut by
              the section's plane, with their images across each declared
              mirror the display unfolds; the 3-D view: each prism's loops
              at both ends of its extrusion and the meshes' feature edges.
    """
    from ion_gym.viz.view_scene import CUTAWAY_FROM_DEG, CUTAWAY_TO_DEG
    from ion_gym.viz.viz_core import SCHEMATIC
    kind = grid.kind
    g = spec.geometry
    reported: List[str] = []
    out = {}

    def done(runs, note):
        d = runs.pack()
        d.update(stamp=SCHEMATIC, note=note, reported=list(reported))
        return d

    if kind == "rz":
        loops = {i: _loops(el, reported)
                 for i, el in enumerate(g.electrodes, start=1)}
        for v in views:
            if not v["enabled"]:
                continue
            if v["kind"] == "end-on":
                out[v["id"]] = dict(reason=(
                    "the end-on view is the section revolved and projected; "
                    "the Design outlines draw in the z–r section and on "
                    "the 3-D view's cut faces"))
                continue
            dim = 3 if v["kind"] == "3d" else 2
            runs = _Runs(dim)
            for i, ls in loops.items():
                for p, _ext in ls:
                    if dim == 2:
                        runs.add(p, i)
                        runs.add(p * [1.0, -1.0], i)
                        continue
                    for t in (CUTAWAY_FROM_DEG, CUTAWAY_TO_DEG):
                        ct, st = math.cos(math.radians(t)), \
                            math.sin(math.radians(t))
                        runs.add(np.c_[p[:, 0], p[:, 1] * ct, p[:, 1] * st],
                                 i)
            out[v["id"]] = done(runs, NOTE_SHAPES)
    elif kind == "planar":
        from ion_gym.viz.view_scene import _axial_extent
        if grid.route == "stl2d":
            segs = _planar_stl_runs(spec, grid, reported)
            note = NOTE_STL
        else:
            segs = None
            loops = {i: _loops(el, reported)
                     for i, el in enumerate(g.electrodes, start=1)}
            note = NOTE_SHAPES
        ext = _axial_extent(spec)
        for v in views:
            if not v["enabled"]:
                continue
            if v["kind"] not in ("section", "3d") or (
                    v["kind"] == "section" and v["id"] != "xy"):
                out[v["id"]] = dict(reason=(
                    "a planar deck's axial views are its section extruded "
                    "(SCHEMATIC); the Design outlines draw in the x–y "
                    "section and the 3-D view"))
                continue
            dim = 3 if v["kind"] == "3d" else 2
            zs = ext if dim == 3 else (None,)
            runs = _Runs(dim)
            for z in zs:
                if segs is not None:
                    for i, s in segs.items():
                        if dim == 2:
                            runs.add_segments(s, i)
                        else:
                            runs.add_segments(np.concatenate(
                                [s, np.full(s.shape[:2] + (1,), z)], 2), i)
                    continue
                for i, ls in loops.items():
                    for p, _e in ls:
                        runs.add(p if dim == 2 else
                                 np.c_[p, np.full(len(p), z)], i)
            out[v["id"]] = done(runs, note)
    elif kind == "volume":
        items = _volume_items(spec, grid, reported)
        planes = _mirror_planes(spec, grid)
        note = (NOTE_STL if items and all(it[0] == "mesh" for it in items)
                else NOTE_SHAPES)
        for v in views:
            if not v["enabled"]:
                continue
            if v["kind"] == "3d":
                runs = _volume_view(items, planes, v, runs3d=_Runs(3))
            else:
                runs = _volume_view(items, planes, v)
            out[v["id"]] = done(runs, note)
    else:
        raise ValueError(f"no authored overlay for deck kind {kind!r}")
    drawn = [k for k, d in out.items() if "runs" in d and len(d["run_label"])]
    reason = None
    if not drawn:
        reason = ("no view has a Design outline to draw: "
                  + ("; ".join(reported) if reported else
                     "the deck declares no shapes or STL meshes the views "
                     "cut"))
    return dict(views=out, reason=reason)


# --------------------------------------------------------------------------
# meshes not yet in a deck, as their files give them (SCHEMATIC)
# --------------------------------------------------------------------------
NOTE_EXPORTED = ("the meshes' faces cut by this view, as their files give "
                 "them (SCHEMATIC)")
REASON_EXPORTED_3D = ("the 3-D view draws the meshes' own triangles and "
                      "feature edges (mesh3d)")


def exported_overlay(meshes, views) -> dict:
    """The sections of meshes not yet in a deck: each mesh (trimesh in mm,
    {electrode label: mesh}, placed as the caller states) cut by each
    enabled section's plane (exported_views' cut), as runs of two points
    in the view's [h, v] frame, labeled by electrode; the 3-D view's
    entry names what draws there instead. Returns authored_overlay's
    shape: {"views": {view id: {runs, run_offsets, run_label, stamp,
    note, reported} or {reason}}, "reason"}."""
    from ion_gym.viz.viz_core import SCHEMATIC
    out = {}
    for v in views:
        if not v["enabled"]:
            continue
        if v["kind"] == "3d":
            out[v["id"]] = dict(reason=REASON_EXPORTED_3D)
            continue
        ha = _AXIS[v["h_axis"]["deck_axis"]]
        va = _AXIS[v["v_axis"]["deck_axis"]]
        ca = _AXIS[v["cut"]["axis"]]
        runs, reported = _Runs(2), []
        for label, mesh in sorted(meshes.items()):
            segs = _mesh_section(mesh, ca, float(v["cut"]["at_mm"]))
            if not len(segs):
                reported.append(f"electrode {label}: its mesh does not "
                                f"reach {v['cut']['text']}")
            runs.add_segments(segs[:, :, [ha, va]], label)
        d = runs.pack()
        d.update(stamp=SCHEMATIC, note=NOTE_EXPORTED, reported=reported)
        out[v["id"]] = d
    drawn = [k for k, d in out.items() if "runs" in d and len(d["run_label"])]
    return dict(views=out, reason=(None if drawn else
                                   "no section cuts a mesh"))


def exported_surface(meshes, face_budget):
    """(mesh3d, reason) of meshes not yet in a deck ({electrode label:
    trimesh in mm}): their own triangles (positions (V, 3) f4, index
    (T, 3) i4, tri_label (T) i2) and feature edges (edges (E, 2, 3) f4,
    edge_label (E) i2), stamped SCHEMATIC, in view_scene.surface_mesh's
    shape (caps and cut None). Past `face_budget` triangles in all,
    (None, the reason with both counts): the triangles are not thinned
    behind the viewer's back."""
    from ion_gym.viz.view_scene import EXPORTED_NOTE_3D, feature_edges
    from ion_gym.viz.viz_core import SCHEMATIC
    n = sum(len(m.faces) for m in meshes.values())
    if n > int(face_budget):
        return None, (f"the meshes have {n:,} triangles, over the 3-D "
                      f"view's budget of {int(face_budget):,}: the sections "
                      f"draw them")
    pos, idx, tl, ed, el = [], [], [], [], []
    nv = 0
    for label, m in sorted(meshes.items()):
        pos.append(np.asarray(m.vertices, float))
        idx.append(np.asarray(m.faces, np.int64) + nv)
        tl.append(np.full(len(m.faces), label))
        e = _mesh_features(m)
        ed.append(e.reshape(-1, 2, 3))
        el.append(np.full(len(e), label))
        nv += len(m.vertices)

    def cat(parts, empty, dtype):
        return (np.concatenate(parts) if parts else empty).astype(dtype)
    mesh = dict(positions=cat(pos, np.zeros((0, 3)), np.float32),
                index=cat(idx, np.zeros((0, 3)), np.int32),
                tri_label=cat(tl, np.zeros(0), np.int16),
                edges=cat(ed, np.zeros((0, 2, 3)), np.float32),
                edge_label=cat(el, np.zeros(0), np.int16),
                caps=None, cut=None, stamp=SCHEMATIC, note=EXPORTED_NOTE_3D)
    mesh["feature_edges"] = feature_edges(mesh)
    return mesh, None


# --------------------------------------------------------------------------
# the Design row of an electrode's card
# --------------------------------------------------------------------------
def _extent_text(ranges) -> str:
    """'z 14 to 15, r 3 to 4 mm' of [(axis name, lo, hi)], in the form the
    card's Solved row uses."""
    return ", ".join(f"{n} {lo:.4g} to {hi:.4g}" for n, lo, hi in ranges) \
        + " mm"


def _shape_ranges(spec, grid, shape) -> list:
    """[(axis name, lo, hi)] of one declared shape's extent in the deck's
    stored frame: its outline's bounds (an r-z deck's x and y read as z
    and r; a planar deck's x and y), and on a 3-D deck the in-plane bounds
    of its extrusion's cyclic plane with the extrusion's own range (no
    descriptor: the full stored depth along DEFAULT_EXTRUDE_AXIS, as the
    overlay draws it), in x, y, z order."""
    x0, y0, x1, y1 = _bbox(shape_outline(shape))
    if grid.kind == "rz":
        return [("z", x0, x1), ("r", y0, y1)]
    if grid.kind == "planar":
        return [("x", x0, x1), ("y", y0, y1)]
    g = spec.geometry
    depth = (float(g.width_mm), float(g.height_mm), float(g.depth_mm))
    a, inplane, lo, hi = _prism(None, _extrude_of(shape), depth)
    by_axis = {a: (lo, hi), inplane[0]: (x0, x1), inplane[1]: (y0, y1)}
    return [("xyz"[k], *by_axis[k]) for k in range(3)]


def _mesh_ranges(spec, grid, label) -> list:
    """[(axis name, lo, hi)] of an STL electrode's mesh where the STL
    builder puts it (its own transform, node i at grid unit i): node0 +
    grid units x pitch, as the solved labels are placed; x and y on the
    planar STL route, x, y and z on a 3-D deck."""
    if grid.kind == "planar":
        from ion_gym.physics.build_stl import stl_slab_meshes
        meshes, _nz, _kmid = stl_slab_meshes(spec)
        n = 2
    else:
        from ion_gym.physics.build_stl3d import stl_grid_meshes
        meshes, _g = stl_grid_meshes(spec)
        n = 3
    b = np.asarray(meshes[label].bounds, float)
    node0 = np.asarray(grid.node0_mm[:n], float)
    lo = node0 + b[0, :n] * grid.pitch_mm
    hi = node0 + b[1, :n] * grid.pitch_mm
    return [("xyz"[k], float(lo[k]), float(hi[k])) for k in range(n)]


def design_lines(spec, grid, label: int) -> List[str]:
    """The Design row of electrode `label`'s card (view.probe): each shape
    the deck declares for it, one line each, its type and extent in the
    form of the Solved row ('rect · z 14 to 15, r 3 to 4 mm'), a cutout
    as each of its children ('cutout rect · …'); an STL electrode's mesh
    ('mesh rod_px.stl · x … mm'). A shape the outline rules refuse is a
    line with the reason. The extents are declared, not solved: the
    Solved row beside them shows what the cells became."""
    el = spec.geometry.electrodes[label - 1]
    if el.stl:
        return [f"mesh {el.stl} · "
                f"{_extent_text(_mesh_ranges(spec, grid, label))}"]
    if not el.shapes:
        return ["no declared shapes or STL mesh (the route builds it "
                "otherwise)"]
    out = []
    for s in el.shapes:
        sh = s.to_dict()
        items = ([(f"cutout {k.get('type')}", k)
                  for k in sh.get("children") or []]
                 if sh.get("type") == "cutout" else [(sh.get("type"), sh)])
        if not items:
            out.append("cutout with no children: nothing to subtract")
        for kind, one in items:
            try:
                out.append(f"{kind} · "
                           f"{_extent_text(_shape_ranges(spec, grid, one))}")
            except ValueError as e:
                out.append(f"{kind} · {e}")
    return out
