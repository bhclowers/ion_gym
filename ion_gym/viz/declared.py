"""The declared metal: a deck's declared shapes and STL meshes drawn filled,
as the View draws them under Metal › Draw › As designed (SCHEMATIC: what
was designed, not what the solver received).

Two parts:

  * declared_sections(spec, grid, views, sections, radial): per 2-D view,
    each electrode's declared section as triangles (positions, index,
    tri_label) with its outline as closed loops (runs, run_offsets,
    run_label, as view_scene.outline_runs packs them), in the frame the
    view's label cells use. An r-z shape is merged with its image across
    the axis, so a shape that closes on the axis draws one body with no
    edge along it. A cutout that cannot be assigned (authored's ghost)
    stays an outline (ghost_runs), its reason in the view's `reported`.
  * declared_surface(spec, grid, face_budget, cut, opening): the 3-D view's
    declared surfaces: an r-z deck's section revolved over the opening, a
    planar deck's section extruded over its declared axial extent, a 3-D
    deck's prisms and STL meshes with the images of each declared mirror;
    a 3-D cut trims each body at the plane and closes it there. Each body's
    feature edges are where its faces meet at more than
    authored.FEATURE_EDGE_DEG.

The shapes are read by the one set of outline rules (authored.shape_outline,
authored.electrode_primitives) and the STL meshes are placed by the STL
builders' own transform (authored._volume_items, authored._planar_stl_runs),
so a body draws where the Design overlay outlines it. The 2-D booleans,
triangulation, revolve and extrusion are manifold3d's (a declared
dependency: trimesh's boolean backend). All lengths are mm.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from ion_gym.viz import authored as A

# a coordinate far outside any deck (mm): the half plane r >= 0 an r-z
# deck's stored section is clipped to is drawn as a box this wide
_FAR_MM = 1.0e6
# collinear points closer than this to their neighbors' line are dropped
# from a filled outline (mm); display fidelity only
_SIMPLIFY_MM = 1.0e-6
# an STL section's segment ends closer than this are one point when the
# segments are chained into loops (mm)
_CHAIN_MM = 1.0e-6

NOTE_DESIGNED_2D = ("the declared shapes, filled (SCHEMATIC): what was "
                    "designed, not what the solver received")
NOTE_NO_SHAPES = ("no declared shape or STL mesh: drawn from the solver's "
                  "grid (Draw › As solved draws every electrode so)")
NOTE_NO_SHAPES_3D = ("no declared shape or STL mesh, so the 3-D view draws "
                     "nothing of it under As designed")


def _manifold():
    """The geometry backend (manifold3d): the same seam authored's boolean
    subtraction uses."""
    return A._manifold()


# --------------------------------------------------------------- 2-D pieces
def _open(loop) -> np.ndarray:
    """A loop as (n, 2) points without the closing repeat."""
    p = np.asarray(loop, float)[:, :2]
    if len(p) > 1 and np.array_equal(p[0], p[-1]):
        p = p[:-1]
    return p


def _even_odd(loops):
    """A CrossSection of loops filled even-odd (an outline and its holes;
    any orientation), or None when no loop has three points."""
    m = _manifold()
    ps = [_open(lp) for lp in loops]
    ps = [p for p in ps if len(p) >= 3]
    if not ps:
        return None
    return m.CrossSection([p.tolist() for p in ps], m.FillRule.EvenOdd)


def _union(pieces):
    """The union of CrossSections (None entries left out), or None."""
    m = _manifold()
    cs = [c for c in pieces if c is not None]
    if not cs:
        return None
    if len(cs) == 1:
        return cs[0]
    return m.CrossSection.batch_boolean(cs, m.OpType.Add)


def _half_plane():
    """The half plane r >= 0 (the second coordinate), as a CrossSection."""
    m = _manifold()
    f = _FAR_MM
    return m.CrossSection([[[-f, 0.0], [f, 0.0], [f, f], [-f, f]]])


def _fill(cs):
    """(points (P, 2), triangles (T, 3), loops [(n, 2)]) of a CrossSection's
    fill, or None when it covers nothing. The loops are its outlines and
    holes as manifold3d gives them (outers counterclockwise, holes
    clockwise)."""
    m = _manifold()
    if cs is None or cs.is_empty():
        return None
    cs = cs.simplify(_SIMPLIFY_MM)
    loops = [np.asarray(p, float) for p in cs.to_polygons()]
    loops = [p for p in loops if len(p) >= 3]
    if not loops:
        return None
    tri = np.asarray(m.triangulate([p.tolist() for p in loops]), np.int64)
    return np.concatenate(loops), tri.reshape(-1, 3), loops


def chain_segments(segs) -> List[np.ndarray]:
    """Two-point segments ((K, 2, 2): an STL mesh cut by a plane) chained
    into closed loops ((n, 2), the first point not repeated). Ends closer
    than _CHAIN_MM are one point. A chain that does not close is refused by
    name: an open section cannot be filled."""
    segs = np.asarray(segs, float).reshape(-1, 2, 2)
    if not len(segs):
        return []
    keys = np.round(segs / _CHAIN_MM).astype(np.int64)
    ids: Dict[tuple, int] = {}
    pts: List[np.ndarray] = []
    ends = np.zeros((len(segs), 2), np.int64)
    for k in range(len(segs)):
        for e in (0, 1):
            key = (int(keys[k, e, 0]), int(keys[k, e, 1]))
            if key not in ids:
                ids[key] = len(pts)
                pts.append(segs[k, e])
            ends[k, e] = ids[key]
    nbr: Dict[int, List[int]] = {}
    for k, (a, b) in enumerate(ends):
        if a == b:
            continue                    # a segment of no length joins nothing
        nbr.setdefault(int(a), []).append(k)
        nbr.setdefault(int(b), []).append(k)
    used = np.zeros(len(segs), bool)
    used[ends[:, 0] == ends[:, 1]] = True
    loops = []
    for k0 in range(len(segs)):
        if used[k0]:
            continue
        start, cur = int(ends[k0, 0]), int(ends[k0, 1])
        used[k0] = True
        loop = [start]
        while cur != start:
            loop.append(cur)
            nxt = [k for k in nbr.get(cur, ()) if not used[k]]
            if not nxt:
                raise ValueError(f"an STL section does not close at "
                                 f"{pts[cur].tolist()} mm: its segments "
                                 f"leave an open chain, which cannot be "
                                 f"filled")
            k = nxt[0]
            used[k] = True
            a, b = int(ends[k, 0]), int(ends[k, 1])
            cur = b if a == cur else a
        loops.append(np.asarray([pts[i] for i in loop], float))
    return loops


class _Packed:
    """One 2-D view's declared fill as it accumulates: triangles and loops
    per electrode label, and the ghosts' outlines."""

    def __init__(self):
        self.pos, self.idx, self.tl = [], [], []
        self.runs, self.labels = [], []
        self.ghosts, self.ghost_labels = [], []
        self.nv = 0

    def add(self, label, cs):
        f = _fill(cs)
        if f is None:
            return
        pts, tri, loops = f
        self.pos.append(pts)
        self.idx.append(tri + self.nv)
        self.tl.append(np.full(len(tri), int(label)))
        self.nv += len(pts)
        for lp in loops:
            self.runs.append(np.vstack([lp, lp[:1]]))
            self.labels.append(int(label))

    def add_ghost(self, label, loop):
        p = _open(loop)
        if len(p) >= 2:
            self.ghosts.append(np.vstack([p, p[:1]]))
            self.ghost_labels.append(int(label))

    @staticmethod
    def _runs(runs, labels):
        pts = (np.concatenate(runs) if runs else np.zeros((0, 2)))
        offs = np.r_[0, np.cumsum([len(r) for r in runs])]
        return (pts.astype(np.float32), offs.astype(np.int32),
                np.asarray(labels, np.int16))

    def pack(self, extent, note, reported) -> dict:
        def cat(parts, empty, dtype):
            return (np.concatenate(parts) if parts else empty).astype(dtype)
        runs, offs, lab = self._runs(self.runs, self.labels)
        gr, go, gl = self._runs(self.ghosts, self.ghost_labels)
        from ion_gym.viz.viz_core import SCHEMATIC
        return dict(kind="mesh", extent_mm=[float(x) for x in extent],
                    positions=cat(self.pos, np.zeros((0, 2)), np.float32),
                    index=cat(self.idx, np.zeros((0, 3)), np.int32),
                    tri_label=cat(self.tl, np.zeros(0), np.int16),
                    runs=runs, run_offsets=offs, run_label=lab,
                    ghost_runs=gr, ghost_run_offsets=go, ghost_run_label=gl,
                    stamp=SCHEMATIC, note=note, reported=list(reported))


def _solids(el, reported):
    """(solids, ghosts) of one electrode's declared shapes: solids
    [(loops: the outline then its holes, extrude or None)], ghosts
    [(loop, extrude or None)] (a cutout that could not be assigned). A shape
    the outline rules refuse is reported by name, not drawn."""
    try:
        prim = A.electrode_primitives([s.to_dict() for s in el.shapes])
    except ValueError as e:
        reported.append(f"{el.name}: {e}")
        return [], []
    reported.extend(f"{el.name}: {r}" for r in prim["reported"])
    solids = [([np.asarray(s["outline"], float)]
               + [np.asarray(h, float) for h in s["holes"]], s["extrude"])
              for s in prim["solids"]]
    ghosts = [(np.asarray(g["outline"], float), g["extrude"])
              for g in prim["ghosts"]]
    return solids, ghosts


def _section_fallback(section, label):
    """An electrode with no declared shape, in a 2-D view: its loops in the
    view's solved (or preview) section, filled even-odd; None when the
    section has none of it."""
    if section is None or "runs" not in section:
        return None
    offs = np.asarray(section["run_offsets"])
    lab = np.asarray(section["run_label"])
    pts = np.asarray(section["runs"], float)
    loops = [pts[offs[r]:offs[r + 1]] for r in range(len(lab))
             if int(lab[r]) == int(label)]
    return _even_odd(loops) if loops else None


def _chords(loops, iu, c):
    """The intervals (w0, w1) the filled loops cover on the line where
    coordinate iu = c (even-odd pairs of the crossings)."""
    closed = [np.vstack([_open(lp), _open(lp)[:1]]) for lp in loops]
    w = A._line_crossings(closed, iu, c)
    return list(zip(w[0::2], w[1::2]))


def _rects(intervals, lo, hi, axial_is_h):
    """Rectangles of a planar deck's axial view: each interval across the
    axis by [lo, hi] along it, as loops in the view's [h, v]."""
    out = []
    for w0, w1 in intervals:
        if axial_is_h:
            out.append(np.array([[lo, w0], [hi, w0], [hi, w1], [lo, w1]]))
        else:
            out.append(np.array([[w0, lo], [w1, lo], [w1, hi], [w0, hi]]))
    return out


def _rz_bodies(spec, reported):
    """{label: (upper half as a CrossSection or None, ghosts, has_shapes)}
    of an r-z deck: each electrode's solids united and clipped to r >= 0,
    the stored half the revolve sweeps."""
    half = _half_plane()
    out = {}
    for i, el in enumerate(spec.geometry.electrodes, start=1):
        solids, ghosts = _solids(el, reported)
        up = _union([_even_odd(loops) for loops, _e in solids])
        out[i] = (None if up is None else up ^ half, ghosts,
                  bool(el.shapes))
    return out


def _ring_fill(packed, label, intervals, n):
    """Annuli about the axis (an r-z end-on view) for each radial interval,
    as triangles and their circles as loops."""
    m = _manifold()
    for r0, r1 in intervals:
        if r1 <= r0:
            continue
        outer = m.CrossSection.circle(float(r1), n)
        cs = outer if r0 <= 0 else outer - m.CrossSection.circle(float(r0), n)
        packed.add(label, cs)


def _rz_sections(bodies, views, sections, radial, reported):
    from ion_gym.viz.view_scene import REVOLVE_SEGMENTS
    out = {}
    for v in views:
        if not v["enabled"] or v["kind"] == "3d":
            continue
        pk = _Packed()
        for i, (up, ghosts, shaped) in bodies.items():
            if not shaped:
                pk.add(i, _section_fallback(sections.get(v["id"]), i))
                continue
            if v["kind"] == "section":
                if up is not None:
                    pk.add(i, up + up.mirror((0.0, 1.0)))
                for g, _e in ghosts:
                    pk.add_ghost(i, g)
                    pk.add_ghost(i, _open(g) * [1.0, -1.0])
                continue
            if up is None:
                continue
            loops = [np.asarray(p, float) for p in up.to_polygons()]
            if v["cut"] is not None:
                iv = _chords(loops, 0, float(v["cut"]["at_mm"]))
            else:
                iv = []
                for comp in up.decompose():
                    _z0, r0, _z1, r1 = comp.bounds()
                    iv.append((max(float(r0), 0.0), float(r1)))
            _ring_fill(pk, i, iv, REVOLVE_SEGMENTS)
        out[v["id"]] = pk.pack(v["extent_mm"], designed_note(v, "rz", radial),
                               reported)
    return out


def _planar_bodies(spec, grid, reported):
    """{label: (CrossSection or None, ghosts, has_shapes)} of a planar
    deck's x-y section: the shapes' solids united, or on the STL route each
    mesh cut at the route's slab row and chained into loops."""
    out = {}
    els = spec.geometry.electrodes
    if grid.route == "stl2d":
        segs = A._planar_stl_runs(spec, grid, reported)
        for i, el in enumerate(els, start=1):
            if i in segs:
                out[i] = (_even_odd(chain_segments(segs[i])), [], True)
            else:
                out[i] = (None, [], bool(el.shapes))
        return out
    for i, el in enumerate(els, start=1):
        solids, ghosts = _solids(el, reported)
        out[i] = (_union([_even_odd(loops) for loops, _e in solids]), ghosts,
                  bool(el.shapes))
    return out


def _planar_sections(spec, bodies, views, sections, reported):
    from ion_gym.viz.view_scene import _axial_extent
    out = {}
    ext = _axial_extent(spec)
    for v in views:
        if not v["enabled"] or v["kind"] == "3d":
            continue
        pk = _Packed()
        axial = "z" in (v["h_axis"]["deck_axis"], v["v_axis"]["deck_axis"])
        for i, (cs, ghosts, shaped) in bodies.items():
            if not shaped and cs is None:
                pk.add(i, _section_fallback(sections.get(v["id"]), i))
                continue
            if cs is None:
                continue
            if not axial:
                pk.add(i, cs)
                for g, _e in ghosts:
                    pk.add_ghost(i, g)
                continue
            loops = [np.asarray(p, float) for p in cs.to_polygons()]
            iu = 0 if v["cut"]["axis"] == "x" else 1
            iv = _chords(loops, iu, float(v["cut"]["at_mm"]))
            axial_is_h = v["h_axis"]["deck_axis"] == "z"
            pk.add(i, _union([_even_odd([r]) for r in
                              _rects(iv, ext[0], ext[1], axial_is_h)]))
        out[v["id"]] = pk.pack(v["extent_mm"], designed_note(v, "planar"),
                               reported)
    return out


def _volume_solids(spec, grid, reported):
    """A 3-D deck's declared items, one per solid: ('prism', label, loops
    (outline then holes, (n, 2)), axis, in-plane axes, lo, hi), ('mesh',
    label, trimesh in mm placed by the STL builder's transform), ('ghost',
    label, loop, axis, in-plane axes, lo, hi); and the labels with no
    declared shape or mesh."""
    g = spec.geometry
    depth = (float(g.width_mm), float(g.height_mm), float(g.depth_mm))
    meshes = {it[1]: it[2] for it in A._volume_items(spec, grid, [])
              if it[0] == "mesh"}
    items, bare = [], []
    for i, el in enumerate(g.electrodes, start=1):
        if i in meshes:
            items.append(("mesh", i, meshes[i]))
            continue
        if not el.shapes:
            bare.append(i)
            continue
        solids, ghosts = _solids(el, reported)
        for loops, ext in solids:
            a, inplane, lo, hi = A._prism(None, ext, depth)
            items.append(("prism", i, loops, a, inplane, lo, hi))
        for loop, ext in ghosts:
            a, inplane, lo, hi = A._prism(None, ext, depth)
            items.append(("ghost", i, loop, a, inplane, lo, hi))
    return items, bare


def _volume_pieces(item, ca, cc, ha, va):
    """One item's section by the plane (deck axis ca) = cc, as a
    CrossSection in the view's [h, v] (or, for a ghost, its loops)."""
    kind = item[0]
    if kind == "mesh":
        segs = A._mesh_section(item[2], ca, cc)
        if not len(segs):
            return None
        return _even_odd(chain_segments(segs[:, :, [ha, va]]))
    _k, _label, loops, a, inplane, lo, hi = item
    if kind == "ghost":
        loops = [loops]
    if ca == a:
        if not lo - 1e-9 <= cc <= hi + 1e-9:
            return None
        q = []
        for p in loops:
            p3 = np.zeros((len(_open(p)), 3))
            p3[:, inplane[0]], p3[:, inplane[1]] = _open(p)[:, 0], _open(p)[:, 1]
            q.append(p3[:, [ha, va]])
        return q if kind == "ghost" else _even_odd(q)
    iu = inplane.index(ca)
    iw_axis = inplane[1 - iu]
    rects = []
    for w0, w1 in _chords(loops, iu, cc):
        q = np.zeros((4, 3))
        q[:, ca] = cc
        q[:, iw_axis] = [w0, w1, w1, w0]
        q[:, a] = [lo, lo, hi, hi]
        rects.append(q[:, [ha, va]])
    if kind == "ghost":
        return rects
    return _union([_even_odd([r]) for r in rects])


def _volume_sections(spec, grid, views, sections, reported):
    items, bare = _volume_solids(spec, grid, reported)
    planes = A._mirror_planes(spec, grid)
    subsets = [axes for _p, axes in A._images(np.zeros((1, 3)), planes)]
    out = {}
    for v in views:
        if not v["enabled"] or v["kind"] == "3d":
            continue
        ha = A._AXIS[v["h_axis"]["deck_axis"]]
        va = A._AXIS[v["v_axis"]["deck_axis"]]
        ca = A._AXIS[v["cut"]["axis"]]
        c = float(v["cut"]["at_mm"])
        by_label: Dict[int, list] = {}
        pk = _Packed()
        for axes in subsets:
            # the image across `axes` meets the plane at c where the
            # original meets it at the reflected position; its section is
            # then reflected back on the view's own axes
            cc = 2.0 * planes[ca] - c if ca in axes else c
            sign = np.array([-1.0 if ha in axes else 1.0,
                             -1.0 if va in axes else 1.0])
            shift = np.array([2.0 * planes[ha] if ha in axes else 0.0,
                              2.0 * planes[va] if va in axes else 0.0])
            for it in items:
                piece = _volume_pieces(it, ca, cc, ha, va)
                if piece is None:
                    continue
                if it[0] == "ghost":
                    for g in piece:
                        pk.add_ghost(it[1], shift + sign * _open(g))
                    continue
                if axes:
                    piece = _even_odd([shift + sign * np.asarray(p, float)
                                       for p in piece.to_polygons()])
                by_label.setdefault(it[1], []).append(piece)
        for label, pieces in sorted(by_label.items()):
            pk.add(label, _union(pieces))
        for label in bare:
            pk.add(label, _section_fallback(sections.get(v["id"]), label))
        out[v["id"]] = pk.pack(v["extent_mm"], designed_note(v, "volume"),
                               reported)
    return out


def designed_note(view, kind, radial=None) -> str:
    """A view's note in its header under As designed: what it draws, and
    where the paths are, in the words view_scene's notes use for the solved
    metal."""
    if view["kind"] == "3d":
        if kind == "rz":
            return "the declared section revolved about the axis"
        if kind == "planar":
            return ("the declared section extruded over the declared axial "
                    "extent")
        return "the declared solids and meshes"
    if kind == "rz" and view["kind"] == "section":
        from ion_gym.viz.view_scene import RZ_RADIAL, check_radial
        return ("the declared shapes mirrored about the axis · "
                + RZ_RADIAL[check_radial("rz", radial)].paths_note)
    if kind == "rz":
        if view["cut"] is not None:
            return (f"the declared section at {view['cut']['text']}, revolved "
                    f"about the axis · paths projected")
        return ("the declared section revolved about the axis, projected "
                "along it · paths projected")
    if view["cut"] is not None:
        return (f"the declared shapes cut at {view['cut']['text']} · paths "
                f"projected")
    return "the declared shapes · paths projected"


def declared_sections(spec, grid, views, sections=None, radial=None) -> dict:
    """The declared metal of each drawn 2-D view, filled: {"views": {view
    id: {kind 'mesh', extent_mm, positions f4 (P, 2) [h, v], index i4 (T,
    3), tri_label i2 (T), runs, run_offsets, run_label (each electrode's
    outline and holes as closed loops), ghost_runs, ghost_run_offsets,
    ghost_run_label (cutouts that could not be assigned, outlines only),
    stamp SCHEMATIC, note (the view's header under As designed), reported
    (what was not drawn and why)}}, "reason": why no view draws one, or
    None}. `sections` ({view id: view_scene.section_cells}) gives the cells
    an electrode with no declared shape is drawn from.

      r-z     the z–r section: each electrode's solids united, clipped to
              r >= 0 and united with their image across the axis; the
              end-on view: each body's radial extent as rings (at the
              view's axial cut, the chords there).
      planar  the x–y section: the solids united (an STL deck: each mesh
              cut at the route's slab row); the axial views: the section's
              chords at the view's cut, over the declared axial extent.
      3-D     each section: the prisms' and meshes' sections by the view's
              plane, with their images across each declared mirror.
    """
    reported: List[str] = []
    sections = sections or {}
    kind = grid.kind
    if kind == "rz":
        out = _rz_sections(_rz_bodies(spec, reported), views, sections,
                           radial, reported)
    elif kind == "planar":
        out = _planar_sections(spec, _planar_bodies(spec, grid, reported),
                               views, sections, reported)
    elif kind == "volume":
        out = _volume_sections(spec, grid, views, sections, reported)
    else:
        raise ValueError(f"no declared metal for deck kind {kind!r}")
    bare = [el.name for el in spec.geometry.electrodes
            if not el.shapes and not getattr(el, "stl", None)]
    if bare:
        reported.append(f"{', '.join(bare)}: {NOTE_NO_SHAPES}")
    for d in out.values():
        d["reported"] = list(reported)
    drawn = [k for k, d in out.items() if len(d["tri_label"])]
    reason = None
    if not drawn:
        reason = ("no view has declared metal to draw: "
                  + ("; ".join(reported) if reported else
                     "the deck declares no shapes or STL meshes the views "
                     "cut"))
    return dict(views=out, reason=reason, note=NOTE_DESIGNED_2D)


# ---------------------------------------------------------------- 3-D bodies
def _to_deck(man, matrix):
    return man.transform(np.asarray(matrix, float))


def _rz_solid(up, opening, segments=None):
    """An r-z body's section (z, r) revolved about the axis over the
    opening, in the deck frame: a point at axial z, radius r and angle t is
    (z, r cos t, r sin t), t from +y toward +z, as the solved revolve;
    `segments` azimuthal steps for the whole turn (None:
    view_scene.REVOLVE_SEGMENTS)."""
    from ion_gym.viz.view_scene import (CUTAWAY_TO_DEG, OPENINGS,
                                        REVOLVE_SEGMENTS)
    m = _manifold()
    start = OPENINGS[opening]["from_deg"]
    start = 0.0 if start is None else float(start)
    sweep = CUTAWAY_TO_DEG - start
    rz = up.transform(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]))
    # manifold3d revolves the (r, z) section about its own z axis from +x
    # (REVOLVE_SEGMENTS for the whole turn); turned by the opening's start,
    # then (x, y, z) -> (z, x, y)
    man = m.Manifold.revolve(rz, int(segments or REVOLVE_SEGMENTS), sweep)
    man = man.rotate((0.0, 0.0, start))
    return _to_deck(man, [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0]])


def _prism_solid(loops, a, inplane, lo, hi):
    """A 3-D shape's prism: its loops (even-odd) extruded from lo to hi
    along deck axis a, the loops in the in-plane axes' coordinates."""
    m = _manifold()
    cs = _even_odd(loops)
    if cs is None or not hi > lo:
        return None
    man = m.Manifold.extrude(cs, float(hi - lo)).translate((0.0, 0.0,
                                                             float(lo)))
    M = np.zeros((3, 4))
    M[inplane[0], 0] = M[inplane[1], 1] = M[a, 2] = 1.0
    return _to_deck(man, M)


def _mesh_solid(mesh):
    """(Manifold or None, why): an STL mesh in mm as a solid; None with the
    reason when its triangles do not close a solid."""
    m = _manifold()
    man = m.Manifold(m.Mesh(np.asarray(mesh.vertices, np.float32),
                            np.asarray(mesh.faces, np.uint32)))
    if man.status() != m.Error.NoError:
        return None, f"its mesh is not a closed solid ({man.status()})"
    return man, None


def _mirrored(man, planes):
    """A body and its images across every subset of the mirror planes."""
    out = [man]
    for a, p in planes.items():
        normal = [0.0, 0.0, 0.0]
        normal[a] = 1.0
        shift = [0.0, 0.0, 0.0]
        shift[a] = float(p)
        neg = [-x for x in shift]
        out += [b.translate(neg).mirror(normal).translate(shift) for b in out]
    return out


def _trimmed(man, cut):
    """A body cut by a 3-D cut ({axis, at_mm, keep}), the kept side closed
    at the plane; the body itself with no cut."""
    if cut is None or man is None:
        return man
    a = A._AXIS[cut["axis"]]
    normal = [0.0, 0.0, 0.0]
    sign = -1.0 if cut["keep"] == "below" else 1.0
    normal[a] = sign
    return man.trim_by_plane(normal, sign * float(cut["at_mm"]))


def _quartered(man, quarter):
    """A body with a quarter cut away (two planes {axis, at_mm, sign}, as
    view_scene.quarter_in_deck states them: the region where sign *
    (coordinate - at_mm) >= 0 on both deck axes), closed on both planes;
    the body itself with no quarter. The kept body is the union of the two
    half-spaces' trims (each keeps sign * (coordinate - at_mm) <= 0)."""
    if quarter is None or man is None:
        return man
    m = _manifold()
    halves = []
    for p in quarter:
        normal = [0.0, 0.0, 0.0]
        s = float(p["sign"])
        normal[A._AXIS[p["axis"]]] = -s
        halves.append(man.trim_by_plane(normal, -s * float(p["at_mm"])))
    halves = [h for h in halves if not h.is_empty()]
    if not halves:
        return None
    return (halves[0] if len(halves) == 1 else
            m.Manifold.batch_boolean(halves, m.OpType.Add))


def _cut_body(man, cut, quarter):
    """A body under the 3-D view's cut: trimmed at the plane, or with the
    quarter cut away (one of them, or neither)."""
    return _quartered(_trimmed(man, cut), quarter)


def _bodies3d(spec, grid, opening, cut, reported, quarter=None):
    """{label: Manifold} of the deck's declared bodies in the deck frame,
    cut where asked (a plane, or a quarter cut away); the bodies a 3-D view
    cannot draw are reported. An r-z body is revolved over the opening, and
    under a plane or a quarter the whole turn, then cut."""
    m = _manifold()
    kind = grid.kind
    out: Dict[int, object] = {}
    els = spec.geometry.electrodes
    if kind == "rz":
        whole = cut is not None or quarter is not None
        for i, (up, _g, _s) in _rz_bodies(spec, reported).items():
            if up is not None and not up.is_empty():
                out[i] = _cut_body(_rz_solid(up, "none" if whole else opening),
                                   cut, quarter)
    elif kind == "planar":
        from ion_gym.viz.view_scene import _axial_extent
        z0, z1 = _axial_extent(spec)
        for i, (cs, _g, _s) in _planar_bodies(spec, grid, reported).items():
            if cs is None or cs.is_empty():
                continue
            out[i] = _cut_body(m.Manifold.extrude(cs, z1 - z0).translate(
                (0.0, 0.0, z0)), cut, quarter)
    elif kind == "volume":
        items, _bare = _volume_solids(spec, grid, reported)
        planes = A._mirror_planes(spec, grid)
        parts: Dict[int, list] = {}
        for it in items:
            if it[0] == "ghost":
                continue
            if it[0] == "mesh":
                man, why = _mesh_solid(it[2])
                if man is None:
                    reported.append(f"{els[it[1] - 1].name}: {why}; the 3-D "
                                    f"view draws its section in the 2-D "
                                    f"views only")
                    continue
            else:
                _k, _l, loops, a, inplane, lo, hi = it
                man = _prism_solid(loops, a, inplane, lo, hi)
                if man is None:
                    continue
            parts.setdefault(it[1], []).extend(_mirrored(man, planes))
        for i, ps in parts.items():
            body = (ps[0] if len(ps) == 1 else
                    m.Manifold.batch_boolean(ps, m.OpType.Add))
            out[i] = _cut_body(body, cut, quarter)
    else:
        raise ValueError(f"no declared surface for deck kind {kind!r}")
    for i, el in enumerate(els, start=1):
        if i not in out and not el.shapes and not getattr(el, "stl", None):
            reported.append(f"{el.name}: {NOTE_NO_SHAPES_3D}")
    return {i: b for i, b in out.items() if b is not None and not b.is_empty()}


def bodies_mesh(bodies) -> dict:
    """{label: Manifold} as one labeled mesh in view_scene.surface_mesh's
    arrays: positions f4 (V, 3), index i4 (T, 3), tri_label i2 (T), edges
    f4 (E, 2, 3) and edge_label i2 (E), each body's feature edges (where
    its faces meet at more than authored.FEATURE_EDGE_DEG)."""
    import trimesh

    from ion_gym.viz.view_scene import _mesh_dict
    pos, idx, tl, ed, el = [], [], [], [], []
    nv = 0
    for label, body in sorted(bodies.items()):
        mesh = body.to_mesh()
        v = np.asarray(mesh.vert_properties, float)[:, :3]
        t = np.asarray(mesh.tri_verts, np.int64)
        pos.append(v)
        idx.append(t + nv)
        tl.append(np.full(len(t), label))
        nv += len(v)
        e = A._mesh_features(trimesh.Trimesh(v, t, process=True))
        ed.append(np.asarray(e, float).reshape(-1, 2, 3))
        el.append(np.full(len(e), label))
    return _mesh_dict(pos, idx, tl, ed, el, dim=3)


def declared_surface(spec, grid, face_budget=None, cut=None,
                     opening=None, quarter=None) -> tuple:
    """(mesh, reason): the 3-D view's declared bodies, in
    view_scene.surface_mesh's shape: positions f4 (V, 3) in the deck frame,
    index i4 (T, 3), tri_label i2 (T), edges f4 (E, 2, 3) and edge_label i2
    (E) (each body's feature edges), caps None (a cut body is closed at the
    plane), stamp SCHEMATIC, note, reported, feature_edges. `cut` trims at a
    plane ({axis, at_mm, keep}, deck frame), `quarter` cuts a quarter away
    (_quartered); an r-z deck's bodies are then revolved the whole turn
    first, else over `opening`. Past `face_budget` triangles in all, (None,
    the reason with both counts): the declared bodies are not thinned.
    (None, reason) too when no electrode has a declared body."""
    from ion_gym.viz.view_scene import (DEFAULT_FACE_BUDGET, DEFAULT_OPENING,
                                        feature_edges)
    from ion_gym.viz.viz_core import SCHEMATIC
    budget = int(DEFAULT_FACE_BUDGET if face_budget is None else face_budget)
    opening = DEFAULT_OPENING if opening is None else opening
    reported: List[str] = []
    bodies = _bodies3d(spec, grid, opening, cut, reported, quarter)
    if not bodies:
        return None, ("no electrode has a declared body to draw"
                      + (f": {'; '.join(reported)}" if reported else ""))
    out = bodies_mesh(bodies)
    n = len(out["index"])
    if n > budget:
        return None, (f"the declared bodies have {n:,} triangles, over the "
                      f"3-D view's budget of {budget:,}: Draw › As solved "
                      f"draws the solved surface")
    out.update(caps=None, cutaway=None, cut=cut, stamp=SCHEMATIC,
               note=designed_note(dict(kind="3d"), grid.kind),
               reported=reported)
    out["feature_edges"] = feature_edges(out)
    return out, None


def declared_metal(spec, grid, views, sections=None, radial=None,
                   face_budget=None, cut=None, opening=None) -> dict:
    """The declared metal of every drawn view: declared_sections' views and
    reason, and the 3-D view's bodies (mesh3d: declared_surface's mesh, or
    None with reason_3d), when the deck draws a 3-D view. A deck the
    outline rules cannot read draws none, and the reason says why."""
    try:
        out = declared_sections(spec, grid, views, sections, radial)
    except (ValueError, OSError) as e:
        return dict(views={}, reason=(f"the declared shapes cannot be "
                                      f"drawn: {type(e).__name__}: {e}"),
                    note=NOTE_DESIGNED_2D, mesh3d=None,
                    reason_3d=None)
    out.update(mesh3d=None, reason_3d=None)
    if any(v["enabled"] and v["kind"] == "3d" for v in views):
        try:
            out["mesh3d"], out["reason_3d"] = declared_surface(
                spec, grid, face_budget, cut, opening)
        except (ValueError, OSError) as e:
            out["reason_3d"] = (f"the declared bodies cannot be drawn: "
                                f"{type(e).__name__}: {e}")
    return out
