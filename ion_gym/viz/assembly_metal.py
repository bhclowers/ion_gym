"""The whole assembly's metal under one cut routine (the View's Show ›
Whole assembly), for every front end.

  * stage_surface(spec, grid, budget, cut, quarter): a stage's solved (or
    preview) 3-D surface in its own deck frame, cut by the whole assembly's
    plane or with its quarter cut away: a 3-D or planar stage as its own
    3-D view cuts it (the plane: view_scene.cut_surface; the quarter: the
    cells past both planes taken out, view_scene.crop_quarter); an r-z
    stage's solved section revolved the whole turn and then cut
    (revolved_surface), since its own 3-D view's revolve is a cutaway.
  * revolved_surface(grid, budget, cut, quarter): an r-z stage's solved
    section, each electrode's cells united, revolved the whole turn as a
    solid (manifold3d, view_scene.REVOLVE_SEGMENTS) and cut, closed on the
    plane: the cut faces are its own section there.
  * place_section(sec, h_map, v_map): a stage's own 2-D section (cells,
    outlines, or the declared fill) moved into a world section: each axis
    by a sign (a flip) and a shift, nothing resampled.

All lengths are mm. Nothing here places a stage by inference: the pose
matrices say where each stage is, and a plane oblique in a stage's frame is
refused by the caller, naming the stage.
"""
from __future__ import annotations

import numpy as np

from ion_gym.viz import view_scene as VS


def _half_plane_section(grid, label):
    """One electrode's cells over the stored half plane r >= 0 of an r-z
    grid, as a CrossSection in (z, r) (each run of cells a rectangle,
    united), or None when it has none."""
    from ion_gym.viz.declared import _manifold
    m = _manifold()
    lab = grid.labels
    h = float(grid.pitch_mm)
    z0 = float(grid.node0_mm[0])
    _p, b0, b1, c0, c1 = VS._plane_rects((lab == label).T[None])
    if not len(b0):
        return None
    polys = [[[z0 + (a - 0.5) * h, max((c - 0.5) * h, 0.0)],
              [z0 + (b + 0.5) * h, max((c - 0.5) * h, 0.0)],
              [z0 + (b + 0.5) * h, (d + 0.5) * h],
              [z0 + (a - 0.5) * h, (d + 0.5) * h]]
             for a, b, c, d in zip(c0, c1, b0, b1)]
    return m.CrossSection(polys, m.FillRule.Positive)


def cut_words(cut, quarter) -> str:
    """What a stage's surface was cut by, in its own frame, for its note."""
    if cut is not None:
        sign = VS.CUT_KEEPS[cut["keep"]]["sign"]
        return f"kept {cut['axis']} {sign} {cut['at_mm']:g} mm"
    if quarter is not None:
        return ("the quarter past " + " and ".join(
            f"{p['axis']} {'≥' if p['sign'] > 0 else '≤'} {p['at_mm']:g} mm"
            for p in quarter) + " cut away")
    return "whole"


def revolved_surface(grid, budget, cut=None, quarter=None):
    """(mesh, pooled) of an r-z stage's solved (or preview) section revolved
    the whole turn and cut: each electrode's cells over r >= 0 united,
    revolved as a solid about the deck's x axis (a point at axial z,
    radius r and angle t is (z, r cos t, r sin t), as the deck's own
    revolve), then trimmed at the plane (cut: {axis, at_mm, keep}) or with
    the quarter cut away (quarter: view_scene.quarter_in_deck's planes),
    closed there: the cut faces carry their electrode, the section itself.
    The arrays are view_scene.surface_mesh's, caps None. The revolve's
    azimuthal steps are coarsened to meet `budget`, down to
    view_scene.MIN_CUTAWAY_SEGMENTS, and pooled says so."""
    from ion_gym.viz.declared import _cut_body, _rz_solid, bodies_mesh
    sections = {}
    for label in np.unique(grid.labels):
        if label == 0:
            continue
        cs = _half_plane_section(grid, int(label))
        if cs is not None and not cs.is_empty():
            sections[int(label)] = cs

    def build(n):
        bodies = {}
        for label, cs in sections.items():
            body = _cut_body(_rz_solid(cs, "none", n), cut, quarter)
            if body is not None and not body.is_empty():
                bodies[label] = body
        return bodies_mesh(bodies)

    full = VS.REVOLVE_SEGMENTS
    mesh = build(full)
    first = len(mesh["index"])
    n = full
    if first > budget:
        n = max(VS.MIN_CUTAWAY_SEGMENTS, int(full * budget / first))
        mesh = build(n)
    pooled = None
    if n < full:
        tris = len(mesh["index"])
        pooled = dict(
            what="revolve", segments=n, segments_full=full,
            faces_before=first, faces_after=tris, pitch_mm=grid.pitch_mm,
            pooled_pitch_mm=grid.pitch_mm, budget=budget,
            note=(f"the revolve drawn in {n} of {full} azimuthal steps over "
                  f"360°: {tris:,} triangles"
                  + ("" if tris <= budget else
                     f", still over the {budget:,}-triangle budget")))
    mesh.update(stamp=grid.stamp, caps=None, cutaway=None, cut=cut,
                quarter=quarter,
                note=(f"the solved section revolved about the axis, the "
                      f"whole turn; {cut_words(cut, quarter)}, closed with "
                      f"its own section there"))
    mesh["feature_edges"] = VS.feature_edges(mesh)
    return mesh, pooled


def stage_surface(spec, grid, budget=None, cut=None, quarter=None):
    """(mesh, pooled) of one stage's solved (or preview) 3-D surface in its
    deck frame under the whole assembly's cut: `cut` a plane ({axis, node,
    at_mm, keep}: the stage's own 3-D cut at its node), `quarter` the
    quarter cut away (view_scene.quarter_in_deck), or neither (the whole
    stage). A 3-D or planar stage: its own surface_mesh with the cut, or
    its cells past both quarter planes taken out (view_scene.crop_quarter:
    the cut faces are the cells' own faces). An r-z stage: the whole turn
    of its section (surface_mesh, opening none), or revolved_surface under
    a plane or the quarter."""
    budget = int(VS.DEFAULT_FACE_BUDGET if budget is None else budget)
    kind = grid.kind
    if kind == "rz":
        if cut is None and quarter is None:
            return VS.surface_mesh(spec, grid, budget, opening="none")
        return revolved_surface(grid, budget, cut, quarter)
    if quarter is None:
        return VS.surface_mesh(spec, grid, budget, cut=cut)
    crop = VS.crop_quarter(quarter)
    if kind == "volume":
        mesh, pooled = VS._surface_volume(grid, budget, crop=crop)
    elif kind == "planar":
        if VS._axial_extent(spec) is None:
            raise ValueError("a planar deck with no declared axial extent "
                             "has no 3-D view")
        mesh, pooled = VS._surface_extruded(spec, grid, budget, crop=crop)
    else:
        raise ValueError(f"no 3-D surface for deck kind {kind!r}")
    mesh.update(cut=None, quarter=quarter,
                note=(f"{mesh['note']}; {cut_words(None, quarter)} at its "
                      f"own nodes: the cut faces are the cells' own faces"))
    mesh["feature_edges"] = VS.feature_edges(mesh)
    return mesh, pooled


def _flip(sign, shift, lo, hi):
    """An interval [lo, hi] moved by x -> sign * x + shift."""
    a, b = sign * lo + shift, sign * hi + shift
    return (a, b) if a <= b else (b, a)


def place_section(sec: dict, h_map, v_map) -> dict:
    """A stage's own 2-D section (view_scene.section_cells, or a declared
    view's fill, declared.declared_sections) moved into a world section:
    h -> h_map[0] * h + h_map[1] and v likewise (each sign +1 or -1, a flip
    of that axis). The cells are flipped to match (they stay the stage's
    own labels, nothing resampled); the outline runs, a declared fill's
    triangles and its ghosts are moved point by point."""
    sh, th = (float(x) for x in h_map)
    sv, tv = (float(x) for x in v_map)
    out = dict(sec)
    e = sec["extent_mm"]
    h0, h1 = _flip(sh, th, float(e[0]), float(e[1]))
    v0, v1 = _flip(sv, tv, float(e[2]), float(e[3]))
    out["extent_mm"] = [h0, h1, v0, v1]
    scale = np.asarray([sh, sv], np.float32)
    shift = np.asarray([th, tv], np.float32)
    for key in ("runs", "positions", "ghost_runs"):
        if key in sec and sec[key] is not None:
            pts = np.asarray(sec[key], np.float32)
            out[key] = (pts * scale + shift).astype(np.float32) if pts.size \
                else pts.astype(np.float32)
    if "labels" in sec and sec["labels"] is not None:
        lab = np.asarray(sec["labels"])
        # the cells' rows run along v and their columns along h
        if sv < 0:
            lab = lab[::-1, :]
        if sh < 0:
            lab = lab[:, ::-1]
        out["labels"] = np.ascontiguousarray(lab)
    return out
