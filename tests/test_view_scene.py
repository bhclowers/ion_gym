"""The viewport's scene (ion_gym.viz.view_scene and the view.scene query),
on toy decks only (tests/support/toy_decks.py).

  T3  display equals solver input: the preview raster at the solve pitch
      equals the build's own label array (model.ele), with the same node 0,
      on every toy route;
  T4  registration: section cell edges sit at node +/- h/2 in the model
      frame, for a signed origin and a mirrored axis (planar), a mirrored
      3-D axis, and the r-z axis; the 3-D surface's bounding box is the
      labels' nodes +/- h/2;
  T1  view.scene before a solve, on every toy route: stamped PREVIEW at
      the solve pitch, field_key the deck's solved-field key, the primary
      section the route's preview raster, axis names from the one table,
      every disabled view with its reason, refusals by name;
  T2  view.scene after a solve (toy rz_rf): stamped SOLVER-DERIVED, the
      section the build's own labels unfolded by the one mirror rule; a
      held geometry_id leaves the arrays out; a voltage change keeps it;
  T5  a small face budget pools the 3-D surface and says so, with both
      pitches;
  T8  view.capture (toy rz_rf, solved) writes a PNG, to the file asked
      for or a new one in the session's figure folder, and names its
      renderer;
  T9  view.capture with the views' field layer (toy xyz_rf, solved): each
      drawn panel's field is view.field's node values on that view's cut,
      at view.field's levels; the metal is cut at the views' cut node; the
      3-D view is left out with its reason; the note says what was and was
      not drawn; without the layer no field is drawn and the note says so;
  T10 view.capture on an r-z deck (toy rz, solved, flown), read off the
      figure, in each radial choice: the view table's title and axis
      names, the paths at the signed y (some below the axis) or at r >= 0,
      and a caption naming the field in its color bar's words;
  T11 the radial choice (the T10 flight): view.scene's menu and axis
      names, view.paths' channels, view.density's cells and view.ion's
      words follow it; the end-on and 3-D views do not; a non-r-z deck
      refuses it;
  T12 view.capture cuts the metal where the views cut, with a 3-D deck's
      signed origin (toy quadrupole at origin (-5, -5)) and on a planar
      deck's axial panel (the cut line extruded, not a projection), and
      titles each panel with the view's cut text; the deck scheme names an
      r-z electrode on its solved half, not on the axis;
  T13 view.capture's text scale (toy rz_rf, solved): at 1.5 the note and
      the figure itself carry the theme's sizes times 1.5 (the color bar's
      words at its own sizes times 1.5); at 0.8 the ticks and the legend
      are held at the floor; 2.5 is refused, naming the range;
  T14 view.capture's color bar label (toy rz_rf, solved) wraps between
      words to the bar's height at 2.0, one line at 1.0;
  T15 view.capture places a station's name ending the overlap gap left of
      its line, inside the panel (toy rz, solved), so both names are drawn;
      near the panel's left edge the name starts at its line instead; a
      bound's name that would touch a station's is left out, the station
      kept first, and its note names what was left out; names that do not
      touch are all drawn;
  T16 a cut asked outside the domain (toy xyz_rf) is drawn at the nearest
      edge node with the engine's note, in view.scene, view.field,
      view.probe and view.capture alike; a cut inside has no note;
  stamp label: view.scene says the stamp once in words for the screen:
      solved (toy rz_rf), before solving at the solve's pitch
      and coarser, a planar deck's extruded views (SCHEMATIC) on hover;
  dark drive sets: view.scene sends both dark drive-outline sets (Vivid,
      Muted) with every group's color, under the same slot, dash and gray
      rules (toy rz_rf, not solved).
  picks: view.scene puts the viewer's picked colors on the legend
      entries they name and states them; a pick the deck does not have is
      dropped with a note; a malformed pick is refused naming it (toy
      rz_rf and rz, not solved).

The solved builds are made once per module and shared.
"""
import json

import numpy as np
import pytest

from ion_gym.engine import Session
from ion_gym.viz import view_scene as VS
from tests.support import toy_decks


def _load(deck_name, folder):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(deck_name, folder))})
    return s


@pytest.fixture(scope="module")
def solved(tmp_path_factory):
    """{toy deck name: Session} with each deck solved once (warm runs hit
    the field cache)."""
    folder = tmp_path_factory.mktemp("toys")
    out = {}
    for name in toy_decks.NAMES:
        s = _load(name, folder)
        s.execute("field.solve", {})
        out[name] = s
    return out


# ------------------------------------------------------------------- T3
@pytest.mark.parametrize("name", toy_decks.NAMES)
def test_T3_preview_at_the_solve_pitch_is_the_builds_labels(solved, name):
    s = solved[name]
    pre = VS.preview_label_grid(s.spec)
    got = VS.solved_label_grid(s.spec, s.build.model)
    assert pre.pitch_mm == got.pitch_mm == s.spec.geometry.mm_per_gu
    assert pre.banner is None
    assert pre.node0_mm == got.node0_mm
    assert pre.labels.shape == got.labels.shape
    assert np.array_equal(pre.labels, np.asarray(s.build.model.ele))
    assert pre.stamp == VS.STAMP_PREVIEW and got.stamp == VS.SOLVER
    assert set(np.unique(got.labels)) == set(
        range(len(s.spec.geometry.electrodes) + 1))


# ------------------------------------------------------------------- T4
def _planar_signed_mirrored():
    """The planar quadrupole in a signed frame centered on 0, mirrored
    about y = 0."""
    d = toy_decks.deck("planar_rf")
    g = d["geometry"]
    cx, cy = toy_decks.QUAD_CENTRE_MM
    g["origin_mm"] = [-cx, -cy]
    g["symmetry"]["planes"]["y"] = "mirror"
    g["symmetry"]["plane_mm"] = {"y": 0.0}
    for el in g["electrodes"]:
        for sh in el["shapes"]:
            sh["cx_mm"] -= cx
            sh["cy_mm"] -= cy
    d["source"].update(x0_mm=0.0, y0_mm=0.0)
    for a, c in (("x", cx), ("y", cy)):
        d["bounds"][f"{a}_min"] -= c
        d["bounds"][f"{a}_max"] -= c
    return d


def _volume_mirrored():
    """The 3-D quadrupole stored as its y >= 0 half, mirrored about y = 0:
    rods on the plane straddle it; the +y rod's image supplies -y."""
    d = toy_decks.deck("xyz_rf")
    g = d["geometry"]
    cx, cy = toy_decks.QUAD_CENTRE_MM
    g["symmetry"]["planes"]["y"] = "mirror"
    g["height_mm"] = cy
    keep = []
    for el in g["electrodes"]:
        sh = el["shapes"][0]
        sh["cy_mm"] -= cy
        if sh["cy_mm"] >= 0:
            keep.append(el)
    g["electrodes"] = keep
    d["source"].update(y0_mm=0.0)
    d["bounds"]["y_max"] = cy
    return d


def _spec(d):
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    return s.spec


def _on_half_cells(values, node0, h):
    """True where each value is a node position +/- h/2."""
    k = (np.asarray(values, float) - node0) / h - 0.5
    return np.allclose(k, np.round(k), atol=1e-6)


def test_T4_cells_sit_at_node_plus_minus_half_a_pitch():
    h = toy_decks.PITCH_MM
    # planar, signed origin and a mirror plane at y = 0
    spec = _spec(_planar_signed_mirrored())
    grid = VS.preview_label_grid(spec)
    assert grid.node0_mm == (-5.0, -5.0)
    views = VS.view_list(spec, grid, VS.resolve_cuts(spec, grid))
    xy = next(v for v in views if v["id"] == "xy")
    sec = VS.section_cells(spec, grid, xy)
    nx, ny = grid.labels.shape
    assert sec["extent_mm"] == [-5.0 - h / 2, -5.0 + (nx - 1) * h + h / 2,
                                -5.0 - h / 2, -5.0 + (ny - 1) * h + h / 2]
    assert sec["labels"].shape == (ny, nx)          # rows on y
    e = sec["runs"]
    assert _on_half_cells(e[..., 0], -5.0, h)
    assert _on_half_cells(e[..., 1], -5.0, h)
    # the cell under each rod's declared center carries that rod's label
    for i, el in enumerate(spec.geometry.electrodes, start=1):
        p = el.shapes[0].params
        col = int((p["cx_mm"] - sec["extent_mm"][0]) // h)
        row = int((p["cy_mm"] - sec["extent_mm"][2]) // h)
        assert sec["labels"][row, col] == i, el.name

    # 3-D, the stored half y >= 0 unfolded about the plane at y = 0
    spec = _spec(_volume_mirrored())
    grid = VS.preview_label_grid(spec)
    ny = grid.labels.shape[1]
    assert grid.node0_mm[1] == -(ny - 1) / 2 * h
    views = VS.view_list(spec, grid, VS.resolve_cuts(spec, grid))
    end_on = next(v for v in views if v["id"] == "xy")
    sec = VS.section_cells(spec, grid, end_on)
    top = (ny - 1) / 2 * h + h / 2
    assert sec["extent_mm"][2:] == [-top, top]
    assert np.array_equal(sec["labels"], sec["labels"][::-1])   # mirrored
    assert _on_half_cells(sec["runs"][..., 1], grid.node0_mm[1], h)

    # r-z: the half plane unfolded about the axis, cells at +/- h/2
    folder_spec = _spec(toy_decks.deck("rz"))
    grid = VS.preview_label_grid(folder_spec)
    views = VS.view_list(folder_spec, grid, {})
    zr = next(v for v in views if v["id"] == "zr")
    sec = VS.section_cells(folder_spec, grid, zr)
    nz, nr = grid.labels.shape
    r_top = (nr - 1) * h + h / 2
    assert sec["extent_mm"] == [-h / 2, (nz - 1) * h + h / 2, -r_top, r_top]
    assert np.array_equal(sec["labels"][nr - 1:], grid.labels.T)
    assert _on_half_cells(sec["runs"][..., 0], 0.0, h)


def _label_box(labels, node0, h):
    """(lo, hi) per axis of the nodes any label occupies, +/- h/2."""
    idx = np.argwhere(labels > 0)
    n0 = np.asarray(node0, float)
    return n0 + (idx.min(0) - 0.5) * h, n0 + (idx.max(0) + 0.5) * h


def test_T4_the_3d_surface_bounds_the_labels_by_half_a_pitch():
    h = toy_decks.PITCH_MM
    for d in (toy_decks.deck("xyz_rf"), _volume_mirrored()):
        spec = _spec(d)
        grid = VS.preview_label_grid(spec)
        mesh, pooled = VS.surface_mesh(spec, grid)
        assert pooled is None
        lo, hi = _label_box(*grid.display_labels(), h)
        p = mesh["positions"]
        assert np.allclose(p.min(0), lo) and np.allclose(p.max(0), hi)
        assert set(np.unique(mesh["tri_label"])) == set(
            range(1, len(spec.geometry.electrodes) + 1))


# ------------------------------------------------------------------- T1
# an r-z section's vertical axis by the default radial choice: the signed x
_NAMES = {"rz": {"zr": ("z", "x"), "xy": ("x", "y")},
          "planar": {"xy": ("x", "y"), "zx": ("z", "x"), "zy": ("z", "y")},
          "volume": {"zx": ("z", "x"), "zy": ("z", "y"), "xy": ("x", "y")}}


@pytest.mark.parametrize("name", toy_decks.NAMES)
def test_T1_scene_before_a_solve_is_the_preview_raster(tmp_path, name):
    from ion_gym.physics.sim_build import (preview_masks3d,
                                           solved_field_key)
    from ion_gym.viz.viz_core import preview_metal_footprint
    s = _load(name, tmp_path)
    r = s.call("view.scene", {})
    assert s.build is None
    assert r["source"] == "preview" and r["stamp"] == "PREVIEW"
    assert r["pitch_mm"] == r["solve_pitch_mm"] == s.spec.geometry.mm_per_gu
    assert r["banner"] is None
    assert r["field_key"] == solved_field_key(s.spec)
    kind = r["deck_kind"]
    for v in r["views"]:
        assert v["enabled"] or v["reason"], v["id"]
        if v["id"] in _NAMES[kind]:
            assert (v["h_axis"]["name"], v["v_axis"]["name"]) == \
                _NAMES[kind][v["id"]]
            assert v["h_axis"]["unit"] == v["v_axis"]["unit"] == "mm"
    primary = next(v["id"] for v in r["views"] if v["primary"])
    sec = r["sections"][primary]
    if r["route"] in ("planar", "rz"):
        # metal where the core's preview footprint says, and each
        # electrode's label in the cell under its shape's center
        _xs, _ys, metal = preview_metal_footprint(s.spec)
        assert np.array_equal(sec["labels"] > 0, metal.T)
        h = s.spec.geometry.mm_per_gu
        x0, _x1, y0, _y1 = sec["extent_mm"]
        for i, el in enumerate(s.spec.geometry.electrodes, start=1):
            p = el.shapes[0].params
            cx = p.get("cx_mm", p.get("x_mm", 0) + p.get("width_mm", 0) / 2)
            cy = p.get("cy_mm", p.get("y_mm", 0) + p.get("height_mm", 0) / 2)
            assert sec["labels"][int((cy - y0) // h),
                                 int((cx - x0) // h)] == i, el.name
        if kind == "rz":
            assert r["views"][1]["reason"] == (
                "identical to the z–x section: the deck is axisymmetric")
    elif r["route"] == "stl2d":                 # the builder's voxelizer
        from ion_gym.physics.build_stl import stl_masks_2d
        want = np.zeros_like(sec["labels"])
        for i, m in stl_masks_2d(s.spec).items():
            want[m.T] = i
        assert np.array_equal(sec["labels"], want)
    else:
        masks, _h, _o, mirror = preview_masks3d(s.spec)
        assert mirror is None
        cut = next(v for v in r["views"] if v["id"] == primary)["cut"]
        k = int(round(cut["at_mm"] / s.spec.geometry.mm_per_gu))
        want = np.zeros_like(sec["labels"])
        for i, m in masks.items():
            want[m[:, k, :]] = i                        # z-x: rows x
        assert np.array_equal(sec["labels"], want)


def test_T1_scene_refusals_name_what_did_not_line_up(tmp_path):
    from ion_gym.engine import CommandRefused
    with pytest.raises(CommandRefused, match="no deck is loaded"):
        Session().call("view.scene", {})
    s = _load("rz", tmp_path)
    with pytest.raises(CommandRefused, match="no solved labels to draw: no "
                                             "field has been solved"):
        s.call("view.scene", {"source": "solved"})
    with pytest.raises(CommandRefused, match=r"no view \['zx'\] on this "
                                             r"deck; its views are"):
        s.call("view.scene", {"views": ["zx"]})
    with pytest.raises(CommandRefused, match="take no cut"):
        s.call("view.scene", {"cut_mm": {"x": 1.0}})
    # a cut is a number in mm: a bool, null, list or object is refused by
    # name, never a failure
    # (view.field takes the same cuts: test_T8 checks it on a solved deck)
    s3 = _load("xyz_rf", tmp_path)
    for bad in (True, None, [1], {"a": 1}, "1"):
        with pytest.raises(CommandRefused,
                           match="the x cut must be a number in mm"):
            s3.call("view.scene", {"cut_mm": {"x": bad}})


# ------------------------------------------------------------------- T2
def test_T2_scene_after_a_solve_is_the_builds_labels(solved):
    from ion_gym.physics.symmetry import mirror_unfold
    s = solved["rz_rf"]
    r = s.call("view.scene", {})
    assert r["source"] == "solved" and r["stamp"] == "SOLVER-DERIVED"
    assert np.array_equal(r["sections"]["zr"]["labels"],
                          mirror_unfold(np.asarray(s.build.model.ele), 1).T)
    again = s.call("view.scene", {"have": r["geometry_id"]})
    assert again["arrays_omitted"] and again["mesh3d"] is None
    assert "labels" not in again["sections"]["zr"]
    # a voltage leaves the geometry (and the arrays) as they are
    s.execute("drive.set_dc", {"electrode": "ring_01", "volts": 3.0})
    try:
        moved = s.call("view.scene", {"have": r["geometry_id"]})
        assert moved["source"] == "solved" and moved["arrays_omitted"]
        row = moved["electrodes"][0]
        assert row["dc_v"] == 3.0 and row["drives"]["kind"] == ["rf"]
        assert row["drives"]["rf_group"] == ["RFA"]
    finally:
        s.undo()


# ------------------------------------------------- stamp label (R14 Q4)
def test_stamp_label_says_the_metal_once_in_the_engines_words(solved,
                                                              tmp_path):
    """view.scene's stamp_label: the stamp in words, said once for every
    view, with what it means on hover; the views keep
    their stamps (captures and reports use them)."""
    import dataclasses
    r = solved["rz_rf"].call("view.scene", {})
    assert r["stamp"] == "SOLVER-DERIVED"
    assert r["stamp_label"] == dict(
        stamp="SOLVER-DERIVED", text="Metal: solved grid · h 0.5 mm",
        title="The metal every view draws is the solver's own grid (stamp "
              "SOLVER-DERIVED), at the pitch it solved on, h 0.5 mm.")
    s = _load("rz_rf", tmp_path)
    r = s.call("view.scene", {})
    assert r["stamp_label"] == dict(
        stamp="PREVIEW", text="Metal: before solving · h 0.5 mm",
        title="Not solved yet: the metal every view draws is the route's "
              "pre-solve raster (stamp PREVIEW), at the solve's pitch, h "
              "0.5 mm. Solve to draw the solved grid.")
    assert {v["stamp"] for v in r["views"]} == {"PREVIEW"}
    # a preview coarser than the solve: the pitch drawn, the solve's on
    # hover
    grid = dataclasses.replace(VS.preview_label_grid(s.spec), pitch_mm=1.0)
    coarse = VS.stamp_label(grid, r["views"])
    assert coarse["text"] == "Metal: before solving · h 1 mm"
    assert "(stamp PREVIEW), at h 1 mm, coarser than the solve's h 0.5 " \
           "mm." in coarse["title"]
    # a planar deck's extruded views are SCHEMATIC: said on hover
    p = _load("planar_rf", tmp_path).call("view.scene", {})
    extruded = [v["label"] for v in p["views"]
                if v["enabled"] and v["stamp"] == "SCHEMATIC"]
    assert len(extruded) >= 2
    assert p["stamp_label"]["text"] == "Metal: before solving · h 0.5 mm"
    assert p["stamp_label"]["title"].endswith(
        f" The {', '.join(extruded[:-1])} and {extruded[-1]} views draw the "
        f"section extruded over the declared axial extent (stamp "
        f"SCHEMATIC): the 2-D solve saw no axial structure.")
    with pytest.raises(ValueError, match="stamp 'MIXED' has no words"):
        VS.stamp_label(dataclasses.replace(grid, stamp="MIXED"), [])


# ------------------------------------------------------- drive fills
# The Teal–orange family's eight electrode fills, light and dark.
TEAL_ORANGE = {
    "light": ["#02948c", "#d35d31", "#ac43a5", "#8c8c06",
              "#ba73ea", "#a06604", "#03a14a", "#d74c82"],
    "dark": ["#06a89f", "#ef7926", "#9eb909", "#cd86fe",
             "#0bca86", "#fb75bb", "#b45bc8", "#7c9205"],
}


def test_drive_fills_are_sent_with_the_slot_rules(tmp_path):
    """view.scene sends each drive group's fill in every mode, the
    Teal–orange eight; slots 5-8 carry the long dash 7/3 for their edge,
    the ninth group takes the neutral, and every Colors choice targets the
    fill. Toy rz_rf, read only (no solve): a nine-phase wave on its six
    rings."""
    s = _load("rz_rf", tmp_path)
    rings = [e.name for e in s.spec.geometry.electrodes]
    s.execute("drive.build_tw", {"electrodes": rings, "n_phases": 9,
                                 "prefix": "PH"})
    r = s.call("view.scene", {})
    neutral = r["drives"]["none"]
    assert (neutral["light"], neutral["dark"]) == ("#484844", "#c3c2bc")
    tw = next(d for d in r["drives"]["dimensions"] if d["id"] == "tw_phase")
    assert [g["key"] for g in tw["groups"]] == [f"PH{k}" for k in range(9)]
    for k, g in enumerate(tw["groups"]):
        c = g["color"]
        assert "dark_sets" not in c, c
        if k < 8:
            assert g["slot"] == k + 1
            assert (c["light"], c["dark"]) == (TEAL_ORANGE["light"][k],
                                               TEAL_ORANGE["dark"][k])
            assert g["dash_px"] == ([7.0, 3.0] if k >= 4 else None), k
        else:
            assert g["slot"] is None and g["dash_px"] is None
            assert (c["light"], c["dark"]) == (neutral["light"],
                                               neutral["dark"])
    assert {c["target"] for c in r["electrode_colors"]["choices"]} == {"fill"}


# ------------------------------------------------------------------- T5
def test_T5_a_small_face_budget_pools_and_says_so(tmp_path):
    s = _load("xyz_rf", tmp_path)
    full = s.call("view.scene", {"views": ["3d"]})
    n = len(full["mesh3d"]["index"])
    assert full["pooled"] is None
    budget = n // 3
    r = s.call("view.scene", {"views": ["3d"], "face_budget": budget})
    p = r["pooled"]
    h = s.spec.geometry.mm_per_gu
    assert p["stride"] > 1 and p["budget"] == budget
    assert p["faces_before"] == n
    assert p["faces_after"] == len(r["mesh3d"]["index"]) <= budget
    assert p["pitch_mm"] == h and p["pooled_pitch_mm"] == h * p["stride"]
    assert f"{h:g} mm" in p["note"] and f"{h * p['stride']:g} mm" in p["note"]


# ------------------------------------------------------------------- T8
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_T8_capture_writes_a_png_and_names_its_renderer(solved, tmp_path):
    from pathlib import Path
    s = solved["rz_rf"]
    out = tmp_path / "views.png"
    r = s.execute("view.capture", {"path": str(out)})
    assert r["renderer"] == "matplotlib"
    assert r["path"] == str(out) and r["views"] == ["zr"]
    assert out.read_bytes()[:8] == PNG_SIGNATURE
    assert r["replaced"] is False
    # the same path again: written, and the result says it replaced a file
    over = s.execute("view.capture", {"path": str(out)})
    assert over["replaced"] is True and str(out) in over["note"]
    # dpi is a whole number from 1 to CAPTURE_DPI_MAX
    from ion_gym.engine import CommandRefused
    from ion_gym.viz.view_scene import CAPTURE_DPI_MAX
    for bad, why in ((CAPTURE_DPI_MAX + 1, "dpi must be 1 to"),
                     (0, "dpi must be 1 to"), (True, "must be an integer"),
                     (150.5, "must be an integer"),
                     ("150", "must be an integer")):
        with pytest.raises(CommandRefused, match=why):
            s.execute("view.capture", {"path": str(out), "dpi": bad})
    # view.field refuses a cut that is not a number, on a solved toy deck
    for bad in (True, None, [1], {"a": 1}):
        with pytest.raises(CommandRefused,
                           match="the x cut must be a number in mm"):
            solved["xyz_rf"].call("view.field", {"cut_mm": {"x": bad}})
    # no path: a new file in the session's figure folder
    s.figure_dir = tmp_path / "figures"
    try:
        again = s.execute("view.capture", {})
    finally:
        s.figure_dir = None
    p = Path(again["path"])
    assert p.parent == tmp_path / "figures"
    assert p.read_bytes()[:8] == PNG_SIGNATURE
    assert again["renderer"] == "matplotlib"


def test_capture_in_bugaloo_is_drawn_on_the_bugaloo_surface(solved,
                                                            tmp_path):
    """R13 Q4: a capture in Electric Bugaloo comes out as the views look,
    its note naming the theme; the renderer's style is put back after.
    Toy rz_rf, solved once by the module (no flight)."""
    import matplotlib.image as mpimg
    from ion_gym.viz import theme
    from ion_gym.viz import viz_core as V
    s = solved["rz_rf"]

    def corner(name, mode):
        r = s.execute("view.capture", {"path": str(tmp_path / name),
                                       "theme": mode})
        px = mpimg.imread(str(tmp_path / name))[2, 2, :3]
        return r, "#" + "".join(f"{round(float(v) * 255):02x}" for v in px)
    r, got = corner("b.png", "bugaloo")
    assert got == theme.tokens("bugaloo")["colors"]["surface"]
    assert r["theme"] == "bugaloo"
    assert "in the Electric Bugaloo theme" in r["note"]
    assert V.STYLE["mode"] == "light" and V.STYLE["metal"] == \
        theme.viz_style("light")["metal"]
    # light, the default, is the renderer's own look, as before
    light, got = corner("l.png", "light")
    assert got == "#ffffff" and "in the Light theme" in light["note"]


# ------------------------------------------------------------------- T9
def test_T9_capture_draws_the_views_field_layer_at_their_cuts(
        solved, tmp_path, monkeypatch):
    from ion_gym.viz import field_layer as FL
    from ion_gym.viz import viz_core
    s = solved["xyz_rf"]
    drawn = []
    real = viz_core.render_mpl

    def spy(sc, views=None, **kw):
        drawn.append((sc, list(views), kw["field"]))
        return real(sc, views=views, **kw)
    monkeypatch.setattr(viz_core, "render_mpl", spy)
    layer = {"quantity": "e_mag", "drive": "rf_peak", "lines": 6,
             "contours": True, "shading": True}
    cut = {"y": 6.0}
    r = s.execute("view.capture", {
        "path": str(tmp_path / "f.png"), "views": ["zx", "xy", "3d"],
        "cut_mm": cut, "field_layer": layer})
    sc, panels, field_on = drawn[-1]
    assert r["views"] == ["zx", "xy"] and panels == ["xz", "xy"] and field_on
    assert [x["id"] for x in r["left_out"]] == ["3d"]
    # each panel's field: view.field's node values on the view's cut, at
    # view.field's levels
    want = s.call("view.field", {k: layer[k] for k in
                                 ("quantity", "drive", "lines")}
                  | {"cut_mm": cut, "views": ["zx", "xy"]})
    levels = tuple(want["lines"]["levels"])
    slabs = {f.plane: f for f in sc.fields}
    assert set(slabs) == {"xz", "xy"}
    for vid, panel in (("zx", "xz"), ("xy", "xy")):
        np.testing.assert_array_equal(slabs[panel].values,
                                      want["views"][vid]["values"])
        assert slabs[panel].levels == levels
    assert slabs["xz"].at == want["views"]["zx"]["cut"]["at_mm"] == 6.0
    # the metal is cut where the views cut it
    assert {m.plane: m.at for m in sc.metal}["xz"] == 6.0
    q = FL.QUANTITIES["e_mag"]
    for words in (q["legend"], "Shading is not drawn", "3-D:",
                  "y = 6 mm (node 12)", "Not drawn:"):
        assert words in r["note"]
    # without the layer: no field, and the note says so
    off = s.execute("view.capture", {"path": str(tmp_path / "g.png"),
                                     "views": ["zx", "xy"]})
    assert drawn[-1][2] is False
    assert "field: not drawn (the field layer is off)" in off["note"]


# ------------------------------------------------------------------- T10
@pytest.fixture(scope="module")
def rz_flown(tmp_path_factory):
    """The toy r-z lens solved and flown once: six ions, seed 7 (the disc
    source puts some of them below the axis, recorded y < 0)."""
    s = _load("rz", tmp_path_factory.mktemp("rz_flown"))
    s.execute("field.solve", {})
    s.execute("source.set", {"n_ions": 6})
    s.execute("source.set_seed", {"seed": 7})
    s.execute("fly.run", {})
    return s


@pytest.mark.parametrize("radial", ["signed", "r"])
def test_T10_rz_capture_speaks_the_view_table(rz_flown, tmp_path,
                                              monkeypatch, radial):
    """view.capture on the toy r-z lens, read off the figure itself, in
    each radial choice: the panel is titled and labeled as the view
    table's axial section under the choice (z–x section under Signed,
    z–r section under r) with the choice's vertical axis; the paths are
    drawn at the signed y (some below the axis) or at r >= 0; and the
    caption names the field in the words of its color bar, with no fill
    the outlines do not have."""
    from ion_gym.viz import viz_core
    s = rz_flown
    drawn = []
    real = viz_core.render_mpl

    def spy(sc, views=None, **kw):
        fig = real(sc, views=views, **kw)
        drawn.append((sc, fig))
        return fig
    monkeypatch.setattr(viz_core, "render_mpl", spy)
    args = {"path": str(tmp_path / "rz.png"),
            "field_layer": {"contours": True}}
    if radial != VS.DEFAULT_RADIAL:
        args["radial"] = radial
    r = s.execute("view.capture", args)
    sc, fig = drawn[-1]
    assert r["views"] == ["zr"]
    row = next(v for v in VS.view_rows("rz", radial) if v.id == "zr")
    assert row.v == VS.RZ_RADIAL[radial].axis
    ax = next(a for a in fig.axes if a.get_title())
    assert ax.get_title() == row.label == VS.RZ_RADIAL[radial].section_label
    assert ax.get_xlabel() == f"{row.h.name} ({VS.VIEW_UNIT})"
    assert ax.get_ylabel() == f"{row.v.name} ({VS.VIEW_UNIT})"
    # the paths: the lines drawn with the legibility ring (draw_view's
    # path effect), at the signed y or at r = sqrt(y² + z²); the recorded
    # y is signed either way
    paths = [ln for ln in ax.get_lines() if ln.get_path_effects()]
    assert len(paths) == 6
    assert min(float(np.min(p[:, 1])) for rr in sc.rays for p in rr.paths) < 0
    lowest = min(float(np.min(ln.get_ydata())) for ln in paths)
    if radial == "r":
        assert lowest >= 0
    else:
        assert lowest < 0
    # the caption and the color bar name the one quantity the field drew;
    # the caption first says what the metal's colors mean (the View's Draw
    # and Colors, as the capture drew them)
    bars = [a.get_ylabel() for a in fig.axes if a is not ax]
    assert bars == [sc.fields[0].quantity]
    caption = [t.get_text() for t in fig.texts if "contours = " in t.get_text()]
    assert sc.metal_basis.startswith("metal: ")
    assert caption == [f"{sc.metal_basis}  |  contours = {bars[0]}"]
    assert not any("fill = DC" in t.get_text() for t in fig.texts)
    assert "labels the r-z plane" not in r["note"]


# ------------------------------------------------------------------- T11
def test_T11_rz_radial_choice_places_every_path(rz_flown, tmp_path):
    """The radial choice on the toy r-z lens (the T10 flight): view.scene
    offers it in the table's words and names the z–r section's vertical
    axis by it; view.paths draws the section at the signed y (negative
    where the ions are below the axis) or at r (none negative); view.density
    bins where the paths are drawn, per section cell either way; view.ion
    words a position in the same axes; the end-on and 3-D views do not
    change; a non-r-z deck refuses any choice but the default."""
    from ion_gym.engine import CommandRefused
    s = rz_flown
    menu = s.call("view.scene", {})["path_radial"]
    assert menu["default"] == menu["chosen"] == VS.DEFAULT_RADIAL == "signed"
    assert [c["id"] for c in menu["choices"]] == list(VS.RZ_RADIAL)
    run = s.runs[s.active]
    yi = list(run.cols).index("y")
    assert min(float(res.traj[:, yi].min()) for res in run.results) < 0
    for radial in VS.RZ_RADIAL:
        want = VS.RZ_RADIAL[radial]
        args = {} if radial == VS.DEFAULT_RADIAL else {"radial": radial}
        scene = s.call("view.scene", args)
        zr = next(v for v in scene["views"] if v["id"] == "zr")
        assert zr["v_axis"] == want.axis.as_dict()
        assert zr["v_axis"]["name"] == {"signed": "x", "r": "r"}[radial]
        # the section's title follows the choice, and so does the reason
        # the end-on z–y view is not drawn
        title = {"signed": "z–x section", "r": "z–r section"}[radial]
        assert zr["label"] == want.section_label == title
        zy = next(v for v in scene["views"] if v["id"] == "zy")
        assert zy["reason"] == (f"identical to the {title}: the deck is "
                                f"axisymmetric")
        assert want.paths_note in zr["note"]
        assert scene["path_radial"]["chosen"] == radial
        end_on = next(v for v in scene["views"] if v["id"] == "xy")
        assert (end_on["h_axis"]["channel"], end_on["v_axis"]["channel"]) \
            == ("y", "z")
        p = s.call("view.paths", args)
        assert p["radial"] == radial
        assert p["views"]["zr"] == {"h": "x", "v": want.axis.channel}
        assert p["views"]["xy"] == {"h": "y", "v": "z"}
        assert p["views"]["3d"] == {"x": "x", "y": "y", "z": "z"}
        pos = p["positions"].astype(float)
        if radial == "r":
            r = p["derived"]["r"].astype(float)
            assert np.allclose(r, np.hypot(pos[:, 1], pos[:, 2]), rtol=1e-6)
            assert r.min() >= 0
        else:
            assert "r" not in p["derived"]
            assert pos[:, 1].min() < 0
        d = s.call("view.density", args)["views"]["zr"]
        lo = d["extent_mm"][2]
        assert (lo == 0.0) if radial == "r" else (lo < 0)
        assert "not divided by r" in d["normalization"]
        assert want.paths_note in d["normalization"]
        born = s.call("view.ion", dict(args, ion=0))["born"]["text"]
        assert f", {want.axis.name} " in born
    planar = _load("planar_rf", tmp_path)
    assert planar.call("view.scene", {})["path_radial"] is None
    with pytest.raises(CommandRefused, match="applies to r-z decks"):
        planar.call("view.scene", {"radial": "r"})


# ------------------------------------------------------------------- T12
def _signed_quadrupole():
    """The toy 3-D quadrupole in a signed frame: origin_mm (-5, -5), the
    rods and the source moved with it, so the axis is at x = y = 0."""
    d = toy_decks.deck("xyz_rf")
    g = d["geometry"]
    g["origin_mm"] = [-5.0, -5.0]
    for e in g["electrodes"]:
        for sh in e["shapes"]:
            sh["cx_mm"] -= 5.0
            sh["cy_mm"] -= 5.0
    d["source"]["x0_mm"] -= 5.0
    d["source"]["y0_mm"] -= 5.0
    d["bounds"].update(x_min=-5.0, x_max=5.0, y_min=-5.0, y_max=5.0)
    return d


def test_T12_capture_cuts_the_metal_where_the_views_cut(tmp_path,
                                                        monkeypatch):
    """view.capture cuts the metal where the views cut and titles each
    panel with the view's own cut text: a 3-D deck with a signed origin
    (toy quadrupole at origin (-5, -5)), each panel's metal at its view's
    cut; a planar deck's axial panel, the section's labels along the cut
    line extruded (toy planar quadrupole: at y = 5 mm the line crosses the
    x rods and the gap between them, where a projection along y would
    show the y rods), not every electrode's extrusion projected."""
    from ion_gym.viz import viz_core
    drawn = []
    real = viz_core.render_mpl

    def spy(sc, views=None, **kw):
        fig = real(sc, views=views, **kw)
        drawn.append((sc, fig))
        return fig
    monkeypatch.setattr(viz_core, "render_mpl", spy)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(_signed_quadrupole())})
    s.execute("field.solve", {})
    cut = {"y": 1.0}
    s.execute("view.capture", {"path": str(tmp_path / "q.png"),
                               "views": ["zx", "xy"], "cut_mm": cut})
    views = {v["id"]: v for v in s.call("view.scene", {"cut_mm": cut})[
        "views"]}
    sc, fig = drawn[-1]
    at = {m.plane: m.at for m in sc.metal}
    assert at["xz"] == views["zx"]["cut"]["at_mm"] == 1.0
    assert at["xy"] == views["xy"]["cut"]["at_mm"]
    titles = [a.get_title() for a in fig.axes if a.get_title()]
    for vid in ("zx", "xy"):
        assert any(f"slice at {views[vid]['cut']['text']}" in t
                   for t in titles), (vid, titles)
    # the planar axial cut
    p = _load("planar_rf", tmp_path)
    p.execute("field.solve", {})
    p.execute("view.capture", {"path": str(tmp_path / "p.png"),
                               "views": ["xy", "zx"], "cut_mm": {"y": 5.0}})
    sc = drawn[-1][0]
    line = {m.plane: m for m in sc.metal}["xz"]
    grid = VS.solved_label_grid(p.spec, p.build.model)
    k = int(round((5.0 - grid.node0_mm[1]) / grid.pitch_mm))
    ele = np.asarray(p.build.model.ele)
    assert line.at == 5.0
    np.testing.assert_array_equal(line.values[:, 0], ele[:, k])
    np.testing.assert_array_equal(line.values[:, 1], ele[:, k])
    centre = int(round((5.0 - grid.node0_mm[0]) / grid.pitch_mm))
    assert line.values[centre, 0] == 0 and line.values[:, 0].max() > 0


def test_T12_deck_scheme_names_rz_electrodes_on_their_metal():
    """deck_scheme_figure on the toy r-z lens: each electrode's name sits
    on its solved half (r >= its inner radius), not on the axis between
    the mirrored halves."""
    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.viz.deck_scheme import deck_scheme_figure
    d = toy_decks.deck("rz")
    spec = SimSpec.from_dict(json.loads(json.dumps(d)))
    fig = deck_scheme_figure(spec, [("geometry", "electrodes", 0)],
                             births=False)
    inner = {e["name"]: e["shapes"][0]["y_mm"]
             for e in d["geometry"]["electrodes"]}
    named = {t.get_text(): t.get_position()[1] for t in fig.axes[1].texts
             if t.get_text() in inner}
    assert set(named) == set(inner)
    for name, y in named.items():
        assert y >= inner[name], (name, y)


# ------------------------------------------------------------------- T13
def test_T13_capture_text_scale_sizes_the_figure_and_says_so(
        solved, tmp_path, monkeypatch):
    from ion_gym.engine import CommandRefused
    from ion_gym.viz import viz_core
    s = solved["rz_rf"]
    figs = []
    real = viz_core.render_mpl

    def spy(sc, views=None, **kw):
        figs.append(real(sc, views=views, **kw))
        return figs[-1]
    monkeypatch.setattr(viz_core, "render_mpl", spy)

    def capture(scale):
        r = s.execute("view.capture", {
            "path": str(tmp_path / f"t{scale}.png"), "text_scale": scale,
            "field_layer": {"contours": True}})
        fig = figs[-1]
        ax = next(a for a in fig.axes if a.get_title())
        bar = next(a for a in fig.axes if a is not ax)
        return r, fig, ax, bar

    r, fig, ax, bar = capture(1.5)
    want = {"title": 19.5, "axis_label": 18.0, "tick": 15.0,
            "annotation": 13.5}
    assert r["text"] == {"scale": 1.5, "sizes_pt": want}
    assert ("text scale 1.50: title 19.5 pt, axis labels 18 pt, ticks 15 "
            "pt, legend 13.5 pt") in r["note"]
    # the figure's own sizes: the title is the first figure text
    assert fig.texts[0].get_fontsize() == 19.5
    assert ax.get_title() and ax.title.get_fontsize() == 18.0
    assert ax.xaxis.label.get_fontsize() == ax.yaxis.label.get_fontsize() \
        == 18.0
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {15.0}
    assert [{t.get_fontsize() for t in leg.get_texts()}
            for leg in fig.legends] == [{13.5}]
    # the renderer's own color bar sizes (label 8, ticks 7) times 1.5
    assert bar.yaxis.label.get_fontsize() == 12.0
    assert {t.get_fontsize() for t in bar.get_yticklabels()} == {10.5}
    # the picture's size does not follow the text
    base, _f, _a, _b = capture(1.0)
    assert fig.get_size_inches().tolist() \
        == figs[-1].get_size_inches().tolist()
    assert base["text"]["sizes_pt"] == {"title": 13, "axis_label": 12,
                                        "tick": 10, "annotation": 9}
    # 0.8: the ticks (8) and the legend (7.2) are held at the 9 pt floor
    low, _fig, ax, _bar = capture(0.8)
    assert low["text"]["sizes_pt"] == {"title": 10.4, "axis_label": 9.6,
                                       "tick": 9, "annotation": 9}
    assert "ticks and legend held at the 9 pt floor" in low["note"]
    assert {t.get_fontsize() for t in ax.get_xticklabels()} == {9}
    with pytest.raises(CommandRefused, match=r"text_scale must be 0\.8 to "
                                             r"2\.0 .*got 2\.5"):
        s.execute("view.capture", {"path": str(tmp_path / "x.png"),
                                   "text_scale": 2.5})


# ------------------------------------------------------------------- T14
def _captured(s, tmp_path, monkeypatch, scale, name):
    """(result, figure, renderer) of a view.capture at text scale `scale`
    with the views' contours, the figure drawn again on an Agg canvas so
    its text can be measured where render_mpl placed it. The metal is drawn
    As solved, the figure these measurements were laid out on (As designed
    stamps the title SCHEMATIC, a second title line at large text)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from ion_gym.viz import viz_core
    figs = []
    real = viz_core.render_mpl

    def spy(sc, views=None, **kw):
        figs.append(real(sc, views=views, **kw))
        return figs[-1]
    monkeypatch.setattr(viz_core, "render_mpl", spy)
    r = s.execute("view.capture", {
        "path": str(tmp_path / f"{name}.png"), "text_scale": scale,
        "field_layer": {"contours": True}, "draw": "as_solved"})
    fig = figs[-1]
    FigureCanvasAgg(fig)
    fig.canvas.draw()
    return r, fig, fig.canvas.get_renderer()


def test_T14_capture_wraps_the_color_bar_label_to_the_bar(solved, tmp_path,
                                                         monkeypatch):
    """Capture's color bar label (toy rz_rf, solved): one line beside the
    bar at 1.0; at 2.0, longer than the bar, it breaks between words into
    as many lines as keep each within the bar's height; its words and size
    unchanged."""
    from ion_gym.viz import viz_core
    s = solved["rz_rf"]
    for scale, lines in ((1.0, 1), (2.0, 2)):
        _r, fig, rnd = _captured(s, tmp_path, monkeypatch, scale,
                                 f"bar{scale}")
        (bar,) = [a for a in fig.axes
                  if a.yaxis.label.get_gid() == viz_core._CBAR_LABEL_GID]
        lab = bar.yaxis.label
        text = lab.get_text()
        assert text.split() == "Potential φ at RF peak (V)".split()
        assert len(text.split("\n")) == lines, text
        assert lab.get_fontsize() == 8 * scale
        assert (lab.get_window_extent(rnd).height
                <= bar.get_window_extent(rnd).height)


# ------------------------------------------------------------------- T15
def _station_at(s, pos_mm):
    """Move the toy rz detector to pos_mm (station.set; undone by the
    caller), its other fields as the deck holds them."""
    s.execute("station.set", {
        "name": "detector", "kind": "detect", "on_hit": "pass", "axis": "x",
        "pos_mm": pos_mm, "window": {"y": [-3.0, 3.0], "z": [-3.0, 3.0]}})


def _mark_texts(fig):
    (ax,) = [a for a in fig.axes if a.get_title()]
    return ax, {t.get_gid(): t for t in ax.texts
                if str(t.get_gid() or "").startswith("ig-mark|")}


def test_T15_capture_places_a_station_name_beside_its_line(
        solved, tmp_path, monkeypatch):
    """Capture's station and bound names (toy rz, solved: the detector at
    x = 19 mm, the bound at x = +20). The station's name ends the overlap
    gap (_MARK_GAP_PT) left of its line, as the bound's name and the views'
    mark names do, inside the panel at 1.0 and 2.0; it touches nothing, so
    both names are drawn and nothing is said. Moved to x = 0.5 mm, where
    ending at its line would cross the panel's left edge, the name starts
    at its line instead. Moved to x = 19.75 mm, the bound's name would
    touch the station's, kept first, so it is left out and the note's Drawn
    part ends by naming it, as the views leave a name out. A deck whose
    names do not touch (toy rz_rf: the bound alone) draws every name and
    says nothing."""
    from ion_gym.viz import viz_core
    s = solved["rz"]
    for scale in (1.0, 2.0):
        r, fig, rnd = _captured(s, tmp_path, monkeypatch, scale,
                                f"marks{scale}")
        ax, marks = _mark_texts(fig)
        assert {g: t.get_visible() for g, t in marks.items()} == {
            "ig-mark|station|detector": True, "ig-mark|bound|x=+20": True}
        name = marks["ig-mark|station|detector"]
        bb = name.get_window_extent(rnd)
        line = ax.transData.transform((toy_decks.RZ_DETECTOR_MM, 0.0))[0]
        gap = viz_core._MARK_GAP_PT * fig.dpi / 72.0
        assert name.get_horizontalalignment() == "right"
        assert abs(bb.x1 - (line - gap)) < 1.0, (bb.x1, line, gap)
        assert bb.x0 >= ax.get_window_extent(rnd).x0
        assert bb.x1 <= ax.get_window_extent(rnd).x1
        assert not any("left out where" in d for d in r["drawn"])
    _station_at(s, 0.5)
    try:
        _r, fig, rnd = _captured(s, tmp_path, monkeypatch, 2.0, "left")
        ax, marks = _mark_texts(fig)
        name = marks["ig-mark|station|detector"]
        bb = name.get_window_extent(rnd)
        line = ax.transData.transform((0.5, 0.0))[0]
        assert name.get_horizontalalignment() == "left"
        assert abs(bb.x0 - (line + gap)) < 1.0, (bb.x0, line, gap)
        assert bb.x0 >= ax.get_window_extent(rnd).x0
    finally:
        s.execute("session.undo", {})
    _station_at(s, 19.75)
    try:
        r, fig, _rnd = _captured(s, tmp_path, monkeypatch, 1.0, "touch")
        _ax, marks = _mark_texts(fig)
        assert {g: t.get_visible() for g, t in marks.items()} == {
            "ig-mark|station|detector": True, "ig-mark|bound|x=+20": False}
        want = "names left out where they would overlap: bound x=+20"
        assert r["drawn"][-1] == want
        assert f"{want}. Not drawn: " in r["note"]
    finally:
        s.execute("session.undo", {})
    r, fig, _rnd = _captured(solved["rz_rf"], tmp_path, monkeypatch, 2.0,
                             "marks_rf")
    (ax,) = [a for a in fig.axes if a.get_title()]
    assert [(t.get_gid(), t.get_visible()) for t in ax.texts
            if str(t.get_gid() or "").startswith("ig-mark|")] \
        == [("ig-mark|bound|x=+20", True)]
    assert not any("left out where" in d for d in r["drawn"])


# ------------------------------------------------------------- default cut
def test_a_slice_that_crosses_no_metal_stays_and_says_so(solved, tmp_path):
    """A slice stays where it was put (the default through the ion source,
    or the slice the person set), whether or not it crosses metal: nothing
    moves it to the metal. On the toy r-z lens's end-on cut (rz_end_on
    'cut'; preview labels, then the solved ones; metal from x = 4 to 16
    mm): through the source at x = 1 mm, a plane with no metal, the cut
    stays at node 2 and states one view advisory naming the view, the
    slice's position, where it looked and what it found; a slice set at
    1.5 mm the same, 'as set'; a slice through metal states none; a
    source outside the domain is cut at the nearest edge, which the
    advisory says, with what it found. The advisories are said once
    (view_scene.view_advisories)."""
    def end_on(s, args=None):
        r = s.call("view.scene", {"rz_end_on": "cut", **(args or {})})
        (v,) = [v for v in r["views"] if v.get("cut")]
        return r, v, v["cut"]
    s = _load("rz", tmp_path)            # source at x = 1 mm: no metal there
    r, v, c = end_on(s)
    assert (c["node"], c["at_mm"], c["why"], c["crosses_metal"],
            c["moved"]) == (2, 1.0, "through the source position", False,
                            None)
    head = f"{v['label']} · {c['name']}"
    want = (f"{head} = 1 mm (through the ion source): this slice crosses no "
            f"metal")
    assert c["advisory"] == want
    assert r["advisories"] == [dict(text=want, level="advisory",
                                    scope="view", label="View", view=v["id"])]
    r, v, c = end_on(s, {"cut_mm": {"x": 1.5}})
    assert (c["node"], c["why"]) == (3, "as asked")
    assert [a["text"] for a in r["advisories"]] == [
        f"{head} = 1.5 mm (as set): this slice crosses no metal"]
    s.execute("source.set", {"x0_mm": 10.0})     # a plane with metal
    r, v, c = end_on(s)
    assert (c["node"], c["crosses_metal"], c["advisory"]) == (20, True, None)
    assert r["advisories"] == []
    s.execute("source.set", {"x0_mm": -5.0})     # outside: its edge has none
    r, v, c = end_on(s)
    edge = ("the ion source (at -5 mm) is outside the domain, so the slice "
            "is at its nearest edge")
    assert (c["node"], c["at_mm"], c["why"], c["moved"]) == (0, 0.0, edge,
                                                             edge)
    assert [a["text"] for a in r["advisories"]] == [
        f"{head} = 0 mm: {edge}; this slice crosses no metal"]
    # the solved labels, by every caller of the rule
    f = solved["rz"].call("view.field", {})
    (c,) = [v["cut"] for v in f["views"].values() if v.get("cut")]
    assert (c["node"], c["advisory"]) == (2, want)
    # one advisory per text, the first view's
    assert VS.view_advisories([("a", "t"), ("b", "t"), ("c", None)]) == [
        dict(VS.VIEW_ADVISORY, text="t", view="a")]


# ------------------------------------------------------------------- T16
def test_T16_a_cut_asked_outside_the_domain_is_drawn_at_its_nearest_edge(
        solved, tmp_path):
    """A cut asked outside the domain (toy xyz_rf, 6 mm deep: -0.25 to
    6.25 mm on z) is drawn at the nearest edge node, never refused, and its
    advisory says what was asked; a cut inside, or one not asked, has none
    (the rods run the whole depth, so every z slice crosses metal).
    The one rule (resolve_cuts) holds for view.scene before a solve and for
    view.field, view.probe and view.capture after one."""
    note_hi = ("the slice asked (9 mm) is outside the domain (-0.25 to 6.25 "
               "mm), so it is at the domain's nearest edge")

    def z_cut(r):
        (c,) = {json.dumps(v["cut"], sort_keys=True) for v in r["views"]
                if v.get("cut") and v["cut"]["axis"] == "z"}
        return json.loads(c)
    # the advisory leads with its view: the z slice is the x–y end-on view's
    led = f"x–y end-on · z = 6 mm: {note_hi}"
    s = _load("xyz_rf", tmp_path)
    r = s.call("view.scene", {"cut_mm": {"z": 9.0}})
    hi = z_cut(r)
    assert (hi["node"], hi["at_mm"], hi["advisory"]) == (12, 6.0, led)
    assert hi["why"] == hi["moved"] == note_hi
    assert hi["text"] == "z = 6 mm (node 12)"
    assert [a["text"] for a in r["advisories"]] == [led]
    lo = z_cut(s.call("view.scene", {"cut_mm": {"z": -3.0}}))
    assert (lo["node"], lo["at_mm"]) == (0, 0.0)
    assert lo["advisory"].startswith("x–y end-on · z = 0 mm: the slice "
                                     "asked (-3 mm) is outside")
    inside = z_cut(s.call("view.scene", {"cut_mm": {"z": 3.0}}))
    assert (inside["node"], inside["why"], inside["advisory"]) == (
        6, "as asked", None)
    assert z_cut(s.call("view.scene", {}))["advisory"] is None
    # the same rule for every caller, after a solve
    sv = solved["xyz_rf"]
    f = sv.call("view.field", {"cut_mm": {"z": 9.0}})
    (fc,) = {v["cut"]["advisory"] for v in f["views"].values()
             if v.get("cut") and v["cut"]["axis"] == "z"}
    assert fc == led
    p = sv.call("view.probe", {"view": "xy", "h_mm": 5.0, "v_mm": 5.0,
                               "cut_mm": {"z": 9.0}})
    assert p["deck_point"]["z"] == 6.0 and led in p["lines"]
    cap = sv.execute("view.capture", {"path": str(tmp_path / "edge.png"),
                                      "views": ["xy", "zx"],
                                      "cut_mm": {"z": 9.0}})
    assert led in cap["drawn"] and f"; {led}; " in cap["note"]


# ------------------------------------------------- R22: picked colors
def _each_of(r):
    """{electrode name: its Each color} of a view.scene answer."""
    return {e["name"]: e["colors"]["each"] for e in r["electrodes"]}


def _groups_of(r, dim):
    """{group key: group} of one drive dimension of a view.scene answer."""
    (d,) = [d for d in r["drives"]["dimensions"] if d["id"] == dim]
    return {g["key"]: g for g in d["groups"]}


def test_picks_are_put_on_the_entries_they_name(tmp_path):
    """view.scene's picks (toy rz_rf, read only, no solve): under Each electrode a family slot, the neutral and a custom
    color each become that electrode's color, own and marked '· your
    color' (the slot in the theme's version in every mode, the neutral the
    viewer's in force, the custom drawn as given in every mode); a group's
    pick colors that group under its drive choice; every other entry keeps
    its color and words. Each pick is stated (a custom color with its
    checks), counted and offered as Reset colors (n); the DC voltage legend
    says the picks are kept; nothing is dropped."""
    from ion_gym.viz import theme
    s = _load("rz_rf", tmp_path)
    base = s.call("view.scene", {})
    pal = theme.drive_colors(theme.drive_slot_count())
    picks = [dict(choice="each", key="ring_02", slot=5),
             dict(choice="each", key="ring_03", neutral=True),
             dict(choice="each", key="ring_04", color="#D9A21B"),
             dict(choice="rf_group", key="RFB", slot=7)]
    r = s.call("view.scene", {"picks": picks, "neutral": {"light": "pale"}})
    modes = theme.MODES
    each, was = _each_of(r), _each_of(base)
    assert {m: each["ring_02"][m] for m in modes} == {m: pal[4][m]
                                                      for m in modes}
    assert each["ring_02"]["token"] == pal[4]["token"]
    # the neutral in force: Pale gray in Light (asked), Dark's default
    assert (each["ring_03"]["light"], each["ring_03"]["dark"]) == (
        "#bdbcb7", "#c3c2bc")
    assert {m: each["ring_03"][m] for m in modes} == {
        m: r["drives"]["none"][m] for m in modes}
    assert {m: each["ring_04"][m] for m in modes} == {m: "#d9a21b"
                                                      for m in modes}
    for name in ("ring_02", "ring_03", "ring_04"):
        assert each[name]["own"] is True, name
        # the entry keeps its place: its slot and its dash
        assert (each[name]["slot"], each[name]["dash_px"]) == (
            was[name]["slot"], was[name]["dash_px"]), name
    for name in ("ring_01", "ring_05", "ring_06"):
        assert each[name] == was[name] and "own" not in each[name], name
    items = {it["name"]: it for it in
             r["electrode_colors"]["legends"]["each"]["items"]}
    for name, it in items.items():
        own = name in ("ring_02", "ring_03", "ring_04")
        assert (it["own"], it["text"]) == (
            own, f"{name} · your color" if own else name), name
        assert it["pick_title"] == f"{name}’s color"
    rfb, rfa = _groups_of(r, "rf_group")["RFB"], _groups_of(r, "rf_group")["RFA"]
    assert {m: rfb["color"][m] for m in modes} == {m: pal[6][m] for m in modes}
    assert (rfb["own"], rfb["text"]) == (True, f"{rfb['label']} · your color")
    old_rfa = _groups_of(base, "rf_group")["RFA"]
    assert (rfa["color"], rfa["own"], rfa["text"]) == (
        old_rfa["color"], False, rfa["label"])
    stated = r["electrode_colors"]["picks"]
    assert [(p["choice"], p["key"], p["source"], p["slot"])
            for p in stated["statements"]] == [
        ("each", "ring_02", "slot", 5), ("each", "ring_03", "neutral", None),
        ("each", "ring_04", "custom", None), ("rf_group", "RFB", "slot", 7)]
    assert [p["checks"] is not None for p in stated["statements"]] == [
        False, False, True, False]
    assert stated["counts"] == {"each": 3, "rf_group": 1}
    assert stated["reset"] == {"each": "Reset colors (3)",
                               "rf_group": "Reset colors (1)"}
    assert stated["dropped"] == []
    rf = theme.drive_dimensions()["rf_group"]
    assert r["electrode_colors"]["legends"]["dc_voltage"]["kept"] == (
        f"your colors under Each electrode and {rf} are kept; DC voltage "
        f"shows the scale")
    assert base["electrode_colors"]["legends"]["dc_voltage"]["kept"] is None


def test_a_pick_the_deck_no_longer_has_is_dropped_with_a_note(tmp_path):
    """A pick naming an electrode, a group or a drive choice the loaded
    deck does not have (the client keeps a pick across a new deck's
    names and Undo) is dropped with a note in the engine's words,
    never refused: the scene is drawn as with no pick, nothing counted.
    Toy rz_rf, then the toy r-z lens (entrance, centre, exit; no drive)
    asked for the ring stack's picks; read only."""
    from ion_gym.engine.commands.view import _DIM_NOUN
    from ion_gym.viz import theme
    s = _load("rz_rf", tmp_path)
    picks = [dict(choice="each", key="ring_02", slot=2),
             dict(choice="rf_group", key="RFA", color="#000000"),
             dict(choice="rf_group", key="RFC", slot=1)]
    kept = s.call("view.scene", {"picks": picks})["electrode_colors"]["picks"]
    assert [(d["choice"], d["key"]) for d in kept["dropped"]] == [
        ("rf_group", "RFC")]
    assert kept["dropped"][0]["text"] == (
        f"RFC: no {_DIM_NOUN['rf_group']} of that name; its color is kept, "
        f"not drawn")
    assert kept["counts"] == {"each": 1, "rf_group": 1}
    s.execute("deck.load", {"path": str(toy_decks.write("rz", tmp_path))})
    base = s.call("view.scene", {})
    r = s.call("view.scene", {"picks": picks})
    rf = theme.drive_dimensions()["rf_group"]
    stated = r["electrode_colors"]["picks"]
    assert stated["dropped"] == [
        dict(choice="each", key="ring_02",
             text="ring_02: no electrode of that name; its color is kept, "
                  "not drawn"),
        dict(choice="rf_group", key="RFA",
             text=f"RFA under {rf}: the deck has no {rf} to color by; its "
                  f"color is kept, not drawn"),
        dict(choice="rf_group", key="RFC",
             text=f"RFC under {rf}: the deck has no {rf} to color by; its "
                  f"color is kept, not drawn")]
    assert (stated["statements"], stated["counts"], stated["reset"]) == (
        [], {}, {})
    assert _each_of(r) == _each_of(base)
    assert r["electrode_colors"]["legends"] == base["electrode_colors"][
        "legends"]


@pytest.mark.parametrize("picks, words", [
    ({"choice": "each", "key": "ring_02", "slot": 1},
     "argument 'picks' must be list, got dict"),
    (["ring_02"], "pick 1 is 'ring_02', not {choice, key, ...}"),
    ([{"choice": "each", "key": "ring_02", "slot": 1, "size": 2}],
     "pick 1 has ['size']; a pick is {choice, key}"),
    ([{"choice": "dc_voltage", "key": "ring_02", "slot": 1}],
     "pick 1: DC voltage takes no pick"),
    ([{"choice": "fate", "key": "ring_02", "slot": 1}],
     "pick 1: choice 'fate' is not one a pick applies to"),
    ([{"choice": "each", "key": "", "slot": 1}],
     "pick 1: key '' names no electrode"),
    ([{"choice": "each", "key": "ring_02"}],
     "pick 1 ('ring_02') takes one of ['slot', 'neutral', 'color'], got none"),
    ([{"choice": "each", "key": "ring_02", "slot": 1, "color": "#000000"}],
     "pick 1 ('ring_02') takes one of ['slot', 'neutral', 'color'], got "
     "['slot', 'color']"),
    ([{"choice": "each", "key": "ring_02", "slot": 9}],
     "pick 1 ('ring_02'): slot 9 is outside 1 to 8"),
    ([{"choice": "each", "key": "ring_02", "slot": True}],
     "pick 1 ('ring_02'): slot True is outside 1 to 8"),
    ([{"choice": "each", "key": "ring_02", "neutral": False}],
     "pick 1 ('ring_02'): neutral is true"),
    ([{"choice": "each", "key": "ring_02", "color": "red"}],
     "pick 1 ('ring_02'): color 'red' is not #rrggbb"),
    ([{"choice": "each", "key": "ring_02", "slot": 1},
      {"choice": "each", "key": "ring_02", "color": "#000000"}],
     "pick 2: a second pick for 'ring_02' under 'each'; one pick per entry"),
])
def test_a_malformed_pick_is_refused_naming_it(tmp_path, picks, words):
    """A malformed pick is refused by view.scene in words that name it
    (a pick is {choice, key} and one of slot 1-8, neutral true or a
    #rrggbb color; DC voltage takes none; one pick per entry). Toy rz_rf,
    read only."""
    from ion_gym.engine import CommandRefused
    s = _load("rz_rf", tmp_path)
    with pytest.raises(CommandRefused) as e:
        s.call("view.scene", {"picks": picks})
    assert str(e.value).startswith("view.scene: ")
    assert words in str(e.value)
