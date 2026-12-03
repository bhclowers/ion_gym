"""Hover, picking and capped cuts in the views, on toy decks of tests/support/toy_decks.py: the 3-D quadrupole and
the r-z RF ring stack solved once per module, the r-z lens flown once.

  P1  view.probe: the value is the solved field interpolated linearly
      between the nodes around the point (at a node, the node's own value,
      the field layer's); |E| from the interpolated components; the
      electrode at the point; refusals by name;
  P2  view.ion: born and ended are the first and last records; an
      electrode is named only for a metal fate whose end point lies in its
      solved metal; view.paths sends each record's time;
  P3  view.ion names the electrode of a strike at a half-node tie by the
      kernel's own metal test, and view.probe finds that metal there by
      the same test; fate 0 reads "struck metal";
  P4  view.probe's node readout rounds a half-node tie up, as the kernel's
      metal test, so the node it names and in_metal agree;
  P5  a 3-D probe is in metal by the drawn node, with a Flight row when
      the flight's eight-node test would not strike there;
  C1  view.scene cut3d: the surface keeps the label cells on one side,
      ends at the cut node, and is capped with the section at that node
      (each label's cells and staircase); refusals by name; the cut is in
      geometry_id;
  C2  the r-z opening: quarter, half and none sweep from 90, 180 and 0
      degrees; none has no cut faces; the electrodes' drives in words;
  D1  the electrode card's Design row: each declared shape's type and
      extent (an STL electrode's mesh), above Solved, in its form;
  E1  an r-z end-on view's hover: every ring's label in axial order and
      the note while the view stacks every axial node.
"""
import copy
import json
import re

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import view_scene as VS
from tests.support import toy_decks


def _solved(tmp_path_factory, name):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        name, tmp_path_factory.mktemp("toys")))})
    s.execute("field.solve")
    return s


@pytest.fixture(scope="module")
def quad(tmp_path_factory):
    return _solved(tmp_path_factory, "xyz_rf")


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    return _solved(tmp_path_factory, "rz_rf")


@pytest.fixture(scope="module")
def lens(tmp_path_factory):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        "rz", tmp_path_factory.mktemp("toys")))})
    s.execute("fly.run", {"workers": 1})
    return s


def _refused(text):
    return pytest.raises(CommandRefused, match=re.escape(text))


def _grid(s):
    return VS.solved_label_grid(s.spec, s.build.model)


def test_P1_probe_is_the_field_between_the_nodes(quad, stack, tmp_path):
    from scipy.interpolate import RegularGridInterpolator
    g = _grid(quad)
    phi = np.asarray(quad.build.model.potential_at_drive("rf_peak"), float)
    axes = [g.node_mm(i) for i in range(3)]
    # the z-x view cuts y at the source's node; a point between nodes
    zx = quad.call("view.probe", {"view": "zx", "h_mm": 3.1, "v_mm": 5.2})
    y = zx["deck_point"]["y"]
    want = RegularGridInterpolator(axes, phi)([[5.2, y, 3.1]])[0]
    assert zx["value"] == pytest.approx(want, rel=1e-12)
    assert zx["value_text"].startswith("φ = ") and "8 nodes" in zx["lines"][2]
    # at a node, the node's own value
    node = quad.call("view.probe", {"view": "zx", "h_mm": 3.0, "v_mm": 5.0})
    k = node["node"]["index"]
    assert node["value"] == pytest.approx(phi[tuple(k)], rel=1e-12)
    assert node["node"]["value"] == pytest.approx(phi[tuple(k)], rel=1e-12)
    # |E| from the interpolated components, never the interpolated |E|
    comps = quad.build.model.efield_at_drive("rf_peak")
    em = quad.call("view.probe", {"view": "zx", "h_mm": 3.1, "v_mm": 5.2,
                                  "quantity": "e_mag"})
    want = np.sqrt(sum(RegularGridInterpolator(axes, np.asarray(c, float))(
        [[5.2, y, 3.1]])[0] ** 2 for c in comps.values()))
    assert em["value"] == pytest.approx(want, rel=1e-12)
    # in metal: the electrode's card; in vacuum: none
    rod = quad.call("view.probe", {"view": "xy", "h_mm": 8.0, "v_mm": 5.0})
    assert rod["in_metal"] and rod["electrode"]["name"] == "rod_px"
    assert [r["label"] for r in rod["electrode"]["rows"]][-2:] == [
        "Solved", "Struck by"]
    assert rod["status"].startswith("view.probe: φ = ")
    gap = quad.call("view.probe", {"view": "xy", "h_mm": 5.0, "v_mm": 5.0})
    assert not gap["in_metal"] and gap["electrode"] is None
    # the r-z section reads r = |v| (the mirror)
    a = stack.call("view.probe", {"view": "zr", "h_mm": 6.3, "v_mm": 1.1})
    b = stack.call("view.probe", {"view": "zr", "h_mm": 6.3, "v_mm": -1.1})
    assert a["value"] == b["value"]
    with _refused("the 3-D view has no single point"):
        quad.call("view.probe", {"view": "3d", "h_mm": 0.0, "v_mm": 0.0})
    with _refused("is outside the view's domain"):
        quad.call("view.probe", {"view": "zx", "h_mm": 7.0, "v_mm": 5.0})
    with _refused("no view 'zr' on this deck"):
        quad.call("view.probe", {"view": "zr", "h_mm": 1.0, "v_mm": 1.0})
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("xyz_rf", tmp_path))})
    with _refused("view.probe: no field is solved in this session"):
        s.call("view.probe", {"view": "zx", "h_mm": 3.0, "v_mm": 5.0})


def _with_end(res, xyz, kind):
    r = copy.copy(res)
    r.summary = dict(res.summary, kind=kind, x_end=xyz[0], y_end=xyz[1],
                     z_end=xyz[2])
    return r


def test_P2_the_ion_card_and_the_struck_electrode(lens):
    run = lens.runs[lens.active]
    cols = list(run.cols)
    res = run.results[0]
    card = lens.call("view.ion", {"ion": res.index})
    t = np.asarray(res.traj, float)
    assert card["born"]["t"] == t[0, cols.index("t")]
    assert card["ended"]["x"] == t[-1, cols.index("x")]
    assert card["records"] == len(t) and card["title"] == f"Ion {res.index}"
    assert [r["label"] for r in card["rows"]] == [
        "Born", "Ended", "Fate", "Struck", "Records", "Run"]
    assert card["status"].startswith(f"view.ion: ion {res.index}")
    # a metal fate whose end lies in metal names the electrode; in vacuum,
    # or with any other fate, none
    g = _grid(lens)
    metal = np.argwhere(g.labels > 0)[0]
    vac = np.argwhere(g.labels == 0)[0]
    at = [float(g.node0_mm[i]) + metal[i] * g.pitch_mm for i in range(2)]
    gap = [float(g.node0_mm[i]) + vac[i] * g.pitch_mm for i in range(2)]
    name = lens.spec.geometry.electrodes[int(g.labels[tuple(metal)]) - 1].name
    keep = list(run.results)
    try:
        run.results[0] = _with_end(res, (at[0], at[1], 0.0), 0)
        hit = lens.call("view.ion", {"ion": res.index})
        assert hit["struck"]["name"] == name and "Fate 0" in hit["note"]
        run.results[0] = _with_end(res, (gap[0], gap[1], 0.0), 0)
        assert lens.call("view.ion", {"ion": res.index})["struck"] is None
        run.results[0] = _with_end(res, (at[0], at[1], 0.0), 3)
        assert lens.call("view.ion", {"ion": res.index})["struck"] is None
    finally:
        run.results[:] = keep
    with _refused("has no ion 99"):
        lens.call("view.ion", {"ion": 99})
    paths = lens.call("view.paths", {})
    assert paths["units"]["times"] == "us"
    lo, hi = paths["offsets"][0], paths["offsets"][1]
    assert np.allclose(paths["times"][lo:hi], t[:, cols.index("t")],
                       atol=1e-5)


def test_P3_a_strike_at_a_half_node_tie_names_its_electrode(lens):
    """A fate-0 end on the metal shell at a half-node tie (the radius
    halfway between a vacuum node and the metal node above it) is a strike
    by the kernel's own test, floor(g + 0.5), and the card names that
    electrode; the fate reads "struck metal"."""
    from ion_gym.physics.raster2d import _metal_nn
    from ion_gym.physics.symmetry import mirror_unfold
    run = lens.runs[lens.active]
    res = run.results[0]
    g = _grid(lens)
    lab, h, m = np.asarray(g.labels), g.pitch_mm, lens.build.model
    # a metal node with vacuum below it, at an odd radial index: the
    # radius (j - 0.5) h is then a tie that round-half-even takes to the
    # vacuum node j - 1
    i, j = next((i, j) for i, j in np.argwhere(lab > 0)
                if j % 2 == 1 and lab[i, j - 1] == 0)
    x, r = i * h, (j - 0.5) * h
    unfolded = mirror_unfold(m.ele, 1).astype(np.float64)
    assert _metal_nn(unfolded, x / m.mm_per_gu, (r - m.u0) / m.mm_per_gu,
                     *m.EzA.shape)
    name = lens.spec.geometry.electrodes[int(lab[i, j]) - 1].name
    keep = list(run.results)
    try:
        run.results[0] = _with_end(res, (x, 0.0, -r), 0)
        hit = lens.call("view.ion", {"ion": res.index})
        assert hit["struck"] == {"label": int(lab[i, j]), "name": name}
        assert hit["fate"]["name"] == "struck metal"
        assert hit["rows"][2]["text"] == "struck metal (fate 0)"
        run.results[0] = _with_end(res, (x, r, 0.0), 1)
        assert lens.call("view.ion", {"ion": res.index})["struck"] is None
    finally:
        run.results[:] = keep
    # view.probe at the same tie is in that metal by the same test
    probe = lens.call("view.probe", {"view": "zr", "h_mm": x, "v_mm": r})
    assert probe["in_metal"] and probe["electrode"]["name"] == name


def test_P4_the_probe_names_the_node_its_metal_test_picks(lens):
    """At a half-node tie the node readout rounds up, floor(g + 0.5), as
    the kernel's metal test does: at z 3.75, r 4.25 it names the vacuum
    node at r 4.5 (not the entrance's node at r 4), and in_metal agrees
    with the node's label."""
    g = _grid(lens)
    p = lens.call("view.probe", {"view": "zr", "h_mm": 3.75, "v_mm": 4.25})
    k = p["node"]["index"]
    assert [float(g.node0_mm[i]) + k[i] * g.pitch_mm for i in range(2)] == [
        4.0, 4.5]
    assert p["node"]["label"] == int(g.labels[tuple(k)]) == 0
    assert not p["in_metal"] and p["electrode"] is None


def test_P5_a_3d_probe_is_in_metal_by_the_drawn_node(quad):
    """On a 3-D route the drawn, solved node decides "in metal": on the
    rod's +x face (x 9 mm) the node is rod_px's, so the probe is in its
    metal, and the card says that the flight's metal test (all eight nodes
    around the point) would not strike there; inside the rod (x 8 mm) it
    would, and the card says nothing of it."""
    from ion_gym.engine.commands.view import NO_STRIKE_3D
    face = quad.call("view.probe", {"view": "zx", "h_mm": 3.0, "v_mm": 9.0})
    assert face["in_metal"] and face["electrode"]["name"] == "rod_px"
    assert face["node"]["label"] == face["electrode"]["label"]
    assert face["electrode"]["rows"][-1] == {"label": "Flight",
                                             "text": NO_STRIKE_3D}
    assert NO_STRIKE_3D in face["lines"]
    inside = quad.call("view.probe", {"view": "zx", "h_mm": 3.0, "v_mm": 8.0})
    assert inside["in_metal"] and inside["electrode"]["name"] == "rod_px"
    assert "Flight" not in [r["label"] for r in inside["electrode"]["rows"]]
    assert NO_STRIKE_3D not in inside["lines"]


def test_C1_the_cut_is_clipped_and_capped_with_the_section(quad):
    g = _grid(quad)
    lab, node0 = g.display_labels()
    h = g.pitch_mm
    whole = quad.call("view.scene", {})
    assert whole["cut3d"]["text"] == "none"
    assert [p["id"] for p in whole["cut_menu"]["planes"]] == ["none", "x",
                                                             "y", "z"]
    for axis, keep in (("x", "below"), ("x", "above"), ("z", "below")):
        sc = quad.call("view.scene", {"cut3d": {"axis": axis, "keep": keep}})
        ax = "xyz".index(axis)
        k, at = sc["cut3d"]["node"], sc["cut3d"]["at_mm"]
        m = sc["mesh3d"]
        side = m["positions"][:, ax] - np.float32(at)
        assert (side <= 0).all() if keep == "below" else (side >= 0).all()
        on = m["positions"][m["index"]][:, :, ax] == np.float32(at)
        assert not on.all(axis=1).any()     # no surface face in the plane
        caps = m["caps"]
        assert (caps["positions"][:, ax] == np.float32(at)).all()
        sl = np.take(lab, k, axis=ax)
        for i in np.unique(sl[sl > 0]):
            tri = caps["positions"][caps["index"][caps["tri_label"] == i]]
            p, q = [j for j in range(3) if j != ax]
            a = tri[:, 1] - tri[:, 0]
            b = tri[:, 2] - tri[:, 0]
            area = 0.5 * np.abs(a[:, p] * b[:, q] - a[:, q] * b[:, p]).sum()
            assert area == pytest.approx((sl == i).sum() * h * h, rel=1e-5)
        seg, _sl = VS.staircase_edges(sl.T, *(
            VS._cell_edges(node0[j] + np.arange(lab.shape[j]) * h, h)
            for j in [j for j in range(3) if j != ax]))
        assert len(caps["edges"]) == len(seg)
        assert sc["geometry_id"] != whole["geometry_id"]
        sign = "≤" if keep == "below" else "≥"
        assert sc["cut3d"]["text"] == f"{axis} {sign} {at:g} mm (node {k})"
    with _refused("cut3d keep 'left'"):
        quad.call("view.scene", {"cut3d": {"axis": "x", "keep": "left"}})
    with _refused("cut3d names ['at_mm']"):
        quad.call("view.scene", {"cut3d": {"axis": "x", "at_mm": 1.0}})
    with _refused("opening 'half' applies to r-z decks"):
        quad.call("view.scene", {"opening": "half"})


def test_C2_the_r_z_opening_and_the_drives_in_words(stack):
    sc = stack.call("view.scene", {})
    assert [o["id"] for o in sc["cut_menu"]["openings"]] == ["quarter",
                                                            "half", "none"]
    for op, start in (("quarter", 90.0), ("half", 180.0)):
        m = stack.call("view.scene", {"opening": op})["mesh3d"]
        assert m["cutaway"]["from_deg"] == start
        ang = np.degrees(np.arctan2(m["caps"]["positions"][:, 2],
                                    m["caps"]["positions"][:, 1])) % 360
        r = np.hypot(m["caps"]["positions"][:, 1], m["caps"]["positions"][:, 2])
        ang = ang[r > 1e-6]
        assert np.isclose(ang, start, atol=1e-3).any()
        assert np.isclose(ang % 360, 0.0, atol=1e-3).any() or \
            np.isclose(ang, 360.0, atol=1e-3).any()
    none = stack.call("view.scene", {"opening": "none"})
    assert none["mesh3d"]["caps"] is None
    assert none["cut3d"]["text"] == "none"
    with _refused("an r-z deck's 3-D view takes an opening"):
        stack.call("view.scene", {"cut3d": {"axis": "x"}})
    with _refused("opening 'eighth'"):
        stack.call("view.scene", {"opening": "eighth"})
    rows = {e["name"]: e["hover_text"] for e in sc["electrodes"]}
    ring = next(iter(rows.values()))
    assert ring[0].startswith("RF") and " V, " in ring[0] and "MHz" in ring[0]
    ladder = [t for v in rows.values() for t in v if "ladder" in t]
    assert ladder and all(re.search(r"rung \d+ of \d+", t) for t in ladder)


def test_D1_the_card_states_the_declared_shapes(stack, quad, tmp_path):
    from ion_gym.viz.authored import design_lines
    # an r-z ring: each declared shape's type and extent, z and r, above
    # the Solved row, in its form
    g = _grid(stack)
    label = int(g.labels[np.argwhere(g.labels > 0)[0][0],
                         np.argwhere(g.labels > 0)[0][1]])
    el = stack.spec.geometry.electrodes[label - 1]
    sh = el.shapes[0].to_dict()
    want = (f"rect · z {sh['x_mm']:.4g} to {sh['x_mm'] + sh['width_mm']:.4g}"
            f", r {sh['y_mm']:.4g} to {sh['y_mm'] + sh['height_mm']:.4g} mm")
    k = np.argwhere(g.labels == label)[0]
    h, v = (float(g.node0_mm[i]) + k[i] * g.pitch_mm for i in range(2))
    card = stack.call("view.probe", {"view": "zr", "h_mm": h,
                                     "v_mm": v})["electrode"]
    rows = [(r["label"], r["text"]) for r in card["rows"]]
    labels = [r[0] for r in rows]
    assert ("Design", want) in rows
    assert labels.index("Design") < labels.index("Solved")
    # a 3-D rod: x, y and z, the extrusion's range included
    rod = quad.call("view.probe", {"view": "xy", "h_mm": 8.0, "v_mm": 5.0})
    design = [r["text"] for r in rod["electrode"]["rows"]
              if r["label"] == "Design"]
    assert design and all(re.fullmatch(
        r"\w+ · x \S+ to \S+, y \S+ to \S+, z \S+ to \S+ mm", t)
        for t in design)
    # an STL electrode: its mesh where the STL builder puts it (read, not
    # solved: the preview raster)
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("xyz_stl_rf",
                                                        tmp_path))})
    pg = VS.preview_label_grid(s.spec)
    lines = design_lines(s.spec, pg, 1)
    assert lines == [lines[0]] and lines[0].startswith(
        f"mesh {s.spec.geometry.electrodes[0].stl} · x ")


def test_E1_end_on_hover_names_the_rings_in_axial_order(stack):
    g = _grid(stack)
    first = {i: np.nonzero((g.labels == i).any(axis=1))[0][0]
             for i in range(1, int(g.labels.max()) + 1)
             if (g.labels == i).any()}
    sc = stack.call("view.scene", {})
    hov = sc["sections"]["xy"]["hover"]
    assert hov["axial_order"] == sorted(first, key=lambda i: (first[i], i))
    assert hov["note"] == VS.END_ON_STACKED and hov["radius"] == "r"
    # at one axial node: that node's rings, no stacking note; the hover
    # survives a request that leaves the arrays out
    at = stack.call("view.scene", {"rz_end_on": "cut",
                                   "cut_mm": {"x": 4.0}})
    one = at["sections"]["xy"]["hover"]
    assert one["note"] is None
    again = stack.call("view.scene", {"have": sc["geometry_id"]})
    assert again["arrays_omitted"] and again["sections"]["xy"]["hover"] == hov
    # axial order, not label order: the rings declared last to first (read,
    # not solved: the preview raster)
    d = toy_decks.deck("rz_rf")
    d["geometry"]["electrodes"].reverse()
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    pg = VS.preview_label_grid(s.spec)
    assert VS.end_on_hover(pg.labels, None)["axial_order"] == [6, 5, 4, 3,
                                                               2, 1]
