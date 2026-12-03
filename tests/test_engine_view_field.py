"""The field layer query (view.field, the views' Field menu), on toy decks
of tests/support/toy_decks.py: the r-z RF ring stack and the 3-D
quadrupole, each solved once per module (no flight).

  V1  display equals solver input: each view's values are the solved
      field at its nodes (the potential A plus each drive channel at its
      RF-peak weight, |E| of the fields the kernel flies), on the view's
      cut, NaN exactly on the metal nodes; the r-z end-on view is the
      axial node's radial line; the cut steps one node;
  V2  the scale: one for every view, from every vacuum node of the whole
      solved field: Auto the 99th percentile of |value| (a node's own),
      Full the largest; signed quantities -lim to +lim, |E| 0 to lim;
      the clipped count; contour levels on round steps inside the range;
  V3  the drive: DC only is the static field, RF peak each group at
      amplitude times cos(phase); zero field says why and shades nothing;
  V4  staleness: after a drive edit the field drawn is the build's, marked
      stale with the re-weight action, until field.solve re-weights it;
  V5  refusals by name; view.scene's cut node and the 3-D cut frames;
  V6  the colors are the viewer's: view.field names
      the scale's kind and its default choice, never stops; the menu's
      defaults are the tokens' (shading off, contours on, 8 lines, 0.85);
      view.capture colors the paths by the path palette, 'same' following
      the plot palette, and refuses a palette it does not offer;
  V7  Export cuts (CSV): with csv, every drawn cut's rows are the layer's
      own nodes in its order (the values it draws, at full precision; a
      metal node empty; the deck-frame coordinates of each cell), the
      deck, field key, quantity and drive in the '#' lines and the file
      name; refused, as csv_refused says, on a zero field, a stale field
      and no field;
  V8  view.field_export (for MCP, which takes no download) writes that
      file byte for byte at path, or as a new file under its own name in
      the figure folder (never over one there); refused as view.field
      refuses, in its own name, and for a path ending in another file
      kind's ending (.csv is added to a name without it) or not in a
      folder that exists; its path is confined as a write.
"""
import csv
import json
import re

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.physics.symmetry import mirror_unfold
from tests.support import toy_decks

FIELD = "view.field"
EXPORT = "view.field_export"


def _solved(tmp_path_factory, name):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        name, tmp_path_factory.mktemp("toys")))})
    s.execute("field.solve")
    return s


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    return _solved(tmp_path_factory, "rz_rf")


@pytest.fixture(scope="module")
def quad(tmp_path_factory):
    return _solved(tmp_path_factory, "xyz_rf")


def _refused(text):
    return pytest.raises(CommandRefused, match=re.escape(text))


def _rz_peak_phi(model):
    """The ring stack's potential at RF peak, by hand: RFA at phase 0
    takes +1, RFB at 180 degrees -1 (each channel's potential carries its
    amplitude)."""
    w = {"RFA": 1.0, "RFB": -1.0}
    phi = np.asarray(model.A, float).copy()
    for B0, g in model.drives:
        phi += w[g.name] * B0
    return phi


def _same(got, want, metal):
    """got (f4, NaN on metal) equals the solver's want on every vacuum
    node, and is NaN on exactly the metal nodes."""
    got = np.asarray(got)
    assert np.array_equal(np.isnan(got), metal)
    assert np.array_equal(got[~metal], np.asarray(want)[~metal].astype(
        np.float32))


def test_V1_values_are_the_solved_field_at_the_nodes(stack, quad):
    m = stack.build.model
    lab = np.asarray(m.ele)
    r = stack.call(FIELD, {})
    phi = _rz_peak_phi(m)
    # the section: the solved half plane mirrored about the axis, rows r
    zr = r["views"]["zr"]
    _same(zr["values"], mirror_unfold(phi, 1).T, mirror_unfold(lab, 1).T > 0)
    assert zr["extent_mm"] == [-0.25, 20.25, -5.25, 5.25]
    # the end-on view: one axial node, its radial line (ring_01 at z = 3)
    r = stack.call(FIELD, {"cut_mm": {"x": 3.0}, "quantity": "e_mag",
                           "drive": "dc"})
    end = r["views"]["xy"]
    assert end["kind"] == "rings" and end["cut"]["node"] == 6
    nr = lab.shape[1]
    emag = np.hypot(m.EzA, m.EuA)[:, nr - 1:] * 1e-3
    _same(end["values"], emag[6], lab[6] > 0)
    assert (lab[6] > 0).any()
    # the metal of the same node beside it (ring_01 only), and the 3-D
    # view's frame on the cut
    assert set(end["metal"]["run_label"]) == {1}
    (frame,) = r["cut_frames"]
    assert np.all(frame["points"][:, 0] == 3.0)
    # the 3-D quadrupole: |E| at RF peak from the fields the kernel flies,
    # on the z-x section at the y cut, which steps one node per 0.5 mm
    f = quad.build.model.fly_fields
    e = [np.asarray(f[s]) + 100.0 * np.asarray(f[k][0])
         - 100.0 * np.asarray(f[k][1])
         for s, k in (("EAx", "ExK"), ("EAy", "EyK"), ("EAz", "EzK"))]
    emag = np.sqrt(sum(c ** 2 for c in e))
    qlab = np.asarray(quad.build.model.ele)
    for y_mm, node in ((5.0, 10), (5.5, 11)):
        r = quad.call(FIELD, {"quantity": "e_mag", "cut_mm": {"y": y_mm}})
        zx = r["views"]["zx"]
        assert zx["cut"]["node"] == node
        _same(zx["values"], emag[:, node, :], qlab[:, node, :] > 0)
    assert r["views"]["3d"] == {"kind": "none",
                                "reason": r["views"]["3d"]["reason"]}


def test_V2_one_scale_from_every_vacuum_node(stack):
    m = stack.build.model
    vac = np.asarray(m.ele) == 0
    phi = _rz_peak_phi(m)[vac]
    mags = np.abs(phi)
    lim = float(np.percentile(mags, 99, method="lower"))
    a = stack.call(FIELD, {"cut_mm": {"x": 3.0}})
    b = stack.call(FIELD, {"cut_mm": {"x": 12.0}})
    for r in (a, b):
        sc = r["scale"]
        assert (sc["lo"], sc["hi"], sc["lim"]) == (-lim, lim, lim)
        assert sc["clipped"] == int((mags > lim).sum()) > 0
        assert sc["n_nodes"] == int(vac.sum())
    full = stack.call(FIELD, {"range": "full"})["scale"]
    assert full["hi"] == mags.max() and full["clipped"] == 0
    e = stack.call(FIELD, {"quantity": "e_mag"})["scale"]
    assert e["lo"] == 0.0 and not e["signed"]
    lines = a["lines"]
    assert lines["asked"] == 8 and lines["drawn"] == len(lines["levels"])
    assert all(-lim < v < lim for v in lines["levels"])
    assert all(abs(v / lines["step"] - round(v / lines["step"])) < 1e-9
               for v in lines["levels"])
    assert stack.call(FIELD, {"lines": 0})["lines"]["levels"] == []
    # every contour segment's ends lie on a cell edge between two vacuum
    # nodes, where the line between their values reads the segment's level
    zr = a["views"]["zr"]
    img = np.asarray(zr["values"], float)
    h0, _h1, v0, _v1 = zr["extent_mm"]
    step = 0.5
    ends = np.asarray(zr["segments"], float).reshape(-1, 2)
    want = np.repeat(np.asarray(lines["levels"])[zr["segment_level"]], 2)
    assert len(ends) > 100
    for (h, v), level in zip(ends, want):
        c, r = (h - h0) / step - 0.5, (v - v0) / step - 0.5
        if abs(c - round(c)) < 1e-6:
            c, r0 = int(round(c)), int(np.floor(r + 1e-9))
            p, q, t = img[r0, c], img[min(r0 + 1, img.shape[0] - 1), c], \
                r - r0
        else:
            r, c0 = int(round(r)), int(np.floor(c + 1e-9))
            p, q, t = img[r, c0], img[r, min(c0 + 1, img.shape[1] - 1)], \
                c - c0
        assert np.isfinite(p) and np.isfinite(q)
        assert p + t * (q - p) == pytest.approx(level, abs=1e-4)


def test_V3_drive_choice_and_the_zero_field(stack, quad):
    m = stack.build.model
    lab = np.asarray(m.ele)
    dc = stack.call(FIELD, {"drive": "dc"})
    _same(dc["views"]["zr"]["values"], mirror_unfold(m.A, 1).T,
          mirror_unfold(lab, 1).T > 0)
    peak = stack.call(FIELD, {})
    assert [(g["name"], g["volts"]) for g in peak["drive"]["groups"]] == [
        ("RFA", 30.0), ("RFB", -30.0)]
    assert [g["volts"] for g in dc["drive"]["groups"]] == [0.0, 0.0]
    # the quadrupole's DC is 0 V on every rod: nothing to shade, and why
    z = quad.call(FIELD, {"drive": "dc"})
    assert z["zero"] and "0 V DC" in z["zero_reason"]
    assert all(v["kind"] == "none" for v in z["views"].values())
    assert z["lines"]["levels"] == []
    # its rods run the whole domain: E axial is 0 at RF peak too
    z = quad.call(FIELD, {"quantity": "e_axial"})
    assert z["zero"] and z["zero_reason"].startswith(
        "E axial (z component) at RF peak is 0 V/mm on every vacuum node")
    assert not quad.call(FIELD, {"quantity": "e_mag"})["zero"]


def test_V4_a_drive_edit_marks_the_field_stale_until_reweighted(stack):
    first = stack.call(FIELD, {"drive": "dc"})
    assert not first["staleness"]["stale"]
    stack.execute("drive.set_dc", {"electrode": "ring_01", "volts": 12.0})
    try:
        r = stack.call(FIELD, {"drive": "dc"})
        st = r["staleness"]
        assert st["stale"] and st["field_weights"] == first[
            "weights_signature"] != st["deck_weights"]
        assert st["action"]["command"] == "field.solve"
        assert "before the edit" in st["banner"]
        # the field drawn is the build's: the voltages before the edit
        assert np.array_equal(r["views"]["zr"]["values"],
                              first["views"]["zr"]["values"],
                              equal_nan=True)
        stack.execute("field.solve")
        r = stack.call(FIELD, {"drive": "dc"})
        assert not r["staleness"]["stale"]
        assert not np.array_equal(r["views"]["zr"]["values"],
                                  first["views"]["zr"]["values"],
                                  equal_nan=True)
    finally:
        stack.undo()
        stack.execute("field.solve")


def test_V5_refusals_and_the_scene_cuts(stack, quad, tmp_path):
    s = Session()
    with _refused("view.field: no deck is loaded"):
        s.call(FIELD, {})
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf",
                                                        tmp_path))})
    with _refused("view.field: no field is solved in this session"):
        s.call(FIELD, {})
    for args, text in [
            ({"quantity": "phi"}, "argument 'quantity' must be one of"),
            ({"drive": "peak"}, "argument 'drive' must be one of"),
            ({"lines": 41}, "lines 41 is outside 0 to 40"),
            ({"views": ["zx"]}, "no view ['zx'] on this deck"),
            ({"cut_mm": {"y": 1.0}}, "cut_mm names ['y']")]:
        with _refused(f"view.field: {text}"):
            stack.call(FIELD, args)
    # a cut outside the domain is drawn at its nearest edge, with the cut's
    # advisory, not refused (test_view_scene T16 checks the rule itself)
    (edge,) = [v["cut"] for v in stack.call(FIELD, {"cut_mm": {"x": 30.0}})[
        "views"].values() if v.get("cut")]
    # led by its view, then the slice as the screen names it (an r-z deck's
    # axis, x, is its z on screen)
    assert edge["advisory"].startswith(
        f"x–y end-on · {edge['name']} = 20 mm: the slice asked (30 mm) is "
        f"outside the domain")
    with _refused("view.scene: rz_end_on 'cut' applies to r-z decks"):
        quad.call("view.scene", {"rz_end_on": "cut"})
    with _refused("cut_mm names x, that view's axial cut"):
        stack.call("view.scene", {"cut_mm": {"x": 3.0}})
    # a table drive has no RF peak: the core's words; DC only still draws
    d = json.loads(stack.spec.to_json())
    d["geometry"]["rf_groups"][0].update(
        waveform="table", table_t_us=[0.0, 1.0], table_v=[1.0, -1.0])
    stack.execute("deck.load_json", {"text": json.dumps(d)})
    try:
        stack.execute("field.solve")
        with _refused("view.field: drive group 'RFA' is a table: it has no "
                      "phase, so it has no RF peak to draw; choose DC only"):
            stack.call(FIELD, {})
        assert not stack.call(FIELD, {"drive": "dc"})["zero"]
        # another geometry: a ring moved after the solve
        d["geometry"]["electrodes"][0]["shapes"][0]["x_mm"] = 4.0
        stack.execute("deck.load_json", {"text": json.dumps(d)})
        with _refused("view.field: the solved field is for another "
                      "geometry"):
            stack.call(FIELD, {"drive": "dc"})
    finally:
        stack.undo()
        stack.undo()
        stack.execute("field.solve")
    # view.scene: each cut's node, and the 3-D view's frames on the cuts
    sc = quad.call("view.scene", {"cut_mm": {"z": 3.0}})
    cuts = {v["id"]: v["cut"] for v in sc["views"] if v["cut"]}
    assert {k: (c["axis"], c["node"]) for k, c in cuts.items()} == {
        "zx": ("y", 10), "zy": ("x", 10), "xy": ("z", 6)}
    for f in sc["cut_frames"]:
        i = "xyz".index(f["axis"])
        assert np.all(f["points"][:, i] == f["at_mm"])
    sc = stack.call("view.scene", {"rz_end_on": "cut",
                                   "cut_mm": {"x": 3.0}})
    end = next(v for v in sc["views"] if v["id"] == "xy")
    assert end["cut"]["node"] == 6
    assert set(sc["sections"]["xy"]["run_label"]) == {1}
    (frame,) = sc["cut_frames"]
    assert np.all(frame["points"][:, 0] == 3.0)


def test_V6_the_scale_is_named_by_kind_and_the_paths_take_the_palette(
        stack, tmp_path):
    from types import SimpleNamespace

    from ion_gym.viz import theme
    from ion_gym.viz.viz_core import ray_mass_colors
    for quantity, kind, default in (("potential", "signed", "blue_red"),
                                    ("e_axial", "signed", "blue_red"),
                                    ("e_mag", "magnitude", "plasma")):
        sc = stack.call(FIELD, {"quantity": quantity})["scale"]
        assert (sc["kind"], sc["default_choice"]) == (kind, default)
        assert sc["choices_token"] == f"scales.choices.{kind}"
        assert "stops" not in sc
    menu = stack.call("view.scene", {})["field_layer"]
    assert menu["defaults"] == {
        "quantity": "potential", "drive": "rf_peak", "range": "auto",
        "lines": 8, "shading": False, "contours": True, "opacity": 0.85}
    assert menu["line_steps"] == [4, 8, 12, 16, 24, 32, 40]
    assert menu["opacity_steps"] == [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    assert [(q["id"], q["kind"]) for q in menu["quantities"]] == [
        ("potential", "signed"), ("e_mag", "magnitude"),
        ("e_axial", "signed")]
    # view.capture: the path palette, 'same' following the plot palette
    png = str(tmp_path / "cap.png")
    for args, want in (({}, "ion_gym"), ({"scheme": "deep"}, "deep"),
                       ({"scheme": "deep", "path_palette": "okabe_ito"},
                        "okabe_ito")):
        r = stack.execute("view.capture", dict(args, path=png))
        assert r["path_palette"]["scheme"] == want
    with _refused("argument 'path_palette' must be one of"):
        stack.execute("view.capture", {"path": png, "path_palette": "Set1"})
    # the renderer colors masses from that scheme, slot k for the k-th
    scene = SimpleNamespace(rays=[SimpleNamespace(masses=[200.0, 100.0])])
    by_mass, _ = ray_mass_colors(scene, "okabe_ito")
    assert list(by_mass.values()) == theme.scheme_colors("okabe_ito")[:2]
    assert list(by_mass) == [100.0, 200.0]


def _csv_of(r):
    """('#' lines, header, rows) of a view.field CSV answer."""
    lines = r["data"].decode("utf-8").splitlines()
    rows = list(csv.reader([ln for ln in lines if not ln.startswith("#")]))
    return [ln for ln in lines if ln.startswith("#")], rows[0], rows[1:]


def test_V7_export_cuts_as_csv(stack, quad, tmp_path):
    for s, args, sc_args in (
            (stack, {"cut_mm": {"x": 3.0}},
             {"cut_mm": {"x": 3.0}, "rz_end_on": "cut"}),
            (quad, {"quantity": "e_mag", "cut_mm": {"y": 5.5}},
             {"cut_mm": {"y": 5.5}})):
        layer = s.call(FIELD, args)
        assert layer["csv_refused"] is None
        r = s.call(FIELD, dict(args, csv=True))
        head, cols, rows = _csv_of(r)
        assert len(r["data"]) == r["n_bytes"] and len(rows) == r["n_rows"]
        q = layer["quantity"]
        assert cols[-1] == layer["legend"]["name"]
        assert {f"# deck: {s.spec.name}", f"# drive: {layer['drive']['text']}",
                f"# quantity: {q['legend']} in {q['unit']}"} <= set(head)
        assert any(layer["field_key"] in h for h in head)
        scene = {v["id"]: v for v in s.call("view.scene", sc_args)["views"]}
        for vid, body in layer["views"].items():
            if body["kind"] == "none":
                assert vid not in r["rows"]
                continue
            mine = [row for row in rows if row[0] == vid]
            assert len(mine) == r["rows"][vid]
            got = np.array([float(x[-1]) if x[-1] else np.nan for x in mine])
            want = np.asarray(body["values"]).ravel()
            # the layer's own nodes, in its order: empty on metal
            assert [x[-1] == "" for x in mine] == list(np.isnan(want))
            fin = ~np.isnan(want)
            assert np.array_equal(got[fin].astype(np.float32), want[fin])
            at = {c: [float(x[1 + n]) for x in mine]
                  for n, c in enumerate(cols[1:-1])}
            cut = body["cut"]
            if body["kind"] == "rings":
                # each radial node once, at its radius, on the axial cut
                assert at["x (mm)"] == [0.5 * j for j in range(len(want))]
                assert set(at["z (mm)"]) == {cut["at_mm"]}
                continue
            h0, _h1, v0, _v1 = body["extent_mm"]
            dh, dv = body["cell_mm"]
            na = np.shape(body["values"])[1]
            k = np.arange(len(mine))
            sv = scene[vid]
            assert np.allclose(at[f"{sv['h_axis']['name']} (mm)"],
                               h0 + (k % na + 0.5) * dh, atol=1e-9)
            assert np.allclose(at[f"{sv['v_axis']['name']} (mm)"],
                               v0 + (k // na + 0.5) * dv, atol=1e-9)
            if cut is not None:
                assert set(at[f"{cut['name']} (mm)"]) == {cut["at_mm"]}
        cut_part = "".join(f"_{c['name']}{c['at_mm']:g}mm" for c in sorted(
            (b["cut"] for b in layer["views"].values() if b.get("cut")),
            key=lambda c: c["axis"]))
        assert r["filename"].endswith(f"_{q['id']}_rf_peak{cut_part}.csv")
    # full precision: the r-z section's rows are the solved field itself
    r = stack.call(FIELD, {"csv": True})
    got = np.array([float(x[-1]) if x[-1] else np.nan
                    for x in _csv_of(r)[2] if x[0] == "zr"])
    phi = mirror_unfold(_rz_peak_phi(stack.build.model), 1).T.ravel()
    fin = ~np.isnan(got)
    assert np.array_equal(got[fin], phi[fin])
    # refusals, with the reason the layer gives for the disabled export
    z = quad.call(FIELD, {"drive": "dc"})
    assert z["csv_refused"].startswith("no cut is drawn: Every electrode is "
                                       "at 0 V DC")
    with _refused(f"view.field: the cuts are not exported: "
                  f"{z['csv_refused']}"):
        quad.call(FIELD, {"drive": "dc", "csv": True})
    stack.execute("drive.set_dc", {"electrode": "ring_01", "volts": 12.0})
    try:
        why = stack.call(FIELD, {})["csv_refused"]
        assert why.startswith("the drive changed since the field was "
                              "weighted") and "Re-weight" in why
        with _refused(f"view.field: the cuts are not exported: {why}"):
            stack.call(FIELD, {"csv": True})
    finally:
        stack.undo()
        stack.execute("field.solve")
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf", tmp_path))})
    with _refused("view.field: no field is solved in this session"):
        s.call(FIELD, {"csv": True})


def test_V8_export_writes_the_csv_to_a_file(stack, quad, tmp_path):
    from ion_gym.engine.confine import Confinement
    from ion_gym.io import paths
    args = {"cut_mm": {"x": 3.0}}
    want = stack.call(FIELD, dict(args, csv=True))
    out = tmp_path / "cuts.csv"
    r = stack.execute(EXPORT, dict(args, path=str(out)))
    assert out.read_bytes() == want["data"]
    assert (r["path"], r["n_bytes"], r["n_rows"], r["rows"]) == (
        str(out), want["n_bytes"], want["n_rows"], want["rows"])
    assert not r["replaced"] and str(out) in r["status"]
    r = stack.execute(EXPORT, dict(args, path=str(out)))
    assert r["replaced"] and "replaced the file there" in r["status"]
    # no path: the figure folder, under the export's own name, never over
    # a file already there
    stack.figure_dir = tmp_path / "figs"
    try:
        a = stack.execute(EXPORT, args)
        b = stack.execute(EXPORT, args)
    finally:
        stack.figure_dir = None
    stem = want["filename"][:-len(".csv")]
    assert a["path"] == str(tmp_path / "figs" / want["filename"])
    assert b["path"] == str(tmp_path / "figs" / f"{stem}_2.csv")
    assert not b["replaced"]
    assert (tmp_path / "figs" / f"{stem}_2.csv").read_bytes() == want["data"]
    # view.field's refusals, in this command's name; then its own
    z = quad.call(FIELD, {"drive": "dc"})["csv_refused"]
    with _refused(f"{EXPORT}: the cuts are not exported: {z}"):
        quad.execute(EXPORT, {"drive": "dc", "path": str(out)})
    with _refused(f"{EXPORT}: a field export ends in .csv; 'x.json' ends "
                  f"in .json"):
        stack.execute(EXPORT, {"path": str(tmp_path / "x.json")})
    assert not (tmp_path / "x.json").exists()
    # a missing folder: refused in every save's words, never made
    with _refused(f"{EXPORT}: no folder {tmp_path / 'none'}; choose an "
                  f"existing folder"):
        stack.execute(EXPORT, {"path": str(tmp_path / "none" / "x.csv")})
    assert not (tmp_path / "none").exists()
    # what every server applies: path confined as a write
    jail = Confinement(allowed=[tmp_path, paths.examples_dir()],
                       read_only=[paths.examples_dir()])
    with _refused("is outside the allowed folders"):
        jail.check(EXPORT, {"path": "/x.csv"}, ("path",), writes=True)
    with _refused("which are read-only"):
        jail.check(EXPORT, {"path": str(paths.examples_dir() / "x.csv")},
                   ("path",), writes=True)
