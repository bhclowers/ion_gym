"""The PE surface query (physics.pe_surface, Analyze › PE surface), on toy
decks of tests/support/toy_decks.py: the r-z RF ring stack (one ion of
each mass), the 3-D quadrupole (two ions) and the planar quadrupole, each
solved and flown once per module.

  P1  the grid: the drawn nodes are the core's compute_component values;
      metal is every labeled node and the trust ring the metal dilated by
      trust_cells, less the metal, never drawn;
  P2  the plateaus: 'barrier' is the median PE of the trusted vacuum
      within trust_cells + 1 cells of the electrode, 'dc' is charge times
      its DC, 'hole' leaves the metal undrawn (NaN);
  P3  the refusals, by name and in the core's words where the core
      refuses;
  P4  staleness: a voltage edit refuses with the re-weight message and
      moves state signatures.weights; after field.solve the result carries
      the new signature;
  P5  the drape: r-z records each drawn once at the signed radius
      sign(y) sqrt(y^2 + z^2), the chosen species only, the points at -rho
      exactly the records with negative y; on the 3-D deck auto drapes the
      whole path on x-y and a slab on x-z and y-z, the slab keeping exactly
      its records, split where a path leaves it;
  P6  r-z: every point's height the node nearest its radius |rho|; an ion
      going round the axis (the toy stack in vacuum with a source
      temperature) breaks where it changes sides away from the axis, and
      nowhere else; a planar deck draws every point once;
  P7  the drape's color: the species' slot of the scheme asked (ion_gym
      when none is), in every mode; a scheme not offered refused.
  P11 the landscape's mesh step (a multiple of the stride, at most the
      theme's mesh_lines_max lines per axis, forced past it) and the look
      each theme mode gives the sheet.
  P12 the drape's one color (view.pe_drape_color): the ink, each slot of
      the path palette and a custom color, in Light and Dark, read against
      the sheet at the contrasts measured independently for its design
      (Map, Landscape at opacity 0.40 and 1.00, bare and with the halo),
      with the menu's note and its warning under 3:1; nothing solved or
      flown.
"""
import json
import re

import numpy as np
import pytest
from scipy.ndimage import binary_dilation

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks

PE = "physics.pe_surface"


def _flown(tmp_path_factory, name):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        name, tmp_path_factory.mktemp("toys")))})
    s.execute("fly.run", {"workers": 1})
    return s


@pytest.fixture(scope="module")
def rf_stack(tmp_path_factory):
    return _flown(tmp_path_factory, "rz_rf")


@pytest.fixture(scope="module")
def quad(tmp_path_factory):
    return _flown(tmp_path_factory, "xyz_rf")


@pytest.fixture(scope="module")
def planar(tmp_path_factory):
    return _flown(tmp_path_factory, "planar_rf")


def _refused(text):
    return pytest.raises(CommandRefused, match=re.escape(f"{PE}: {text}"))


def _core(session, mass, component):
    """The core's sheet on the r-z plane (pe_view.compute_component)."""
    from ion_gym.viz import pe_view as PV
    a, b, pe, ele = PV.compute_component(session.build.model, mass, 1,
                                         component, plane="rz")
    return (np.asarray(a, float), np.asarray(b, float),
            np.asarray(pe, float), np.asarray(ele))


def _records(session, species=None):
    """[(ion index, its x, y, z records)] of the active run, of one mass
    key or all."""
    from ion_gym.physics.ion_envelope import summary_value
    from ion_gym.viz.viz_core import mz_key
    run = session.runs[session.active]
    ci = [list(run.cols).index(c) for c in ("x", "y", "z")]
    return [(int(res.index), np.asarray(res.traj, float)[:, ci])
            for res in run.results
            if species is None
            or mz_key(summary_value(res.summary, "mz")) == species]


@pytest.mark.parametrize("component, core", [("effective", "effective"),
                                             ("pseudopotential", "rf")])
def test_P1_drawn_nodes_are_the_cores_and_the_ring_is_never_drawn(
        rf_stack, component, core):
    r = rf_stack.call(PE, {"species": "200", "component": component,
                        "trust_cells": 3, "drape": False})
    a, b, pe, ele = _core(rf_stack, 200.0, core)
    metal = ele > 0
    near = binary_dilation(metal, iterations=3)
    trusted = ~near & np.isfinite(pe)
    assert r["shape"] == list(pe.shape) and trusted.any()
    assert np.array_equal(r["a_mm"], a) and np.array_equal(r["b_mm"], b)
    assert np.array_equal(r["metal"], metal)
    assert np.array_equal(r["trust_ring"], near & ~metal)
    assert np.array_equal(r["pe"][trusted], pe[trusted].astype(np.float32))
    assert np.isnan(r["pe"][near & ~metal]).all()
    assert r["scale"]["lo"] == pe[trusted].min()
    assert r["scale"]["hi"] == pe[trusted].max()
    assert r["scale"]["n_nodes"] == int(trusted.sum())


def test_P2_barrier_and_dc_plateaus_and_holes(rf_stack):
    _a, _b, pe, ele = _core(rf_stack, 100.0, "effective")
    metal = ele > 0
    trusted = ~binary_dilation(metal, iterations=2) & np.isfinite(pe)

    def rows(r):
        return {row["label"]: row for row in r["electrodes"]["plateaus"]}

    r = rf_stack.call(PE, {"species": "100", "drape": False})   # barrier
    got = rows(r)
    assert sorted(got) == [1, 2, 3, 4, 5, 6]
    for L, row in got.items():
        sel = ele == L
        want = float(np.median(pe[binary_dilation(sel, iterations=3)
                                  & trusted]))
        assert row["value_ev"] == pytest.approx(want, rel=1e-12)
        assert (r["pe"][sel] == np.float32(want)).all()
    # ring_01 a free 10 V electrode; the ladder 8 V to 0 V on rings 2-6;
    # charge 1
    want_dc = dict(zip(range(1, 7), (10.0, 8.0, 6.0, 4.0, 2.0, 0.0)))
    r = rf_stack.call(PE, {"species": "100", "electrodes": "dc",
                        "drape": False})
    for L, row in rows(r).items():
        assert row["electrodes"] == [f"ring_{L:02d}"]
        assert row["value_ev"] == want_dc[L]
        assert (r["pe"][ele == L] == np.float32(want_dc[L])).all()
    r = rf_stack.call(PE, {"species": "100", "electrodes": "hole",
                        "drape": False})
    assert all(row["value_ev"] is None for row in rows(r).values())
    assert np.isnan(r["pe"][metal]).all()


def test_P3_refusals_by_name_and_in_the_cores_words(rf_stack, quad, tmp_path):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf",
                                                        tmp_path))})
    with _refused("no field is solved in this session: run field.solve"):
        s.call(PE, {"species": "100"})
    for args, text in [
            ({}, "the deck lists 2 masses ['100', '200']; name one as "
                 "species"),
            ({"species": "150"}, "no mass '150' in the deck; its masses "
                                 "are ['100', '200']"),
            ({"species": "100", "trust_cells": 7},
             "trust_cells 7 is outside 1 to 6 cells"),
            ({"species": "100", "trust_cells": 0},
             "trust_cells 0 is outside 1 to 6 cells"),
            ({"species": "100", "plane": "xy"},
             "this deck's solved field has no 'xy' plane; it has ['rz']"),
            ({"species": "100", "cut_node": 3},
             "plane 'rz' has no normal axis to cut: a cut needs a 3-D "
             "deck"),
            ({"species": "100", "lab_time_us": 3.5},
             "lab time t = 3.5 µs is outside the valid window [0, 3] µs"),
            ({"species": "100", "lab_time_us": -0.5},
             "lab time t = -0.5 µs is outside the valid window [0, 3] µs")]:
        with _refused(text):
            rf_stack.call(PE, args)
    # the core's words: the 3-D model's plane slice, the pseudopotential
    with _refused("index 99 outside the y axis (0..20)"):
        quad.call(PE, {"plane": "xz", "cut_node": 99})
    d = json.loads(rf_stack.spec.to_json())
    d["geometry"]["rf_groups"][0].update(
        waveform="table", table_t_us=[0.0, 1.0], table_v=[1.0, -1.0],
        pe_mode="pseudo")
    rf_stack.execute("deck.load_json", {"text": json.dumps(d)})
    try:
        rf_stack.execute("field.solve")
        with _refused("pseudopotential: drive group 'RFA' is a table; it "
                      "has no adiabatic envelope"):
            rf_stack.call(PE, {"species": "100", "drape": False})
    finally:
        rf_stack.undo()
        rf_stack.execute("field.solve")


def test_P4_a_voltage_edit_refuses_until_field_solve_reweights(rf_stack):
    first = rf_stack.call(PE, {"species": "100", "drape": False})
    sig = first["weights_signature"]
    assert sig and rf_stack.state()["signatures"]["weights"] == sig
    rf_stack.execute("drive.set_dc", {"electrode": "ring_01", "volts": 5.0})
    try:
        now = rf_stack.state()["signatures"]["weights"]
        assert now and now != sig
        with _refused("the drive changed since the field was weighted (DC, "
                      "drive groups or waveforms): run field.solve, which "
                      "re-weights the cached field without a new solve"):
            rf_stack.call(PE, {"species": "100", "drape": False})
        rf_stack.execute("field.solve")
        r = rf_stack.call(PE, {"species": "100", "electrodes": "dc",
                            "drape": False})
        assert r["weights_signature"] == now
        assert r["field_key"] == first["field_key"]
        assert r["electrodes"]["plateaus"][0]["value_ev"] == 5.0
    finally:
        rf_stack.undo()
        rf_stack.execute("field.solve")
    assert rf_stack.call(PE, {"species": "100",
                           "drape": False})["weights_signature"] == sig


def _signed_radius(xyz):
    """Each record's signed radius: sign(y) * sqrt(y^2 + z^2), y = 0 on the
    + side."""
    return np.where(xyz[:, 1] < 0, -1.0, 1.0) * np.hypot(xyz[:, 1],
                                                          xyz[:, 2])


def test_P5_rz_drape_at_the_signed_radius_for_the_chosen_species(rf_stack):
    """Each record drawn once, at (x, sign(y) sqrt(y^2 + z^2)): no point
    twice, and the points at -rho are exactly the records whose own y is
    negative."""
    for species in ("100", "200"):
        d = rf_stack.call(PE, {"species": species})["drape"]
        ((ion, xyz),) = _records(rf_stack, species)
        assert d["drawn"] and d["scope"] == "rz" and d["slab_mm"] is None
        assert d["n_ions_species"] == 1 and set(d["ion"]) == {ion}
        n = len(xyz)
        assert d["offsets"][-1] == n and d["paths"] == 1
        want = np.column_stack([xyz[:, 0], _signed_radius(xyz)])
        assert np.allclose(d["points"], want, atol=1e-5)
        assert ((d["points"][:, 1] < 0) == (xyz[:, 1] < 0)).all()


def test_P6_rz_heights_at_the_radius_and_planar_once(rf_stack, planar):
    """r-z: each point's height is the node nearest (x, |rho|): the sheet's
    value at the point's radius; the note states the rule; the decimation
    counts the one path. Planar: every point once, projected."""
    for species in ("100", "200"):
        r = rf_stack.call(PE, {"species": species})
        d = r["drape"]
        pts, height = d["points"], d["height"]
        a_mm, b_mm, h = r["a_mm"], r["b_mm"], r["pitch_mm"]
        ia = np.rint((pts[:, 0] - a_mm[0]) / h).astype(int)
        ib = np.rint((np.abs(pts[:, 1]) - b_mm[0]) / h).astype(int)
        assert np.array_equal(height, r["pe"][ia, ib], equal_nan=True)
        assert any(n.startswith("r-z: each recorded point is drawn once, "
                                "at the signed radius") for n in d["notes"])
        assert d["decimation"]["paths_sent"] == 1
        assert "mirrored" not in d and "mirror_start" not in d
    d = planar.call(PE, {})["drape"]
    recs = _records(planar)
    assert d["drawn"] and d["breaks"] is None
    assert len(d["offsets"]) == len(recs) + 1
    assert np.allclose(d["points"],
                       np.concatenate([xyz[:, :2] for _, xyz in recs]),
                       atol=1e-5)
    assert not any(n.startswith("r-z") for n in d["notes"])


def test_P6_rz_an_orbiting_ion_breaks_where_it_goes_round_the_axis(
        tmp_path_factory):
    """The toy RF stack in vacuum, born 1.5 mm off the axis with a 3000 K
    spread (toy deck only): an ion going round the axis changes sides with
    its step passing far from it. The drape breaks there (a new segment,
    counted in breaks and the note) and nowhere else; a step through the
    axis stays in one segment."""
    d = toy_decks.deck("rz_rf")
    d["source"].update(temperature_k=3000.0, n_ions=3, seed=4, r_mm=1.5)
    d["collisions"]["enabled"] = False
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 1})
    r = s.call(PE, {"species": "200"})
    dr, h = r["drape"], r["pitch_mm"]
    recs = _records(s, "200")
    t = np.linspace(0.0, 1.0, 2001)
    want = 0
    for _ion, xyz in recs:
        y, z = xyz[:, 1], xyz[:, 2]
        side = np.where(y < 0, -1, 1)
        # a change of side whose straight y-z step, sampled finely, passes
        # more than a pitch from the axis
        for k in np.flatnonzero(side[1:] != side[:-1]):
            near = np.hypot(y[k] + t * (y[k + 1] - y[k]),
                            z[k] + t * (z[k + 1] - z[k])).min()
            want += int(near > h)
    assert want > 0 and dr["breaks"] == want
    assert len(dr["offsets"]) - 1 == dr["paths"] + want
    assert any(f"{want:,} break(s) where a path changes sides going round "
               f"the axis" in n for n in dr["notes"])
    # every point once: the segments hold exactly the records
    assert dr["offsets"][-1] == sum(len(xyz) for _, xyz in recs)


def _slab_segments(recs, axis, cut, slab, cols):
    """The segments a slab keeps: each path's runs of records within slab
    of the cut, in path order."""
    segs, ions = [], []
    for ion, xyz in recs:
        inside = np.abs(xyz[:, axis] - cut) <= slab
        start = None
        for k, keep in enumerate(list(inside) + [False]):
            if keep and start is None:
                start = k
            elif not keep and start is not None:
                segs.append(xyz[start:k][:, cols])
                ions.append(ion)
                start = None
    return segs, ions


def test_P5_3d_auto_drapes_the_whole_path_on_xy_and_a_slab_elsewhere(quad):
    recs = _records(quad)
    total = sum(len(xyz) for _, xyz in recs)
    d = quad.call(PE, {})["drape"]                           # x-y
    assert d["scope"] == "path" and d["slab_mm"] is None
    assert "crosses the xy plane" in d["scope_reason"]
    assert np.allclose(d["points"],
                       np.concatenate([xyz[:, :2] for _, xyz in recs]),
                       atol=1e-5)
    partial = split = 0
    for plane, axis, cols in (("xz", 1, [0, 2]), ("yz", 0, [1, 2])):
        for node in range(21):
            r = quad.call(PE, {"plane": plane, "cut_node": node})
            d = r["drape"]
            assert r["cut"]["axis"] == "xyz"[axis]
            assert r["cut"]["position_mm"] == node * toy_decks.PITCH_MM
            assert d["scope"] == "slice"
            assert f"within the {plane} plane" in d["scope_reason"]
            # 10 % of the 10 mm sheet, and at least 3 cells: 1.5 mm
            assert d["slab_mm"] == 1.5
            segs, ions = _slab_segments(recs, axis, node * 0.5, 1.5, cols)
            want = np.r_[0, np.cumsum([len(s) for s in segs])]
            assert list(d["offsets"]) == list(want)
            assert list(d["ion"]) == ions
            if segs:
                assert np.allclose(d["points"], np.concatenate(segs),
                                   atol=1e-5)
            partial += 0 < want[-1] < total
            split += len(segs) > len(set(ions))
    assert partial and split


def test_P7_drape_color_is_the_species_slot_of_the_scheme_asked(rf_stack):
    """The drape takes the species' slot (its place among the run's masses,
    ascending) of the scheme asked, in every mode: ion_gym when none is
    asked; a scheme not offered is refused."""
    from ion_gym.engine.commands.analysis import SCHEMES
    from ion_gym.viz import theme
    for species, slot in (("100", 0), ("200", 1)):
        for scheme in (None, "okabe_ito", "deep"):
            args = {"species": species}
            if scheme is not None:
                args["scheme"] = scheme
            color = rf_stack.call(PE, args)["drape"]["color"]
            name = scheme or "ion_gym"
            assert color == dict(token=f"{name}.{slot}", **{
                m: theme.scheme_colors(name, m)[slot] for m in theme.MODES})
    assert "nope" not in SCHEMES
    with pytest.raises(CommandRefused, match="scheme"):
        rf_stack.call(PE, {"species": "100", "scheme": "nope"})


def test_P11_the_landscape_mesh_step_and_the_sheets_looks(rf_stack,
                                                          monkeypatch):
    """The landscape's mesh: a step in solved nodes, a multiple of the
    stride, holding every axis at the theme's mesh_lines_max lines (the
    note names the step in mm); past the limit (forced: the toy is small)
    the step grows. The scale's colors name each theme mode's look."""
    from ion_gym.engine.commands import physics as P
    from ion_gym.viz import theme
    r = rf_stack.call(PE, {"species": "100", "drape": False})
    na, nb = r["shape"]
    land = r["landscape"]
    mesh = land["mesh"]
    every = theme.pe_mesh_step(max(na, nb), land["stride"])
    assert mesh == dict(every=every, mm=every * r["pitch_mm"],
                        lines_max=theme.pe_sheet()["mesh_lines_max"],
                        note=f"grid every {every * r['pitch_mm']:.4g} mm")
    assert r["scale"]["colors"]["looks"] == theme.pe_sheet()["modes"]
    sheet = theme.pe_sheet()
    monkeypatch.setattr(theme, "pe_sheet",
                        lambda: dict(sheet, mesh_lines_max=3))
    forced = P._mesh(na, nb, 1, r["pitch_mm"])
    assert forced["lines_max"] == 3 and forced["every"] > every
    n, step = max(na, nb) - 1, forced["every"]
    assert n // step + 1 + (1 if n % step else 0) <= 3


def test_P8_one_notes_list_the_sheets_and_the_drapes(rf_stack):
    """The surface's notes are one list of
    {text, tone, about, label}: the drape's notes joined to the sheet's,
    each 'drawn'. A drape note saying the draped run records no deck comes
    first, as provenance (a run that records no deck is not draped today,
    flown_geometry refuses it first, so the rule is checked on the list
    itself); a run without its deck that is not draped adds no note."""
    from ion_gym.engine.commands.analysis import _flown_charge
    from ion_gym.engine.commands.physics import _result_notes
    r = rf_stack.call(PE, {"species": "100"})
    texts = [n["text"] for n in r["notes"]]
    assert all(set(n) == {"text", "tone", "about", "label"}
               for n in r["notes"])
    assert r["drape"]["notes"] and set(r["drape"]["notes"]) <= set(texts)
    assert {n["about"] for n in r["notes"]} == {"drawn"}
    run = rf_stack.runs[rf_stack.active]
    kept = run.provenance
    run.provenance = None
    try:
        bare = rf_stack.call(PE, {"species": "100"})
        assert not bare["drape"]["drawn"]
        assert {n["about"] for n in bare["notes"]} <= {"drawn"}
        _q, said = _flown_charge(rf_stack, run)
        notes = _result_notes(rf_stack, ["sheet"],
                              dict(run=run.name, notes=["drape", said]))
    finally:
        run.provenance = kept
    assert [(n["about"], n["text"]) for n in notes] == [
        ("provenance", said), ("drawn", "sheet"), ("drawn", "drape")]


def test_P9_csv_every_node_at_full_precision(rf_stack, tmp_path):
    """csv writes the sheet the surface draws,
    every node (the axial axis outer, as the map lays it out) at full
    precision, with the deck, field key, weights signature, what is drawn
    and the notes as '#' lines; it is refused as the surface is."""
    import csv
    import io
    r = rf_stack.call(PE, {"species": "100", "drape": False})
    out = rf_stack.call(PE, {"species": "100", "csv": True})
    assert set(out) >= {"data", "filename", "n_bytes", "n_rows", "status"}
    assert out["filename"].endswith(".csv") and "_pe_effective_100_rz" in \
        out["filename"]
    text = out["data"].decode("utf-8")
    head = [ln[2:] for ln in text.splitlines() if ln.startswith("# ")]
    assert head[0] == ("ion_gym physics.pe_surface: the potential energy at "
                       "every node of the sheet")
    assert f"deck: {rf_stack.spec.name}" in head
    assert (f"field key: {r['field_key']}; weights signature: "
            f"{r['weights_signature']}") in head
    assert f"{r['title']} · {r['subtitle']}" in head
    assert [f"note: {n['text']}" for n in r["notes"]] == [
        h for h in head if h.startswith("note: ")]
    rows = list(csv.reader(io.StringIO(
        "\n".join(ln for ln in text.splitlines()
                  if not ln.startswith("#")))))
    names = {a["name"]: a for a in (r["axes"]["a"], r["axes"]["b"])}
    hz = r["axes"][r["axes"]["horizontal"]]["name"]
    assert rows[0][0] == f"{hz} ({names[hz]['unit']})"
    assert rows[0][2:] == ["PE (eV)", "node", "electrode"]
    body = rows[1:]
    na, nb = r["shape"]
    assert len(body) == na * nb == out["n_rows"]
    # the core's sheet at full precision where drawn, empty on the ring
    _a, _b, pe, ele = _core(rf_stack, 100.0, "effective")
    flip = r["axes"]["horizontal"] == "b"
    for k, row in enumerate(body):
        i, j = divmod(k, na if flip else nb)
        node = (j, i) if flip else (i, j)
        kind = ("metal" if r["metal"][node] else
                "trust ring" if r["trust_ring"][node] else "")
        assert row[3] == kind
        if kind == "":
            assert float(row[2]) == pe[node]
        elif kind == "trust ring":
            assert row[2] == "" and row[4] == ""
        else:
            assert row[4] != ""
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf",
                                                        tmp_path))})
    with _refused("no field is solved in this session"):
        s.call(PE, {"species": "100", "csv": True})


def test_P10_csv_heads_keep_a_multiline_name_in_comment_lines(tmp_path):
    """Every line of a head text starts with '# ' (field_layer.
    csv_head_lines, the PE CSV's and view.field's): a deck name holding
    line breaks, a comma and a quote leaves the column heads the first row
    a CSV reader sees."""
    import csv
    import io
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf",
                                                        tmp_path))})
    s.execute("field.solve", {})
    s.execute("deck.set_info", {"name": 'ring stack\nB, "quoted"\r\nC'})
    for cmd, args, head0 in (
            (PE, {"species": "100", "csv": True}, "z (mm)"),
            ("view.field", {"csv": True}, "view")):
        lines = s.call(cmd, args)["data"].decode("utf-8").split("\n")
        k = lines.index("# deck: ring stack")
        assert lines[k + 1:k + 3] == ['# B, "quoted"', "# C"], cmd
        first = next(csv.reader(io.StringIO(
            "\n".join(ln for ln in lines if not ln.startswith("#")))))
        assert first[0] == head0, (cmd, first)


# The drape rows measured independently of the engine for the drape's
# design: per mode, the drape's color and its worst-point contrast against
# the default sheet, (Map bare, Map with the halo, Landscape at opacity 0.40
# bare and with the halo, at 1.00 bare and with the halo). The rows: the
# ink, the path palette's eight slots (ion_gym), and a custom plum.
MEASURED_DRAPE = {
    "light": [
        ({}, "#1f1f1e", (7.37, 7.37, 10.86, 10.86, 5.4, 5.4)),
        ({"slot": 1}, "#2a78d6", (1.97, 2.0, 2.91, 2.91, 1.44, 1.99)),
        ({"slot": 2}, "#eb6834", (1.43, 1.72, 2.11, 2.11, 1.05, 1.72)),
        ({"slot": 3}, "#1baf7a", (1.26, 1.62, 1.85, 1.85, 1.0, 1.62)),
        ({"slot": 4}, "#eda100", (1.0, 1.43, 1.42, 1.43, 1.0, 1.43)),
        ({"slot": 5}, "#e87ba4", (1.2, 1.59, 1.77, 1.77, 1.0, 1.58)),
        ({"slot": 6}, "#008300", (2.21, 2.21, 3.25, 3.25, 1.62, 2.1)),
        ({"slot": 7}, "#6250d6", (2.58, 2.58, 3.8, 3.8, 1.89, 2.26)),
        ({"slot": 8}, "#e34948", (1.76, 1.9, 2.6, 2.6, 1.29, 1.9)),
        ({"color": "#7d3c98"}, "#7d3c98", (3.16, 3.16, 4.65, 4.65, 2.31,
                                           2.49)),
    ],
    "dark": [
        ({}, "#f0efec", (1.0, 3.63, 4.2, 4.2, 1.0, 3.62)),
        ({"slot": 1}, "#3987e5", (1.02, 2.13, 1.33, 2.09, 1.01, 2.09)),
        ({"slot": 2}, "#d95926", (1.01, 2.09, 1.24, 2.02, 1.01, 2.05)),
        ({"slot": 3}, "#199e70", (1.02, 2.19, 1.42, 2.16, 1.01, 2.18)),
        ({"slot": 4}, "#c98500", (1.03, 2.31, 1.57, 2.27, 1.01, 2.28)),
        ({"slot": 5}, "#d55181", (1.01, 2.06, 1.22, 2.02, 1.0, 2.03)),
        ({"slot": 6}, "#008300", (1.01, 1.96, 1.01, 1.83, 1.0, 1.83)),
        ({"slot": 7}, "#9085e9", (1.01, 2.3, 1.54, 2.25, 1.01, 2.24)),
        ({"slot": 8}, "#e66767", (1.03, 2.3, 1.49, 2.21, 1.01, 2.23)),
        ({"color": "#7d3c98"}, "#7d3c98", (1.0, 1.96, 1.01, 1.54, 1.0, 1.53)),
    ],
}


def _drape_args(row):
    """view.pe_drape_color's arguments for a measured row: the default (the
    ink), a path palette slot, or a custom color."""
    if "slot" in row:
        return {"color_by": "slot", "slot": row["slot"]}
    if "color" in row:
        return {"color_by": "custom", "color": row["color"]}
    return {}


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_P12_the_drape_color_reads_as_measured(mode):
    """view.pe_drape_color, on no deck (nothing is computed of the
    surface): every measured row, the ink (the default, halo on), the path
    palette's eight slots and a custom color, is drawn in the row's color
    in `mode` and reads against the default sheet at the row's contrasts,
    on the Map and on the Landscape at opacity 0.40 and 1.00, bare and
    with the halo. The menu's note at each step states the halo's numbers
    and warns under the theme's 3:1; with the halo off it states the bare
    line's."""
    from ion_gym.viz import theme
    s = Session()
    floor = theme.pe_sheet()["drape"]["warn_below"]
    assert floor == 3.0
    for row, hexv, want in MEASURED_DRAPE[mode]:
        r = s.call("view.pe_drape_color", _drape_args(row))
        assert r["color"][mode] == hexv, row
        assert r["halo"]["on"] is True
        c = r["checks"][mode]
        land = {x["opacity"]: x for x in c["landscape"]}
        got = (c["map"]["bare"], c["map"]["halo"], land[0.4]["bare"],
               land[0.4]["halo"], land[1.0]["bare"], land[1.0]["halo"])
        assert got == want, (mode, row)
        notes = {n["opacity"]: n for n in r["notes"][mode]}
        assert set(notes) == set(land)
        for a, (on_map, on_land) in ((0.4, (want[1], want[3])),
                                     (1.0, (want[1], want[5]))):
            n = notes[a]
            assert f"{on_map:.2f}:1 or more on the Map" in n["text"], (row, a)
            assert (f"{on_land:.2f}:1 on the Landscape at opacity {a:.2f} "
                    f"(with the halo)") in n["text"], (row, a)
            assert n["warn"] is (min(on_map, on_land) < floor), (row, a)
            assert ("thin paths will be hard to see" in n["text"]) is n["warn"]
    # the halo off: the note states the bare line's numbers
    _row, _hex, want = MEASURED_DRAPE[mode][0]
    bare = {n["opacity"]: n for n in s.call(
        "view.pe_drape_color", {"halo": False})["notes"][mode]}
    assert (f"{want[0]:.2f}:1 or more on the Map, {want[4]:.2f}:1 on the "
            f"Landscape at opacity 1.00 (no halo)") in bare[1.0]["text"]
    assert bare[1.0]["warn"] is (min(want[0], want[4]) < floor)
