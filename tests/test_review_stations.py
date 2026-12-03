"""Station crossings read off recorded trajectories (physics.stations), on
synthetic trajectories and toy decks, and the three station kinds in
flight.

Pinned here:
  * station_hits keeps a crossing inside the first recorded interval (a
    two-row record): the t_min guard is on the crossing's own time, so an
    ion born on the plane still makes no crossing;
  * impact_hits reads an aperture_plate as a plate with a hole: an ion
    through the window passes and is not an impact, an ion outside it is
    one, its first such crossing only; a plate with no window is a wall,
    every crossing an impact; an impact_plane logs an ion's first
    in-window crossing; a detect station still logs its in-window
    crossings;
  * station_terminates (the drift beyond the solved domain) applies each
    kind's window sense;
  * in flight, on the r-z, planar, 3-D and staged routes: an impact_plane
    stops every ion crossing inside its window (fate 7) and passes the
    rest, exactly as a detect splat patch with the same window does (fate
    6), and an aperture_plate stops exactly the ions the impact_plane
    passes (fate 5);
  * a deck written before schema_version 2 with a windowed impact_plane
    is refused on load, naming aperture_plate; one with an empty window
    loads; a schema_version 2 deck takes the new meaning.
The flights are toy decks only.
"""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec, StationSpec
from ion_gym.physics.stations import (impact_hits, station_hits,
                                      station_terminates)
from tests.support import toy_decks

COLS = ["t", "x", "y", "z", "vx", "vy", "vz"]


def _track(ts, xs, y=0.0):
    tr = np.zeros((len(ts), len(COLS)))
    tr[:, 0] = ts
    tr[:, 1] = xs
    tr[:, 2] = y
    tr[:, 4] = 1.0
    return tr


def test_a_crossing_in_the_first_recorded_interval_is_kept():
    det = StationSpec(name="det", kind="detect", on_hit="pass", axis="x",
                      pos_mm=5.0)
    (hit,) = station_hits(_track([0.0, 10.0], [0.0, 10.0]), COLS, det)
    assert hit["t_us"] == 5.0 and hit["x"] == 5.0 and hit["k"] == 0
    # born on the plane (a rounding hair behind it) at t = 0: the flip at
    # the first sample is still not a crossing
    assert station_hits(_track([0.0, 1.0], [5.0 - 1e-12, 6.0]), COLS,
                        det) == []


def _ion(xs, y, mz=100.0):
    ts = 0.1 * np.arange(1, len(xs) + 1)
    return SimpleNamespace(traj=_track(ts, xs, y),
                           summary={"kind": 2, "mz": mz})


def test_aperture_plate_reports_splats_not_passes():
    spec = SimSpec.from_dict(toy_decks.deck("rz"))
    spec.stations = [
        StationSpec(name="plate", kind="aperture_plate", axis="x",
                    pos_mm=5.0, window={"y": [-1.0, 1.0]}),
        StationSpec(name="wall", kind="aperture_plate", axis="x",
                    pos_mm=8.0),
        StationSpec(name="patch", kind="detect", on_hit="pass", axis="x",
                    pos_mm=3.0, window={"y": [-1.0, 1.0]})]
    results = [_ion([2.0, 4.0, 6.0, 10.0], y=0.0),         # through the hole
               _ion([2.0, 4.0, 6.0, 10.0], y=3.0),         # on the plate
               _ion([4.0, 6.0, 4.0, 6.0], y=3.0)]          # plate, 3 times
    hits = [(h["station"], h["y"], round(h["t_us"], 9))
            for h in impact_hits(spec, COLS, results)]
    assert hits == [("wall", 0.0, 0.35), ("patch", 0.0, 0.15),
                    ("plate", 3.0, 0.25), ("wall", 3.0, 0.35),
                    ("plate", 3.0, 0.15)]


def test_impact_plane_reports_its_in_window_stop():
    """An impact_plane logs an ion's first crossing inside its window
    (where it stops) and none outside; with no window, every crossing (a
    wall, as an aperture_plate with no window)."""
    spec = SimSpec.from_dict(toy_decks.deck("rz"))
    spec.stations = [
        StationSpec(name="target", kind="impact_plane", axis="x",
                    pos_mm=5.0, window={"y": [-1.0, 1.0]}),
        StationSpec(name="wall", kind="impact_plane", axis="x", pos_mm=8.0)]
    results = [_ion([2.0, 4.0, 6.0, 4.0, 6.0], y=0.0),     # inside, twice
               _ion([2.0, 4.0, 6.0, 10.0], y=3.0)]         # outside
    hits = [(h["station"], h["y"], round(h["t_us"], 9))
            for h in impact_hits(spec, COLS, results)]
    assert hits == [("target", 0.0, 0.25), ("wall", 3.0, 0.35)]


@pytest.mark.parametrize("kind, inside, outside, empty", [
    ("impact_plane", 7, None, 7),
    ("aperture_plate", None, 5, 5),
    ("detect", 6, None, 6),
])
def test_station_terminates_applies_each_kinds_window_sense(
        kind, inside, outside, empty):
    """The analytic drift's rule: the fate a crossing at a point gets."""
    on_hit = "splat" if kind == "detect" else None
    win = StationSpec(name="s", kind=kind, on_hit=on_hit, axis="x",
                      pos_mm=5.0, window={"y": [-1.0, 1.0]})
    bare = StationSpec(name="s", kind=kind, on_hit=on_hit, axis="x",
                       pos_mm=5.0)
    assert station_terminates(win, (5.0, 0.0, 9.0)) == inside
    assert station_terminates(win, (5.0, 3.0, 0.0)) == outside
    assert station_terminates(bare, (5.0, 3.0, 9.0)) == empty


# ---------------------------------------------- the three kinds in flight
# (route, toy deck, station axis, position mm, window): windows chosen so
# the toy beam has ions both inside and outside them
ROUTES = [
    ("rz", "rz", "x", 2.5, {"y": [-0.2, 0.5]}),
    ("planar", "planar_rf", "z", 4.0, {"x": [4.8, 5.2]}),
    ("3-D", "xyz_rf", "z", 3.0, {"x": [4.8, 5.2]}),
]


@pytest.fixture
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))


def _station(kind, axis, pos, window):
    return dict(name="P", kind=kind,
                on_hit="splat" if kind == "detect" else None,
                axis=axis, pos_mm=pos, window=dict(window))


def _fly_kinds(base, axis, pos, window):
    """{kind: [(fate, last record), ...]} for one toy deck, one station."""
    from ion_gym.physics.sim_build import build_run
    out = {}
    for kind in ("detect", "impact_plane", "aperture_plate"):
        d = copy.deepcopy(base)
        d["stations"] = [_station(kind, axis, pos, window)]
        spec = SimSpec.from_dict(d)
        _m, fly, cols, _b = build_run(spec)
        rows = []
        for i in range(spec.source.n_ions):
            tr, summ = fly(i)
            rows.append((int(summ["kind"]), np.asarray(tr)))
        out[kind] = rows
    return out, cols


@pytest.mark.parametrize("route, name, axis, pos, window", ROUTES,
                         ids=[r[0] for r in ROUTES])
def test_impact_plane_stops_inside_and_aperture_plate_outside(
        _isolated_cache, route, name, axis, pos, window):
    d = toy_decks.deck(name)
    d["schema_version"] = 2
    d["source"].update(seed=1, n_ions=8)
    got, cols = _fly_kinds(d, axis, pos, window)
    det, imp, ape = got["detect"], got["impact_plane"], got["aperture_plate"]
    stopped = [f == 7 for f, _tr in imp]
    assert any(stopped) and not all(stopped), [f for f, _ in imp]
    ia, (t1,) = cols.index(axis), tuple(window)
    for (fd, td), (fi, ti), (fa, ta) in zip(det, imp, ape):
        # the impact plane is the detector patch's sense: same path, its
        # own fate
        assert fi == (7 if fd == 6 else fd)
        np.testing.assert_array_equal(ti, td)
        if fi == 7:
            # stopped on the plane, inside the window; the plate passes it
            assert ti[-1, ia] == pytest.approx(pos, abs=1e-9)
            lo, hi = window[t1]
            assert lo <= ti[-1, cols.index(t1)] <= hi
            assert fa != 5
        else:
            # passed outside the window; the plate stops it there
            assert fa == 5
            assert ta[-1, ia] == pytest.approx(pos, abs=1e-9)
            lo, hi = window[t1]
            assert not lo <= ta[-1, cols.index(t1)] <= hi


def test_staged_route_agrees(_isolated_cache, tmp_path):
    """The same rule in a stage of an assembly: the impact plane stops the
    ions the aperture plate passes, and each ion ends on 7 or 5."""
    from ion_gym.physics.staged_flight import fly_packet, load_assembly
    ends = {}
    for kind in ("impact_plane", "aperture_plate"):
        doc = toy_decks.two_stage_assembly(n=8, stack_gas="vacuum")
        for st in doc["stages"]:
            st["spec"]["schema_version"] = 2
            st["spec"]["source"]["seed"] = 1
        doc["stages"][0]["spec"]["stations"] = [
            _station(kind, "x", 2.5, {"y": [-0.2, 0.5]})]
        doc["beam"]["seed"] = 5
        p = toy_decks.write_assembly(tmp_path, doc, f"{kind}.json")
        regions, beam = load_assembly(str(p))
        out = fly_packet(regions, beam, check_seams=False)
        ends[kind] = [(int(r["end_kind"]), bool(r["arrived"]))
                      for r in out["per_ion"]]
    imp, ape = ends["impact_plane"], ends["aperture_plate"]
    assert any(k == 7 for k, _ in imp) and any(k == 5 for k, _ in ape)
    for (ki, ai), (ka, aa) in zip(imp, ape):
        assert (ki == 7) != (ka == 5)
        assert not (ki == 7 and ai) and not (ka == 5 and aa)


# ------------------------------------------------- the schema_version rule
def _rz_with(kind, window, version):
    d = toy_decks.deck("rz")
    d["stations"] = [_station(kind, "x", 2.5, window)]
    if version is None:
        d.pop("schema_version")
    else:
        d["schema_version"] = version
    return d


@pytest.mark.parametrize("version", [1, None])
def test_old_deck_with_a_windowed_impact_plane_is_refused(version):
    d = _rz_with("impact_plane", {"y": [-0.2, 0.5]}, version)
    with pytest.raises(ValueError) as e:
        SimSpec.from_dict(d)
    msg = str(e.value)
    assert "CHANGED MEANING" in msg and "'aperture_plate'" in msg
    assert "station 'P'" in msg and "schema_version 2" in msg


def test_old_deck_with_an_empty_window_impact_plane_loads():
    spec = SimSpec.from_dict(_rz_with("impact_plane", {}, 1))
    assert spec.validate() == []
    assert spec.stations[0].kind == "impact_plane"


def test_new_deck_takes_the_new_meaning_and_saves_at_schema_2():
    spec = SimSpec.from_dict(_rz_with("impact_plane", {"y": [-0.2, 0.5]}, 2))
    assert spec.validate() == []
    saved = json.loads(spec.to_json())
    assert saved["schema_version"] == 2
    # the saved deck reads back with the same meaning
    assert SimSpec.from_dict(saved).stations[0].window == {"y": [-0.2, 0.5]}
    # the old plate under its new name loads at either schema
    for v in (1, 2):
        SimSpec.from_dict(_rz_with("aperture_plate", {"y": [-0.2, 0.5]}, v))
