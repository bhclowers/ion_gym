"""The engine's first end-to-end slice: field.solve, fly.run and
analysis.stats as commands, and a headless replay.

Pinned here:
  * the engine's numbers ARE the core's: for one seed, fly.run plus
    analysis.stats give exactly what build_run, fly_all and
    stats.ensemble_stats give called directly (display == solver ==
    notebook);
  * a random-mode deck records the seed its flight used, and the
    exported history replays in a new session to identical fates and
    statistics;
  * statistics are refused before a flight, and again after a deck change
    leaves the flight stale; a changed deck re-flies on a new build;
  * `ion-gym run` replays a script file headless and writes the results.
The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import copy
import dataclasses
import json

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.script import export_script, replay
from tests.support import toy_decks

N_IONS = 4          # per mass: enough to exercise every path, quickly


def _deck_text(seed):
    d = toy_decks.deck("rz")
    d["source"]["n_ions"] = N_IONS
    d["source"]["seed"] = seed
    return json.dumps(d)


def _session(seed):
    s = Session()
    s.execute("deck.load_json", {"text": _deck_text(seed)})
    return s


def _plain(stats):
    return json.loads(json.dumps(stats, sort_keys=True, default=str))


def test_engine_numbers_equal_the_core_path():
    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.physics.ensemble_driver import IonResult, fly_all
    from ion_gym.physics.sim_build import build_run
    from ion_gym.physics.stats import ensemble_stats

    s = _session(seed=7)
    s.execute("fly.run", {"workers": 2})
    got = s.execute("analysis.stats")

    spec = SimSpec.from_json(_deck_text(seed=7))
    _m, fly, _c, births = build_run(copy.deepcopy(spec))
    pairs = fly_all(births.shape[0], fly, n_workers=1)
    res = [IonResult(index=i, traj=t, summary=x)
           for i, (t, x) in enumerate(pairs)]
    everything, by_mass = ensemble_stats(spec, res)
    want = dict(all=dataclasses.asdict(everything),
                by_mass={m: dataclasses.asdict(v) for m, v in by_mass.items()})
    # the numbers; the result also carries units and fate names beside them,
    # and each per_mz row its species' name (label)
    numbers = _plain({k: got[k] for k in ("all", "by_mass")})
    for stats in [numbers["all"], *numbers["by_mass"].values()]:
        for row in stats["per_mz"]:
            assert isinstance(row.pop("label"), str)
    assert numbers == _plain(want)


def test_random_mode_records_its_seed_and_replays():
    s = _session(seed=None)
    first = s.execute("fly.run", {"workers": 2})
    assert isinstance(first["seed"], int)
    assert s.history[-1]["args"]["seed"] == first["seed"]
    stats = s.execute("analysis.stats")
    r, outs = replay(export_script(s))
    assert outs[-2]["fate_counts"] == first["fate_counts"]
    assert _plain(outs[-1]) == _plain(stats)
    assert r.spec.source.seed is None          # the deck stays random


def test_random_mode_draws_fresh_births_each_flight():
    # as the dashboard always has: a random-mode Fly is a new draw, while
    # a seeded deck reuses its build
    s = _session(seed=None)
    a = s.execute("fly.run", {"workers": 2})
    b = s.execute("fly.run", {"workers": 2})
    assert a["seed"] != b["seed"]
    t = _session(seed=21)
    t.execute("fly.run", {"workers": 2})
    built = t.build
    t.execute("fly.run", {"workers": 2})
    assert t.build is built


def test_station_edit_reuses_the_build_but_refreshes_the_flight():
    # the fly function reads stations from the live deck at flight time,
    # so a station edit re-flies without re-composing the field
    from ion_gym.io.sim_spec import StationSpec
    s = _session(seed=4)
    s.execute("fly.run", {"workers": 2})
    built = s.build
    s.spec.stations = list(s.spec.stations) + [StationSpec(
        name="probe", axis="x", pos_mm=10.0)]
    s.pipeline.refresh(s.spec)
    assert s.state()["pipeline"]["fly"]["status"] == "stale"
    s.execute("fly.run", {"workers": 2})
    assert s.build is built


def test_seed_other_than_the_decks_is_refused():
    s = _session(seed=4)
    with pytest.raises(CommandRefused, match="states seed 4"):
        s.execute("fly.run", {"seed": 5, "workers": 2})


def test_replayed_seed_leaves_a_random_deck_random():
    s = _session(seed=None)
    s.execute("field.solve", {"seed": 1234})
    assert s.spec.source.seed is None
    assert s.spec.source._drawn_seed == 1234
    from ion_gym.io.run_provenance import run_seed
    assert run_seed(s.spec) == (1234, "drawn")


def test_stats_refused_until_the_flight_is_fresh():
    s = _session(seed=3)
    with pytest.raises(CommandRefused, match="nothing has been flown"):
        s.execute("analysis.stats")
    s.execute("fly.run", {"workers": 2})
    s.execute("analysis.stats")
    build_before = s.build
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 20.0})
    with pytest.raises(CommandRefused, match="flight is stale"):
        s.execute("analysis.stats")
    s.execute("fly.run", {"workers": 2})
    assert s.build is not build_before          # rebuilt for the new deck
    s.execute("analysis.stats")
    assert all(v["status"] == "fresh"
               for v in s.state()["pipeline"].values())


def test_a_new_deck_shows_a_run_of_its_own_geometry():
    """After a load (or an undo or redo across one) the active run is one
    flown in the deck's geometry: the active one kept when it did, else the
    newest stored one that did, else none; every run stays stored."""
    from ion_gym.engine.runs import get_run
    s = _session(seed=7)
    s.execute("fly.run", {"workers": 2})
    first = s.active
    other = json.dumps(toy_decks.deck("planar_rf"))
    s.execute("deck.load_json", {"text": other})
    assert s.active is None and list(s.runs) == [first]
    assert s.state()["active"] is None
    with pytest.raises(CommandRefused, match=r"no run is on display \(none "
                                             r"of the stored runs flew"):
        get_run(s, None, "view.paths")
    s.execute("session.undo")                   # back to the r-z lens
    assert s.active == first
    s.execute("session.redo")
    assert s.active is None
    s.execute("deck.load_json", {"text": _deck_text(seed=7)})
    assert s.active == first                    # the newest that flew here
    s.execute("fly.run", {"workers": 2})
    second = s.active
    assert second != first
    s.execute("run.select", {"name": first})
    s.execute("deck.load_json", {"text": _deck_text(seed=7)})
    assert s.active == first                    # kept: it flew here


def test_cli_run_replays_a_script(tmp_path):
    from ion_gym.cli import main
    deck = tmp_path / "deck.json"
    deck.write_text(_deck_text(seed=11), encoding="utf-8")
    script = tmp_path / "script.json"
    script.write_text(json.dumps([
        {"cmd": "fly.run", "args": {"workers": 2}},
        {"cmd": "analysis.stats", "args": {}}]), encoding="utf-8")
    out = tmp_path / "out.json"
    assert main(["run", str(script), "--deck", str(deck),
                 "--out", str(out)]) == 0
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["cmd"] for r in rows] == ["deck.load", "fly.run",
                                        "analysis.stats"]
    assert rows[1]["result"]["seed"] == 11
    assert rows[2]["result"]["all"]["n_total"] == N_IONS


def test_results_with_mixed_key_types_write_as_json():
    # statistics mix integer fate codes and text keys; `ion-gym run --out`
    # failed on sorting them (found by the MCP acceptance on the RF funnel)
    from ion_gym.engine.script import to_json
    out = json.loads(to_json({"by_fate": {0: 2, "unknown": 1, 3: (1, 2)}}))
    assert out == {"by_fate": {"0": 2, "3": [1, 2], "unknown": 1}}
