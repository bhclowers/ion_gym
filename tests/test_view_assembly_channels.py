"""The assembly flight's paths colored by a recorded channel (kinetic
energy, speed and time; no velocity component), on one toy flight per
module: the toy r-z lens of tests/support/toy_decks.py flown as a deck
(recording speed and ke_ev), and the same deck, seeded the same, as a
one-stage assembly turned onto
world z (toy_decks.MIXED_POSE_LENS), so the assembly's records are the
deck's records in another frame.

Pinned here:
  * the channels offered on the whole assembly and on Show › the stage are
    the speed, the kinetic energy and the time, the entries a deck run
    lists for them (ids, labels, phrases, units);
  * the values per record are the deck run's own speed, kinetic energy and
    time for the same records (the speed is frame-invariant; the kinetic
    energy from it and the ion's mass, as the kernels compute it), with the
    deck's color scale and legend;
  * a flight recorded before the speed was kept offers the time only and
    refuses the speed and the kinetic energy in the engine's words;
  * a component along a frame's axis is refused, saying why, and a
    channel the flight does not keep is refused naming what it keeps.
Toy decks only, with a temporary cache.
"""
import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import path_color as PC
from ion_gym.viz import view_scene as VS
from tests.support import toy_decks

WHOLE = VS.SUBJECT_ASSEMBLY
SEED = 5


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """(deck session, assembly session): the toy r-z lens flown as a deck
    and as a one-stage assembly posed onto world z, both seeded SEED."""
    work = tmp_path_factory.mktemp("assembly_channels")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ION_GYM_CACHE", str(work / "cache"))
        from ion_gym.physics import build_rz
        build_rz.clear_memory_cache()
        spec = toy_decks.deck("rz")
        spec["source"]["seed"] = SEED
        deck = Session()
        deck.execute("deck.load", {"path": str(toy_decks.write_assembly(
            work, spec, "lens.json"))})
        deck.execute("fly.run", {"workers": 1})
        doc = {"schema": "ion_gym.assembly/1", "name": "one lens, turned",
               "stages": [{"name": "lens", "spec": spec, "gas": "spec",
                           "pose": dict(toy_decks.MIXED_POSE_LENS)}],
               "beam": {"mz": 100.0, "from_stage": "lens"}}
        asm = Session()
        asm.execute("assembly.load", {"path": str(toy_decks.write_assembly(
            work, doc, "one.json"))})
        for cmd in ("assembly.solve", "assembly.fly"):
            j = asm.submit(cmd, {})
            j.join(600)
            assert j.status == "done", j.error
        yield deck, asm


def _deck_column(deck, name):
    run = deck.runs[deck.active]
    k = list(run.cols).index(name)
    return [np.asarray(res.traj, float)[:, k] for res in run.results]


def _channel(s, subject, channel):
    return s.call("view.paths", {"subject": subject, "color_by": "channel",
                                 "channel": channel})


def test_the_assembly_offers_speed_kinetic_energy_and_time(pair):
    deck, asm = pair
    run = deck.runs[deck.active]
    on_deck = {c["id"]: c for c in PC.color_channels(run.cols)}
    for subject in (WHOLE, "lens"):
        p = asm.call("view.paths", {"subject": subject})
        assert [c["id"] for c in p["color_channels"]] == ["speed", "ke_ev",
                                                          "t"]
        # the entries a deck run lists for the same channels
        assert p["color_channels"] == [on_deck[c] for c in
                                       ("speed", "ke_ev", "t")]


def test_the_values_are_the_deck_runs_for_the_same_records(pair):
    deck, asm = pair
    first = asm.call("view.paths", {"subject": WHOLE})
    # the frame differs: the lens's axial x runs along world z
    x = _deck_column(deck, "x")
    for k in range(len(x)):
        z = first["positions"][first["offsets"][k]:first["offsets"][k + 1], 2]
        assert np.allclose(z, x[k][:len(z)], atol=1e-4)
    for subject in (WHOLE, "lens"):
        for channel, unit in (("ke_ev", "eV"), ("speed", "mm/us"),
                              ("t", "us")):
            p = _channel(asm, subject, channel)
            assert len(p["values"]) == len(p["positions"])
            want = _deck_column(deck, channel)
            assert len(p["offsets"]) - 1 == len(want)
            for k, col in enumerate(want):
                got = p["values"][p["offsets"][k]:p["offsets"][k + 1]]
                # the assembly's paths end at the detector; the deck's
                # records run on past it (a pass-through station)
                assert 0 < len(got) <= len(col)
                assert np.allclose(got, col[:len(got)], rtol=1e-6, atol=0)
            assert p["units"]["values"] == unit
            assert p["color_scale"]["channel"] == channel
    ke = _channel(asm, WHOLE, "ke_ev")
    sc = ke["color_scale"]
    assert sc["kind"] == "magnitude"
    assert sc["text"].startswith("Paths by kinetic energy: ")
    assert ke["legend_title"] == "Paths by kinetic energy"
    assert ke["color_phrase"] == "by kinetic energy"
    assert ke["series_info"] == []


def test_a_flight_recorded_before_the_speed_was_kept(pair):
    _deck, asm = pair
    held = asm.assembly.held
    rec = held.flight
    old = dict(rec, _traces=[
        dict(tr, regions=[{k: v for k, v in rg.items() if k != "speed"}
                          for rg in tr["regions"]])
        for tr in rec["_traces"]])
    held.flight = old
    try:
        for subject in (WHOLE, "lens"):
            p = asm.call("view.paths", {"subject": subject})
            assert p["drawable"] and [c["id"] for c in
                                      p["color_channels"]] == ["t"]
            t = _channel(asm, subject, "t")
            assert np.array_equal(t["values"], t["times"])
            for channel in ("speed", "ke_ev"):
                with pytest.raises(CommandRefused,
                                   match="this flight was recorded before "
                                         "velocities were kept: fly the "
                                         "assembly again"):
                    _channel(asm, subject, channel)
    finally:
        held.flight = rec


def test_components_and_channels_not_kept_are_refused(pair):
    _deck, asm = pair
    for channel in ("vx", "vy", "vz", "ke_x"):
        with pytest.raises(CommandRefused,
                           match=f"'{channel}' is a component along one "
                                 f"frame's axis"):
            _channel(asm, WHOLE, channel)
    with pytest.raises(CommandRefused,
                       match="keeps the time and the speed of every record "
                             r".* not 'e_field': color by speed, kinetic "
                             "energy or time"):
        _channel(asm, WHOLE, "e_field")
