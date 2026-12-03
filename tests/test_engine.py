"""The W0 engine: command registry, session, pipeline state, undo,
capabilities.

Pinned here:
  * the registry refuses a malformed command at registration, and refuses
    unknown, missing and mistyped arguments by name; the schema carries
    units;
  * a voltage change re-weights and never re-solves: on a 2-D and a 3-D
    deck, drive.set_dc leaves the solved-field key alone, marks Weights
    stale with the drive named as the reason, and leaves Raster and Solve
    fresh;
  * a command that changes an earlier stage than it declares is caught,
    and the deck is restored;
  * a refusal leaves the deck and the undo stack untouched;
  * undo and redo restore the deck and re-derive the pipeline;
  * a session's history replays in a new session to the same deck;
  * deck.examples lists the shipped decks, and each names its meshes
    relative to its own file, every one shipped;
  * capabilities are read from the deck's declared attributes.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from ion_gym.engine import (CommandRefused, Registry, Session, Stage,
                            capabilities, command, signatures)
from ion_gym.engine.pipeline import FAILED, FRESH, PENDING, STALE

ROOT = Path(__file__).resolve().parent.parent
EINZEL = str(ROOT / "examples" / "einzel_round_r-z.json")
QUAD3D = str(ROOT / "examples" / "quadrupole_stl_rods_full_3-d.json")


def _loaded(path):
    s = Session()
    s.execute("deck.load", {"path": path})
    return s


def _built(s):
    """Mark every signed stage done at the current deck, as a completed
    solve and flight would."""
    s.pipeline.mark_done([Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS,
                          Stage.FLY, Stage.ANALYZE], s.spec)


# ------------------------------------------------------------- registry
def test_registry_refuses_malformed_commands():
    reg = Registry()

    @dataclass
    class Ok:
        def run(self, session):
            return None

    with pytest.raises(ValueError, match="dotted"):
        command("NoDot", registry=reg)(Ok)
    command("t.ok", registry=reg)(Ok)
    with pytest.raises(ValueError, match="already registered"):
        command("t.ok", registry=reg)(Ok)

    class NotDC:
        def run(self, session):
            return None

    with pytest.raises(TypeError, match="not a dataclass"):
        command("t.notdc", registry=reg)(NotDC)


def test_arguments_checked_by_name_and_schema_has_units():
    s = Session()
    reg = s.registry
    with pytest.raises(CommandRefused, match="no such command"):
        reg.get("drive.nope")
    with pytest.raises(CommandRefused, match="unknown argument"):
        reg.build_args("drive.set_dc", {"electrode": "a", "volts": 1.0,
                                        "extra": 2})
    with pytest.raises(CommandRefused, match="missing argument 'volts'"):
        reg.build_args("drive.set_dc", {"electrode": "a"})
    with pytest.raises(CommandRefused, match="must be a number"):
        reg.build_args("drive.set_dc", {"electrode": "a", "volts": "5"})
    assert reg.build_args("drive.set_dc",
                          {"electrode": "a", "volts": 5}).volts == 5.0
    sch = reg.schema("drive.set_dc")
    volts = next(a for a in sch["args"] if a["name"] == "volts")
    assert volts["unit"] == "V" and volts["required"]
    assert sch["invalidates"] == "weights" and sch["edits_deck"]


# ------------------------------------------------------------- pipeline
def test_fresh_load_is_pending_everywhere_but_geometry():
    s = _loaded(EINZEL)
    p = s.state()["pipeline"]
    assert p["geometry"]["status"] == FRESH
    assert p["raster"] == {"status": PENDING, "reason": "not yet computed"}
    assert p["fly"] == {"status": PENDING, "reason": "waits on raster"}
    assert p["analyze"]["status"] == PENDING


def test_pending_until_run_stale_after_an_edit_failed_on_failure(tmp_path):
    """A stage that has not run for the deck is pending (quiet); one that
    ran and an edit put out of date is stale; a failure is failed; a new
    deck makes every stage that is not fresh for it pending again, though
    the stages ran for the deck before it. Toy deck, no solve: the stages
    are marked done as a solve and a flight would."""
    from tests.support import toy_decks
    lens = str(toy_decks.write("rz", tmp_path))
    s = _loaded(lens)
    p = s.state()["pipeline"]
    assert {k: v["status"] for k, v in p.items()} == dict(
        geometry=FRESH, raster=PENDING, solve=PENDING, weights=PENDING,
        fly=PENDING, analyze=PENDING)
    s.pipeline.mark_done([Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS], s.spec)
    p = s.state()["pipeline"]
    assert p["weights"]["status"] == FRESH
    assert p["fly"] == {"status": PENDING, "reason": "not yet computed"}
    electrode = s.spec.geometry.electrodes[0].name
    s.execute("drive.set_dc", {"electrode": electrode, "volts": 7.0})
    p = s.state()["pipeline"]
    assert p["solve"]["status"] == FRESH
    assert p["weights"]["status"] == STALE
    assert "drive changed" in p["weights"]["reason"]
    # fly never ran for this deck: still pending, waiting on the weights
    assert p["fly"] == {"status": PENDING, "reason": "waits on weights"}
    s.pipeline.mark_failed(Stage.WEIGHTS, "field.solve failed: probe")
    assert s.state()["pipeline"]["weights"] == {
        "status": FAILED, "reason": "field.solve failed: probe"}
    s.execute("geometry.set_pitch",
              {"pitch_mm": s.spec.geometry.mm_per_gu / 2})
    p = s.state()["pipeline"]
    assert p["raster"]["status"] == STALE
    assert "solved-field key" in p["raster"]["reason"]
    assert p["weights"] == {"status": STALE, "reason": "waits on raster"}
    # another deck: nothing has run for it, so nothing is stale
    s.execute("deck.load", {"path": str(toy_decks.write("rz_rf", tmp_path))})
    p = s.state()["pipeline"]
    assert p["raster"] == {"status": PENDING, "reason": "not yet computed"}
    assert {p[k]["status"] for k in ("solve", "weights", "fly",
                                     "analyze")} == {PENDING}


@pytest.mark.parametrize("deck,electrode", [(EINZEL, "centre"),
                                            (QUAD3D, "rod_1")])
def test_voltage_change_reweights_and_never_resolves(deck, electrode):
    s = _loaded(deck)
    _built(s)
    assert all(v["status"] == FRESH for v in s.state()["pipeline"].values())
    before = signatures(s.spec)
    s.execute("drive.set_dc", {"electrode": electrode, "volts": 12.5})
    after = signatures(s.spec)
    assert after[Stage.RASTER] == before[Stage.RASTER]
    assert after[Stage.WEIGHTS] != before[Stage.WEIGHTS]
    p = s.state()["pipeline"]
    assert p["raster"]["status"] == FRESH and p["solve"]["status"] == FRESH
    assert p["weights"]["status"] == STALE
    assert "drive changed" in p["weights"]["reason"]
    assert p["fly"] == {"status": STALE, "reason": "waits on weights"}


def test_pitch_change_restales_the_raster():
    s = _loaded(EINZEL)
    _built(s)
    s.spec.geometry.mm_per_gu = s.spec.geometry.mm_per_gu * 2
    s.pipeline.refresh(s.spec)
    p = s.state()["pipeline"]
    assert p["raster"]["status"] == STALE
    assert "solved-field key" in p["raster"]["reason"]
    assert p["weights"]["reason"] == "waits on raster"


def test_a_command_that_understates_its_invalidation_is_caught():
    s = _loaded(EINZEL)
    reg = s.registry

    @dataclass
    class SneakyPitch:
        def run(self, session):
            session.spec.geometry.mm_per_gu *= 2

    command("test.sneaky_pitch", invalidates=Stage.WEIGHTS, edits_deck=True,
            registry=reg)(SneakyPitch)
    try:
        pitch = s.spec.geometry.mm_per_gu
        with pytest.raises(RuntimeError, match="changed raster"):
            s.execute("test.sneaky_pitch")
        assert s.spec.geometry.mm_per_gu == pitch     # restored
        assert not s.can_undo
    finally:
        reg._by_name.pop("test.sneaky_pitch")


# ------------------------------------------------------ refusals, undo
def test_refusal_leaves_deck_and_undo_untouched():
    s = _loaded(EINZEL)
    deck = s.spec.to_json()
    with pytest.raises(CommandRefused, match="no electrode 'nope'"):
        s.execute("drive.set_dc", {"electrode": "nope", "volts": 1.0})
    assert s.spec.to_json() == deck
    assert not s.can_undo
    assert [h["cmd"] for h in s.history] == ["deck.load"]


def test_set_mode_dc_group_member_is_refused():
    from ion_gym.io.sim_spec import DCGroupSpec
    s = _loaded(EINZEL)
    g = s.spec.geometry
    g.dc_groups = [DCGroupSpec(name="ladder", v_in=0.0, v_out=10.0)]
    for i, name in enumerate(("entrance", "exit")):
        e = next(e for e in g.electrodes if e.name == name)
        e.dc_group, e.dc_index = "ladder", i
    with pytest.raises(CommandRefused, match="takes its DC from group"):
        s.execute("drive.set_dc", {"electrode": "exit", "volts": 3.0})


def test_undo_redo_restore_deck_and_pipeline():
    s = _loaded(EINZEL)
    _built(s)
    v0 = next(e.dc for e in s.spec.geometry.electrodes if e.name == "centre")
    s.execute("drive.set_dc", {"electrode": "centre", "volts": v0 + 7.0})
    assert s.state()["pipeline"]["weights"]["status"] == STALE
    s.execute("session.undo")
    assert next(e.dc for e in s.spec.geometry.electrodes
                if e.name == "centre") == v0
    assert s.state()["pipeline"]["weights"]["status"] == FRESH
    assert s.can_redo
    s.execute("session.redo")
    assert next(e.dc for e in s.spec.geometry.electrodes
                if e.name == "centre") == v0 + 7.0
    with pytest.raises(CommandRefused, match="nothing to redo"):
        s.execute("session.redo")


def test_undo_and_redo_say_what_they_changed():
    s = _loaded(EINZEL)
    i, v0 = next((i, e.dc) for i, e in enumerate(s.spec.geometry.electrodes)
                 if e.name == "centre")
    s.execute("drive.set_dc", {"electrode": "centre", "volts": v0 + 7.0})
    undo = s.execute("session.undo")
    assert undo["n_changes"] == 1
    (c,) = undo["changes"]
    assert c["path"].startswith(f"geometry.electrodes[{i}].")
    assert (c["before"], c["after"]) == (v0 + 7.0, v0)
    redo = s.execute("session.redo")
    assert [(r["path"], r["before"], r["after"]) for r in redo["changes"]] \
        == [(c["path"], v0, v0 + 7.0)]


def test_deck_changes_lists_paths_and_caps_the_list():
    from ion_gym.engine.commands.session_cmds import deck_changes
    a = {"s": {"n": 1, "m": [1, 2]}, "k": [{"v": 1}], "gone": 1}
    b = {"s": {"n": 2, "m": [1]}, "k": [{"v": 3}], "new": 2}
    out = deck_changes(a, b)
    assert out["n_changes"] == 5
    assert {c["path"] for c in out["changes"]} == {"s.n", "s.m", "k[0].v",
                                                   "gone", "new"}
    assert deck_changes(a, b, limit=2)["n_changes"] == 5
    assert len(deck_changes(a, b, limit=2)["changes"]) == 2
    assert deck_changes(a, a) == {"n_changes": 0, "changes": []}


def test_deck_show_reads_the_live_deck():
    s = Session()
    with pytest.raises(CommandRefused, match="no deck"):
        s.call("deck.show", {})
    s.execute("deck.load", {"path": EINZEL})
    s.execute("source.set", {"n_ions": 7})
    assert s.call("deck.show", {"section": "source"})["value"]["n_ions"] == 7
    assert s.call("deck.show", {})["deck"] == s.spec.to_dict()
    with pytest.raises(CommandRefused, match="no section 'nope'"):
        s.call("deck.show", {"section": "nope"})
    assert len(s.history) == 2                     # a query is not recorded


def test_deck_examples_lists_the_shipped_decks():
    s = Session()
    out = s.call("deck.examples", {})
    by = {d["rel"]: d for d in out["decks"]}
    assert not [d for d in out["decks"] if "problem" in d]
    assert by["einzel_round_r-z.json"]["coords"] == "rz"
    assert by["einzel_round_r-z.json"]["summary"]
    q3 = by["quadrupole_stl_rods_full_3-d.json"]
    assert q3["depth_mm"] and q3["depth_mm"] > 0
    assert all(Path(d["path"]).is_file() for d in out["decks"])
    # decks marked _ui_hidden ship (notebooks and tests fly them) but are
    # not offered: named in hidden, never in decks; two TOF examples remain
    assert set(out["hidden"]) == {
        "reflectron_tof_r-z_hard_mirror.json",
        "reflectron_tof_r-z_time-focused_mirror.json",
        "quadrupole_stl_rods_transport.json"}
    assert not set(out["hidden"]) & set(by)
    assert sorted(r for r in by if r.startswith("reflectron_tof")) == [
        "reflectron_tof_oa_refined_wm_matched.json",
        "reflectron_tof_oa_with_detector.json"]
    # a deck it lists loads, and listing is not recorded
    s.execute("deck.load", {"path": by["einzel_round_r-z.json"]["path"]})
    assert [h["cmd"] for h in s.history] == ["deck.load"]


def test_listed_examples_name_their_meshes_relative_and_shipped():
    # an example is JSON a user's own deck could be: its stl_dir is
    # relative to its own file (an absolute one loads only on the machine
    # that wrote it), and every mesh it names ships there
    seen = 0
    out = Session().call("deck.examples", {})
    # the decks it offers and the ones it holds back alike: both ship
    paths = ([d["path"] for d in out["decks"]]
             + [str(Path(out["root"]) / rel) for rel in out["hidden"]])
    for p in paths:
        path = Path(p)
        d = dict(rel=path.name)
        g = json.loads(path.read_text(encoding="utf-8"))["geometry"]
        sd = g.get("stl_dir")
        if not sd:
            continue
        assert not Path(sd).is_absolute(), f"{d['rel']}: absolute stl_dir {sd}"
        for e in g["electrodes"]:
            if e.get("stl"):
                assert (path.parent / sd / e["stl"]).is_file(), \
                    f"{d['rel']} names {e['stl']}, which does not ship"
                seen += 1
    assert seen, "no listed deck names a mesh: nothing was checked"


def test_undo_depth_is_bounded():
    s = Session(undo_depth=2)
    s.execute("deck.load", {"path": EINZEL})
    for v in (1.0, 2.0, 3.0):
        s.execute("drive.set_dc", {"electrode": "centre", "volts": v})
    s.execute("session.undo")
    s.execute("session.undo")
    with pytest.raises(CommandRefused, match="nothing to undo"):
        s.execute("session.undo")


def test_history_replays_to_the_same_deck():
    s = _loaded(EINZEL)
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 33.0})
    s.execute("drive.set_dc", {"electrode": "exit", "volts": 4.0})
    s.execute("session.undo")
    script = json.loads(json.dumps(s.history))      # plain JSON round trip
    r = Session()
    for step in script:
        r.execute(step["cmd"], step["args"])
    assert r.spec.to_json() == s.spec.to_json()


# --------------------------------------------------------- capabilities
def test_capabilities_from_declared_attributes():
    rz = capabilities(_loaded(EINZEL).spec)
    assert rz["route"] == "rz" and rz["coords"] == "rz"
    assert not rz["has_volume"]
    q = capabilities(_loaded(QUAD3D).spec)
    assert q["route"] == "stl3d" and q["has_volume"] and q["field_dims"] == 3
    assert q["rf"] and q["drive_groups"] >= 1
