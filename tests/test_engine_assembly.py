"""The assembly commands (I/O › Assembly): assembly.load, show,
select, solve, seams, fly, save and close, on the two-stage toy assembly
(tests/support/toy_decks.two_stage_assembly: the gas stack's stage, a seam
at x = 18 mm, the r-z lens posed beyond it).

Pinned here, one test per command (its result and its refusals):
  * assembly.load reads and checks a document without solving any stage;
    its first stage becomes the live deck; a refused document leaves the
    deck loaded before in place, refused in the core's words;
  * assembly.show lists the stages with their frame, pose, exit and field
    state, the beam in one line, the seams, what Solve all stages solves
    and what each choice of What flies flies;
  * assembly.select makes a stage the live deck; its edits write back to
    the document, and Undo restores the stage edited before;
  * assembly.solve builds the stages that are not solved;
  * assembly.seams measures each seam once both stages are solved;
  * assembly.fly solves what needs it, flies the beam across the seam and
    keeps the per-stage counts over the whole packet, stale after an edit;
  * solving and flying never mark the document edited (a ladder rung a
    bit off its derived value is derived at load, not by the build);
  * assembly.save writes the document with the edits inline, or returns it;
  * assembly.close returns to a single deck, and Undo reopens it.
Toy decks only, with a temporary cache.
"""
import json

import pytest

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _open(iso, **kw):
    """A session with the toy r-z lens loaded, then the two-stage toy
    assembly opened from its file."""
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", iso))})
    p = toy_decks.write_assembly(iso, toy_decks.two_stage_assembly(**kw),
                                 "two.json")
    s.execute("assembly.load", {"path": str(p)})
    return s, p


def _job(s, name, args=None):
    j = s.submit(name, args or {})
    j.join(300)
    assert j.status == "done", (j.status, j.error)
    return j.result


def test_load_checks_without_solving_and_refuses_in_the_cores_words(iso):
    s, p = _open(iso)
    st = s.state()["assembly"]
    assert st["editing"] == "stack" and st["birth"] == "stack"
    assert [x["name"] for x in st["stages"]] == ["stack", "lens2"]
    assert st["line"] == "assembly · 2 stages · r-z" and not st["edited"]
    assert s.spec.name == "toy r-z lens" and s.build is None
    assert s.state()["pipeline"]["solve"]["status"] == "pending"
    # the birth stage without a source: refused in the core's words, and
    # the deck loaded before stays
    s2 = Session()
    s2.execute("deck.load", {"path": str(toy_decks.write("rz", iso))})
    bad = toy_decks.two_stage_assembly()
    del bad["stages"][0]["spec"]["source"]
    with pytest.raises(CommandRefused, match="is the assembly's birth "
                                             "stage .beam.from_stage. but "
                                             "declares no source"):
        s2.execute("assembly.load", {"text": json.dumps(bad)})
    assert s2.assembly is None and s2.spec.name == "toy r-z lens"
    with pytest.raises(CommandRefused, match="exactly one of them"):
        s2.execute("assembly.load", {"text": "{}", "path": str(p)})
    with pytest.raises(CommandRefused, match="not JSON"):
        s2.execute("assembly.load", {"text": "{"})
    with pytest.raises(CommandRefused, match="assembly schema"):
        s2.execute("assembly.load", {"text": json.dumps({"stages": []})})


def test_load_refuses_the_dead_view_keys_by_name(iso):
    """The document's top-level view block (trace_fraction, trace_floor)
    is read by nothing: refused by name, the deck loaded before kept."""
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", iso))})
    bad = toy_decks.two_stage_assembly()
    bad["view"] = {"trace_fraction": 0.5, "trace_floor": 10}
    with pytest.raises(CommandRefused,
                       match=r"\['trace_fraction', 'trace_floor'\], which "
                             r"are no longer read"):
        s.execute("assembly.load", {"text": json.dumps(bad)})
    assert s.assembly is None and s.spec.name == "toy r-z lens"


def test_fly_refuses_a_birth_stage_whose_source_is_not_set(iso):
    """A beam born from a stage whose ion source is not set
    (source.is_set false): assembly.fly refuses before any stage is built,
    in the engine's words, and the assembly summary carries the same
    reason for Fly; setting that stage's source lifts it."""
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", iso))})
    doc = toy_decks.two_stage_assembly(n=4)
    doc["stages"][0]["spec"]["source"]["is_set"] = False
    s.execute("assembly.load", {"text": json.dumps(doc)})
    why = s.state()["assembly"]["fly_why"]
    assert why.startswith("the beam is born from stack's source "
                          "(beam.from_stage), and stack's ion source is not "
                          "set (source.is_set is false)")
    assert why.endswith("Edit stack and set it in Ions › Source, or with "
                        "source.set, before flying.")
    j = s.submit("assembly.fly", {})
    j.join(60)
    assert j.status == "failed" and why in str(j.error)
    assert s.build is None and not s.assembly.held.builds   # nothing built
    s.execute("source.set", {"n_ions": 4})          # stack is being edited
    assert s.state()["assembly"]["fly_why"] is None


def test_show_states_the_stages_beam_seams_and_what_flies(iso):
    s, _p = _open(iso, n=4)
    sh = s.call("assembly.show", {})
    assert sh["header"] == "ion_gym.assembly/1 · two.json · 2 stages, 1 seam"
    assert sh["chip"] == {"text": "saved", "tone": "plain"}
    stack, lens2 = sh["stages"]
    assert stack["frame"] == "r-z · N2, 0.05 Torr" and stack["born_here"]
    assert stack["pose_text"] == "x +0.0 mm, no rotation"
    assert stack["exit_text"] == "exit: x = 18 mm, +x"
    assert lens2["frame"] == "r-z · vacuum" and not lens2["born_here"]
    assert lens2["pose_text"] == "x +18.0 mm, no rotation"
    assert lens2["exit_text"] == "final stage: no exit"
    assert lens2["source_note"].startswith("lens2's own source does not fly")
    assert [x["field"]["state"] for x in sh["stages"]] == ["unsolved"] * 2
    assert sh["beam"]["line"].startswith(
        "Born from stack's source (beam.from_stage), 4 ions per mass")
    assert sh["seams"][0]["plane"] == "x = 18 mm (world), stack's exit, +x"
    assert sh["solve"]["stages"] == ["stack", "lens2"]
    assert sh["solve"]["disabled"] is None
    all_, one = sh["fly"]
    assert all_["sub"] == "stack → seam at x = 18 mm → lens2 (assembly.fly)"
    assert all_["before"].startswith("Solves stack and lens2 first: ")
    assert one["command"] == "fly.run" and one["fly_label"] == "Fly stack alone"
    assert sh["handoff"] is None
    with pytest.raises(CommandRefused, match="no assembly is loaded"):
        Session().call("assembly.show", {})


def test_select_makes_a_stage_live_and_its_edits_write_back(iso):
    s, _p = _open(iso)
    s.execute("assembly.select", {"stage": "lens2"})
    assert s.assembly.editing == "lens2" and s.state()["deck"] == "toy r-z lens"
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 6.0})
    sh = s.call("assembly.show", {})
    assert sh["edited"] and sh["edited_stages"] == ["lens2"]
    assert sh["chip"]["text"] == "edited, not saved"
    doc = json.loads(s.call("assembly.save", {})["data"])
    centre = [e for e in doc["stages"][1]["spec"]["geometry"]["electrodes"]
              if e["name"] == "centre"][0]
    assert centre["dc"] == 6.0
    # stack is unchanged, so its entry is the one loaded (no source added)
    assert doc["stages"][0]["spec"] == \
        toy_decks.two_stage_assembly()["stages"][0]["spec"]
    s.execute("session.undo", {})               # the edit
    s.execute("session.undo", {})               # the select
    assert s.assembly.editing == "stack" and not s.call(
        "assembly.show", {})["edited"]
    with pytest.raises(CommandRefused, match="no stage 'lens3'"):
        s.execute("assembly.select", {"stage": "lens3"})


def test_solve_builds_the_stages_not_solved(iso):
    s, _p = _open(iso)
    out = _job(s, "assembly.solve", {"stages": ["lens2"]})
    assert [x["stage"] for x in out["stages"]] == ["lens2"]
    assert out["stages"][0]["field_source"] in ("solved", "built")
    states = [x["field"]["state"]
              for x in s.call("assembly.show", {})["stages"]]
    assert states == ["unsolved", "solved"]
    out = _job(s, "assembly.solve")             # the rest: stack only
    assert [x["stage"] for x in out["stages"]] == ["stack"]
    assert s.call("assembly.show", {})["solve"]["disabled"] is not None
    with pytest.raises(CommandRefused, match="no stage 'nope'"):
        s.execute("assembly.solve", {"stages": ["nope"]})


def test_seams_measure_once_both_stages_are_solved(iso):
    s, _p = _open(iso)
    (row,) = s.call("assembly.seams", {})["seams"]
    assert not row["measured"]
    assert row["text"] == ("Not measured: needs both stages solved (stack "
                           "and lens2 are not).")
    _job(s, "assembly.solve")
    (row,) = s.call("assembly.seams", {})["seams"]
    assert row["measured"] and row["verdict"] == "dead"
    assert 0.0 <= row["e_dc_v_per_mm"] <= row["e_max_v_per_mm"] < 1.0
    assert row["tol_text"] == "1 V/mm" and row["text"].startswith("Dead: ")
    with pytest.raises(CommandRefused, match="no assembly is loaded"):
        Session().call("assembly.seams", {})


def test_the_whole_assemblys_fly_and_analyze_follow_its_flight(iso,
                                                                monkeypatch):
    """state.assembly.pipeline: Fly and Analyze of the whole assembly
    (the stage's own pipeline knows only fly.run): pending before a flight,
    fresh after assembly.fly, stale with the Handoff's reason once a stage
    changes, running while assembly.fly runs, failed with its error."""
    import types

    s, _p = _open(iso, n=4, stack_gas="vacuum")
    pipe = lambda: s.state()["assembly"]["pipeline"]  # noqa: E731
    assert pipe() == dict(
        fly=dict(status="pending", reason="the assembly has not flown yet"),
        analyze=dict(status="pending", reason="waits on fly"))
    _job(s, "assembly.fly")
    assert pipe()["fly"] == dict(status="fresh",
                                 reason="the assembly flown as it stands")
    assert pipe()["analyze"]["status"] == "fresh"
    # the stage's own Fly still knows only fly.run (it has never flown)
    assert s.state()["pipeline"]["fly"]["status"] == "pending"
    s.execute("source.set", {"n_ions": 5})
    assert pipe()["fly"]["status"] == "stale"
    assert pipe()["fly"]["reason"].startswith("stack changed since this "
                                              "flight")
    assert pipe()["analyze"] == dict(status="stale", reason="waits on fly")
    s.undo()
    assert pipe()["fly"]["status"] == "fresh"
    s.job = types.SimpleNamespace(name="assembly.fly")
    try:
        assert pipe()["fly"] == dict(status="running",
                                     reason="assembly.fly is running")
    finally:
        s.job = None

    def boom(*a, **k):
        raise RuntimeError("probe failure")

    monkeypatch.setattr("ion_gym.physics.staged_flight.fly_packet", boom)
    j = s.submit("assembly.fly", {})
    j.join(300)
    assert j.status == "failed"
    assert pipe()["fly"] == dict(
        status="failed",
        reason="assembly.fly failed: RuntimeError: probe failure")
    assert pipe()["analyze"]["status"] == "stale"


def test_a_signed_origin_3d_birth_stage_flies_staged_as_it_flies_alone(iso):
    """The toy 3-D quadrupole in a signed frame (origin_mm [-5, -5]) as the
    birth stage of a one-stage assembly (identity pose) flies as it flies
    alone: births, a windowed wall's fates (x window), and a windowed
    detector's arrivals and points (y window) agree, the staged ones in
    world = deck - shift. Its stations and births are authored in the deck
    frame; the staged flight once took them as the region frame (5 of 6
    births outside the solved domain, the windows 5 mm off)."""
    import numpy as np

    from ion_gym.physics.staged_flight import stage_frame_shift_mm
    from ion_gym.io.sim_spec import SimSpec

    n = 6
    q = toy_decks.quad_on_axis()
    q["source"]["n_ions"] = n
    q["source"]["seed"] = 11
    q["stations"] = [
        dict(name="WALL", kind="aperture_plate", axis="z", pos_mm=3.0,
             window={"x": [0.0, 5.0]}),
        dict(name="DET", kind="detect", on_hit="pass", axis="z",
             pos_mm=5.0, window={"y": [-5.0, 0.0]})]
    shift = np.asarray(stage_frame_shift_mm(SimSpec.from_dict(q)), float)
    assert shift.tolist() == [-5.0, -5.0, 0.0]
    alone = Session()
    alone.execute("deck.load_json", {"text": json.dumps(q)})
    alone.execute("fly.run", {"workers": 1})
    trajs = [np.asarray(r.traj) for r in alone.runs[alone.active].results]

    def crossing(t, z0):
        """(x, y) where the deck-frame trace first reaches z0, or None."""
        k = int(np.argmax(t[:, 3] >= z0))
        if t[k, 3] < z0 or k == 0:
            return None
        a = (z0 - t[k - 1, 3]) / (t[k, 3] - t[k - 1, 3])
        return t[k - 1, 1:3] + a * (t[k, 1:3] - t[k - 1, 1:3])

    doc = {"schema": "ion_gym.assembly/1", "name": "signed-origin birth",
           "stages": [{"name": "quad", "spec": q, "gas": "vacuum",
                       "pose": {"offset_mm": [0.0, 0.0, 0.0]}}],
           "beam": {"mz": 100.0, "from_stage": "quad", "n": n}}
    s = Session()
    s.execute("assembly.load", {"text": json.dumps(doc)})
    _job(s, "assembly.fly")
    rec = s.assembly.held.flight
    assert rec["lost_at_birth"] == 0
    walled = 0
    for t, tr, row in zip(trajs, rec["_traces"], rec["_per_ion"]):
        reg = tr["regions"][0]
        # born where the deck births are, in world = deck - shift
        assert np.allclose([reg["x"][0], reg["y"][0], reg["z"][0]],
                           t[0, 1:4] - shift, atol=1e-9)
        wall = crossing(t, 3.0)
        if wall is not None and not 0.0 <= wall[0] <= 5.0:
            walled += 1
            assert row["end_kind"] == 5 and not row["arrived"]
            continue
        det = crossing(t, 5.0)
        hit = det is not None and -5.0 <= det[1] <= 0.0
        assert row["arrived"] == hit
        if hit:
            assert np.allclose([row["x"], row["y"]], det - shift[:2],
                               atol=1e-6)
    assert walled == 2 and rec["detected"] >= 1


def test_fly_hands_the_packet_across_the_seam_and_counts_every_ion(iso):
    s, _p = _open(iso, n=4, stack_gas="vacuum")
    out = _job(s, "assembly.fly")               # solves both stages first
    assert out["n"] == 4 and out["seed"] == 0 and not out["stale"]
    stack, lens2 = (r["values"] for r in out["stages"])
    ended = sum(v for r in out["stages"] for k, v in r["values"].items()
                if k.startswith("end_"))
    assert stack["entered"] == 4
    assert stack["handed_on"] == lens2["entered"] > 0
    assert lens2["handed_on"] is None
    assert out["lost_at_birth"] + out["detected"] + ended == 4
    assert out["detected"] == stack["detected"] + lens2["detected"]
    assert [c["label"] for c in out["columns"]][:5] == [
        "Entered", "Handed on", "Detected", "Hit metal", "Crossed a bound"]
    assert out["seams"][0]["verdict"] == "dead"
    assert s.history[-1] == {"cmd": "assembly.fly", "args": {"seed": 0}}
    # the tally the counts come from, over ions ending in each stage and
    # one lost at birth (staged_flight.stage_counts)
    from ion_gym.physics.staged_flight import stage_counts
    recs = [dict(i=0, arrived=False, stages_entered=1, stage="stack",
                 end_kind=0),
            dict(i=1, arrived=True, stages_entered=2, stage="lens2",
                 end_kind=3),
            dict(i=2, arrived=False, stages_entered=0, stage=None,
                 end_kind=None)]
    c = stage_counts(recs, ["stack", "lens2"])
    assert [(r["entered"], r["handed_on"], r["detected"], r["ended"])
            for r in c["stages"]] == [(2, 1, 0, {0: 1}), (1, 0, 1, {})]
    assert c["lost_at_birth"] == 1
    # an edit of lens2 marks the kept flight stale, naming the stage
    s.execute("assembly.select", {"stage": "lens2"})
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 6.0})
    h = s.call("assembly.show", {})["handoff"]
    assert h["stale"] and h["reason"].startswith(
        "lens2 changed since this flight (a re-weight)")
    with pytest.raises(CommandRefused, match="no assembly is loaded"):
        Session().execute("assembly.fly", {})


def test_solving_and_flying_never_mark_the_deck_edited(iso):
    """A DC ladder rung written one bit off its derived value (as a file
    written by another tool can carry it) is the derived value once
    loaded, so the build that writes every rung leaves the deck as loaded:
    the assembly's chip stays 'saved' after assembly.fly (which solves
    first), and a single deck's deck.changes stays empty after
    field.solve."""
    import numpy as np
    rf = toy_decks.deck("rz_rf")
    rung = next(e for e in rf["geometry"]["electrodes"]
                if e["dc_group"] is not None and e["dc_index"] == 3)
    rung["dc"] = float(np.nextafter(rung["dc"], np.inf))
    doc = toy_decks.two_stage_assembly(n=1, stack_gas="vacuum")
    doc["stages"][0]["spec"] = rf
    p = toy_decks.write_assembly(iso, doc, "ladder.json")
    s = Session()
    s.execute("assembly.load", {"path": str(p)})
    assert s.call("assembly.show", {})["chip"]["text"] == "saved"
    _job(s, "assembly.fly")
    sh = s.call("assembly.show", {})
    assert sh["chip"] == {"text": "saved", "tone": "plain"}, \
        sh["edited_stages"]
    deck = iso / "ladder_deck.json"
    deck.write_text(json.dumps(rf), encoding="utf-8")
    s2 = Session()
    s2.execute("deck.load", {"path": str(deck)})
    _job(s2, "field.solve")
    assert s2.call("deck.changes", {})["n_changes"] == 0


def test_save_writes_the_document_with_the_edits_inline(iso):
    s, p = _open(iso)
    s.execute("assembly.select", {"stage": "lens2"})
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 6.0})
    out = iso / "saved.json"
    r = s.call("assembly.save", {"path": str(out)})
    assert r["path"] == str(out) and r["n_bytes"] == out.stat().st_size
    assert not s.call("assembly.show", {})["edited"]
    s2 = Session()
    s2.execute("assembly.load", {"path": str(out)})
    s2.execute("assembly.select", {"stage": "lens2"})
    assert s2.spec.dc_effective(s2.spec.geometry.electrodes[1]) == 6.0
    got = s.call("assembly.save", {})
    assert got["filename"] == "saved.json" and got["n_bytes"] > 0
    # a name without .json gets it; another file kind's ending is refused
    bare = s.call("assembly.save", {"path": str(iso / "bare")})
    assert bare["path"] == str(iso / "bare.json")
    assert bare["n_bytes"] == (iso / "bare.json").stat().st_size
    with pytest.raises(CommandRefused, match="ends in .json; 'x.csv'"):
        s.call("assembly.save", {"path": str(iso / "x.csv")})
    assert not (iso / "x.csv").exists()
    with pytest.raises(CommandRefused, match="no folder"):
        s.call("assembly.save", {"path": str(iso / "none" / "x.json")})
    from pathlib import Path

    from ion_gym.io.paths import examples_dir
    with pytest.raises(CommandRefused, match="read-only"):
        s.call("assembly.save",
               {"path": str(Path(examples_dir()) / "x.json")})


def test_close_returns_to_a_single_deck_and_undo_reopens(iso):
    s, _p = _open(iso)
    s.execute("assembly.select", {"stage": "lens2"})
    r = s.execute("assembly.close", {})
    assert r == {"closed": "toy gas stack (2-stage variant)",
                 "deck": "toy r-z lens", "unsaved": False}
    assert s.assembly is None and s.state()["assembly"] is None
    s.execute("session.undo", {})
    assert s.assembly.editing == "lens2"
    with pytest.raises(CommandRefused, match="no assembly is loaded"):
        Session().execute("assembly.close", {})
