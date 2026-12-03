"""The engine's run store and run.* commands.

Pinned here:
  * fly.run stores the flight as a named, active run carrying its
    provenance and column names; the name is recorded, so a replay names
    it the same;
  * run.save writes a trajectory file and run.load reads it back as a run
    with the same ions and fates and the file's own provenance;
  * run.export returns the bytes run.save writes (npz) and one row per
    recorded step (csv);
  * run.select and run.clear, and refusals for an unknown run, kind or
    dtype;
  * a replayed script skips effect commands (a replay does not overwrite
    files) unless asked;
  * Session.call runs a command without recording it, and refuses a
    command that edits the deck.
The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import json

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.script import export_script, replay
from tests.support import toy_decks


def _flown(n_ions=4, seed=6):
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=n_ions, seed=seed)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 2, "name": "first"})
    return s


def _fates(results):
    from ion_gym.physics.ion_envelope import summary_fate
    return [(r.index, summary_fate(r.summary)) for r in results]


def test_flight_is_stored_named_and_active():
    s = _flown()
    run = s.runs["first"]
    assert s.active == "first" and run.done == run.total == 4
    assert run.provenance and run.cols
    out = s.execute("fly.run", {"workers": 2})
    assert out["name"] in s.runs and s.active == out["name"]
    assert s.history[-1]["args"]["name"] == out["name"]
    r, _ = replay(export_script(s))
    assert list(r.runs) == list(s.runs)


def test_save_then_load_round_trip(tmp_path):
    s = _flown()
    path = s.execute("run.save", {"path": str(tmp_path / "a.traj.npz")})["path"]
    out = s.execute("run.load", {"path": path, "name": "back"})
    assert out["n_ions"] == 4 and out["n_without_summary"] == 0
    assert _fates(s.runs["back"].results) == _fates(s.runs["first"].results)
    assert s.runs["back"].provenance == s.runs["first"].provenance
    assert s.active == "back"


def test_export_bytes(tmp_path):
    s = _flown()
    npz = s.call("run.export", {"kind": "npz", "name": "first"})["data"]
    p = tmp_path / "e.traj.npz"
    s.execute("run.export", {"kind": "npz", "path": str(p)})
    assert p.read_bytes()[:4] == npz[:4] == b"PK\x03\x04"
    s.execute("run.load", {"path": str(p), "name": "from export"})
    assert _fates(s.runs["from export"].results) == \
        _fates(s.runs["first"].results)
    csv = s.call("run.export", {"kind": "csv"})["data"].decode()
    rows = csv.strip().splitlines()
    n_steps = sum(len(r.traj) for r in s.runs["first"].results)
    assert rows[0].startswith("ion,") and len(rows) - 1 == n_steps


def test_saves_add_their_ending_and_report_the_size(tmp_path):
    """run.save and run.export write the name given with its format's
    ending added when it lacks it (.traj.npz; .csv, and .traj.npz for npz;
    any case kept), and return the path written and n_bytes, the file's
    size on disk; files.save_name gives the same name before the save. A
    name ending in another file kind's ending is refused in the save's
    words, naming the ending expected, and nothing is written."""
    import re
    s = _flown()
    named = [("run.save", None, "a", "a.traj.npz"),
             ("run.export", "csv", "b", "b.csv"),
             ("run.export", "npz", "c", "c.traj.npz"),
             ("run.export", "csv", "d.CSV", "d.CSV")]
    for cmd, kind, given, want in named:
        args = {} if kind is None else {"kind": kind}
        q = s.call("files.save_name", {"for_command": cmd, "name": given,
                                       **args})
        assert (q["name"], q["problem"]) == (want, None)
        r = s.execute(cmd, {**args, "path": str(tmp_path / given)})
        out = tmp_path / want
        assert r["path"] == str(out)
        assert r["n_bytes"] == out.stat().st_size > 0
        assert r["written"] == [dict(path=str(out), n_bytes=r["n_bytes"])]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        w for *_x, w in named)
    refused = [("run.save", None, "x.csv", ".traj.npz"),
               ("run.export", "npz", "x.npz", ".traj.npz"),
               ("run.export", "csv", "x.traj.npz", ".csv")]
    for cmd, kind, given, ending in refused:
        args = {} if kind is None else {"kind": kind}
        q = s.call("files.save_name", {"for_command": cmd, "name": given,
                                       **args})
        assert q["name"] is None
        assert q["problem"].startswith(f"a trajectory file ends in {ending}"
                                       if ending != ".csv" else
                                       "a run's CSV export ends in .csv")
        with pytest.raises(CommandRefused, match=re.escape(q["problem"])):
            s.execute(cmd, {**args, "path": str(tmp_path / given)})
        assert not (tmp_path / given).exists()


def test_select_clear_and_refusals():
    s = _flown()
    s.execute("fly.run", {"workers": 2, "name": "second"})
    s.execute("run.select", {"name": "first"})
    assert s.active == "first"
    with pytest.raises(CommandRefused, match="no run 'nope'"):
        s.execute("run.select", {"name": "nope"})
    with pytest.raises(CommandRefused, match="'kind' must be one of"):
        s.call("run.export", {"kind": "pdf"})
    with pytest.raises(CommandRefused, match="'dtype' must be one of"):
        s.call("run.export", {"kind": "npz", "dtype": "float16"})
    s.execute("run.clear")
    assert s.runs == {} and s.active is None
    with pytest.raises(CommandRefused, match="no run is stored"):
        s.call("run.export", {"kind": "csv"})


def test_replay_skips_effects_unless_asked(tmp_path):
    s = _flown()
    p = tmp_path / "saved.traj.npz"
    s.execute("run.save", {"path": str(p)})
    p.unlink()
    replay(export_script(s))
    assert not p.exists()                     # skipped
    replay(export_script(s), effects=True)
    assert p.exists()                         # run when asked


def test_call_is_not_recorded_and_refuses_deck_edits():
    s = _flown()
    n = len(s.history)
    s.call("run.export", {"kind": "csv"})
    assert len(s.history) == n
    with pytest.raises(CommandRefused, match="edits the deck"):
        s.call("source.set", {"ke_lo": 1.0})
