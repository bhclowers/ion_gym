"""Saves sent to this computer: what the engine says before
the click, and the one file each save sends.

Pinned here:
  * files.save_name's local block: the file sent, the system Save dialog's
    type filter (its description, last ending and media type), one picker
    id per kind of save, both sentences naming the file, and nothing when
    the name is refused; field.save's own file name once solved, with the
    field-only line; a file sent from the allowed folders under its own
    name;
  * the saves with no path take the File name row's name (deck.save,
    run.export, assembly.save is the same rule), their ending added as a
    save into a folder adds it, a name ending in another kind's ending
    refused, and a name with no file sent refused;
  * field.save with send sends the field file only (it carries its deck:
    field_io opens it alone) and writes no folder, label or deck JSON;
    run.save with send sends the trajectory file under the name given;
    each is a temporary file in the session's send folder.
The deck is the toy r-z lens (tests/support/toy_decks.py), solved and
flown with two ions on a temporary cache.
"""
import json
from pathlib import Path

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.deckfile import FIELD_ONLY, SentFile
from tests.support import toy_decks


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ION_GYM_FIELDS", str(tmp_path / "fields"))
    from ion_gym.physics import build_planar, build_rz, build_stl, \
        build_stl3d
    for m in (build_planar, build_rz, build_stl, build_stl3d):
        m.clear_memory_cache()
    return tmp_path


def _session(tmp_path):
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=2, seed=4)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.sends = tmp_path / "sends"
    return s


def _name(s, **args):
    return s.call("files.save_name", args)


def test_save_name_says_what_is_sent_before_the_click(isolated):
    s = _session(isolated)
    deck = _name(s, for_command="deck.save", name="lens")
    local = deck["local"]
    assert deck["name"] == "lens.json" and local["sends"] == "lens.json"
    assert (local["description"], local["ending"], local["media_type"]) == (
        "ion_gym deck", ".json", "application/json")
    assert local["picker_id"] == "ion_gym_deck" and local["several"] is None
    assert local["with_picker"] == (
        "Opens your system's Save dialog with lens.json; you choose the "
        "folder. The engine never learns where it went.")
    assert local["without_picker"] == (
        "This browser saves lens.json to its Downloads folder, or asks "
        "where, depending on its settings.")
    assert local["history"] == "to this computer"
    # a trajectory file: the filter takes the last ending, the name keeps
    # the whole one; one picker id per kind of save
    run = _name(s, for_command="run.export", name="scan", kind="npz")["local"]
    assert (run["sends"], run["ending"], run["description"]) == (
        "scan.traj.npz", ".npz", "ion_gym trajectory file")
    csv = _name(s, for_command="run.export", name="scan", kind="csv")["local"]
    assert (csv["picker_id"], csv["media_type"]) == ("ion_gym_export",
                                                     "text/csv")
    # a refused name says nothing about sending it
    bad = _name(s, for_command="run.save", name="scan.csv")
    assert bad["problem"] is not None and bad["local"] is None
    # a file from the allowed folders goes under its own name
    files = _name(s, for_command="download", name="old.field.npz")["local"]
    assert (files["sends"], files["description"], files["picker_id"]) == (
        "old.field.npz", "ion_gym field", "ion_gym_files")
    # field.save names its own file, once there is a solved field
    with pytest.raises(CommandRefused, match="nothing to save"):
        _name(s, for_command="field.save")
    s.execute("field.solve")
    field = _name(s, for_command="field.save")
    assert field["name"].endswith(".field.npz")
    assert field["local"]["sends"] == field["name"]
    assert field["local"]["several"] == FIELD_ONLY
    with pytest.raises(CommandRefused, match="names its own file"):
        _name(s, for_command="field.save", name="x")


def test_saves_with_no_path_take_the_name_given(isolated, tmp_path):
    s = _session(isolated)
    named = s.execute("deck.save", {"filename": "lens"})
    assert named["filename"] == "lens.json"
    assert json.loads(named["data"])["name"] == "toy r-z lens"
    # empty: the engine's own name (deck.changes' save_default)
    default = s.call("deck.changes", {})["save_default"]["name"]
    assert s.execute("deck.save", {})["filename"] == default
    with pytest.raises(CommandRefused, match="ends in .json"):
        s.execute("deck.save", {"filename": "lens.csv"})
    with pytest.raises(CommandRefused, match="without a folder"):
        s.execute("deck.save", {"filename": "a/lens"})
    with pytest.raises(CommandRefused, match="the path names the file"):
        s.execute("deck.save", {"path": str(tmp_path / "x.json"),
                                "filename": "lens"})
    assert not (tmp_path / "x.json").exists()
    # the deck sent does not count as saved
    assert s.call("deck.changes", {})["base"]["how"] == "loaded"
    s.execute("fly.run", {"workers": 1, "name": "scan 1"})
    csv = s.execute("run.export", {"kind": "csv", "filename": "mine"})
    assert csv["filename"] == "mine.csv"
    npz = s.execute("run.export", {"kind": "npz"})
    assert npz["filename"] == "scan_1.traj.npz"


def test_field_and_run_send_one_file_each(isolated):
    s = _session(isolated)
    s.execute("field.solve")
    out = s.execute("field.save", {"send": True})
    sent = out["data"]
    assert isinstance(sent, SentFile)
    assert Path(sent.path).parent == s.sends
    assert out["filename"] == sent.filename
    assert sent.filename.endswith(".field.npz")
    assert out["n_bytes"] == Path(sent.path).stat().st_size
    assert out["notes"] == [FIELD_ONLY]
    # the field file alone: no deck JSON beside it, no folder left behind,
    # nothing written to the fields folder; it carries its own deck
    assert sorted(p.name for p in s.sends.iterdir()) == [
        Path(sent.path).name]
    assert not (isolated / "fields").exists()
    from ion_gym.io import field_io
    spec, _meta = field_io.read_spec_from_field(sent.path)
    assert spec.name == "toy r-z lens"
    for bad in ({"directory": str(isolated)}, {"label": "x"}):
        with pytest.raises(CommandRefused, match="takes no"):
            s.execute("field.save", {"send": True, **bad})
    s.execute("fly.run", {"workers": 1, "name": "first"})
    run = s.execute("run.save", {"send": True, "filename": "mine"})
    assert run["filename"] == "mine.traj.npz"
    assert isinstance(run["data"], SentFile)
    trajs, _meta, _warn = field_io.load_trajectories(run["data"].path,
                                                     s.spec)
    assert len(trajs) == 2
    # with no name, the one the trajectories folder would give it
    plain = s.execute("run.save", {"send": True})
    assert plain["filename"] == field_io.trajectory_file_name(
        field_io.read_trajectory_meta(plain["data"].path))
    with pytest.raises(CommandRefused, match="not both"):
        s.execute("run.save", {"send": True, "path": str(isolated / "r")})
    with pytest.raises(CommandRefused, match="the path names the file"):
        s.execute("run.save", {"filename": "mine"})
