"""The file commands: deck.save, deck.check, deck.changes, files.list,
field.open, geometry.set_pitch, geometry.sizing, fly.run's replace_runs,
session.revert_launch and drive.import_groups.

Pinned here, one test per command (its result and its refusals):
  * deck.save writes the live deck to a path (and the deck then counts as
    saved), or returns the bytes and a file name; it refuses a path in the
    shipped examples, a name not ending in .json and a missing folder;
    with text, it writes (or returns) that text as given, only when it
    would load, and the loaded deck and its base stay;
  * deck.check reads text or a path without loading it: parse errors,
    refusals and changes each carry their line, a change its stage; text
    with loaded_from resolves its relative meshes beside that file;
  * deck.changes lists the edits since the load as commands, with what
    changed from what, and where Save deck writes by default (never the
    read-only examples); an undo across a load brings back the earlier
    deck's file and base, and an edit's undo keeps a base a save moved;
    the state's deck_serial moves on a load only (not an edit, a save, an
    undo or a redo);
  * files.list lists decks, assemblies, fields and run files of the allowed
    folders with their fit to the loaded deck and each action's refusal,
    and each deck row's Import drive groups with its note;
  * field.open opens a field file's own deck and reinstates its field;
  * geometry.sizing states the cost at a candidate pitch, and
    geometry.set_pitch sets it (the raster goes stale); a pitch or a
    smallest feature that is not a finite number above 0 refuses by name;
  * a deck whose STL mesh disappears leaves the session working: its
    stages show stale naming the file, deck.load_json refuses a deck whose
    meshes are missing, another deck replaces it; a failure computing the
    signatures after a command puts the deck back;
  * fly.run replace_runs drops the earlier stored runs;
  * session.revert_launch goes back to the launch deck and drops the runs;
  * drive.import_groups takes another deck's drive groups and says so in
    one line.
The path confinement every server applies refuses each new path argument
outside the allowed folders, and a write into the examples; and, in a
confined session, every file a deck names inside its own JSON (meshes,
births file) outside them, by name and before anything reads it, through
each door a deck enters by (deck.load, deck.load_json, deck.check,
session.revert_launch, assembly.load, field.open, run.load); the library
takes the same deck as it is.
Toy decks only (tests/support/toy_decks.py), with a temporary cache,
fields and trajectories folder.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.confine import Confinement, path_args
from ion_gym.engine.registry import REGISTRY
from ion_gym.io import paths
from tests.support import toy_decks


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ION_GYM_FIELDS", str(tmp_path / "fields"))
    monkeypatch.setenv("ION_GYM_TRAJECTORIES", str(tmp_path / "traj"))
    from ion_gym.physics import build_planar, build_rz, build_stl, \
        build_stl3d
    for m in (build_planar, build_rz, build_stl, build_stl3d):
        m.clear_memory_cache()
    decks = tmp_path / "decks"
    decks.mkdir()
    return tmp_path


def _session(iso, name="rz"):
    """A session confined to the temporary folders plus the examples (read
    only), with the toy deck loaded from its file."""
    s = Session()
    s.allowed = Confinement(
        allowed=[paths.examples_dir(), iso / "fields", iso / "traj",
                 iso / "decks"],
        read_only=[paths.examples_dir()])
    p = toy_decks.write(name, iso / "decks")
    s.execute("deck.load", {"path": str(p)})
    return s, p


def _confine(session, name, args):
    spec = REGISTRY.get(name)
    return session.allowed.check(name, args, path_args(REGISTRY)[name],
                                 writes=spec.effect)


def test_deck_save(iso):
    s, p = _session(iso)
    s.execute("source.set", {"n_ions": 20})
    out = iso / "decks" / "saved.json"
    r = s.execute("deck.save", {"path": str(out)})
    assert r["path"] == str(out) and r["n_bytes"] == out.stat().st_size
    assert json.loads(out.read_text())["source"]["n_ions"] == 20
    ch = s.call("deck.changes", {})
    assert ch["base"] == dict(path=str(out), how="saved",
                              name="toy r-z lens")
    assert ch["n_changes"] == 0
    got = s.call("deck.save", {})
    assert json.loads(got["data"].decode())["source"]["n_ions"] == 20
    assert got["filename"] == "saved.json"
    ex = paths.examples_dir() / "toy_copy.json"
    with pytest.raises(CommandRefused, match="read-only"):
        s.execute("deck.save", {"path": str(ex)})
    assert not ex.exists()
    with pytest.raises(CommandRefused, match="ends in .json"):
        s.execute("deck.save", {"path": str(iso / "decks" / "x.csv")})
    assert not (iso / "decks" / "x.csv").exists()
    # a name without .json gets it
    bare = s.execute("deck.save", {"path": str(iso / "decks" / "bare")})
    assert bare["path"] == str(iso / "decks" / "bare.json")
    assert bare["n_bytes"] == (iso / "decks" / "bare.json").stat().st_size
    assert not (iso / "decks" / "bare").exists()
    with pytest.raises(CommandRefused, match="no folder"):
        s.execute("deck.save", {"path": str(iso / "none" / "x.json")})
    with pytest.raises(CommandRefused, match="no deck is loaded"):
        Session().call("deck.save", {})
    # what every server applies before the engine sees the path
    with pytest.raises(CommandRefused, match="outside the allowed folders"):
        _confine(s, "deck.save", {"path": str(iso / "x.json")})
    with pytest.raises(CommandRefused, match="read-only"):
        _confine(s, "deck.save", {"path": str(ex)})


def test_deck_save_elsewhere_rewrites_a_relative_stl_dir(iso):
    """An STL deck whose stl_dir is relative ('.') saved into another folder
    has stl_dir rewritten to reach the same meshes from there, stated in a
    note, and the saved deck loads; saved beside its own file it keeps '.'
    and says nothing."""
    s, p = _session(iso, "xyz_stl_rf")
    sub = iso / "decks" / "sub"
    sub.mkdir()
    out = sub / "saved.json"
    r = s.execute("deck.save", {"path": str(out)})
    assert json.loads(out.read_text())["geometry"]["stl_dir"] == ".."
    assert len(r["notes"]) == 1
    assert r["notes"][0].startswith("stl_dir rewritten from '.' to '..' "
                                    "(relative to the saved file's folder)")
    assert str((iso / "decks").resolve()) in r["notes"][0]
    # the saved deck reads the same meshes from its new folder
    from ion_gym.io.stl_resolve import resolve_stl_dir
    s2 = Session()
    s2.execute("deck.load", {"path": str(out)})
    d2 = resolve_stl_dir(s2.spec)
    assert d2.resolve() == (iso / "decks").resolve()
    assert all((d2 / el.stl).is_file()
               for el in s2.spec.geometry.electrodes)
    # saved beside its own file: unchanged, no note
    s3, _ = _session(iso, "xyz_stl_rf")
    beside = iso / "decks" / "beside.json"
    r3 = s3.execute("deck.save", {"path": str(beside)})
    assert json.loads(beside.read_text())["geometry"]["stl_dir"] == "."
    assert r3["notes"] == []


def test_deck_save_text(iso):
    """deck.save text writes (or returns) the given deck text as it is,
    refused unless deck.check passes it; the loaded deck and the file it
    counts as saved to stay; the download's name is the file's with
    '_edited'."""
    from ion_gym.engine.commands.deck import SAVED_TEXT_NOTE
    s, p = _session(iso)
    d = json.loads(p.read_text())
    d["source"]["n_ions"] = 7
    text = json.dumps(d, indent=1)
    out = iso / "decks" / "kept.json"
    r = s.execute("deck.save", {"text": text, "path": str(out)})
    assert out.read_text(encoding="utf-8") == text     # as given
    n = len(text.encode())
    assert r == dict(path=str(out), n_bytes=n, notes=[SAVED_TEXT_NOTE],
                     written=[dict(path=str(out), n_bytes=n)])
    # not the loaded deck, and not a save of it
    assert s.spec.source.n_ions == 2
    ch = s.call("deck.changes", {})
    assert ch["base"]["path"] == str(p) and ch["base"]["how"] == "loaded"
    assert ch["save_text_default"]["name"] == "rz_edited.json"
    assert ch["save_text_default"]["folder"] == ch["save_default"]["folder"]
    got = s.call("deck.save", {"text": text})
    assert got["data"] == text.encode() and got["filename"] == "rz_edited.json"
    assert got["notes"] == [SAVED_TEXT_NOTE]
    # only text that would load: deck.load_json's refusals, nothing written
    bad = iso / "decks" / "bad.json"
    with pytest.raises(CommandRefused, match="not a readable deck"):
        s.execute("deck.save", {"text": "{", "path": str(bad)})
    d["geometry"]["mm_per_gu"] = 0.0
    with pytest.raises(CommandRefused, match="is refused"):
        s.execute("deck.save", {"text": json.dumps(d), "path": str(bad)})
    secret, named = _secret(iso)
    with pytest.raises(CommandRefused, match=OUTSIDE):
        s.call("deck.save", {"text": json.dumps(named)})
    with pytest.raises(CommandRefused, match="ends in .json"):
        s.execute("deck.save", {"text": text,
                                "path": str(iso / "decks" / "x.traj.npz")})
    assert not bad.exists()
    # a relative mesh folder written elsewhere is rewritten, and said
    s2, p2 = _session(iso, "xyz_stl_rf")
    sub = iso / "decks" / "sub"
    sub.mkdir()
    r2 = s2.execute("deck.save", {"text": p2.read_text(),
                                  "path": str(sub / "s.json")})
    assert json.loads((sub / "s.json").read_text())["geometry"]["stl_dir"] \
        == ".."
    assert r2["notes"][0].startswith("stl_dir rewritten from '.' to '..'")
    assert r2["notes"][-1] == SAVED_TEXT_NOTE


def _edited_text(d, pitch, dc):
    d = json.loads(json.dumps(d))
    d["geometry"]["mm_per_gu"] = pitch
    d["geometry"]["electrodes"][1]["dc"] = dc
    return json.dumps(d, indent=1)


def test_deck_check(iso):
    s, p = _session(iso)
    loaded = s.call("deck.show", {})["deck"]
    n_hist = len(s.history)
    text = _edited_text(loaded, 0.25, 6.0)
    r = s.call("deck.check", {"text": text})
    assert r["passes"] and r["parses"] and r["n_changes"] == 2
    lines = text.splitlines()
    by_path = {c["path"]: c for c in r["changes"]}
    pitch = by_path["geometry.mm_per_gu"]
    assert '"mm_per_gu"' in lines[pitch["line"] - 1]
    assert pitch["stage"] == "raster" and r["invalidates"] == "raster"
    dc = by_path["geometry.electrodes[1].dc"]
    assert '"dc": 6.0' in lines[dc["line"] - 1] and dc["stage"] == "weights"
    assert r["size"]["grid_text"] == "81 × 21"
    assert r["size"]["n_nodes"] == 81 * 21
    # nothing was loaded
    assert s.spec.geometry.mm_per_gu == 0.5 and len(s.history) == n_hist
    # a parse error carries its line
    broken = text.replace('"dc": 6.0,', '"dc": 6.0', 1)
    r = s.call("deck.check", {"text": broken})
    (prob,) = r["problems"]
    assert not r["parses"] and prob["kind"] == "parse"
    assert prob["line"] == dc["line"] + 1
    assert prob["text"].startswith("the text is not a readable deck")
    # a refusal carries the line of the value it names
    r = s.call("deck.check", {"text": _edited_text(loaded, 0.0, 5.0)})
    refusals = [q for q in r["problems"] if q["kind"] == "refusal"]
    assert not r["passes"] and refusals and r["size"] is None
    assert refusals[0]["line"] == pitch["line"]
    # an unchanged deck is in sync; a path reads the file
    r = s.call("deck.check", {"path": str(p)})
    assert r["passes"] and r["in_sync"] and r["path"] == str(p)
    with pytest.raises(CommandRefused, match="exactly one"):
        s.call("deck.check", {"text": text, "path": str(p)})
    with pytest.raises(CommandRefused, match="exactly one"):
        s.call("deck.check", {})
    with pytest.raises(CommandRefused, match="no deck file"):
        s.call("deck.check", {"path": str(iso / "decks" / "none.json")})
    with pytest.raises(CommandRefused, match="outside the allowed folders"):
        _confine(s, "deck.check", {"path": str(iso / "x.json")})


def test_deck_check_with_an_stl_deck_whose_stl_dir_is_relative(iso):
    """deck.check while an STL deck with a relative stl_dir ('.') is loaded
    reads the loaded deck's meshes beside its own file (it read them from
    the working folder: a failure on every check, by path or text); a deck
    checked whose meshes cannot be read is refused with deck.load_json's
    STL preflight report, never a failure, and a change naming a missing
    mesh is not staged, saying why. The toy STL deck, read only."""
    s, p = _session(iso, "xyz_stl_rf")
    r = s.call("deck.check", {"path": str(p)})
    assert r["passes"] and r["in_sync"] and r["size"] is not None
    # an edit, checked by its file beside the meshes
    d = json.loads(p.read_text())
    d["integration"]["dt_ns"] = 1.0
    edited = iso / "decks" / "edited.json"
    edited.write_text(json.dumps(d, indent=1))
    r = s.call("deck.check", {"path": str(edited)})
    assert r["passes"] and r["n_changes"] == 1
    assert r["changes"][0]["stage"] == "fly" and r["invalidates"] == "fly"
    # text has no file: its relative meshes resolve against the working
    # folder, outside a server's allowed folders; in the library, the
    # preflight's refusal, as Apply (deck.load_json) without loaded_from
    r = s.call("deck.check", {"text": p.read_text()})
    assert not r["passes"] and "outside the allowed folders" in r["refusal"]
    lib = Session()
    lib.execute("deck.load", {"path": str(p)})
    r = lib.call("deck.check", {"text": p.read_text()})
    assert not r["passes"] and r["size"] is None
    assert r["refusal"].startswith("STL preflight for")
    assert "CWD fallback" in r["refusal"]
    assert r["size_why"] == "not sized: its STL meshes are refused"
    with pytest.raises(CommandRefused, match="STL preflight"):
        lib.execute("deck.load_json", {"text": p.read_text()})
    # a mesh the deck names that is not there
    d = json.loads(p.read_text())
    gone = d["geometry"]["electrodes"][0]["stl"]
    d["geometry"]["electrodes"][0]["stl"] = "missing.stl"
    missing = iso / "decks" / "missing_mesh.json"
    missing.write_text(json.dumps(d, indent=1))
    r = s.call("deck.check", {"path": str(missing)})
    assert not r["passes"] and "MISSING (1): missing.stl" in r["refusal"]
    assert r["invalidates"] is None
    (ch,) = [c for c in r["changes"] if c["path"].endswith(".stl")]
    assert ch["before"] == gone and ch["after"] == "missing.stl"
    assert ch["stage"] is None
    assert ch["stage_why"].startswith("this change alone does not make a "
                                      "deck (FileNotFoundError")


def test_deck_check_of_text_at_the_file_it_came_from(iso):
    """deck.check of a deck's text with loaded_from reads its relative
    meshes beside that file, as deck.load_json (Apply JSON) reads them, so
    the text of an STL deck with a relative stl_dir passes and its edits
    are staged; loaded_from is confined as deck.load_json's is (a server
    refuses one outside the allowed folders, by name) and refused beside
    path. The toy STL deck, read only."""
    s, p = _session(iso, "xyz_stl_rf")
    text = p.read_text()
    r = s.call("deck.check", {"text": text, "loaded_from": str(p)})
    assert r["passes"] and r["in_sync"] and r["size"] is not None
    d = json.loads(text)
    d["integration"]["dt_ns"] = 1.0
    r = s.call("deck.check", {"text": json.dumps(d, indent=1),
                              "loaded_from": str(p)})
    assert r["passes"] and r["n_changes"] == 1
    assert r["changes"][0]["stage"] == "fly" and r["invalidates"] == "fly"
    # the library too: the same text, refused without it (the preflight's
    # working-folder fallback), passes at the deck's file
    lib = Session()
    lib.execute("deck.load", {"path": str(p)})
    assert not lib.call("deck.check", {"text": text})["passes"]
    assert lib.call("deck.check", {"text": text,
                                   "loaded_from": str(p)})["passes"]
    with pytest.raises(CommandRefused, match="loaded_from goes with text"):
        s.call("deck.check", {"path": str(p), "loaded_from": str(p)})
    # what every server applies before the engine sees it, as for Apply
    assert path_args(REGISTRY)["deck.check"] == ("path", "loaded_from")
    for name in ("deck.check", "deck.load_json"):
        with pytest.raises(CommandRefused, match="argument 'loaded_from'.* "
                                                 "outside the allowed"):
            _confine(s, name, {"text": text,
                               "loaded_from": str(iso / "elsewhere.json")})


def test_a_path_argument_holding_a_nul_is_refused_by_name(iso):
    """A NUL character in a path argument names no file: every server's
    confinement refuses it by name (it reached Path.resolve as a
    ValueError, a failure, not a refusal)."""
    s, _p = _session(iso)
    nul = str(iso / "decks" / "a\x00b.json")
    for name, args in (("deck.check", {"path": nul}),
                       ("deck.save", {"path": nul}),
                       ("field.open", {"path": nul})):
        with pytest.raises(CommandRefused, match="argument 'path' names no "
                                                 "file: it holds a NUL"):
            _confine(s, name, args)


def test_deck_changes(iso):
    s, p = _session(iso)
    s.execute("source.set", {"n_ions": 20})
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 7.0})
    r = s.call("deck.changes", {})
    assert r["base"]["path"] == str(p) and r["base"]["how"] == "loaded"
    assert r["n_changes"] == 2 and r["reproduces"]
    rows = {c["command"]: c for c in r["commands"]}
    assert rows["source.set"]["args"] == {"n_ions": 20}
    (part,) = rows["source.set"]["parts"]
    assert part["before"] == 2 and part["after"] == 20
    assert part["text"].endswith("2 → 20")
    assert rows["drive.set_dc"]["parts"][0]["text"].endswith("5 V → 7 V")
    d = r["save_default"]
    assert d["path"] == str(p) and d["exists"] and d["why"] == \
        "the deck's own folder"
    # a deck from the shipped examples saves to the outputs folder
    ex = sorted(paths.examples_dir().glob("*.json"))[0]
    assert s.state()["deck_serial"] == 1         # the load; edits do not move it
    s.execute("deck.load", {"path": str(ex)})
    assert s.state()["deck_serial"] == 2
    d = s.call("deck.changes", {})["save_default"]
    assert Path(d["folder"]) == Path(paths.outputs_dir()).resolve()
    assert "read-only" in d["why"]
    # undo across the load: the lens as edited, its file and the changes'
    # base come back; redo loads the example again, with its own base
    s.execute("session.undo")
    r = s.call("deck.changes", {})
    assert r["base"]["path"] == str(p) and r["n_changes"] == 2
    assert s.spec._loaded_from == str(p)
    s.execute("session.redo")
    r = s.call("deck.changes", {})
    assert r["base"]["path"] == str(ex) and r["n_changes"] == 0
    assert s.spec._loaded_from == str(ex)
    # an edit's undo keeps a base a save moved since
    s.execute("session.undo")
    s.execute("source.set", {"n_ions": 30})
    out = iso / "decks" / "saved.json"
    s.execute("deck.save", {"path": str(out)})
    s.execute("session.undo")
    r = s.call("deck.changes", {})
    assert r["base"]["path"] == str(out) and r["base"]["how"] == "saved"
    assert s.spec._loaded_from == str(p)
    # an undo or redo of a load, an edit and a save are no new deck
    assert s.state()["deck_serial"] == 2
    # the commands that replace the deck with another
    assert {n for n in REGISTRY.names() if REGISTRY.get(n).new_deck} == {
        "deck.load", "deck.load_json", "assembly.load", "field.open",
        "session.revert_launch", "deck.from_meshes"}
    with pytest.raises(CommandRefused, match="no deck is loaded"):
        Session().call("deck.changes", {})


@pytest.fixture
def solved(iso):
    """The toy r-z lens solved and its field saved to the fields folder."""
    s, p = _session(iso)
    s.execute("field.solve")
    f = s.execute("field.save", {})["path"]
    return s, p, f


def test_files_list(solved, iso):
    s, p, f = solved
    decks = iso / "decks"
    toy_decks.write("rz_rf", decks)
    toy_decks.write_assembly(decks)
    (decks / "broken.json").write_text("{", encoding="utf-8")
    (decks / "notes.json").write_text('{"a": 1}', encoding="utf-8")
    (decks / "run.csv").write_text("t,x\n0,0\n", encoding="utf-8")
    np.savez(iso / "fields" / "scratch.npz", a=np.zeros(3))
    (iso / "traj").mkdir()
    (iso / "traj" / "bad.traj.npz").write_bytes(b"not a zip")
    r = s.call("files.list", {})
    rows = {Path(x["path"]).name: x for x in r["files"]}
    assert "notes.json" not in rows
    assert rows["rz.json"]["chip"]["text"] == "loaded"
    assert rows["rz.json"]["actions"][0]["disabled"].startswith(
        "this is the loaded deck's file")
    assert rows["rz_rf.json"]["chip"]["text"] == "r-z"
    assert rows["rz_rf.json"]["actions"][0]["disabled"] is None
    # the import picker's action, beside the row's own actions
    from ion_gym.engine.commands.files import IMPORT_NOTE, IMPORT_OWN_NOTE
    imp = rows["rz_rf.json"]["import_action"]
    assert (imp["label"], imp["command"], imp["args"], imp["disabled"],
            imp["note"]) == ("Import drive groups", "drive.import_groups",
                             {"path": rows["rz_rf.json"]["path"]}, None,
                             IMPORT_NOTE)
    assert [a["command"] for a in rows["rz_rf.json"]["actions"]] == [
        "deck.load"]
    assert rows["rz.json"]["loaded"] and not rows["rz_rf.json"]["loaded"]
    assert rows["rz.json"]["import_action"]["note"] == IMPORT_OWN_NOTE
    assert rows["broken.json"]["import_action"]["disabled"].startswith(
        "drive.import_groups would refuse: the file cannot be read")
    assert rows["assembly.json"]["import_action"] is None
    assert rows["assembly.json"]["kind"] == "assembly"
    assert rows["broken.json"]["chip"]["text"] == "unreadable"
    assert rows["run.csv"]["kind"] == "export"
    field_row = rows[Path(f).name]
    assert field_row["chip"]["text"] == "matches this deck"
    acts = {a["label"]: a for a in field_row["actions"]}
    assert acts["Load field"]["disabled"] is None
    assert acts["Open deck and field"]["args"] == {"path": field_row["path"]}
    assert rows["scratch.npz"]["problem"] and rows["scratch.npz"]["kind"] \
        == "field"
    assert rows["bad.traj.npz"]["kind"] == "run"
    assert rows["bad.traj.npz"]["chip"]["text"] == "unreadable"
    counts = {k["kind"]: k["count"] for k in r["kinds"]}
    assert counts["field"] == 2 and counts["run"] == 1
    roles = {x["role"] for x in r["folders"]}
    assert "examples" in roles
    # another deck loaded: the field does not fit, in field.load's words
    s.execute("deck.load", {"path": str(decks / "rz_rf.json")})
    rows = {Path(x["path"]).name: x
            for x in s.call("files.list", {"kind": "field"})["files"]}
    acts = {a["label"]: a for a in rows[Path(f).name]["actions"]}
    assert acts["Load field"]["disabled"].startswith(
        "field.load would refuse:")
    assert "different geometry" in acts["Load field"]["disabled"]
    assert {x["kind"] for x in rows.values()} == {"field"}
    with pytest.raises(CommandRefused, match="not one of the allowed"):
        s.call("files.list", {"directory": str(iso)})
    with pytest.raises(CommandRefused, match="outside the allowed folders"):
        _confine(s, "files.list", {"directory": str(iso)})


def test_field_open(solved, iso):
    s, p, f = solved
    s.execute("cache.clear")
    toy_decks.write("rz_rf", iso / "decks")
    s.execute("deck.load", {"path": str(iso / "decks" / "rz_rf.json")})
    r = s.execute("field.open", {"path": f})
    assert r["name"] == "toy r-z lens" and s.spec.name == "toy r-z lens"
    from ion_gym.io import field_io
    assert field_io.is_solved(s.spec)
    assert s.history[-1]["cmd"] == "field.open"
    other = iso / "fields" / "other.npz"
    np.savez(other, a=np.zeros(3))
    with pytest.raises(CommandRefused, match="not an ion_gym field file"):
        s.execute("field.open", {"path": str(other)})
    assert s.spec.name == "toy r-z lens"
    with pytest.raises(CommandRefused, match="outside the allowed folders"):
        _confine(s, "field.open", {"path": str(iso / "x.field.npz")})


def test_pitch_and_sizing(iso):
    s, _p = _session(iso)
    r = s.call("geometry.sizing", {"pitch_mm": 0.25, "min_feature_mm": 0.5})
    assert r["now"]["grid_text"] == "41 × 11" and r["now"]["n_nodes"] == 451
    assert r["at"]["grid_text"] == "81 × 21" and r["changes"]
    assert r["at"]["min_feature_cells"] == pytest.approx(2.0)
    assert any("cells" in w for w in r["at"]["warnings"])
    assert s.call("geometry.sizing", {})["at"] is None
    s.execute("field.solve")
    out = s.execute("geometry.set_pitch", {"pitch_mm": 0.25})
    assert out["pitch_before_mm"] == 0.5 and s.spec.geometry.mm_per_gu == 0.25
    assert s.state()["pipeline"]["raster"]["status"] == "stale"
    with pytest.raises(CommandRefused, match="already 0.25"):
        s.execute("geometry.set_pitch", {"pitch_mm": 0.25})
    with pytest.raises(CommandRefused, match="more than 0"):
        s.execute("geometry.set_pitch", {"pitch_mm": 0.0})
    with pytest.raises(CommandRefused, match="more than 0"):
        s.call("geometry.sizing", {"pitch_mm": -1.0})
    with pytest.raises(CommandRefused, match="no deck is loaded"):
        Session().call("geometry.sizing", {})
    # not a number the solve can take: refused by name, in the engine's
    # words (infinity reached set_pitch as "cannot convert float NaN")
    with pytest.raises(CommandRefused, match="'pitch_mm' .Grid pitch. must "
                                             "be finite, got inf"):
        s.execute("geometry.set_pitch", {"pitch_mm": float("inf")})
    for bad in (float("nan"), -1.0, 0.0):
        with pytest.raises(CommandRefused,
                           match="'min_feature_mm' .Smallest feature."):
            s.call("geometry.sizing", {"min_feature_mm": bad})
    with pytest.raises(CommandRefused, match="more than 0 mm, got -1.0"):
        s.call("geometry.sizing", {"min_feature_mm": -1.0})


def test_a_deck_whose_mesh_disappears_does_not_wedge_the_session(iso):
    # the toy STL deck, read only (nothing is solved): a mesh deleted
    # after the load leaves every command working; the stages show stale
    # with the file named, never fresh; another deck replaces it
    from ion_gym.engine.pipeline import Stage
    s, p = _session(iso, "xyz_stl_rf")
    # as if solved: the field stages completed at the deck's signatures
    s.pipeline.mark_done([Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS], s.spec)
    assert s.state()["pipeline"]["solve"]["status"] == "fresh"
    gone = iso / "decks" / "rod_mx.stl"
    gone.unlink()
    s.execute("source.set_seed", {"seed": 3})
    st = s.state()
    assert st["pipeline"]["raster"]["status"] == "stale"
    assert st["pipeline"]["solve"]["status"] == "stale"
    assert "rod_mx.stl" in st["pipeline"]["raster"]["reason"]
    assert st["pipeline"]["fly"]["reason"] == "waits on raster"
    assert set(st["signatures"].values()) == {None}
    s.execute("session.undo", {})
    # a deck given as text is checked for its meshes before it replaces
    # the loaded one
    with pytest.raises(CommandRefused, match="MISSING.*rod_mx.stl"):
        s.execute("deck.load_json", {"text": p.read_text(),
                                     "loaded_from": str(p)})
    assert s.spec.name == "toy 3-D RF quadrupole (STL)"
    other = toy_decks.write("rz", iso / "decks")
    s.execute("deck.load", {"path": str(other)})
    assert s.spec.name == "toy r-z lens"
    raster = s.state()["pipeline"]["raster"]
    assert raster["status"] == "pending" and "rod_mx" not in raster["reason"]
    assert None not in s.state()["signatures"].values()


def test_a_failure_after_the_command_puts_the_deck_back(iso, monkeypatch):
    # the deck's signatures after a command are inside the restore path:
    # if they cannot be computed (a defect), the deck goes back
    from ion_gym.engine import session as session_mod
    s, _p = _session(iso)
    real = session_mod.stage_signatures
    calls = []

    def after_fails(spec):
        calls.append(spec)
        if len(calls) == 2:
            raise ValueError("signature defect")
        return real(spec)

    before = s.spec.source.n_ions
    monkeypatch.setattr(session_mod, "stage_signatures", after_fails)
    with pytest.raises(ValueError, match="signature defect"):
        s.execute("source.set", {"n_ions": before + 5})
    assert s.spec.source.n_ions == before and len(calls) == 2


def test_fly_replace_runs(iso):
    s, _p = _session(iso)
    first = s.execute("fly.run", {"name": "first"})
    assert first["runs_cleared"] == []
    s.execute("fly.run", {"name": "second"})
    assert list(s.runs) == ["first", "second"]
    r = s.execute("fly.run", {"name": "third", "replace_runs": True})
    assert r["runs_cleared"] == ["first", "second"]
    assert list(s.runs) == ["third"] and s.active == "third"
    assert s.history[-1]["args"]["replace_runs"] is True


def test_revert_launch(iso):
    s, p = _session(iso)
    s.mark_launch()
    s.execute("source.set", {"n_ions": 20})
    # over the launch deck's own file: the revert keeps the deck as launched
    s.execute("deck.save", {"path": str(p)})
    s.runs["r1"] = None
    s.active = "r1"
    assert REGISTRY.get("session.revert_launch").destructive
    r = s.execute("session.revert_launch", {})
    assert r["runs_dropped"] == ["r1"] and s.runs == {} and s.active is None
    assert s.spec.source.n_ions == 2 and r["n_changes"] == 1
    assert "toy r-z lens" in s.history[-1]["args"]["text"]
    s.execute("session.undo")
    assert s.spec.source.n_ions == 20
    with pytest.raises(CommandRefused, match="started with no deck"):
        Session().execute("session.revert_launch", {})


def test_import_groups(iso):
    s, _p = _session(iso)
    src = toy_decks.write("rz_rf", iso / "decks")
    r = s.execute("drive.import_groups", {"path": str(src)})
    assert r["rf_loaded"] == ["RFA", "RFB"] and r["dc_loaded"] == ["ladder"]
    assert [g.name for g in s.spec.geometry.rf_groups] == ["RFA", "RFB"]
    assert r["electrodes_cleared"] == 0 and r["electrodes_total"] == 3
    # the imported ladder has no member yet: stated, not hidden, and the
    # import picker's note says so before the import
    from ion_gym.engine.commands.files import IMPORT_NOTE
    assert any("ladder" in e for e in r["refusals"])
    assert ("An imported DC ladder has no members, so the deck will not "
            "validate until electrodes are assigned to it.") in IMPORT_NOTE
    # the report in one line, in the engine's words
    assert r["summary"] == (
        "Imported 2 RF groups (RFA, RFB) and 1 DC ladder (ladder) from 'toy "
        "r-z RF ring stack' (rz_rf.json); the loaded deck had no group to "
        "remove. 0 of 3 electrodes lost their group membership; their DC "
        "values are kept. Assign them in Drives › Electrodes (Undo brings "
        "the old groups back).")
    s2, _p2 = _session(iso, "rz_rf")
    planar = toy_decks.write("planar_rf", iso / "decks")
    r2 = s2.execute("drive.import_groups", {"path": str(planar)})
    assert r2["summary"].startswith(
        "Imported 2 RF groups (RFA, RFB) and no DC ladder from 'toy planar "
        "RF quadrupole' (planar_rf.json); removed 2 RF groups (RFA, RFB) "
        "and 1 DC ladder (ladder). ")
    assert (f" {r2['electrodes_cleared']} of {r2['electrodes_total']} "
            f"electrodes lost") in r2["summary"]
    with pytest.raises(CommandRefused, match="no deck file"):
        s.execute("drive.import_groups",
                  {"path": str(iso / "decks" / "none.json")})
    bad = iso / "decks" / "bad.json"
    d = toy_decks.deck("rz")
    d["geometry"]["mm_per_gu"] = 0.0
    bad.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(CommandRefused, match="is refused"):
        s.execute("drive.import_groups", {"path": str(bad)})
    with pytest.raises(CommandRefused, match="outside the allowed folders"):
        _confine(s, "drive.import_groups", {"path": str(iso / "x.json")})


def _secret(iso):
    """A text file outside the allowed folders, and the toy lens naming it
    as its births file (distribution unchanged: nothing flies from it)."""
    secret = iso / "secret.csv"
    secret.write_text("TOPSECRET,line\n1,2\n", encoding="utf-8")
    d = toy_decks.deck("rz")
    d["source"]["births_file"] = str(secret)
    return secret, d


OUTSIDE = "outside the allowed folders"


def test_a_deck_names_files_only_inside_the_allowed_folders(iso):
    # a confined session (a server's): every file a deck names inside its
    # own JSON lies under the allowed folders, refused by name otherwise,
    # before anything reads it; the library takes the same deck as it is
    s, p = _session(iso)
    secret, d = _secret(iso)
    text = json.dumps(d, indent=1)
    with pytest.raises(CommandRefused, match=r"deck.load_json: the deck names "
                                             r"1 file\(s\) outside.*source."
                                             r"births_file -> .*secret.csv"):
        s.execute("deck.load_json", {"text": text})
    # relative: read beside the deck's own file, so '../' climbs out
    d["source"]["births_file"] = "../secret.csv"
    with pytest.raises(CommandRefused, match=OUTSIDE):
        s.execute("deck.load_json", {"text": json.dumps(d),
                                     "loaded_from": str(p)})
    bad = iso / "decks" / "bad_births.json"
    bad.write_text(json.dumps(d), encoding="utf-8")
    with pytest.raises(CommandRefused, match=r"deck.load: .*births_file"):
        s.execute("deck.load", {"path": str(bad)})
    # meshes: a mesh folder elsewhere, and a mesh name climbing out of an
    # allowed one (the toy STL deck, read only)
    elsewhere = toy_decks.write("xyz_stl_rf", iso / "elsewhere")
    stl = json.loads(elsewhere.read_text(encoding="utf-8"))
    stl["geometry"]["stl_dir"] = str(elsewhere.parent)
    with pytest.raises(CommandRefused, match=r"4 file\(s\) outside.*"
                                             r"geometry.electrodes\[0\].stl"):
        s.execute("deck.load_json", {"text": json.dumps(stl)})
    inside = toy_decks.write("xyz_stl_rf", iso / "decks")
    stl = json.loads(inside.read_text(encoding="utf-8"))
    first = stl["geometry"]["electrodes"][0]["stl"]
    stl["geometry"]["electrodes"][0]["stl"] = f"../elsewhere/{first}"
    with pytest.raises(CommandRefused, match=r"1 file\(s\) outside.*"
                                             r"electrodes\[0\].stl"):
        s.execute("deck.load_json", {"text": json.dumps(stl),
                                     "loaded_from": str(inside)})
    # text is JSON, never a file name to read
    with pytest.raises(CommandRefused, match="not a readable deck"):
        s.execute("deck.load_json", {"text": str(p)})
    # deck.check states the refusal and reads nothing: no size, no stages
    r = s.call("deck.check", {"text": text})
    assert not r["passes"] and r["valid"] and r["size"] is None
    assert "source.births_file" in r["refusal"]
    (prob,) = [q for q in r["problems"] if OUTSIDE in q["text"]]
    assert prob["kind"] == "refusal"
    assert '"births_file"' in text.splitlines()[prob["line"] - 1]
    assert r["changes"] and all(c["stage"] is None for c in r["changes"])
    with pytest.raises(CommandRefused, match=r"revert_launch: the launch "
                                             r"deck names .*births_file"):
        s.execute("session.revert_launch", {"text": text})
    asm = toy_decks.gas_assembly()
    asm["stages"][0]["spec"]["source"]["births_file"] = str(secret)
    with pytest.raises(CommandRefused, match=r"assembly.load: stage 'stack' "
                                             r"names .*births_file"):
        s.execute("assembly.load", {"text": json.dumps(asm)})
    # nothing was loaded
    assert s.spec.name == "toy r-z lens" and s.assembly is None
    # inside the allowed folders: loads (the births file beside the deck;
    # the shipped assembly, read and checked, not solved)
    ok = toy_decks.deck("rz")
    ok["source"]["births_file"] = "births.csv"
    okp = iso / "decks" / "ok.json"
    okp.write_text(json.dumps(ok), encoding="utf-8")
    s.execute("deck.load", {"path": str(okp)})
    s.execute("assembly.load", {"path": str(
        paths.examples_dir() / "funnel_hexapole" / "instrument.json")})
    # the library (no server) takes the deck as it is
    lib = Session()
    lib.execute("deck.load_json", {"text": text})
    assert lib.spec.source.births_file == str(secret)


def test_field_and_run_files_name_their_decks_files_inside_too(iso):
    # a field file and a run file record the deck they came from; opened
    # in a confined session, that deck's files are confined too (a toy
    # solve and a toy flight in the library, which takes the deck)
    secret, d = _secret(iso)
    lib = Session()
    lib.execute("deck.load_json", {"text": json.dumps(d)})
    lib.execute("field.solve")
    f = lib.execute("field.save", {})["path"]
    lib.execute("fly.run", {})
    t = lib.execute("run.save", {})["path"]
    s, _p = _session(iso)
    with pytest.raises(CommandRefused, match=r"field.open: the deck in .* "
                                             r"names .*births_file"):
        s.execute("field.open", {"path": f})
    with pytest.raises(CommandRefused, match=r"run.load: the deck .* records "
                                             r"it flew names .*births_file"):
        s.execute("run.load", {"path": t})
    assert s.spec.source.births_file is None and s.runs == {}
