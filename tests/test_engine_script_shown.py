"""How the History names a path on screen (engine.script.shown_script,
engine.confine.Confinement.shown_path): a path argument in a folder the
session confines to is named from that folder, by the label files.list
gives a folder under the output root (the shipped examples, the uploads
folder) or by the folder's own name (a folder added with --allow-dir); the
innermost folder names it; a name two folders would share names neither;
a path in no allowed folder, or not absolute, is left as sent. The script
itself (export_script, what a replay and the MCP server read) keeps every
path exact and carries no shown form.

Toy decks only (tests/support/toy_decks.py); the shipped einzel is loaded,
never solved or flown. The names are compared on text: nothing is written
to the shipped examples or the uploads folder.
"""
from pathlib import Path

from ion_gym.engine import Session
from ion_gym.engine.confine import Confinement, place_label
from ion_gym.engine.script import export_script, shown_script
from ion_gym.io import paths
from tests.support import toy_decks

EXAMPLES = Path(paths.examples_dir()).resolve()
EINZEL = EXAMPLES / "einzel_round_r-z.json"


def _server_folders(tmp_path):
    """The folders a web server confines to (web.app.Backend): the
    defaults, the uploads folder it installs meshes in (by default the
    uploads folder's 'decks') and a folder added with --allow-dir."""
    return Confinement.default(extra=[paths.uploads_dir("decks"),
                                      tmp_path / "mine"])


def test_each_known_folder_names_its_paths(tmp_path):
    conf = _server_folders(tmp_path)
    up = Path(paths.uploads_dir("decks")).resolve()
    mine = (tmp_path / "mine").resolve()
    # the shipped examples and the uploads folder, by files.list's labels
    assert place_label(EXAMPLES) == "examples"
    assert conf.shown_path(EINZEL) == "examples/einzel_round_r-z.json"
    assert place_label(up) == "uploads/decks"
    assert conf.shown_path(up / "a1b2" / "lens.json") == \
        "uploads/decks/a1b2/lens.json"
    # an --allow-dir folder (files.list labels it by its full path): its
    # own name; the folder itself reads as its name
    assert place_label(mine) == str(mine)
    assert conf.shown_path(mine / "sub" / "rz.json") == "mine/sub/rz.json"
    assert conf.shown_path(mine) == "mine"
    # outside every allowed folder, or not absolute: shown as sent
    assert conf.shown_path(tmp_path / "other" / "rz.json") is None
    assert conf.shown_path("mine/rz.json") is None


def test_the_innermost_folder_names_a_path(tmp_path):
    # the checkout itself, allowed ahead of the examples it holds: an
    # example still reads from the examples folder, any other file from
    # the checkout's own name; two --allow-dir folders, one in the other,
    # likewise
    root = Path(paths.repo_root()).resolve()
    conf = Confinement(allowed=[root, EXAMPLES])
    assert conf.shown_path(EINZEL) == "examples/einzel_round_r-z.json"
    assert conf.shown_path(root / "README.md") == f"{root.name}/README.md"
    outer = (tmp_path / "outer").resolve()
    conf = Confinement(allowed=[outer, outer / "inner"])
    assert conf.shown_path(outer / "inner" / "rz.json") == "inner/rz.json"
    assert conf.shown_path(outer / "rz.json") == "outer/rz.json"


def test_a_name_never_stands_for_two_folders(tmp_path):
    # an --allow-dir folder named like a known one, and two sharing a
    # name: none of those three is named; the shipped examples keep theirs
    clash = [tmp_path / "examples", tmp_path / "a" / "decks",
             tmp_path / "b" / "decks"]
    conf = Confinement.default(extra=clash)
    assert conf.shown_path(EINZEL) == "examples/einzel_round_r-z.json"
    for folder in clash:
        assert conf.shown_path(folder.resolve() / "rz.json") is None


def test_the_script_names_paths_and_keeps_them_exact(tmp_path):
    s = Session()
    s.allowed = _server_folders(tmp_path)
    mine = toy_decks.write("rz", tmp_path / "mine").resolve()
    other = toy_decks.write("rz", tmp_path / "other").resolve()
    for p in (EINZEL, mine, other):
        s.execute("deck.load", {"path": str(p)})
    s.execute("source.set", {"n_ions": 3})
    shown = shown_script(s)
    assert [e.get("shown") for e in shown] == [
        {"path": "examples/einzel_round_r-z.json"}, {"path": "mine/rz.json"},
        None, None]
    # the arguments stay exact; the script a replay, the exported script
    # and the MCP server read carries no shown form
    exact = export_script(s)
    assert [e["args"] for e in shown] == [e["args"] for e in exact]
    assert [e["args"].get("path") for e in exact] == [
        str(EINZEL), str(mine), str(other), None]
    assert all("shown" not in e for e in exact)
