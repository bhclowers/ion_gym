"""`ion-gym run` refuses an unknown command by name, writes a sent file's
result as JSON, and leaves no temporary file behind.

The replay looked the command up outside its refusal handling, so an
unknown name ended in a traceback instead of REFUSED and exit 1; the
results writer had no JSON form for a save's SentFile (or a Path); and a
replayed save that sends its file to this computer (run.save send) left
its temporary file in the download folder, where no browser would ever
fetch it. Now the lookup refuses like any refusal, SentFile and Path are
written as plain data, and the replay's sends go to a folder of its own,
removed when it ends. Toy r-z lens (tests/support/toy_decks.py), flown on
a temporary cache.
"""
import json
from pathlib import Path

from ion_gym import cli
from ion_gym.engine.deckfile import SentFile
from ion_gym.engine.script import to_json
from ion_gym.io.paths import downloads_dir
from tests.support import toy_decks


def _script(tmp_path, steps):
    p = tmp_path / "script.json"
    p.write_text(json.dumps(steps), encoding="utf-8")
    return str(p)


def test_an_unknown_command_is_refused_with_exit_1(tmp_path, capsys):
    path = _script(tmp_path, [{"cmd": "no.such.cmd", "args": {}}])
    assert cli.main(["run", path]) == 1
    out = capsys.readouterr()
    assert "REFUSED at step 0 (no.such.cmd)" in out.out
    assert "Traceback" not in out.err


def test_a_sent_file_and_a_path_have_a_json_form():
    sent = SentFile(path="/x/send_1.traj.npz", filename="a.traj.npz",
                    n_bytes=2)
    back = json.loads(to_json({"data": sent, "where": Path("/x/y")}))
    assert back == {"data": {"path": "/x/send_1.traj.npz",
                             "filename": "a.traj.npz", "n_bytes": 2},
                    "where": "/x/y"}


def test_a_replayed_send_leaves_nothing_in_the_download_folder(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    d = toy_decks.deck("rz")
    d["source"]["seed"] = 4
    path = _script(tmp_path, [
        {"cmd": "deck.load_json", "args": {"text": json.dumps(d)}},
        {"cmd": "fly.run", "args": {"workers": 1, "name": "one"}},
        {"cmd": "run.save", "args": {"send": True}}])
    assert cli.main(["run", path, "--effects"]) == 0
    downloads = Path(downloads_dir())
    left = sorted(downloads.iterdir()) if downloads.exists() else []
    assert left == []
    printed = capsys.readouterr().out
    assert "[2] run.save: done (" in printed and "not kept" in printed
