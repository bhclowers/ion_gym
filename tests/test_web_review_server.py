"""Web-server defects from the external code review (security and
robustness). The app runs in Starlette's in-process test client; the deck
is the toy r-z lens, loaded and saved, never solved; no browser starts.

Pinned here:
  * M20: the token file replaces a dangling link left at its name (it
    used to stop the server starting), and is written where os.fchmod
    does not exist (Windows);
  * M19: a warning raised while the tee publishes reaches the terminal
    only (it used to publish itself again and again); remove() puts the
    streams back before its last flush, and once removed the tee
    publishes nothing and starts no timer;
  * m1: HEAD on a download link neither serves nor spends it: without the
    server's token it is refused (the exemption is GET's alone), with it
    the route refuses the method;
  * m2: a 0-D array encodes as its scalar.
"""
import io
import os
import stat
import sys
import warnings

import numpy as np
import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from starlette.testclient import TestClient  # noqa: E402

from ion_gym.web import launch as L  # noqa: E402
from ion_gym.web import tee as T  # noqa: E402
from ion_gym.web.app import Backend, create_app  # noqa: E402
from ion_gym.web.downloads import Downloads  # noqa: E402
from ion_gym.web.protocol import ArrayStore, encode  # noqa: E402
from tests.support import toy_decks  # noqa: E402

PORT = 8767
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-token-R3v13wHeadQ9vX3kLmN0pRsT4u"
AUTH = {"Authorization": f"Bearer {TOKEN}"}


# ---------------------------------------------------------------- M20
@pytest.fixture
def token_path(tmp_path, monkeypatch):
    path = tmp_path / ".web" / "43211.token"
    monkeypatch.setattr(L, "token_file", lambda port: path)
    return path


@pytest.mark.skipif(sys.platform == "win32",
                    reason="a symbolic link needs a privilege on Windows")
def test_token_file_replaces_a_dangling_link(token_path, tmp_path):
    token_path.parent.mkdir()
    token_path.symlink_to(tmp_path / "gone")
    path = L.write_token_file(43211, "secret")
    assert not path.is_symlink()
    assert path.read_text(encoding="ascii") == "secret"
    assert not (tmp_path / "gone").exists()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_token_file_without_fchmod(token_path, monkeypatch):
    if hasattr(os, "fchmod"):
        monkeypatch.delattr(os, "fchmod")
    path = L.write_token_file(43211, "secret")
    assert path.read_text(encoding="ascii") == "secret"
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


# ---------------------------------------------------------------- M19
def test_a_warning_raised_while_publishing_is_not_published():
    events = []

    def publish(e):
        events.append(e)
        warnings.warn("raised while publishing", UserWarning)
    def terminal_hook(message, category, filename, lineno, file=None,
                      line=None):
        # what Python's default hook does: render to stderr
        (file or sys.stderr).write(warnings.formatwarning(
            message, category, filename, lineno, line))
    err = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = terminal_hook
        t = T.OutputTee(publish, timers=False)
        t.install(stdout=io.StringIO(), stderr=err)
        try:
            print("trigger")
        finally:
            t.remove()
    assert [e["text"] for e in events] == ["trigger"]
    # the terminal still shows the warning, once
    assert err.getvalue().count("UserWarning: raised while publishing") == 1


def test_remove_restores_the_streams_before_its_last_flush_then_is_closed():
    seen = []
    t = T.OutputTee(lambda e: seen.append((e["text"], sys.stdout)),
                    max_lines_per_s=1, timers=True)
    out = io.StringIO()
    before = sys.stdout
    t.install(stdout=out, stderr=io.StringIO())
    stream = t.streams["stdout"]
    sys.stdout.write("no newline yet")
    t.remove()
    # the last flush published with the streams already put back
    assert seen == [("no newline yet", before)]
    # a writer still holding the tee's stream after remove(): the terminal
    # gets it, the event stream does not, and no timer starts
    stream.write("a\nb\nc\n")
    assert out.getvalue().endswith("a\nb\nc\n")
    assert len(seen) == 1
    assert all(w.timer is None for w in t._win.values())


# ---------------------------------------------------------------- m1
@pytest.fixture
def server(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    backend = Backend(uploads=tmp_path / "uploads", allow_dirs=(allowed,),
                      downloads=Downloads(folder=tmp_path / "downloads"))
    app = create_app(token=TOKEN, port=PORT, backend=backend,
                     static_dir=tmp_path / "no_static")
    deck = toy_decks.write("rz", allowed)
    with TestClient(app, base_url=BASE, headers=AUTH) as c, \
            TestClient(app, base_url=BASE) as anon:
        r = c.post("/api/command", json={"name": "deck.load",
                                         "args": {"path": str(deck)}})
        assert r.status_code == 200, r.text
        yield c, anon


def test_head_on_a_download_link_does_not_spend_it(server):
    c, anon = server
    r = c.post("/api/command", json={"name": "deck.save", "args": {}})
    assert r.status_code == 200, r.text
    link = r.json()["result"]["data"]["$download"]
    # without the server's token: only GET goes without it
    assert anon.head(link).status_code == 401
    assert anon.post(link).status_code == 401
    # with it: the route serves GET only
    r = c.head(link)
    assert r.status_code == 405
    # the link still serves its one GET
    r = anon.get(link)
    assert r.status_code == 200 and b'"toy r-z lens"' in r.content
    assert anon.get(link).status_code == 404


# ---------------------------------------------------------------- m2
def test_a_zero_d_array_encodes_as_its_scalar():
    store = ArrayStore()
    assert encode(np.array(1.5), store) == 1.5
    assert encode(np.array(7), store) == 7
    assert encode(np.array(np.nan), store) == {"$num": "NaN"}
    assert encode({"a": np.array(2.0), "b": [np.array(True)]}, store) == {
        "a": 2.0, "b": [True]}
