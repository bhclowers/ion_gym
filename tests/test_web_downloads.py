"""The web server's downloads (GET /api/download/<token>, POST
/api/download) through Starlette's in-process test client.

Pinned here:
  * a command's bytes (deck.save with no path) come back as a download link
    that serves exactly those bytes as an attachment, without the
    Authorization header, and once only;
  * a link expires: past its time it is refused (410), and never served;
  * a wrong token is refused (404), and the refusal never echoes it; every
    other /api/ route still needs the server's token, and a download link
    still needs this server's Host;
  * a file is offered only inside the allowed folders (the shipped
    examples are readable), and is confined again when it is served: a
    file replaced by a link to outside the folders is refused;
  * a command's bytes are written once to a temporary file in the
    download folder, streamed with their length, and the file is deleted
    once served (or when its link expires); History records the save "to
    this computer" with the name and size sent, never a folder.
The deck is the toy r-z lens, loaded and saved, never solved.
"""
import os
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from starlette.testclient import TestClient  # noqa: E402

from ion_gym.io import paths  # noqa: E402
from ion_gym.web.app import Backend, create_app  # noqa: E402
from ion_gym.web.downloads import Downloads  # noqa: E402
from tests.support import toy_decks  # noqa: E402

PORT = 8766
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-token-Dl0wnL0adZq9vX3kLmN0pRsT4u"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
TTL_S = 60.0


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def setup(tmp_path):
    clock = Clock()
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    backend = Backend(uploads=tmp_path / "uploads", allow_dirs=(allowed,),
                      downloads=Downloads(ttl_s=TTL_S, clock=clock,
                                          folder=tmp_path / "downloads"))
    app = create_app(token=TOKEN, port=PORT, backend=backend,
                     static_dir=tmp_path / "no_static")
    deck = toy_decks.write("rz", allowed)
    with TestClient(app, base_url=BASE, headers=AUTH) as c, \
            TestClient(app, base_url=BASE) as anon:
        r = c.post("/api/command", json={"name": "deck.load",
                                         "args": {"path": str(deck)}})
        assert r.status_code == 200, r.text
        yield c, anon, clock, tmp_path, allowed


def _deck_link(c):
    r = c.post("/api/command", json={"name": "deck.save", "args": {}})
    assert r.status_code == 200, r.text
    data = r.json()["result"]["data"]
    assert data["$bytes"] > 0 and data["filename"] == "rz.json"
    return data


def test_bytes_download_is_single_use(setup):
    c, anon, _clock, _tmp, _allowed = setup
    link = _deck_link(c)
    r = anon.get(link["$download"])
    assert r.status_code == 200 and len(r.content) == link["$bytes"]
    assert b'"toy r-z lens"' in r.content
    assert r.headers["content-disposition"].startswith(
        'attachment; filename="rz.json"')
    assert r.headers["cache-control"] == "no-store"
    again = anon.get(link["$download"])
    assert again.status_code == 404
    assert "used already" in again.json()["message"]


def test_link_expires(setup):
    c, anon, clock, tmp, _allowed = setup
    link = _deck_link(c)
    clock.now += TTL_S + 1.0
    r = anon.get(link["$download"])
    assert r.status_code == 410 and "expired" in r.json()["message"]
    assert anon.get(link["$download"]).status_code == 404
    # the expired link's temporary file is gone with it
    assert list((tmp / "downloads").iterdir()) == []


def test_sent_bytes_stream_from_a_temporary_file_deleted_once_served(setup):
    c, anon, _clock, tmp, _allowed = setup
    folder = tmp / "downloads"
    link = _deck_link(c)
    # the bytes wait on disk, not in memory: one temporary file
    held = list(folder.iterdir())
    assert len(held) == 1 and held[0].stat().st_size == link["$bytes"]
    before = held[0].read_bytes()
    r = anon.get(link["$download"])
    assert r.status_code == 200 and r.content == before
    # streamed with its length, so the client can count its progress
    assert int(r.headers["content-length"]) == link["$bytes"]
    # and deleted once served
    assert list(folder.iterdir()) == []
    # History records the save sent to this computer: the name and size,
    # no folder; the command and its arguments as before
    step = c.get("/api/script").json()["script"][-1]
    assert step["cmd"] == "deck.save" and step["args"] == {}
    from ion_gym.engine.commands.cache import size_text
    assert step["note"] == (f"to this computer: rz.json "
                            f"({size_text(link['$bytes'])})")
    # a save into a folder gets no such note
    out = tmp / "allowed" / "copy.json"
    r = c.post("/api/command", json={"name": "deck.save",
                                     "args": {"path": str(out)}})
    assert r.status_code == 200, r.text
    assert "note" not in c.get("/api/script").json()["script"][-1]


def test_wrong_token_and_guards(setup):
    c, anon, _clock, _tmp, _allowed = setup
    link = _deck_link(c)
    token = link["$download"].rsplit("/", 1)[1]
    wrong = token[:-2] + ("AA" if not token.endswith("AA") else "BB")
    r = anon.get(f"/api/download/{wrong}")
    assert r.status_code == 404 and wrong not in r.text
    assert token not in r.text
    # the real link still works after a wrong guess
    assert anon.get(link["$download"]).status_code == 200
    # only the link itself goes without the server's token
    assert anon.post("/api/download", json={"path": "x"}).status_code == 401
    assert anon.get("/api/state").status_code == 401
    link = _deck_link(c)
    r = anon.get(link["$download"], headers={"Host": "evil.example:80"})
    assert r.status_code == 403


def test_file_download_is_confined(setup):
    c, anon, _clock, tmp, allowed = setup
    inside = allowed / "notes.csv"
    inside.write_bytes(os.urandom(300_000))
    r = c.post("/api/download", json={"path": str(inside)})
    assert r.status_code == 200, r.text
    got = anon.get(r.json()["url"])
    assert got.status_code == 200 and got.content == inside.read_bytes()
    outside = tmp / "secret.txt"
    outside.write_text("not for the browser", encoding="utf-8")
    r = c.post("/api/download", json={"path": str(outside)})
    assert r.status_code == 422
    assert "outside the allowed folders" in r.json()["message"]
    r = c.post("/api/download", json={"path": str(allowed)})
    assert r.status_code == 422 and "not a file" in r.json()["message"]
    ex = sorted(Path(paths.examples_dir()).glob("*.json"))[0]
    r = c.post("/api/download", json={"path": str(ex)})
    assert r.status_code == 200
    # a file swapped for a link to outside before it is served
    swap = allowed / "swap.csv"
    swap.write_text("a,b\n", encoding="utf-8")
    r = c.post("/api/download", json={"path": str(swap)})
    assert r.status_code == 200
    swap.unlink()
    swap.symlink_to(outside)
    got = anon.get(r.json()["url"])
    assert got.status_code == 403
    assert "outside the allowed folders" in got.json()["message"]
    assert b"not for the browser" not in got.content
