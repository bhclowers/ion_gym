"""Launching the web server (ion_gym.web.launch): the token file is
written for this user only and removed at exit; a launch binds 127.0.0.1
only, on a free port when asked for port 0, and serves the API behind the
token. The real server runs in a thread and is reached over loopback; no
browser is opened and nothing leaves the machine.
"""
import stat
import threading
import time

import pytest

pytest.importorskip("starlette")
pytest.importorskip("uvicorn")
httpx = pytest.importorskip("httpx")

from ion_gym.web import launch as L  # noqa: E402


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache"


def test_token_file_is_user_only_and_removed(cache):
    path = L.write_token_file(43210, "secret-token")
    assert path == cache / ".web" / "43210.token"
    # the token folder is not a cache entry, and clearing the cache keeps it
    from ion_gym.io import fa_cache
    (cache / "some_entry").mkdir()
    assert [e["key"] for e in fa_cache.entries(str(cache))] == ["some_entry"]
    fa_cache.clear_all(str(cache))
    assert path.read_text() == "secret-token"
    assert not (cache / "some_entry").exists()
    assert path.read_text() == "secret-token"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    # a file left by a server that died on the port is replaced
    again = L.write_token_file(43210, "another")
    assert again.read_text() == "another"
    assert stat.S_IMODE(again.stat().st_mode) == 0o600
    L.remove_token_file(again)
    assert not again.exists()


def test_launch_binds_loopback_and_serves_behind_the_token(cache, tmp_path,
                                                           monkeypatch):
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda *a, **k: opened.append(a))
    launch = L.Launch(port=0, static_dir=tmp_path / "no_static",
                      uploads=tmp_path / "uploads")
    assert launch.sock.getsockname()[0] == "127.0.0.1"
    assert launch.port > 0
    assert launch.url == f"http://127.0.0.1:{launch.port}/#t={launch.token}"
    assert len(launch.token) >= 40
    assert launch.token_path.read_text() == launch.token
    t = threading.Thread(target=launch.serve, daemon=True)
    t.start()
    try:
        deadline = time.monotonic() + 30
        while not launch.server.started:
            assert time.monotonic() < deadline, "the server did not start"
            time.sleep(0.05)
        base = f"http://127.0.0.1:{launch.port}"
        # trust_env=False: no proxy from the environment for loopback
        with httpx.Client(base_url=base, trust_env=False, timeout=10) as c:
            assert c.get("/api/hello").status_code == 401
            r = c.get("/api/hello", headers={
                "Authorization": f"Bearer {launch.token}"})
            assert r.status_code == 200 and r.json()["protocol"] == 1
            assert "not built" in c.get("/").text
    finally:
        launch.server.should_exit = True
        t.join(30)
    assert not t.is_alive()
    assert not launch.token_path.exists()
    assert opened == []


def test_sigterm_ends_the_server_and_removes_its_token_file(cache, tmp_path):
    # A real server process stopped as a terminal or a process manager
    # stops it. uvicorn re-raises the SIGTERM it caught after shutting
    # down; under the default handler that skipped the token file's
    # removal.
    import os
    import signal
    import subprocess
    import sys
    code = ("from ion_gym.web.launch import run; "
            f"run(open_browser=False, static_dir={str(tmp_path / 's')!r})")
    p = subprocess.Popen([sys.executable, "-c", code],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True, env=dict(os.environ,
                                             ION_GYM_CACHE=str(cache)))
    try:
        url = p.stdout.readline().strip().split(": ", 1)[1]
        token_path = cache / ".web" / p.stdout.readline().strip().rsplit(
            "/", 1)[1]
        base, token = url.split("/#t=")
        assert token_path.read_text() == token
        deadline = time.monotonic() + 30
        with httpx.Client(base_url=base, trust_env=False, timeout=5) as c:
            while True:
                try:
                    if c.get("/").status_code == 200:
                        break
                except httpx.TransportError:
                    pass       # not accepting yet; the deadline bounds this
                assert time.monotonic() < deadline, "the server did not start"
                time.sleep(0.1)
        p.send_signal(signal.SIGTERM)
        assert p.wait(30) == 128 + signal.SIGTERM
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(10)
    assert not token_path.exists()


def test_a_port_in_use_is_refused_by_name(cache, tmp_path):
    first = L.Launch(port=0, static_dir=tmp_path / "s",
                     uploads=tmp_path / "u")
    try:
        with pytest.raises(OSError, match=f"cannot listen on 127.0.0.1:"
                                          f"{first.port}"):
            L.Launch(port=first.port, static_dir=tmp_path / "s",
                     uploads=tmp_path / "u")
    finally:
        first.sock.close()
        L.remove_token_file(first.token_path)
