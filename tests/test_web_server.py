"""The web server's API through Starlette's in-process test client (no
socket is opened, no browser, no network).

  * the guard: a request without the token, or with another, is refused
    (401) and the refusal never contains the token; a foreign Host or
    Origin is refused (403); the static page needs no token;
  * every route answers; unknown routes and an unknown download link
    refuse by name;
  * the recorded fixtures (web_client/fixtures) replay through HTTP with
    the same shapes: the same commands give envelopes with the same keys
    and kinds, the refusal the same message, a real failure a 500 with
    the exception's type and the traceback in the log;
  * path arguments outside the allowed folders are refused by name;
  * the script the History reads names each path from its folder (an
    entry's `shown`) and keeps the exact path in its args;
  * arrays in a result are served as binary frames that parse;
  * jobs: a short real flight produces job events and a final envelope
    with its result; a long one stops; the event-stream cap refuses past
    its limit;
  * the client's Quit (POST /api/shutdown): refused without a launcher
    (501) or the token; an idle server tells every stream (a `shutdown`
    event) and calls its launcher once; a running job is refused by name
    (409) unless force, which stops it first; a bad body is refused; a
    real server process quit over HTTP exits 0 and removes its token
    file.
The fixture replay solves and flies the toy r-z lens
(tests/support/toy_decks.py), the deck the fixtures' session was recorded
on, as do the long flights that are stopped; other tests only load the
shipped einzel, never solving or flying it.
"""
import contextlib
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("starlette")
pytest.importorskip("httpx")

from starlette.testclient import TestClient  # noqa: E402

from ion_gym.web import protocol as P  # noqa: E402
from ion_gym.web.app import create_app  # noqa: E402
from tests.support import toy_decks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FX = ROOT / "web_client" / "fixtures"
EINZEL = str(ROOT / "examples" / "einzel_round_r-z.json")
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
TOKEN = "test-token-Zq9vX3kLmN0pRsT4uVwXyZ12"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
# the longest a test waits for an event (s); a cold toy solve is far
# quicker, and the field is normally cached
EVENT_WAIT_S = 600


def _fixture(name):
    return json.loads((FX / f"{name}.json").read_text(encoding="utf-8"))


@pytest.fixture
def app(tmp_path):
    # the test's own folder is allowed, so a test can load a toy deck
    # written there (tests/support/toy_decks.py)
    return create_app(token=TOKEN, port=PORT, uploads=tmp_path / "uploads",
                      static_dir=tmp_path / "no_static", heartbeat_s=0.5,
                      allow_dirs=(tmp_path,))


def _lens(tmp_path):
    """The toy r-z lens, written into the test's folder; its path."""
    return str(toy_decks.write("rz", tmp_path / "decks"))


@pytest.fixture
def client(app):
    with TestClient(app, base_url=BASE, headers=AUTH) as c:
        yield c


@pytest.fixture
def anon(app):
    with TestClient(app, base_url=BASE) as c:
        yield c


def _cmd(client, name, args=None, status=200):
    r = client.post("/api/command", json={"name": name, "args": args or {}})
    assert r.status_code == status, r.text
    return r.json()


# ------------------------------------------------------------- shapes
def _same_shape(got, want, where="$"):
    """Same keys and the same kinds of value, recursively. null on either
    side matches anything (an optional value set in one session and not
    the other); a list is compared by its first element."""
    if got is None or want is None:
        return
    if isinstance(want, dict):
        assert isinstance(got, dict), f"{where}: want an object, got {got!r}"
        assert set(got) == set(want), (
            f"{where}: keys differ: extra {sorted(set(got) - set(want))}, "
            f"missing {sorted(set(want) - set(got))}")
        for k in want:
            _same_shape(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, list):
        assert isinstance(got, list), f"{where}: want a list, got {got!r}"
        if got and want:
            _same_shape(got[0], want[0], f"{where}[0]")
    elif isinstance(want, bool):
        assert isinstance(got, bool), f"{where}: want a bool, got {got!r}"
    elif isinstance(want, (int, float)):
        assert isinstance(got, (int, float)) and not isinstance(got, bool), \
            f"{where}: want a number, got {got!r}"
    else:
        assert type(got) is type(want), \
            f"{where}: want {type(want).__name__}, got {got!r}"


# ------------------------------------------------------------- events
def _events(lines):
    """(event, data) from server-sent-event lines; ("heartbeat", None)
    for a keep-alive comment, so a reader can check its deadline."""
    event, data = None, None
    for line in lines:
        if line.startswith(":"):
            yield "heartbeat", None
        elif line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            data = json.loads(line[len("data: "):])
        elif line == "" and event is not None:
            yield event, data
            event, data = None, None


def _until(stream, pred, timeout=EVENT_WAIT_S):
    """Every event read until (and including) the first for which
    pred(event, data) holds."""
    deadline = time.monotonic() + timeout
    seen = []
    for ev, data in stream:
        if ev != "heartbeat":
            seen.append((ev, data))
            if pred(ev, data):
                return seen
        assert time.monotonic() < deadline, \
            f"no matching event in {timeout} s; saw {[e for e, _ in seen]}"
    pytest.fail(f"the event stream ended; saw {[e for e, _ in seen]}")


@contextlib.contextmanager
def _stream(client):
    with client.stream("GET", "/api/events") as r:
        assert r.status_code == 200, r.read()
        assert r.headers["content-type"].startswith("text/event-stream")
        ev = _events(r.iter_lines())
        first = next(e for e in ev if e[0] != "heartbeat")
        assert first[0] == "state"
        yield ev


def _final_job(ev, name):
    seen = _until(ev, lambda e, d: e == "job_end" and d["command"] == name)
    return seen, seen[-1][1]


# -------------------------------------------------------------- guard
def test_token_refused_and_accepted(client, anon):
    r = anon.get("/api/hello")
    assert r.status_code == 401 and r.json()["kind"] == "refused"
    assert "no Authorization header" in r.json()["message"]
    assert r.headers["www-authenticate"] == "Bearer"
    for bad in (f"Bearer {TOKEN}x", f"Bearer {TOKEN[:-1]}", TOKEN,
                f"Basic {TOKEN}", "Bearer ", f"bearer {TOKEN}"):
        r = anon.get("/api/state", headers={"Authorization": bad})
        assert r.status_code == 401, bad
    assert client.get("/api/hello").status_code == 200


def test_refusals_never_contain_the_token(client, anon):
    bodies = [anon.get("/api/hello").text,
              anon.get("/api/state",
                       headers={"Authorization": f"Bearer {TOKEN}x"}).text,
              anon.post("/api/command", json={"name": "deck.show"},
                        headers={"Authorization": TOKEN}).text,
              client.get("/api/state", headers={"Host": "evil.test"}).text,
              client.get("/api/state",
                         headers={"Origin": "http://evil.test"}).text,
              client.get("/api/nope").text,
              client.get("/api/array/a999").text,
              client.post("/api/command", content=b"{").text]
    for text in bodies:
        assert TOKEN not in text and TOKEN[:12] not in text, text


def test_host_and_origin_guards(client, anon):
    for host in ("evil.test", f"evil.test:{PORT}", "127.0.0.1",
                 f"127.0.0.1:{PORT + 1}", f"0.0.0.0:{PORT}"):
        r = client.get("/api/hello", headers={"Host": host})
        assert r.status_code == 403 and "Host" in r.json()["message"], host
        # the static page is guarded the same way
        assert anon.get("/", headers={"Host": host}).status_code == 403
    assert client.get("/api/hello", headers={
        "Host": f"localhost:{PORT}"}).status_code == 200
    for origin in ("http://evil.test", f"https://127.0.0.1:{PORT}",
                   f"http://127.0.0.1:{PORT + 1}", "null"):
        r = client.get("/api/hello", headers={"Origin": origin})
        assert r.status_code == 403 and "origin" in r.json()["message"]
    for origin in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
        assert client.get("/api/hello", headers={
            "Origin": origin}).status_code == 200


def test_static_fallback_page_needs_no_token(anon, tmp_path):
    r = anon.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    assert "not built" in r.text and "does not exist" in r.text


def test_static_client_is_served_when_built(tmp_path):
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<!doctype html><p>shell</p>")
    (static / "app.js").write_text("console.log(1)")
    app = create_app(token=TOKEN, port=PORT, uploads=tmp_path / "u",
                     static_dir=static)
    with TestClient(app, base_url=BASE) as anon:
        assert "shell" in anon.get("/").text
        assert anon.get("/app.js").status_code == 200
        assert anon.get("/api/hello").status_code == 401


# ------------------------------------------------------------- routes
def test_hello_registry_state_script(client):
    hello = client.get("/api/hello").json()
    assert set(_fixture("hello")["response"]) <= set(hello)
    assert hello["protocol"] == P.PROTOCOL
    assert isinstance(hello["server_time"], float) and hello["session"]

    reg = client.get("/api/registry").json()
    want = _fixture("registry")["response"]
    assert [c["name"] for c in reg["commands"]] == \
        [c["name"] for c in want["commands"]]
    for got, w in zip(reg["commands"], want["commands"]):
        assert set(got) == set(w)
        assert got["schema"]["type"] == "object"

    st = client.get("/api/state").json()
    assert st["deck"] is None and st["history_length"] == 0
    assert st["job"] is None
    assert client.get("/api/script").json() == {"script": []}
    assert client.post("/api/job/stop").json() == {"stopped": False}


def test_unknown_route_download_and_bad_bodies(client):
    r = client.get("/api/nope")
    assert r.status_code == 404 and "/api/command" in r.json()["message"]
    r = client.get("/api/download/x1")
    assert r.status_code == 404 and r.json()["kind"] == "refused"
    assert "no such download" in r.json()["message"]
    r = client.post("/api/command", content=b"{not json")
    assert r.status_code == 422 and "JSON" in r.json()["message"]
    r = client.post("/api/command", json=[1, 2])
    assert r.status_code == 422
    r = client.post("/api/command", json={"name": "deck.show", "x": 1})
    assert r.status_code == 422 and "'x'" in r.json()["message"]
    r = client.post("/api/command", json={"name": "deck.show", "args": [1]})
    assert r.status_code == 422 and "args" in r.json()["message"]
    r = client.post("/api/command", json={"args": {}})
    assert r.status_code == 422 and "name" in r.json()["message"]
    r = client.post("/api/command", json={"name": "no.such"})
    assert r.status_code == 422 and "no such command" in r.json()["message"]
    # a job is refused on /api/command with a pointer to /api/job, and the
    # other way round
    r = client.post("/api/command", json={"name": "fly.run"})
    assert r.status_code == 422 and "/api/job" in r.json()["message"]
    r = client.post("/api/job", json={"name": "deck.show"})
    assert r.status_code == 422 and "/api/command" in r.json()["message"]
    r = client.get("/api/array/a12345")
    assert r.status_code == 404 and "unknown" in r.json()["message"]


def test_path_arguments_are_confined(client):
    # the recorded failure's path lies outside the allowed folders here:
    # the server refuses it by name before the engine sees it
    out = _cmd(client, "field.load", {"path": str(ROOT / "no_such.npz")},
               status=422)
    assert "outside the allowed folders" in out["message"]
    out = _cmd(client, "deck.load", {"path": "/etc/hosts"}, status=422)
    assert "outside the allowed folders" in out["message"]
    _cmd(client, "deck.load", {"path": EINZEL})
    out = _cmd(client, "run.save", {"path": str(ROOT / "examples" /
                                                "x.traj.npz")}, status=422)
    assert "read-only" in out["message"]


def test_start_deck_is_loaded_and_its_folder_allowed(tmp_path):
    mine, other = tmp_path / "mine", tmp_path / "other"
    for d in (mine, other):
        d.mkdir()
        (d / "deck.json").write_bytes(Path(EINZEL).read_bytes())
    app = create_app(token=TOKEN, port=PORT, deck=mine / "deck.json",
                     uploads=tmp_path / "u", static_dir=tmp_path / "s")
    with TestClient(app, base_url=BASE, headers=AUTH) as c:
        st = c.get("/api/state").json()
        assert st["deck"] and st["history_length"] == 1
        assert c.get("/api/script").json()["script"][0]["cmd"] == \
            "deck.load"
        _cmd(c, "deck.load", {"path": str(mine / "deck.json")})
        out = _cmd(c, "deck.load", {"path": str(other / "deck.json")},
                   status=422)
        assert "outside the allowed folders" in out["message"]


def test_script_names_paths_from_their_folders(tmp_path):
    # GET /api/script: a path in the shipped examples, the uploads folder
    # or an --allow-dir folder carries its on-screen form (`shown`, named
    # from that folder); the args keep the exact path. The server refuses a
    # path outside its folders, so none is recorded here (the engine's test
    # leaves one as sent: test_engine_script_shown).
    up, mine = tmp_path / "up", tmp_path / "mine"
    app = create_app(token=TOKEN, port=PORT, uploads=up, allow_dirs=(mine,),
                     static_dir=tmp_path / "s")
    sent = [Path(EINZEL), toy_decks.write("rz", up / "staged"),
            toy_decks.write("rz", mine)]
    with TestClient(app, base_url=BASE, headers=AUTH) as c:
        for p in sent:
            _cmd(c, "deck.load", {"path": str(p)})
        script = c.get("/api/script").json()["script"]
    assert [e["shown"] for e in script] == [
        {"path": "examples/einzel_round_r-z.json"},
        {"path": "up/staged/rz.json"}, {"path": "mine/rz.json"}]
    assert [e["args"] for e in script] == [{"path": str(p.resolve())}
                                           for p in sent]


# ------------------------------------------- the fixtures, replayed
def test_fixtures_replay_with_the_same_shapes(client, caplog, tmp_path,
                                              monkeypatch):
    from ion_gym.io.paths import fields_dir
    from ion_gym.web import app as web_app
    # a job event every millisecond, so the flight's progress is checked
    # mid-flight however fast the flight runs (warm or cold kernels)
    monkeypatch.setattr(web_app, "JOB_EVENT_EVERY_S", 0.001)

    def same(name, got, status=200):
        want = _fixture(name)
        assert want["request"]["path"] == "/api/command"
        assert got["command"] == want["request"]["body"]["name"]
        _same_shape(got, want["response"])

    def replay(name, args=None, status=200):
        body = _fixture(name)["request"]["body"]
        got = _cmd(client, body["name"],
                   body["args"] if args is None else args, status)
        same(name, got)
        return got

    with _stream(client) as ev:
        replay("deck_examples")
        out = replay("deck_load", {"path": _lens(tmp_path)})
        assert out["history_length"] == out["state"]["history_length"] == 1
        replay("source_set")
        replay("source_set_seed")
        replay("deck_show_source")
        replay("drive_set_dc")
        replay("session_undo")
        out = replay("refusal_unknown_electrode", status=422)
        assert out["message"] == \
            _fixture("refusal_unknown_electrode")["response"]["message"]
        with caplog.at_level(logging.ERROR, logger="ion_gym.web"):
            out = replay("failure_missing_field_file", status=500, args={
                "path": str(Path(fields_dir()) / "no_such_field.npz")})
        assert out["type"] == "FileNotFoundError"
        assert any(r.exc_info and "field.load" in r.getMessage()
                   for r in caplog.records), "the traceback was not logged"

        # events so far: a state and a history entry for each recorded
        # command, the shapes of the recorded events
        want_ev = {e["event"]: e["data"]
                   for e in _fixture("events")["response"]}
        seen = _until(ev, lambda e, d: e == "history"
                      and d["cmd"] == "session.undo")
        kinds = [e for e, _d in seen]
        assert kinds.count("history") == 5          # recorded commands
        for e, d in seen:
            if e == "state":
                _same_shape(d, want_ev["state"])
            elif e == "history":
                assert set(d) == {"cmd", "args"}

        # the jobs, with their events and final envelopes
        for name in ("field_solve", "fly_run"):
            fx = _fixture(name)
            body = fx["request"]["body"]
            r = client.post("/api/job", json=body)
            assert r.status_code == 200, r.text
            _same_shape(r.json(), fx["response"])
            assert r.json()["job"]["status"] == "running"
            seen, final = _final_job(ev, body["name"])
            _same_shape(final, fx["final"])
            assert final["ok"] and final["job"]["status"] == "done"
            assert final["state"]["job"] is None
            assert seen[-1][0] == "job_end"
            if name == "fly_run":       # the events fixture's job_end
                _same_shape(final, want_ev["job_end"])
            for e, d in seen[:-1]:
                assert e != "job_end"
                if e == "job":
                    # a solve has no ion count: its progress is the
                    # elapsed time only; a flight's carries, as it goes,
                    # its ions done and its fates and live paths, each in
                    # the recorded shape (a cold first flight sends one
                    # before its first ion is done)
                    assert set(d) == set(want_ev["job"])
                    want_p = want_ev["job"]["progress"]
                    got_p = dict(d["progress"])
                    assert set(got_p) <= set(want_p)
                    # fates maps each fate so far to its ions (none yet
                    # before the first ion lands): names and counts
                    fates = got_p.pop("fates", {})
                    assert all(isinstance(k, str) and type(v) is int
                               for k, v in fates.items()), fates
                    _same_shape(got_p, {k: want_p[k] for k in got_p})
            # whether a mid-flight event arrives at all depends on how
            # fast the toy flight runs (a warm process can finish before
            # the first progress tick), so none is required; each one
            # that arrives is checked against the recorded shape above
            after = _until(ev, lambda e, d: e == "history")
            assert after[-1][1]["cmd"] == body["name"]
        assert final["job"]["result"]["flown"] == 3

    stats = replay("analysis_stats")
    assert stats["result"]["units"]["tof_mean"] == "us"
    plot = replay("analysis_plot")
    # the engine pins its template on every figure, so the figure's
    # styling is the recorded one whatever else ran in this process
    assert plot["result"]["figure"]["layout"]["template"] == \
        _fixture("analysis_plot")["response"]["result"]["figure"][
            "layout"]["template"]
    refs =[s[k] for s in plot["result"]["series"] for k in ("x", "y")]
    assert refs and all("$array" in r for r in refs)
    for ref in refs:
        r = client.get(f"/api/array/{ref['$array']}")
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/octet-stream"
        header, arr = P.parse_frame(r.content)
        assert header["id"] == ref["$array"] and header["order"] == "C"
        assert list(arr.shape) == ref["shape"] == header["shape"]
        assert header["dtype"] == ref["dtype"] == "f8"
        assert header["unit"] == ref["unit"] == "mm"

    st = client.get("/api/state").json()
    _same_shape(st, _fixture("state")["response"])
    script = client.get("/api/script").json()["script"]
    assert [s["cmd"] for s in script] == \
        [s["cmd"] for s in _fixture("script")["response"]["script"]]


# --------------------------------------------------------------- jobs
def test_a_flight_stops(client, tmp_path):
    _cmd(client, "deck.load", {"path": _lens(tmp_path)})
    # far more ions than fly in the time the test takes to stop them
    _cmd(client, "source.set", {"n_ions": 200000})
    # a sparse record keeps the planned trajectory store small (the
    # engine refuses a record over its memory budget)
    _cmd(client, "integration.set", {"rec_every": 4000})
    with _stream(client) as ev:
        assert client.post("/api/job", json={
            "name": "field.solve", "args": {}}).status_code == 200
        _seen, solved = _final_job(ev, "field.solve")
        assert solved["ok"] and solved["job"]["status"] == "done", solved
        r = client.post("/api/job", json={"name": "fly.run", "args": {
            "workers": 1, "keep_traj": False, "check_every": 500}})
        assert r.status_code == 200, r.text
        # a second job while one runs is refused
        r2 = client.post("/api/job", json={"name": "field.solve"})
        assert r2.status_code == 422
        assert "already running" in r2.json()["message"]
        # the deck cannot change under it
        r3 = client.post("/api/command", json={
            "name": "source.set", "args": {"n_ions": 5}})
        assert r3.status_code == 422 and "running" in r3.json()["message"]
        seen = _until(ev, lambda e, d: e == "job" and d.get("status")
                      == "running" and d["progress"].get("done", 0) > 0)
        p = seen[-1][1]["progress"]
        assert p["total"] == 200000 and "elapsed_s" in p
        assert client.post("/api/job/stop").json() == {"stopped": True}
        seen, final = _final_job(ev, "fly.run")
    assert final["ok"] and final["job"]["status"] == "stopped"
    assert final["job"]["stop_reason"] == "stopped by the web client"
    res = final["job"]["result"]
    assert res["stopped"] and 0 < res["flown"] < res["total"] == 200000
    assert final["state"]["job"] is None
    assert client.post("/api/job/stop").json() == {"stopped": False}


def test_a_job_refused_on_its_worker_ends_with_the_refusal(client):
    # no deck: the arguments are fine, so the job starts; the solve is
    # refused on the worker, and the final event carries the refusal
    with _stream(client) as ev:
        r = client.post("/api/job", json={"name": "field.solve"})
        assert r.status_code == 200, r.text
        _seen, final = _final_job(ev, "field.solve")
    assert not final["ok"] and final["kind"] == "refused"
    assert final["message"].startswith("field.solve:")
    assert final["job"]["status"] == "failed" and final["job"]["error"]
    assert final["state"]["job"] is None
    # arguments that do not line up refuse before a job starts
    r = client.post("/api/job", json={"name": "fly.run",
                                      "args": {"workers": "many"}})
    assert r.status_code == 422 and r.json()["kind"] == "refused"
    # and a count outside the range, at submit, by name (no thread starts)
    for workers, words in ((-1, "at least 0"),
                           (1000000, "this machine's logical cores")):
        r = client.post("/api/job", json={"name": "fly.run",
                                          "args": {"workers": workers}})
        assert r.status_code == 422 and r.json()["kind"] == "refused"
        assert "'workers'" in r.json()["message"]
        assert words in r.json()["message"]
    assert client.get("/api/state").json()["job"] is None


# ------------------------------------------------------------ streams
def test_event_stream_cap(app, client):
    cap = app.state.backend.hub.max_streams
    with contextlib.ExitStack() as stack:
        for _ in range(cap):
            stack.enter_context(_stream(client))
        assert app.state.backend.hub.count == cap
        r = client.get("/api/events")
        assert r.status_code == 429 and r.json()["kind"] == "refused"
        assert f"({cap})" in r.json()["message"]
    # closed streams free their slots
    deadline = time.monotonic() + 10
    while app.state.backend.hub.count and time.monotonic() < deadline:
        time.sleep(0.05)
    assert app.state.backend.hub.count == 0
    with _stream(client):
        assert app.state.backend.hub.count == 1


def test_events_reach_every_stream(client):
    with _stream(client) as a, _stream(client) as b:
        _cmd(client, "deck.load", {"path": EINZEL})
        for ev in (a, b):
            seen = _until(ev, lambda e, d: e == "history")
            assert seen[-1][1] == {"cmd": "deck.load",
                                   "args": {"path": EINZEL}}


# ------------------------------------------------------------- quit
def _quit_app(tmp_path, on_shutdown):
    return create_app(token=TOKEN, port=PORT, uploads=tmp_path / "uploads",
                      static_dir=tmp_path / "no_static", heartbeat_s=0.5,
                      on_shutdown=on_shutdown, allow_dirs=(tmp_path,))


def test_without_a_launcher_shutdown_refuses(tmp_path):
    with TestClient(_quit_app(tmp_path, None), base_url=BASE,
                    headers=AUTH) as c:
        r = c.post("/api/shutdown")
    assert r.status_code == 501
    assert r.json()["kind"] == "refused" and "ion-gym ui" in \
        r.json()["message"]


def test_shutdown_needs_the_token(tmp_path):
    calls = []
    with TestClient(_quit_app(tmp_path, lambda: calls.append(1)),
                    base_url=BASE) as c:
        assert c.post("/api/shutdown").status_code == 401
    assert calls == []


def test_idle_shutdown_tells_the_streams_then_ends(tmp_path):
    calls = []
    with TestClient(_quit_app(tmp_path, lambda: calls.append(1)),
                    base_url=BASE, headers=AUTH) as c:
        with _stream(c) as ev:
            r = c.post("/api/shutdown")
            assert r.status_code == 200, r.text
            assert r.json() == {"ok": True, "command": "shutdown",
                                "stopped_job": None}
            seen = _until(ev, lambda e, d: e == "shutdown", timeout=30)
            assert "shutting down" in seen[-1][1]["text"]
    assert calls == [1]


@pytest.mark.parametrize("body", ['{"force": "yes"}', '{"now": true}',
                                  '[1]', 'not json'])
def test_a_bad_shutdown_body_is_refused(tmp_path, body):
    calls = []
    with TestClient(_quit_app(tmp_path, lambda: calls.append(1)),
                    base_url=BASE, headers=AUTH) as c:
        r = c.post("/api/shutdown", content=body)
    assert r.status_code == 422 and r.json()["kind"] == "refused"
    assert calls == []


def test_quit_refuses_a_running_job_then_stops_it_with_force(tmp_path):
    calls = []
    with TestClient(_quit_app(tmp_path, lambda: calls.append(1)),
                    base_url=BASE, headers=AUTH) as c:
        _cmd(c, "deck.load", {"path": _lens(tmp_path)})
        _cmd(c, "source.set", {"n_ions": 200000})
        _cmd(c, "integration.set", {"rec_every": 4000})
        with _stream(c) as ev:
            assert c.post("/api/job", json={
                "name": "field.solve", "args": {}}).status_code == 200
            _final_job(ev, "field.solve")
            assert c.post("/api/job", json={"name": "fly.run", "args": {
                "workers": 1, "keep_traj": False}}).status_code == 200
            _until(ev, lambda e, d: e == "job" and d["status"] == "running"
                   and d["progress"].get("done", 0) > 0)
            r = c.post("/api/shutdown")
            assert r.status_code == 409
            assert "fly.run is running" in r.json()["message"]
            assert calls == []
            r = c.post("/api/shutdown", json={"force": True})
            assert r.status_code == 200, r.text
            assert r.json()["stopped_job"] == "fly.run"
        st = c.get("/api/state").json()
    assert st["job"] is None
    assert calls == [1]


def test_a_real_server_quits_over_http(tmp_path):
    import httpx
    cache = tmp_path / "cache"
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
        deadline = time.monotonic() + 30
        with httpx.Client(base_url=base, trust_env=False, timeout=10,
                          headers={"Authorization": f"Bearer {token}"}) as c:
            while True:
                try:
                    if c.get("/api/hello").status_code == 200:
                        break
                except httpx.TransportError:
                    pass       # not accepting yet; the deadline bounds this
                assert time.monotonic() < deadline, "the server did not start"
                time.sleep(0.1)
            r = c.post("/api/shutdown")
            assert r.status_code == 200, r.text
            assert r.json()["ok"] is True
        assert p.wait(30) == 0
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(10)
    assert not token_path.exists()
