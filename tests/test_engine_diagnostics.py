"""Diagnostics (engine.diagnostics, the Activity panel): the session
settings, the memory log and the report.

Pinned here:
  * session.set_options sets the build log (the build option build_run
    takes) and the memory log, returns the settings, what changed and a
    line saying what each does; refuses a call that sets neither and a
    value outside the choices; is a session setting, run through the
    dispatcher without being recorded in the history;
  * the memory log reads on its own thread (a short interval here), each
    reading in the session state and teed as source "memory", and stops
    with its thread gone when switched off and when the session closes;
  * what a build prints is teed as source "build";
  * session.diagnostics reports versions, the deck, pipeline, field key,
    settings, memory, recent failures (not refusals) with their short
    traceback, and the last log lines and History steps, bounded, as text
    and as data, with a front end's own lines added.
Toy decks only (tests/support/toy_decks.py).
"""
import gc
import io
import threading
import time

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine import diagnostics as D
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.engine.script import export_script
from ion_gym.web.tee import OutputTee
from tests.support import toy_decks


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ION_GYM_FIELDS", str(tmp_path / "fields"))
    monkeypatch.setenv("ION_GYM_TRAJECTORIES", str(tmp_path / "traj"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _loaded(iso, name="rz"):
    s = Session()
    d = Dispatcher(s)
    d.run("deck.load", {"path": str(toy_decks.write(name, iso))})
    return s, d


def _heartbeats():
    return [t for t in threading.enumerate() if t.name == "mem-heartbeat"]


def test_set_options_results_refusals_and_history(iso):
    s, d = _loaded(iso)
    script = export_script(s)
    opts = s.state()["options"]
    assert {k: opts[k] for k in ("build_log", "memory_log",
                                 "memory_log_every_s",
                                 "record_budget_gb")} == dict(
        build_log="quiet", memory_log="off", memory_log_every_s=30.0,
        record_budget_gb=None)
    r = d.run("session.set_options", {"build_log": "verbose"})
    assert r["options"]["build_log"] == "verbose"
    assert r["changed"] == ["build_log"]
    assert r["note"].startswith('Build log verbose: a build prints what it '
                                'does and why, as source "build". Memory '
                                'log off.')
    assert s.build_options["verbose"] is True
    again = d.run("session.set_options", {"build_log": "verbose"})
    assert again["changed"] == [] and "Nothing changed" in again["note"]
    d.run("session.set_options", {"build_log": "quiet"})
    assert s.build_options["verbose"] is False
    with pytest.raises(CommandRefused, match="nothing to set"):
        d.run("session.set_options", {})
    with pytest.raises(CommandRefused, match="must be one of"):
        d.run("session.set_options", {"memory_log": "loud"})
    # a session setting: not in the history, the script or the undo stack
    assert export_script(s) == script and not s.can_undo
    spec = s.registry.schema("session.set_options")
    assert spec["setting"] and not spec["query"]
    labels = {a["name"]: (a["label"], a["choice_labels"])
              for a in spec["args"]}
    assert labels == {"build_log": ("Build log", {"quiet": "Quiet",
                                                  "verbose": "Verbose"}),
                      "memory_log": ("Memory log", {"off": "Off",
                                                    "on": "On"}),
                      "record_budget_gb": ("Record RAM budget", None)}


@pytest.fixture
def frozen_heap():
    """Each memory reading runs a full gc.collect(); in a test process that
    has imported the whole suite that walk alone takes about a second. The
    objects alive before the test are moved out of the collector's reach
    (gc.freeze) for its length, so a reading costs what this test makes."""
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


def test_memory_log_runs_on_its_own_thread_and_stops(iso, frozen_heap):
    s, d = _loaded(iso)
    events, readings = [], []
    s.diag.memory_log_every_s = 0.05
    s.diag.on_memory_reading = lambda: readings.append(s.state()["memory"])
    tee = OutputTee(events.append, timers=False).install(
        stdout=io.StringIO(), stderr=io.StringIO())
    try:
        r = d.run("session.set_options", {"memory_log": "on"})
        assert r["changed"] == ["memory_log"]
        assert r["options"]["memory_log"] == "on" and len(_heartbeats()) == 1
        deadline = time.monotonic() + 5.0
        while len(readings) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(readings) >= 2
        mem = s.state()["memory"]
        assert mem["label"] in ("footprint", "rss") and mem["rss_mb"] > 0
        assert mem["text"].endswith("MB" if not mem["fallback"]
                                    else f"MB ({mem['label']})")
        assert mem["at"] == mem["note"].split(" at ")[1][:8]
        off = d.run("session.set_options", {"memory_log": "off"})
        assert off["changed"] == ["memory_log"] and _heartbeats() == []
        assert s.state()["memory"] is None
    finally:
        tee.remove()
    mem_lines = [e for e in events if e["source"] == "memory"]
    assert len(mem_lines) >= 2
    assert all(e["text"].startswith(("[mem] ", "WARNING [mem] "))
               for e in mem_lines)
    assert "deck='toy r-z lens' field=no" in mem_lines[-1]["text"]
    # close() stops a running memory log and waits for its thread
    d.run("session.set_options", {"memory_log": "on"})
    s.close()
    assert _heartbeats() == [] and s.options()["memory_log"] == "off"


def test_a_builds_lines_are_tagged_build(iso):
    s, d = _loaded(iso)
    d.run("session.set_options", {"build_log": "verbose"})
    events = []
    tee = OutputTee(events.append, timers=False).install(
        stdout=io.StringIO(), stderr=io.StringIO())
    try:
        s.execute("field.solve", {})
        print("after the build")
    finally:
        tee.remove()
    by = {}
    for e in events:
        by.setdefault(e["source"], []).append(e["text"])
    assert any("solved" in t for t in by.get("build", [])), by
    assert "after the build" in by["engine"]


def test_diagnostics_report(iso):
    s, d = _loaded(iso)
    for i in range(D.LOG_SHOWN + 10):
        s.diag.note_log({"text": f"line {i}", "level": "info",
                         "source": "server"})
    for v in range(D.HISTORY_SHOWN + 5):
        d.run("source.set", {"n_ions": 2 + v})
    with pytest.raises(CommandRefused):
        d.run("drive.set_dc", {"electrode": "middle", "volts": 1.0})
    with pytest.raises(FileNotFoundError):
        d.run("field.load", {"path": str(iso / "no_such_field.npz")})
    r = d.run("session.diagnostics", {"client_lines": ["12:00:00 warning "
                                                       "client x"]})
    data, text = r["data"], r["text"]
    assert set(data["versions"]) == {"ion_gym", "python", "numpy",
                                     "platform"}
    assert data["deck"] == dict(name="toy r-z lens",
                                file=str(iso / "rz.json"), coords="r-z",
                                electrodes=3)
    assert data["pipeline"]["solve"] == dict(status="pending",
                                             reason="waits on raster")
    assert data["field_key"] is None
    assert data["settings"]["build_log"] == "quiet"
    assert data["memory"]["log"] is None and data["memory"]["now"]["mb"] > 0
    # the failure, not the refusal, with its short traceback
    (err,) = data["errors"]
    assert (err["command"], err["type"]) == ("field.load",
                                             "FileNotFoundError")
    tb = err["traceback"]
    assert tb.count('  File "') == D.TRACEBACK_FRAMES
    assert tb.splitlines()[-1].startswith("FileNotFoundError: ")
    # each frame's file named from its import folder, not this machine's path
    files = [ln.split('"')[1] for ln in tb.splitlines()
             if ln.startswith('  File "')]
    assert "ion_gym/io/field_io.py" in files
    assert not any(f.startswith("/") for f in files), files

    # a deeper failure keeps only its innermost frames (two call lines, so
    # Python's repeated-frame folding does not shorten the chain itself)
    def deep(n):
        if n == 0:
            raise ValueError("deep")
        if n % 2:
            deep(n - 1)
        else:
            deep(n - 1)

    with pytest.raises(ValueError) as caught:
        deep(D.TRACEBACK_FRAMES + 3)
    short = D.short_traceback(caught.value)
    assert short.count('  File "') == D.TRACEBACK_FRAMES
    assert short.endswith("ValueError: deep")
    # bounded tails
    assert data["log"]["total"] == D.LOG_SHOWN + 10
    assert [e["text"] for e in data["log"]["lines"]][0] == "line 10"
    assert len(data["history"]["steps"]) == D.HISTORY_SHOWN
    assert data["history"]["total"] == D.HISTORY_SHOWN + 6
    assert data["client"] == dict(total=1, lines=["12:00:00 warning client x"])
    for head in ("ion_gym diagnostics · ", "deck: toy r-z lens (",
                 "  solve: pending (waits on raster)", "field: none built",
                 "settings: build log quiet · memory log off",
                 "errors (1):", "  Failed: field.load (FileNotFoundError)",
                 f"history (last {D.HISTORY_SHOWN} of "
                 f"{D.HISTORY_SHOWN + 6}):",
                 f"log (last {D.LOG_SHOWN} of {D.LOG_SHOWN + 10}):",
                 "front end: none named (the engine used directly)",
                 "client (last 1 of 1):"):
        assert head in text, head
    assert data["front_end"] is None
    # a query: the report is not recorded
    assert s.history[-1]["cmd"] == "source.set"
    # each server names itself and its protocol, which the report states
    from ion_gym.mcp.server import Backend as McpBackend
    from ion_gym.web import protocol as P
    from ion_gym.web.app import Backend as WebBackend
    for backend, named in (
            (WebBackend(uploads=iso / "uploads"), f"web protocol {P.PROTOCOL}"),
            (McpBackend(figure_dir=iso / "figs"), "MCP server")):
        got = backend.dispatch.run("session.diagnostics", {})
        assert got["data"]["front_end"] == named
        assert f"\nfront end: {named}\n" in got["text"]
    with pytest.raises(ValueError, match="front_end names the front end"):
        Session(front_end="")
