"""The engine's terminal output as `log` events (ion_gym.web.tee).

  * every write reaches the terminal at once and unchanged;
  * writes become whole lines: a partial write waits for its newline (or
    for remove), blank lines are not sent;
  * the level is what the line states: "[ADVISORY]" advisory, "WARNING"
    warning, else info; an IonGymAdvisory warning is advisory, any other
    warning is warning;
  * the rate cap counts what it leaves out and says how many, per source;
  * writes from many threads lose no line;
  * install and remove put sys.stdout, sys.stderr and showwarning back;
  * the server's own log events carry level and source.
"""
import io
import sys
import threading
import warnings

import pytest

from ion_gym.advisories import IonGymAdvisory
from ion_gym.web import tee as T


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def _tee(cap=20, clock=None):
    events = []
    out, err = io.StringIO(), io.StringIO()
    t = T.OutputTee(events.append, max_lines_per_s=cap,
                    clock=clock or Clock(), timers=False)
    t.install(stdout=out, stderr=err)
    return t, events, out, err


def test_lines_partial_writes_and_the_terminal():
    t, ev, out, err = _tee()
    try:
        sys.stdout.write("[seed] random")
        assert out.getvalue() == "[seed] random" and ev == []
        sys.stdout.write(" mode: drew 7\nsecond line\r\nthi")
        print("rd", file=sys.stdout)
        print("", file=sys.stdout)              # blank: not sent
        sys.stderr.write("on stderr\n")
    finally:
        t.remove()
    assert out.getvalue() == ("[seed] random mode: drew 7\nsecond line\r\n"
                              "third\n\n")
    assert err.getvalue() == "on stderr\n"
    assert ev == [
        {"text": "[seed] random mode: drew 7", "level": "info",
         "source": "engine"},
        {"text": "second line", "level": "info", "source": "engine"},
        {"text": "third", "level": "info", "source": "engine"},
        {"text": "on stderr", "level": "info", "source": "engine"}]


def test_a_partial_line_is_sent_at_remove():
    t, ev, out, _err = _tee()
    sys.stdout.write("no newline yet")
    t.remove()
    assert ev == [{"text": "no newline yet", "level": "info",
                   "source": "engine"}]
    assert out.getvalue() == "no newline yet"


def test_levels_from_what_the_engine_states():
    assert T.line_level("[ADVISORY] integration: dt") == "advisory"
    assert T.line_level("WARNING collisions: coarse") == "warning"
    assert T.line_level("WARNING: the CCS fit") == "warning"
    assert T.line_level("[sizing] 3 MB") == "info"
    assert T.line_level("a WARNING inside") == "info"
    assert T.line_level("WARNINGS") == "info"
    def terminal_hook(message, category, filename, lineno, file=None,
                      line=None):
        # what Python's default hook does: render to stderr
        (file or sys.stderr).write(warnings.formatwarning(
            message, category, filename, lineno, line))

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = terminal_hook
        t, ev, _out, err = _tee()
        try:
            warnings.warn("[ADVISORY] two lines\nof text", IonGymAdvisory)
            warnings.warn("P_pa is deprecated", FutureWarning)
        finally:
            t.remove()
        assert warnings.showwarning is terminal_hook
    assert ev == [
        {"text": "[ADVISORY] two lines", "level": "advisory",
         "source": "engine"},
        {"text": "of text", "level": "advisory", "source": "engine"},
        {"text": "FutureWarning: P_pa is deprecated", "level": "warning",
         "source": "engine"}]
    # the terminal got Python's own rendering, once, not re-sent as info
    assert err.getvalue().count("IonGymAdvisory: [ADVISORY] two") == 1
    assert "FutureWarning: P_pa is deprecated" in err.getvalue()


def test_the_rate_cap_counts_and_says_what_it_left_out():
    clock = Clock()
    t, ev, out, _err = _tee(cap=3, clock=clock)
    try:
        for i in range(10):
            print(f"line {i}")
        sys.stderr.write("err 0\n")           # its own window
        assert [e["text"] for e in ev] == ["line 0", "line 1", "line 2",
                                           "err 0"]
        clock.t = 1.5                          # the next window
        print("line 10")
    finally:
        t.remove()
    texts = [e["text"] for e in ev]
    note = ("7 line(s) of engine stdout left out of the event stream (more "
            "than 3 per second); the terminal has every line")
    assert texts[4:] == [note, "line 10"]
    assert ev[4]["level"] == "warning" and ev[4]["source"] == "server"
    assert out.getvalue() == "".join(f"line {i}\n" for i in range(11))


def test_flush_reports_a_pending_count_and_a_timer_reports_it_alone():
    clock = Clock()
    t, ev, _out, _err = _tee(cap=1, clock=clock)
    print("a")
    print("b")
    t.flush()
    assert [e["text"] for e in ev][-1].startswith("1 line(s) of engine "
                                                  "stdout left out")
    t.remove()
    # with timers, the count arrives when the window ends, unprompted
    got = threading.Event()
    events = []

    def publish(e):
        events.append(e)
        if "left out" in e["text"]:
            got.set()
    t2 = T.OutputTee(publish, max_lines_per_s=1)
    t2.install(stdout=io.StringIO(), stderr=io.StringIO())
    try:
        print("x")
        print("y")
        assert got.wait(3.0), events
    finally:
        t2.remove()


def test_many_threads_lose_no_line():
    t, ev, out, _err = _tee(cap=10 ** 6)

    def work(k):
        for i in range(200):
            sys.stdout.write(f"t{k} ")
            sys.stdout.write(f"{i}\n")
    th = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    try:
        for x in th:
            x.start()
        for x in th:
            x.join()
    finally:
        t.remove()
    assert len(ev) == 1600
    assert out.getvalue().count("\n") == 1600


def test_install_and_remove_restore_the_streams():
    before = (sys.stdout, sys.stderr, warnings.showwarning)
    t, _ev, _out, _err = _tee()
    assert isinstance(sys.stdout, T.TeeStream)
    with pytest.raises(RuntimeError, match="already installed"):
        t.install()
    t.remove()
    assert (sys.stdout, sys.stderr, warnings.showwarning) == before
    with pytest.raises(RuntimeError, match="not installed"):
        t.remove()


def test_a_publish_that_writes_does_not_feed_itself():
    events = []

    def publish(e):
        events.append(e)
        sys.stderr.write("written while publishing\n")
    err = io.StringIO()
    t = T.OutputTee(publish, timers=False)
    t.install(stdout=io.StringIO(), stderr=err)
    try:
        print("one")
    finally:
        t.remove()
    assert [e["text"] for e in events] == ["one"]
    assert err.getvalue() == "written while publishing\n"


def test_backend_installs_the_tee_and_tags_its_own_log_events(tmp_path):
    from ion_gym.web.app import Backend
    b = Backend(uploads=tmp_path)
    seen = []
    b.hub.publish = lambda event, data: seen.append((event, data))
    b.install_output_tee(stdout=io.StringIO(), stderr=io.StringIO(),
                         timers=False)
    try:
        print("[ADVISORY] from the engine")
        with pytest.raises(RuntimeError, match="already installed"):
            b.install_output_tee()
    finally:
        b.remove_output_tee()
    assert ("log", {"text": "[ADVISORY] from the engine",
                    "level": "advisory", "source": "engine"}) in seen
    b.log_event("a server note", "warning")
    assert seen[-1] == ("log", {"text": "a server note", "level": "warning",
                                "source": "server"})
    # a failed command's note: a warning from the server
    from pathlib import Path

    from ion_gym.io.paths import fields_dir
    deck = Path(__file__).resolve().parent.parent / "examples" / \
        "einzel_round_r-z.json"
    status, _env = b.command("deck.load", {"path": str(deck)})
    assert status == 200
    status, _env = b.command("field.load", {"path": str(
        Path(fields_dir()) / "no_such_field.npz")})
    assert status == 500
    assert seen[-1][0] == "log" and seen[-1][1]["level"] == "warning" \
        and seen[-1][1]["source"] == "server" \
        and seen[-1][1]["text"].startswith("field.load failed")
