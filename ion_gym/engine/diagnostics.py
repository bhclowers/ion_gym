"""What a session keeps for diagnosing a problem, and the report of it.

Each Session holds one Diagnostics (session.diag):

  log       the last LOG_KEPT log lines a front end saw (note_log): the
            engine's output, the build log, the memory log and the
            server's own messages, each with its time, level and source
  errors    the last ERRORS_KEPT failures of a command (not refusals, not
            a stop): the command, the exception's type and message, and its
            short traceback (the last TRACEBACK_FRAMES frames)
  memory    the memory log: a MemoryHeartbeat (io.telemetry) on its own
            thread, a line every MEMORY_LOG_EVERY_S, and its latest reading

Two session settings change what is logged (session.set_options): the
build log (quiet or verbose, the build option build_run takes) and the
memory log (off or on). Neither changes a deck, a result or a file, so
neither is recorded in the history, and both reset with the session.

report(session) is session.diagnostics' answer: versions, the front end
and the protocol it speaks (Session.front_end, as the front end names
it), the deck and its file, coordinates, pipeline states and reasons, the field key,
settings, memory, recent errors with their tracebacks, the last
LOG_SHOWN log lines and the last HISTORY_SHOWN history steps, as text
(shown before it is copied) and as data.
"""
from __future__ import annotations

import json
import sys
import threading
import time
import traceback
from collections import deque
from pathlib import Path

# how often the memory log reads the server's memory (s)
MEMORY_LOG_EVERY_S = 30.0
# frames of a failure's traceback kept and sent (the innermost)
TRACEBACK_FRAMES = 5
# log lines and failures a session keeps
LOG_KEPT = 200
ERRORS_KEPT = 10
# what the report shows of each
LOG_SHOWN = 50
HISTORY_SHOWN = 20
# a history step longer than this is cut in the report (a deck's JSON text)
STEP_CHARS = 240
# how long close() waits for the memory log's thread to end (s)
CLOSE_WAIT_S = 10.0

BUILD_LOG = ("quiet", "verbose")
MEMORY_LOG = ("off", "on")


def short_traceback(exc: BaseException,
                    frames: int = TRACEBACK_FRAMES) -> str:
    """The innermost `frames` frames of `exc`'s traceback and its last
    line, as Python prints them, with each file named from the folder it
    was imported from ("ion_gym/physics/sim_build.py",
    "numpy/lib/_npyio_impl.py") rather than this machine's full path. ""
    for an exception that was never raised (no traceback)."""
    tb = traceback.extract_tb(exc.__traceback__)
    if not tb:
        return ""
    tb = traceback.StackSummary.from_list(
        [(_short_path(f.filename), f.lineno, f.name, f.line)
         for f in tb[-int(frames):]])
    lines = tb.format()
    lines += traceback.format_exception_only(type(exc), exc)
    return "".join(lines).rstrip("\n")


def _short_path(filename: str) -> str:
    """`filename` relative to the longest import folder (sys.path) that
    holds it; unchanged when none does."""
    p = Path(filename)
    best = None
    for entry in sys.path:
        if not entry:
            continue
        root = Path(entry)
        try:
            rel = p.relative_to(root)
        except ValueError:
            continue           # not under this folder: try the next one
        if best is None or len(rel.parts) < len(best.parts):
            best = rel
    return filename if best is None else best.as_posix()


def is_failure(exc: BaseException) -> bool:
    """True for an exception a session records as a failure: not a
    refusal (the command said why it would not run) and not a stop (the
    solver's interrupt after the user stopped a job)."""
    from ion_gym.engine.jobs import _is_interrupt
    from ion_gym.engine.registry import CommandRefused
    return not isinstance(exc, CommandRefused) and not _is_interrupt(exc)


def _clock(t: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


class Diagnostics:
    """A session's log tail, recent failures and memory log (see the
    module docstring). Thread-safe: log lines arrive from any thread."""

    def __init__(self, session):
        self._session = session
        self._lock = threading.Lock()
        self.log: deque = deque(maxlen=LOG_KEPT)
        self.log_seen = 0                 # every line noted, kept or not
        self.errors: deque = deque(maxlen=ERRORS_KEPT)
        self.memory_log_every_s = MEMORY_LOG_EVERY_S
        # called (no arguments, from the memory log's thread) after each
        # reading, so a front end can send the new state
        self.on_memory_reading = None
        self._heartbeat = None

    # ---------------------------------------------------------- the log
    def note_log(self, event: dict) -> None:
        """Keep one log line a front end saw: {text, level, source}."""
        with self._lock:
            self.log.append(dict(at=time.time(), level=event.get("level"),
                                 source=event.get("source"),
                                 text=event.get("text")))
            self.log_seen += 1

    def note_failure(self, command: str, exc: BaseException) -> None:
        """Keep a command's failure, with its short traceback."""
        with self._lock:
            self.errors.append(dict(
                at=time.time(), command=command, type=type(exc).__name__,
                message=str(exc), traceback=short_traceback(exc)))

    # ---------------------------------------------------- the memory log
    @property
    def memory_log_on(self) -> bool:
        return self._heartbeat is not None and self._heartbeat.running

    def set_memory_log(self, on: bool) -> bool:
        """Start or stop the memory log; True when that changed it. The
        first reading is taken at once, then one every
        memory_log_every_s."""
        from ion_gym.io.telemetry import MemoryHeartbeat
        if bool(on) == self.memory_log_on:
            return False
        if on:
            self._heartbeat = MemoryHeartbeat(
                interval_s=self.memory_log_every_s,
                context_fn=self._context, on_reading=self._reading,
                read_at_start=True)
            self._heartbeat.start()
        else:
            self._heartbeat.stop(timeout=CLOSE_WAIT_S)
        return True

    def _context(self) -> dict:
        s = self._session
        return dict(deck=(repr(s.spec.name) if s.spec is not None else None),
                    field=("yes" if s.build is not None else "no"))

    def _reading(self, _snap) -> None:
        if self.on_memory_reading is not None:
            self.on_memory_reading()

    def memory(self) -> dict | None:
        """The memory log's latest reading while it runs, else None:
        rss_mb (MB), label (the quantity read: 'footprint' or 'rss'), at
        (its clock time), fallback (True when the label is a stand-in,
        io.telemetry.reading_falls_back), text (how a front end shows it)
        and note (what it is)."""
        from ion_gym.io.telemetry import reading_falls_back
        hb = self._heartbeat
        snap = hb.latest if (hb is not None and hb.running) else None
        if snap is None:
            return None
        mb, label = float(snap["rss_mb"]), str(snap["rss_label"])
        fallback = reading_falls_back(label)
        return dict(
            rss_mb=mb, label=label, at=snap["t"], fallback=fallback,
            text=f"{mb:,.0f} MB" + (f" ({label})" if fallback else ""),
            note=(f"Server memory ({label}) at {snap['t']}, from the memory "
                  f"log" + ("; macOS phys_footprint could not be read, so "
                            "this is rss, which excludes compressed pages"
                            if fallback else "")))

    def close(self, timeout: float = CLOSE_WAIT_S) -> None:
        """Stop the memory log and wait for its thread to end."""
        if self._heartbeat is not None:
            self._heartbeat.stop(timeout=timeout)


# ------------------------------------------------------------ options
def options(session) -> dict:
    """The session settings as plain data: build_log ('quiet' or
    'verbose'), memory_log ('off' or 'on'), memory_log_every_s (s),
    record_budget_gb (the declared record RAM budget in GB, or None:
    derived from the machine) and record_ceiling, the ceiling a build
    refuses a trajectory record at with that budget
    (physics.sizing.record_ceiling: ram_gb, warn_gb, refuse_gb and a line
    of text)."""
    from ion_gym.physics.sizing import record_ceiling
    budget = session.build_options.get("record_budget_gb")
    ceiling = record_ceiling(budget)
    return dict(
        build_log=("verbose" if session.build_options.get("verbose")
                   else "quiet"),
        memory_log=("on" if session.diag.memory_log_on else "off"),
        memory_log_every_s=session.diag.memory_log_every_s,
        record_budget_gb=budget,
        record_ceiling={k: ceiling[k] for k in ("ram_gb", "warn_gb",
                                                "refuse_gb", "text")})


# ------------------------------------------------------------- report
def versions() -> dict:
    """The running versions: ion_gym, Python, numpy and the platform. The
    report's and session.about's one source, so About and a bug report
    never disagree."""
    import platform

    import numpy

    import ion_gym
    return dict(ion_gym=ion_gym.__version__,
                python=platform.python_version(),
                numpy=numpy.__version__,
                platform=platform.platform(terse=True))


def version_line(v: dict) -> str:
    """`versions()` as one line, as the report's second line and the About
    window show it: 'ion_gym 584 · Python 3.12.13 · numpy 2.4.6 ·
    macOS-27.2'."""
    return (f"ion_gym {v['ion_gym']} · Python {v['python']} · numpy "
            f"{v['numpy']} · {v['platform']}")


def _deck(session) -> dict | None:
    from ion_gym.engine.display import coords_label
    spec = session.spec
    if spec is None:
        return None
    g = spec.geometry
    where = getattr(spec, "_loaded_from", None)
    base = session.deck_base
    return dict(name=spec.name,
                file=(str(where) if where is not None else
                      base["path"] if base is not None else None),
                coords=coords_label(g.symmetry.coords, g.depth_mm),
                electrodes=len(g.electrodes))


def _step(entry: dict) -> str:
    text = f"{entry['cmd']} {json.dumps(entry['args'], default=str)}"
    if len(text) > STEP_CHARS:
        text = (f"{text[:STEP_CHARS]}... ({len(text) - STEP_CHARS} more "
                f"characters)")
    return text


def report(session, client_lines=()) -> dict:
    """session.diagnostics' answer: {text, data} (see the module
    docstring). `client_lines` are a front end's own log lines, which
    never reached the engine; the last LOG_SHOWN are added."""
    from ion_gym.io.telemetry import mem_reading
    d = session.diag
    with d._lock:
        log = list(d.log)
        log_seen = d.log_seen
        errors = list(d.errors)
    now_mb, now_label = mem_reading()
    hist = session.history
    client = list(client_lines)
    data = dict(
        generated_at=time.strftime("%Y-%m-%d %H:%M:%S"),
        versions=versions(),
        front_end=session.front_end,
        deck=_deck(session),
        pipeline=session.pipeline.as_dict(),
        field_key=(session.build.field_key if session.build is not None
                   else None),
        settings=options(session),
        memory=dict(now=dict(mb=now_mb, label=now_label),
                    log=d.memory()),
        errors=[dict(e, at=_clock(e["at"])) for e in errors],
        log=dict(total=log_seen,
                 lines=[dict(e, at=_clock(e["at"]))
                        for e in log[-LOG_SHOWN:]]),
        history=dict(total=len(hist), steps=hist[-HISTORY_SHOWN:]),
        client=dict(total=len(client), lines=client[-LOG_SHOWN:]))
    return dict(text=_text(data), data=data)


def _text(r: dict) -> str:
    out = [f"ion_gym diagnostics · {r['generated_at']} (session.diagnostics)",
           version_line(r["versions"]),
           "front end: " + (r["front_end"] or "none named (the engine "
                                               "used directly)")]
    deck = r["deck"]
    out.append("deck: none loaded" if deck is None else
               f"deck: {deck['name']} ({deck['file'] or 'no file'}) · "
               f"{deck['coords']} · {deck['electrodes']} electrodes")
    out.append("pipeline:")
    out += [f"  {st}: {s['status']}" + (f" ({s['reason']})" if s["reason"]
                                        else "")
            for st, s in r["pipeline"].items()]
    out.append(f"field: {r['field_key'] or 'none built'}")
    s = r["settings"]
    budget = s["record_budget_gb"]
    out.append(f"settings: build log {s['build_log']} · memory log "
               f"{s['memory_log']}"
               + (f" (every {s['memory_log_every_s']:g} s)"
                  if s["memory_log"] == "on" else "")
               + " · record RAM budget "
               + ("from the machine's RAM" if budget is None
                  else f"{budget:g} GB"))
    m = r["memory"]
    out.append(f"memory: {m['now']['label']} {m['now']['mb']:,.0f} MB now"
               + ("" if m["log"] is None else
                  f"; memory log {m['log']['text']} at {m['log']['at']}"))
    out.append("")
    out.append(f"errors ({len(r['errors'])}):" if r["errors"]
               else "errors: none in this session")
    for e in r["errors"]:
        out.append(f"  Failed: {e['command']} ({e['type']}) at {e['at']}")
        out.append(f"  {e['message']}")
        out += [f"    {ln}" for ln in e["traceback"].splitlines()]
    h = r["history"]
    out.append("")
    out.append(f"history (last {len(h['steps'])} of {h['total']}):")
    out += [f"  {_step(e)}" for e in h["steps"]]
    lg = r["log"]
    out.append("")
    out.append(f"log (last {len(lg['lines'])} of {lg['total']}):")
    out += [f"  {e['at']} {e['level']} {e['source']} {e['text']}"
            for e in lg["lines"]]
    c = r["client"]
    if c["total"]:
        out.append("")
        out.append(f"client (last {len(c['lines'])} of {c['total']}):")
        out += [f"  {ln}" for ln in c["lines"]]
    return "\n".join(out)
