"""The engine's terminal output, also sent to the web client.

While `ion-gym ui` runs, what the engine prints to stdout or stderr, and
every Python warning it raises, still goes to the terminal, unchanged and
at once, and is also published as `log` events:

    {"text": <one line>, "level": "info" | "advisory" | "warning",
     "source": "engine" | "build" | "memory" | "prewarm"}

The source is the printing thread's tag (io.telemetry.output_source):
"build" for what a build prints, "memory" for the memory log's lines,
"prewarm" for the startup prewarm's (engine.prewarm), "engine" for
everything else, warnings included.

The level comes only from what the engine itself states (line_level):
  * a warning of category IonGymAdvisory (ion_gym.advisories; the build
    raises each deck advisory so, its text starting "[ADVISORY]") is
    "advisory"; any other warning is "warning";
  * a printed line that starts "[ADVISORY]" is "advisory", one that starts
    "WARNING" is "warning" (the prefixes the package prints);
  * everything else ("[seed] ...", "[sizing] ...", solver lines) is
    "info".

Writes are split into whole lines: a partial write waits for its newline
(or for remove(), or for MAX_PARTIAL characters, whichever comes first).
Blank lines carry nothing and are not published. Commands run on a thread
pool and jobs on worker threads, so all state is under one lock; a write
made, or a warning raised, while this module publishes (a log handler
writing to stderr) goes to the terminal only, so publishing can never feed
itself.

The event rate is capped per source (stdout, stderr, warnings): at most
max_lines_per_s lines in any one-second window. Lines past the cap are
counted, never silently dropped: when the window ends (a timer, the next
line, flush() or remove()) one `log` event says how many lines of which
source were left out; the terminal has every one of them.
"""
from __future__ import annotations

import re
import sys
import threading
import time
import warnings

from ion_gym.io.telemetry import current_output_source

# lines per second per source before the rest of the window is counted
MAX_LINES_PER_S = 20
WINDOW_S = 1.0
# a partial line longer than this is sent as a line of its own
MAX_PARTIAL = 65536

INFO, ADVISORY, WARNING = "info", "advisory", "warning"
SOURCES = ("stdout", "stderr", "warnings")
# the event source of a line printed outside any output_source
ENGINE = "engine"

_WARNING_PREFIX = re.compile(r"^WARNING\b")


def line_level(text: str) -> str:
    """The level a printed line states for itself; "info" when it states
    none."""
    if text.startswith("[ADVISORY]"):
        return ADVISORY
    if _WARNING_PREFIX.match(text):
        return WARNING
    return INFO


def warning_level(category) -> str:
    """"advisory" for ion_gym's own advisory category, else "warning"."""
    from ion_gym.advisories import IonGymAdvisory
    return ADVISORY if issubclass(category, IonGymAdvisory) else WARNING


class _Window:
    __slots__ = ("start", "sent", "dropped", "timer")

    def __init__(self, start):
        self.start, self.sent, self.dropped, self.timer = start, 0, 0, None


class TeeStream:
    """A text stream that writes through to `target` (the terminal) and
    hands what it wrote to the tee, line by line."""

    def __init__(self, tee, source, target):
        self._tee, self._source, self._target = tee, source, target

    def write(self, s):
        n = self._target.write(s)          # the terminal first, always
        self._tee._feed(self._source, s)
        return n

    def writelines(self, lines):
        for s in lines:
            self.write(s)

    def flush(self):
        self._target.flush()

    def __getattr__(self, name):
        # encoding, isatty, fileno, buffer, ...: the terminal's own
        return getattr(self._target, name)


class OutputTee:
    """Tee the process's stdout, stderr and warnings into `publish`, which
    is called with each event's data dict (the server passes the event
    hub's `log` publisher). stdout and stderr default to the streams in
    sys at install(); tests pass their own. `clock` and `timers` exist for
    tests: timers=False reports a full window's count only on the next
    line of that source, flush() or remove()."""

    def __init__(self, publish, *, max_lines_per_s=MAX_LINES_PER_S,
                 clock=time.monotonic, timers=True):
        if int(max_lines_per_s) < 1:
            raise ValueError(f"max_lines_per_s must be at least 1, got "
                             f"{max_lines_per_s!r}")
        self.publish = publish
        self.cap = int(max_lines_per_s)
        self.clock = clock
        self.timers = bool(timers)
        self._lock = threading.RLock()
        self._local = threading.local()
        self._partial = {s: "" for s in SOURCES}
        self._win = {s: _Window(clock()) for s in SOURCES}
        self._saved = None
        # set by remove(), under the lock, before its last flush: from then
        # on nothing is fed and no timer starts
        self._closed = False
        self.streams: dict = {}

    # ------------------------------------------------------------ install
    @property
    def installed(self) -> bool:
        return self._saved is not None

    def install(self, stdout=None, stderr=None):
        """Replace sys.stdout, sys.stderr and warnings.showwarning with
        the tee's. Refuses a second install."""
        with self._lock:
            if self._saved is not None:
                raise RuntimeError("the output tee is already installed")
            out = stdout if stdout is not None else sys.stdout
            err = stderr if stderr is not None else sys.stderr
            self.streams = {"stdout": TeeStream(self, "stdout", out),
                            "stderr": TeeStream(self, "stderr", err)}
            self._saved = (sys.stdout, sys.stderr, warnings.showwarning)
            self._closed = False
            self._show = warnings.showwarning
            sys.stdout = self.streams["stdout"]
            sys.stderr = self.streams["stderr"]
            warnings.showwarning = self._showwarning
        return self

    def remove(self):
        """Put the streams and showwarning back and close the tee, then
        send what is left (partial lines, the dropped counts) and cancel
        the timers. Closed first, under the lock: a write after that (a
        thread still holding the tee's stream) reaches the terminal only,
        and no timer starts once the last flush has cancelled them. A
        stream or hook someone else replaced since install() is left in
        place, and that is logged to the terminal rather than
        overwritten."""
        with self._lock:
            if self._saved is None:
                raise RuntimeError("the output tee is not installed")
            out, err, show = self._saved
            self._saved = None
            self._closed = True
            restored = []
            if sys.stdout is self.streams.get("stdout"):
                sys.stdout = out
                restored.append("stdout")
            if sys.stderr is self.streams.get("stderr"):
                sys.stderr = err
                restored.append("stderr")
            if warnings.showwarning == self._showwarning:
                warnings.showwarning = show
                restored.append("showwarning")
        self.flush(partial=True)
        left = sorted({"stdout", "stderr", "showwarning"} - set(restored))
        if left:
            err.write(f"ion_gym web: output tee removed, but {left} had been "
                      f"replaced since it was installed and were left as "
                      f"they are\n")

    # -------------------------------------------------------------- input
    # The writing thread's depth inside this module's own output (the
    # terminal hook in _showwarning, publish in _send). A count, not a
    # flag: a warning raised while publishing re-enters, and the inner
    # exit used to clear a flag the outer call still needed.
    def _busy(self) -> bool:
        return getattr(self._local, "depth", 0) > 0

    def _enter(self):
        self._local.depth = getattr(self._local, "depth", 0) + 1

    def _leave(self):
        self._local.depth -= 1

    def _feed(self, source, s):
        if self._busy() or self._closed or not s:
            # written by this module itself, or after remove(): terminal only
            return
        # the part of the program that printed it, by the writing thread's
        # tag (io.telemetry.output_source): "build", "memory", else engine
        tag = current_output_source() or ENGINE
        with self._lock:
            buf = self._partial[source] + s
            *lines, rest = buf.split("\n")
            while len(rest) > MAX_PARTIAL:
                lines.append(rest[:MAX_PARTIAL])
                rest = rest[MAX_PARTIAL:]
            self._partial[source] = rest
            events = self._admit(source, [(ln.rstrip("\r"), None)
                                          for ln in lines], tag)
        self._send(events)

    def _showwarning(self, message, category, filename, lineno, file=None,
                     line=None):
        # the terminal gets Python's own rendering (the hook that was in
        # place at install); its write is not published again as a line
        reentered = self._busy() or self._closed
        self._enter()
        try:
            self._show(message, category, filename, lineno, file, line)
        finally:
            self._leave()
        if reentered:
            # raised while this module was publishing (a publish that
            # warns would otherwise publish its own warning again, up to
            # the rate cap), or after remove(): the terminal only
            return
        level = warning_level(category)
        text = str(message)
        if level == WARNING:
            text = f"{category.__name__}: {text}"
        with self._lock:
            events = self._admit("warnings", [(ln, level)
                                              for ln in text.split("\n")])
        self._send(events)

    # -------------------------------------------------------------- output
    def _admit(self, source, lines, tag=None):
        """The events to send for these lines under the rate cap (call
        with the lock held); each carries `tag` as its source ("engine"
        when None)."""
        tag = tag or ENGINE
        out = []
        w = self._win[source]
        for text, level in lines:
            if not text.strip():
                continue
            now = self.clock()
            if now - w.start >= WINDOW_S:
                out += self._close_window(source, now)
                w = self._win[source]
            if w.sent < self.cap:
                w.sent += 1
                out.append(dict(text=text, level=level or line_level(text),
                                source=tag))
            else:
                w.dropped += 1
                if self.timers and w.timer is None and not self._closed:
                    w.timer = threading.Timer(
                        max(0.0, w.start + WINDOW_S - now),
                        self._timer_fired, args=(source, w))
                    w.timer.daemon = True
                    w.timer.start()
        return out

    def _close_window(self, source, now):
        """End the source's window; the dropped-count event, if any."""
        w = self._win[source]
        if w.timer is not None:
            w.timer.cancel()
        self._win[source] = _Window(now)
        if not w.dropped:
            return []
        return [dict(text=f"{w.dropped} line(s) of engine {source} left out "
                          f"of the event stream (more than {self.cap} per "
                          f"second); the terminal has every line",
                     level=WARNING, source="server")]

    def _timer_fired(self, source, window):
        with self._lock:
            if self._win[source] is not window:
                return            # that window was already closed
            events = self._close_window(source, self.clock())
        self._send(events)

    def flush(self, partial=False):
        """Report every window's dropped count now; with partial, also
        send each source's unfinished line."""
        with self._lock:
            events = []
            if partial:
                for src in ("stdout", "stderr"):
                    rest, self._partial[src] = self._partial[src], ""
                    events += self._admit(src, [(rest.rstrip("\r"), None)])
            now = self.clock()
            for src in SOURCES:
                events += self._close_window(src, now)
        self._send(events)

    def _send(self, events):
        if not events:
            return
        self._enter()
        try:
            for ev in events:
                self.publish(ev)
        finally:
            self._leave()
