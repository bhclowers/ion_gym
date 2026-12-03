"""Process-memory telemetry for diagnosing long-session memory growth, and
the tag that says which part of the program printed a line.

A long session can grow to several GB of RSS and then go partly
unresponsive, so a heartbeat driven by a front end's event loop can stall
WITH it and capture nothing at the moment that matters. MemoryHeartbeat
runs on its OWN daemon thread, independent of any event loop, so it keeps
logging the RSS trajectory right up to (and through) a wedge.

Boring by design: read RSS, count a couple of leak indicators, print one
line, sleep. No program state is mutated. `mem_reading()` is the single
correct-units memory reader (resource.ru_maxrss is KB on Linux but BYTES
on macOS; psutil removes the ambiguity).

This module is core: the engine reports memory through it (the memory log
session setting), so no front end keeps its own copy.

Output source. `output_source(name)` tags what the current thread prints
while it is active ("build" while a build runs, "memory" for a heartbeat
line), and `current_output_source()` reads the tag. A front end that
copies the process's output elsewhere (the web server's tee) reads it to
say which part of the program a line came from. The tag is per thread: a
thread a build starts does not inherit it.
"""
from __future__ import annotations

import contextlib
import gc
import os
import sys
import threading
import time


# Set to a type name to have every heartbeat report WHAT REFERS TO it.
# A list so it can be retargeted from a running process without reload:
#   from ion_gym.io import telemetry; telemetry.REFERRER_TARGET[0] = "X"
# Costs a gc.get_referrers walk per reading, so it is OFF by default.
REFERRER_TARGET = [None]

# Console volume. MINIMAL is the default because the heartbeat prints on
# a 30 s timer for the life of the session and the diagnostic form --
# holders plus a referrer block -- runs to six lines a reading, which
# buries the [compose]/[reuse]/[seed] lines the console is needed for.
# VERBOSE is opt-in, for a hunt.
#   from ion_gym.io import telemetry
#   telemetry.VERBOSE[0] = True
#   telemetry.REFERRER_TARGET[0] = "Stl3DModel"   # or "dict:res"
VERBOSE = [False]

# THRESHOLD-TRIGGERED HOLDER DIAGNOSTICS (added after a 16 GB
# footprint flying the split-float deck): when set to a number of MB,
# any heartbeat whose reading crosses it prints the array-holder table
# for THAT reading even with VERBOSE off -- so the quiet default stays
# quiet and the one line that matters names WHO holds the memory the
# moment it appears. A list toggle like the others, retargetable live:
#   from ion_gym.io import telemetry; telemetry.HOLDERS_ABOVE_MB[0] = 8000
HOLDERS_ABOVE_MB = [None]

# the tag a line printed with no output_source active carries
_SOURCE = threading.local()


@contextlib.contextmanager
def output_source(name: str):
    """Tag what this thread prints, while the block runs, as coming from
    `name` ("build", "memory"). Nests: the inner tag wins and the outer
    one is back when the inner block ends."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"an output source is a non-empty name, got "
                         f"{name!r}")
    before = getattr(_SOURCE, "name", None)
    _SOURCE.name = name
    try:
        yield
    finally:
        _SOURCE.name = before


def current_output_source() -> str | None:
    """The tag output_source set on this thread, or None outside one."""
    return getattr(_SOURCE, "name", None)


def _macos_phys_footprint_mb():
    """macOS phys_footprint in MB, or None if unavailable.

    THE NUMBER ACTIVITY MONITOR SHOWS, and the one that predicts a
    freeze. psutil's rss maps to Mach `resident_size`, which EXCLUDES
    COMPRESSED PAGES: macOS compresses inactive pages instead of
    swapping, so a page you allocated and stopped touching leaves
    resident_size while still being held against physical memory.
    Measured: the heartbeat read 463 MB while Activity
    Monitor showed the same process at 20 GB, and killing it returned
    20 GB. Three conclusions in this investigation were drawn from
    resident_size and two of them were wrong in opposite directions.

    Read via libproc proc_pid_rusage(RUSAGE_INFO_V0), whose struct is
    a 16-byte uuid followed by ten uint64s; ri_phys_footprint is the
    eighth of those. Returns None when it cannot be read, never a
    substitute number -- the caller labels which metric it got, so a
    fallback is never mistaken for the real thing. WHY it could not be
    read is printed once per process (it was `except Exception`,
    silent, so a broken read and a non-mac host looked the same).
    """
    if sys.platform != "darwin":
        return None                 # not macOS: rss is the right metric
    import ctypes
    import ctypes.util

    class _RUsageV0(ctypes.Structure):
        _fields_ = [("ri_uuid", ctypes.c_uint8 * 16),
                    ("ri_fields", ctypes.c_uint64 * 10)]

    try:
        # OSError: libc not loadable; AttributeError: no proc_pid_rusage
        libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        buf = _RUsageV0()
        rc = libc.proc_pid_rusage(ctypes.c_int(os.getpid()),
                                  ctypes.c_int(0),
                                  ctypes.byref(buf))
    except (OSError, AttributeError) as e:
        _note_footprint_unavailable(f"{type(e).__name__}: {e}")
        return None
    if rc != 0:
        _note_footprint_unavailable(
            f"proc_pid_rusage returned {rc} (errno {ctypes.get_errno()})")
        return None
    return buf.ri_fields[7] / (1024.0 ** 2)


_FOOTPRINT_NOTED = [False]


def _note_footprint_unavailable(why):
    """Print, once per process, why phys_footprint could not be read; the
    readings that follow are labelled rss and so not mistaken for it. The
    line starts "WARNING" so a front end that reads levels from the text
    shows it as one."""
    if not _FOOTPRINT_NOTED[0]:
        _FOOTPRINT_NOTED[0] = True
        print(f"WARNING [mem] macOS phys_footprint unavailable ({why}); "
              f"reporting rss, which EXCLUDES compressed pages", flush=True)


def mem_reading() -> tuple:
    """(value_mb, label). Footprint where it is the right quantity.

    macOS  -> phys_footprint, labelled 'footprint'
    else   -> psutil rss, labelled 'rss' (psutil is a core dependency;
              the old resource.ru_maxrss fallback, a high-water mark that
              cannot fall, is gone with its guarded import)
    """
    fp = _macos_phys_footprint_mb()
    if fp is not None:
        return fp, "footprint"
    # psutil is a core dependency (pyproject): imported, never guarded. A
    # guarded import here once fell back to the high-water mark, a
    # different number under the same readout.
    import psutil
    return psutil.Process().memory_info().rss / (1024.0 ** 2), "rss"


def reading_falls_back(label: str) -> bool:
    """True when a reading labelled `label` is a stand-in for the right
    quantity: rss on macOS, where phys_footprint is the number that
    predicts a freeze and could not be read. On other hosts rss is the
    right quantity."""
    return label == "rss" and sys.platform == "darwin"


def array_holders(top=8):
    """([(holder_type, mb, n_arrays)], skipped) -- WHO is holding array
    memory, and how many objects the walk could NOT inspect.

    THE WALK THAT REACHES WHAT THE OTHERS CANNOT. A numeric ndarray is
    not GC-tracked, and CPython UNTRACKS a dict whose values are all
    untracked, so neither a global array scan nor a container walk finds
    arrays held in a cache dict or an instance __dict__ (both measured,
    both returned 0 while a gigabyte was held). But an INSTANCE is
    tracked, and its __dict__ is reachable THROUGH it -- so walking
    objects and charging their ndarray-valued attributes reaches exactly
    the category that has stayed invisible all session.

    Attributed to the HOLDER'S TYPE, so the answer is a name to go fix,
    not another total. Dedup by array id; views skipped via .base so a
    slice is never charged against the buffer it borrows.

    `skipped` is {exception type name: count} for objects whose attribute
    access raised. The heap holds every kind of object -- weakref proxies
    (ReferenceError), lazy modules, objects whose __getattr__ raises
    anything -- so the per-object catch has to be broad, but it no longer
    DROPS them silently (`except Exception: continue` undercounted
    with no sign); format_line prints the count.
    """
    import numpy as np              # core: never guarded (an empty answer
    #                                 here would read as "no arrays held")
    by_type, seen, skipped = {}, set(), {}

    def charge(holder, v):
        if type(v) is not np.ndarray or v.base is not None:
            return
        if id(v) in seen:
            return
        seen.add(id(v))
        mb, n = by_type.get(holder, (0.0, 0))
        by_type[holder] = (mb + v.nbytes / (1024.0 ** 2), n + 1)

    for o in gc.get_objects():
        try:
            d = getattr(o, "__dict__", None)
            if isinstance(d, dict) and d:
                nm = type(o).__name__
                for v in list(d.values()):
                    charge(nm, v)
                    if isinstance(v, dict):
                        for vv in list(v.values()):
                            charge(nm + ".dict", vv)
                    elif isinstance(v, (list, tuple)):
                        for vv in list(v):
                            charge(nm + ".seq", vv)
            elif isinstance(o, dict):
                for v in list(o.values()):
                    charge("<dict>", v)
            elif isinstance(o, (list, tuple)):
                for v in list(o):
                    charge("<seq>", v)
        except Exception as e:  # noqa: BLE001 -- foreign objects: counted
            skipped[type(e).__name__] = skipped.get(type(e).__name__, 0) + 1
    rows = sorted(((mb, n, k) for k, (mb, n) in by_type.items()),
                  reverse=True)
    return [(k, mb, n) for mb, n, k in rows[:top]], skipped


def _live_figures() -> int:
    """Count live Plotly Figure objects -- the prime suspect for a per-
    render leak (a replot that leaves the previous figure referenced).
    Zero when plotly was never imported: then no Figure can exist, and
    the count is exact without importing it here. (It returned -1 on any
    failure, which reads like a count.)"""
    go = sys.modules.get("plotly.graph_objects")
    if go is None:
        return 0
    return sum(1 for o in gc.get_objects() if isinstance(o, go.Figure))


def referrers_of(type_name, max_objs=3, depth=2):
    """Who still points at the leaked instances of `type_name`.

    THE LAST LINK. array_holders() names the OBJECT holding the memory
    (measured: 20 live Stl3DModel instances, 16.0 GB). It cannot say why
    they are still alive. gc.get_referrers() on one of them names what
    refers to it, which is the thing to go and fix.

    Referrers are described, never returned, because a returned referrer
    is itself a new reference that would keep the leak alive while you
    look at it. Frames are reported with their FUNCTION NAME: a referrer
    that is a frame means a live call is holding the object, and a
    referrer that is a cell means a CLOSURE captured it -- a front end's
    callback defined per flight with the model in scope keeps that model
    for as long as the widget lives, which is the leading hypothesis.
    A dict referrer is reported with the attribute name the object sits
    under, plus the type that owns that dict, so 'Session.build' or
    'dict in _reuse_cache' comes out directly rather than 'a dict'.

    Bounded: at most `max_objs` instances examined and `depth` levels
    followed, so a diagnostic cannot walk the whole heap.
    """
    out = []
    # "dict:KEY" targets PLAIN DICTS CARRYING THAT KEY, because the thing
    # we now need to trace is one: the per-build state dict st = {done,
    # res, err, ...} that pins a full model through st["res"]. Targeting
    # by type name cannot reach it -- every dict in the process is named
    # "dict", so the ordinary path would examine an arbitrary three of
    # hundreds of thousands. The key IS the identity here.
    if type_name.startswith("dict:"):
        want = type_name.split(":", 1)[1]
        targets = [o for o in gc.get_objects()
                   if isinstance(o, dict) and want in o][:max_objs]
    else:
        targets = [o for o in gc.get_objects()
                   if type(o).__name__ == type_name][:max_objs]
    if not targets:
        return [f"no live {type_name} found"]
    out.append(f"{type_name}: examining "
               f"{len(targets)} of the live instances")

    def describe(r, obj):
        tn = type(r).__name__
        if tn == "frame":
            return f"frame in {r.f_code.co_name}() — a live call holds it"
        if tn == "cell":
            return "cell — CAPTURED BY A CLOSURE"
        if isinstance(r, dict):
            key = next((k for k, v in list(r.items()) if v is obj), None)
            owners = [o for o in gc.get_referrers(r)
                      if getattr(o, "__dict__", None) is r]
            if owners:
                return f"{type(owners[0]).__name__}.{key} (attribute)"
            return f"dict[{key!r}]"
        if isinstance(r, (list, tuple, set)):
            return f"{tn} of len {len(r)}"
        return tn

    for i, obj in enumerate(targets, 1):
        seen = {id(obj)}
        level = [obj]
        for d in range(depth):
            nxt, lines = [], []
            for o in level:
                for r in gc.get_referrers(o):
                    if id(r) in seen or r is level or r is targets:
                        continue
                    seen.add(id(r))
                    lines.append(describe(r, o))
                    nxt.append(r)
            if not lines:
                break
            uniq = sorted(set(lines))
            out.append(f"  [{i}] depth {d + 1}: " + "; ".join(uniq[:6]))
            level = nxt[:12]
            del nxt
        del level, seen
    del targets
    return out


def snapshot(collect: bool = True, **context) -> dict:
    """One telemetry reading: RSS, live-figure count before AND after a
    cyclic collection, total GC object count, plus caller context.

    WHY THE COLLECT. Measured on a live session: RSS climbed
    ~365 MB per flight while `figures` rose by exactly 4 and never fell,
    `gc_objects` stayed flat at ~630k, and dropping every stored run
    freed 30 MB out of 10.4 GB. Four is the number of Plotly panes in the
    dashboard, so each flight leaves the previous four figures alive, each
    holding its copy of the plotted arrays.

    Plotly figures contain REFERENCE CYCLES (traces and layout hold
    back-references to the parent), so they are never freed by
    refcounting -- only by the cyclic collector, which nothing in the
    dashboard calls. That gives two possibilities with completely
    different fixes, and this reading separates them in ONE LINE:

      figs=22->6   collectable. They were garbage all along and the
                   program simply never collected. Fix is a collect on
                   replot.
      figs=22->22  NOT collectable. Something still holds a live
                   reference (Panel's model registry, the Bokeh
                   document). Fix is a real teardown on replot.

    The collect costs a pause proportional to the heap -- noticeable on a
    multi-GB process, which is why it is a parameter and not forced. It
    runs on the monitor's own daemon thread, never an event loop.
    """
    _mem, _lbl = mem_reading()
    figs_pre = _live_figures()
    n_collected = gc.collect() if collect else None
    # gather holders for VERBOSE (every reading) OR when this reading
    # crossed the declared threshold (HOLDERS_ABOVE_MB) -- the walk costs
    # a gc pass, so it runs only when one of the two asks for it
    _thr = HOLDERS_ABOVE_MB[0]
    _want_holders = VERBOSE[0] or (_thr is not None and _mem > float(_thr))
    _holders, _skipped = array_holders() if _want_holders else (None, None)
    snap = {"t": time.strftime("%H:%M:%S"),
            "rss_mb": _mem, "rss_label": _lbl,
            "figures_pre": figs_pre,
            "figures": _live_figures() if collect else figs_pre,
            "collected": n_collected,
            "gc_objects": len(gc.get_objects()),
            "holders": _holders,
            "holders_skipped": _skipped,
            "holders_reason": ("verbose" if VERBOSE[0] else
                               f"footprint over {float(_thr):.0f}MB"
                               if _want_holders else None),
            "referrers": (referrers_of(REFERRER_TARGET[0])
                          if (_want_holders and REFERRER_TARGET[0])
                          else None)}
    snap.update(context)
    return snap


def format_line(snap: dict, delta_mb: float | None = None) -> str:
    d = f" Δ{delta_mb:+.0f}MB" if delta_mb is not None else ""
    ctx = " ".join(f"{k}={v}" for k, v in snap.items()
                   if k not in ("t", "rss_mb", "figures", "figures_pre",
                                "collected", "gc_objects",
                                "rss_label", "holders", "holders_reason",
                                "holders_skipped", "referrers"))
    pre, post = snap.get("figures_pre"), snap["figures"]
    figs = (f"{post}" if pre is None or pre == post
            else f"{pre}->{post}")
    col = ("" if snap.get("collected") is None
           else f" gc={snap['collected']:,}")
    head = (f"[mem] {snap['t']} {snap.get('rss_label', 'rss')}"
            f"~{snap['rss_mb']:.0f}MB{d} "
            f"figs={figs}{col} objs={snap['gc_objects']:,}"
            + (f" | {ctx}" if ctx else ""))
    # WHO is holding it, printed under the line. The whole point of this
    # build: a total tells you there is a problem, a holder tells you
    # where to go. Printed whenever the snapshot GATHERED them -- every
    # reading under VERBOSE, or the reading that crossed HOLDERS_ABOVE_MB
    # (the reason is stated inline so a lone holder block in a quiet log
    # explains itself).
    hold = snap.get("holders")
    if hold is None:
        return head
    reason = snap.get("holders_reason")
    head += ("\n       holders"
             + (f" ({reason})" if reason and reason != "verbose" else "")
             + ": "
             + ("; ".join(f"{k} {mb:.0f}MB x{n}"
                          for k, mb, n in hold if mb >= 1.0)
                or "none over 1 MB"))
    skipped = snap.get("holders_skipped") or {}
    if skipped:
        head += ("\n       holders walk could not inspect "
                 f"{sum(skipped.values())} object(s) ("
                 + ", ".join(f"{k} x{n}" for k, n in sorted(skipped.items()))
                 + ") — their arrays are not in the totals above")
    for line in (snap.get("referrers") or []):
        head += "\n       " + line
    return head


class MemoryHeartbeat:
    """Daemon-thread RSS logger. Survives an event-loop wedge because it
    does not run on that loop. `context_fn` (optional) returns a dict of
    program state (plane, model, spec) to tag each line -- called from
    the monitor thread, so it must only READ cheap attributes.

    Each reading is printed as one line under the output source "memory"
    and kept as `latest` (the snapshot dict); `on_reading` (optional) is
    called with it after the line is printed, from the monitor thread.
    With `read_at_start` the first reading is taken as soon as the thread
    starts, not one interval later, so a switch turned on shows a reading
    at once.

    Start/stop are idempotent. The thread is a daemon: it never blocks
    process exit, and there is nothing to clean up if the process is
    killed. stop(timeout) also waits for the thread to end, so an owner
    that shuts down leaves no thread behind."""

    def __init__(self, interval_s: float = 30.0, context_fn=None,
                 on_reading=None, read_at_start: bool = False):
        if not float(interval_s) > 0:
            raise ValueError(f"interval_s must be > 0 s, got {interval_s!r}")
        self.interval_s = float(interval_s)
        self._context_fn = context_fn
        self._on_reading = on_reading
        self._read_at_start = bool(read_at_start)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._last_rss: float | None = None
        self.latest: dict | None = None

    def _run(self):
        with output_source("memory"):
            if self._read_at_start:
                self._read_once()
            while not self._stop.wait(self.interval_s):
                self._read_once()

    def _read_once(self):
        ctx = {}
        if self._context_fn is not None:
            try:
                ctx = self._context_fn() or {}
            except Exception as e:  # noqa: BLE001 -- reported on the line
                # never let a context read kill the monitor; report it
                ctx = {"context_error": f"{type(e).__name__}: {e}"}
        snap = snapshot(**ctx)
        delta = (None if self._last_rss is None
                 else snap["rss_mb"] - self._last_rss)
        self._last_rss = snap["rss_mb"]
        self.latest = snap
        print(format_line(snap, delta), flush=True)
        if self._on_reading is not None:
            self._on_reading(snap)

    def start(self) -> bool:
        """Begin logging. Returns True if newly started, False if already
        running."""
        if self._thread is not None and self._thread.is_alive():
            return False
        self._stop.clear()
        self._last_rss = None
        self.latest = None
        self._thread = threading.Thread(
            target=self._run, name="mem-heartbeat", daemon=True)
        self._thread.start()
        return True

    def stop(self, timeout: float | None = None) -> bool:
        """Stop logging. Returns True if it was running. With `timeout`
        (s), wait that long for the thread to end; a thread still alive
        after it (a reading that outlasted the wait) is refused loudly."""
        if self._thread is None or not self._thread.is_alive():
            return False
        self._stop.set()
        if timeout is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise RuntimeError(f"the memory heartbeat did not stop within "
                                   f"{timeout:g} s")
        return True

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()
