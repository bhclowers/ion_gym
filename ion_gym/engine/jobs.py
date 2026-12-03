"""Jobs: a long command (field.solve, fly.run, cache.remove, cache.clear)
run off the caller's thread.

Session.submit(name, args) starts the command on a worker thread and
returns a Job at once. The caller polls job.latest for progress (for a
flight, the ensemble's EnsembleProgress, partial results included),
calls job.stop() to end it early, and reads job.result or job.error when
job.done. A command finds its own job through session.job and registers
what stopping means for it (a flight's stop token, the multigrid stop
event) with add_stop_hook.

A job that is stopped ends with status 'stopped': a solve raises the
core's interrupt (SolveInterrupted, RasterInterrupted) and keeps no
build; a flight keeps the ions that flew; a cache purge stops between
entries and says what it removed and what remains.
"""
from __future__ import annotations

import threading
import traceback

RUNNING, DONE, STOPPED, FAILED = "running", "done", "stopped", "failed"


class Job:
    def __init__(self, name: str, args: dict | None):
        self.name = name
        self.args = dict(args or {})
        self.status = RUNNING
        self.result = None
        self.error: BaseException | None = None
        self.error_tb = ""
        self.latest = None             # the command's latest progress
        # a flight's finished ions while it runs (engine.runs.LiveFlight),
        # read by view.paths live; None for every other job
        self.live = None
        self.stop_reason: str | None = None
        self._stop = threading.Event()
        self._hooks: list = []
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------ stopping
    def add_stop_hook(self, fn) -> None:
        """fn(reason) runs when the job is stopped (at once if it already
        was)."""
        with self._lock:
            self._hooks.append(fn)
            already = self._stop.is_set()
        if already:
            fn(self.stop_reason)

    def stop(self, reason: str = "user requested") -> None:
        with self._lock:
            if self._stop.is_set():
                return
            self.stop_reason = reason
            self._stop.set()
            hooks = list(self._hooks)
        for fn in hooks:
            fn(reason)

    @property
    def stopping(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------- waiting
    @property
    def done(self) -> bool:
        return self.status != RUNNING

    def join(self, timeout: float | None = None):
        if self._thread is not None:
            self._thread.join(timeout)
        return self.result

    def as_dict(self) -> dict:
        """Plain data for a front end."""
        return dict(name=self.name, status=self.status,
                    stop_reason=self.stop_reason,
                    error=(f"{type(self.error).__name__}: {self.error}"
                           if self.error is not None else None))


class Progress:
    """A job's progress as the dispatcher reads it: steps done of the
    total, and a note a front end shows as it is (the engine's words, such
    as entries removed and bytes freed so far). A command sets it as
    job.latest; front ends sample it on their own clock, so setting it on
    every step costs nothing however many steps there are."""

    def __init__(self, done: int, total: int, note: str):
        self.done, self.total, self.note = int(done), int(total), str(note)


def own_job(session, name: str):
    """The job running `name` when this call is on that job's own thread,
    else None (the command was run directly, as a library or test call
    does, or under another command's job)."""
    job = session.job
    if (job is not None and job.name == name
            and threading.current_thread() is job._thread):
        return job
    return None


class JobStopped(Exception):
    """A command's own work ended on a stop request with nothing kept (an
    assembly flight, whose counts would cover part of its packet; a
    fly.run stopped before any ion finished)."""


def _is_interrupt(e: BaseException) -> bool:
    from ion_gym.physics.multigrid3d import SolveInterrupted
    from ion_gym.physics.raster2d import RasterInterrupted
    return isinstance(e, (SolveInterrupted, RasterInterrupted, JobStopped))


def run_job(session, job: Job) -> None:
    """The worker body: run the command, record how it ended. The session
    is freed (session.job cleared) BEFORE the job's final status is set,
    so a front end that sees job.done can submit the next command at once
    without finding this job still in the way."""
    status = FAILED
    try:
        job.result = session.execute(job.name, job.args)
        status = STOPPED if job.stopping else DONE
    except BaseException as e:  # noqa: BLE001 -- recorded on the job, surfaced
        # A worker thread has no caller to raise to: the exception and its
        # traceback are recorded on the job, which the front end reads (the
        # core's RunHandle contract). A stop the core raised as an
        # interrupt is 'stopped'; anything else is 'failed'.
        job.error = e
        job.error_tb = traceback.format_exc()
        status = STOPPED if (job.stopping and _is_interrupt(e)) else FAILED
    finally:
        session.job = None
        job.status = status
