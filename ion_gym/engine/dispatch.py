"""Running a registered command the way every front end does.

A front end (the MCP server, the web server) hands a command name and its
plain arguments here; how the command runs follows from its registration,
never from the front end:

  query    Session.call: reads only, not recorded
  setting  Session.call: a session setting (how much it logs) or the
           viewer's preferences (the preferences file), not recorded
  job      Session.submit: runs on the session's worker thread; refused
           here unless submitted as a job; its deck checks (the
           arguments' before_job) answer the submission
  others   Session.execute: recorded in the history, except a deck
           edit's dry run (registry dry_run), which Session.execute runs
           as a query

One command at a time runs on the session (a lock); a job runs on its own
thread and the engine refuses deck edits under it. The front end keeps its
own policy: path confinement, a read-only mode, how long a call waits for a
job, and how a result is shaped for its client.
"""
from __future__ import annotations

import threading
import time

from ion_gym.engine.registry import CommandRefused


class Dispatcher:
    """Runs commands on one Session for one front end."""

    def __init__(self, session):
        self.session = session
        self.registry = session.registry
        self.last_job = None          # the most recent job, running or ended
        self.job_started = None       # its start, time.monotonic()
        self._lock = threading.Lock()

    def run(self, name: str, args: dict | None):
        """Run a command that is not a job, to completion; its result."""
        spec = self.registry.get(name)
        if spec.job:
            raise CommandRefused(name, "runs as a job; submit it")
        with self._lock:
            fn = (self.session.call if spec.query or spec.setting
                  else self.session.execute)
            return fn(name, dict(args or {}))

    def submit(self, name: str, args: dict | None):
        """Start a job command; its Job. The arguments are checked before
        the job starts, so a mistake refuses here, not on the worker: their
        own checks (Registry.build_args), then, when the command's
        arguments define before_job(session), its checks that read only
        the deck (nothing is built, solved or run before the job is
        accepted; the command runs them again on the worker)."""
        spec = self.registry.get(name)
        if not spec.job:
            raise CommandRefused(name, "is not a job; run it")
        args = dict(args or {})
        with self._lock:
            obj = self.registry.build_args(name, args)
            before = getattr(obj, "before_job", None)
            if before is not None:
                before(self.session)
            # else: a job whose refusals all need its work (a cache purge)
            # has no deck checks to run first; its run() refuses as it goes
            job = self.session.submit(name, args)
        self.last_job, self.job_started = job, time.monotonic()
        return job

    def stop(self, reason: str = "stopped by the client") -> bool:
        """Stop the running job; True when there was one."""
        return self.session.stop(reason)

    def current_job(self):
        """The running job, else the last one (or None)."""
        return self.session.job or self.last_job

    def progress(self, job=None) -> dict:
        """A job's latest progress as plain data: ions done of the total
        for a flight, entries of the total for a cache purge; note, the
        step's words, when the job gives them (a cache purge: entries
        removed and bytes freed so far); the elapsed time for every job.
        A fly.run flight also
        gives fates ({fate name: ions} of the ions done, in the engine's
        fate words) and live: the run it is stored under, the ions a
        front end can read with view.paths live (done), whether it keeps
        trajectories, and, when it keeps none, why nothing is drawn."""
        job = job if job is not None else self.current_job()
        out: dict = {}
        if job is None:
            return out
        p = job.latest
        if p is not None and hasattr(p, "done") and hasattr(p, "total"):
            out.update(done=int(p.done), total=int(p.total))
        note = getattr(p, "note", None)
        if isinstance(note, str):
            # the step's words (jobs.Progress), shown as given
            out["note"] = note
        live = getattr(job, "live", None)
        if live is not None:
            n_done, out["fates"] = live.tally()
            out["live"] = dict(
                run=live.name, done=n_done, total=live.total,
                keep_traj=live.keep_traj,
                note=(None if live.keep_traj else
                      f"run {live.name!r} keeps no trajectories (flown with "
                      f"keep_traj false): fates and summaries only, so there "
                      f"are no paths to draw, live or stored"))
        if self.job_started is not None and job is self.last_job:
            out["elapsed_s"] = round(time.monotonic() - self.job_started, 1)
        return out
