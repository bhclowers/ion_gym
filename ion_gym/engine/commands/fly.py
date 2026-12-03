"""fly.*: fly the loaded deck's ions."""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.engine.runs import LiveFlight
from ion_gym.engine.runs import Run as StoredRun
from ion_gym.engine.runs import ensure_build, run_name, store_run

# progress is reported every this-many ions when the caller names none:
# about twenty reports per flight, never more often than every 5 ions
_PROGRESS_REPORTS = 20
_PROGRESS_MIN_IONS = 5


def range_text(r):
    """An inclusive [first, last] range as a person types it: '0-99', or
    '7' for one ion."""
    a, b = r
    return f"{a}" if a == b else f"{a}-{b}"


def _ions_refused(name, text):
    """A refusal of the ions argument, named so a front end shows it under
    that field."""
    return CommandRefused(name, f"ions: {text}", arg="ions")


def check_ion_ranges(ranges, name="fly.run"):
    """Refuse inclusive [first, last] ranges that are not pairs of whole
    numbers, name a negative ion, run backward, are out of ascending order
    or overlap, or name no ion. Needs no deck: the count is
    check_ion_count's."""
    prev = None
    for r in ranges:
        if (not isinstance(r, (list, tuple)) or len(r) != 2
                or not all(isinstance(v, int) and not isinstance(v, bool)
                           for v in r)):
            raise _ions_refused(name, f"each range is [first, last] of "
                                      f"integers, got {r!r}")
        a, b = r
        if a < 0 or b < 0:
            raise _ions_refused(name, f"{a}-{b} names a negative ion; ions "
                                      f"are numbered from 0.")
        if b < a:
            raise _ions_refused(name, f"{a}-{b} runs backward; write the "
                                      f"first ion first, {b}-{a}.")
        if prev is not None and a <= prev[1]:
            if b < prev[0]:
                raise _ions_refused(name, f"{range_text(r)} comes before "
                                          f"{range_text(prev)}, the range "
                                          f"before it; list the ranges in "
                                          f"ascending order.")
            raise _ions_refused(name, f"{range_text(r)} overlaps "
                                      f"{range_text(prev)}, the range before "
                                      f"it; ranges go in ascending order and "
                                      f"do not overlap.")
        prev = r
    if prev is None:
        raise _ions_refused(name, "names no ion")


def check_ion_count(ranges, n, name="fly.run"):
    """Refuse a range past the last of the deck's n ions (numbered 0 to
    n - 1)."""
    for r in ranges:
        if r[1] >= n:
            raise _ions_refused(name, f"{range_text(r)} goes past the last "
                                      f"ion, {n - 1:,}; this deck births "
                                      f"{n:,} ions (0 to {n - 1:,}).")


def ion_indices(ranges, n, name="fly.run"):
    """The ion indices named by inclusive [first, last] ranges, checked
    (check_ion_ranges, check_ion_count against n)."""
    check_ion_ranges(ranges, name)
    check_ion_count(ranges, n, name)
    out = []
    for a, b in ranges:
        out.extend(range(a, b + 1))
    return out


def index_ranges(indices):
    """Sorted indices as inclusive [start, end] ranges: 0..1369 is one."""
    out = []
    for i in sorted(indices):
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


@command("fly.run", job=True)
@dataclass
class Run:
    """Fly the loaded deck's ions. Builds the field first when the deck
    has changed since the last build (through the solver's caches). The
    seed used is recorded here, so a replayed script flies the same ions.
    ions: inclusive [first, last] index ranges to fly (empty: every ion),
    checked against the deck's ion count before anything is built; a
    stopped flight records the ranges that actually flew, so its replay
    flies exactly those. The flight is stored as a run under `name`
    (recorded, so a replay names it the same) and becomes the active run;
    a failed flight stores the ions that flew as '<name> (failed)'.
    workers: thread count (0: the package default).
    keep_traj: keep each ion's trajectory (False: fates and summaries
    only). check_every: ions between progress reports (0: about twenty
    per flight). replace_runs: drop the stored runs first (named in
    runs_cleared). Returns the flight (seed, ions flown of the total, how
    it ended, elapsed seconds) with the count of each fate code and its
    name (fate_counts, fate_names). Run as a job, it reports progress with the partial
    results and can be stopped; a stopped flight keeps the ions that
    flew."""
    seed: int | None = field(default=None,
                             metadata={"label": "Seed",
                                       "doc": "Run seed; empty: the "
                                              "build's (the deck's own, or "
                                              "a fresh one in random "
                                              "mode)."})
    ions: list | None = field(default=None, metadata={
        "label": "Ions to fly",
        # typed as ranges, "0-99, 200-299"; the deck's count is shown with
        # the field (deck.values source.set, derived total_ions)
        "list": "ranges", "empty": "every ion",
        "note_from": {"command": "source.set", "derived": "total_ions"},
        "doc": "Ions to fly, as ranges first-last (0-99) or single ions "
               "(7), separated by commas, ascending and not overlapping; "
               "empty: every ion. Sent as inclusive [first, last] pairs, "
               "[[0, 99], [7, 7]]."})
    name: str | None = field(default=None,
                             metadata={"label": "Run name",
                                       "doc": "Name of the stored run; "
                                              "empty: the deck's name and "
                                              "the time."})
    workers: int = field(default=0, metadata={
        "label": "Workers", "minimum": 0,
        "doc": "Flight threads; 0: the package default. At most this "
               "machine's logical cores. Results are identical for a seed "
               "at any count."})
    keep_traj: bool = field(default=True, metadata={
        "label": "Keep trajectories",
        "doc": "Keep each ion's trajectory; false keeps fates and "
               "summaries only (low memory)."})
    check_every: int = field(default=0, metadata={
        "label": "Report every", "minimum": 0,
        "doc": "Ions between progress reports; 0: about twenty reports "
               "per flight."})
    replace_runs: bool = field(default=False, metadata={
        "label": "Clear stored runs",
        "doc": "Drop every stored run before this flight, once its field "
               "is built, so this flight's is the only one kept (the "
               "result counts them in runs_cleared). Off: the earlier runs "
               "stay beside it."})

    def __post_init__(self):
        # checked when the arguments are built (Registry.build_args), so a
        # job submit refuses before it is accepted; the floor of 0 is the
        # registry's (metadata "minimum")
        from ion_gym.physics.ensemble_driver import max_workers
        if self.ions is not None:
            # the ranges' own shape and order need no deck
            check_ion_ranges(self.ions)
        most = max_workers()
        if self.workers > most:
            raise CommandRefused(
                "fly.run", f"argument 'workers' (Workers) must be at most "
                           f"{most}, this machine's logical cores (0: the "
                           f"package default), got {self.workers}; more "
                           f"threads than cores fly no faster",
                arg="workers")

    def before_job(self, session):
        """The refusals that read only the deck, run by the dispatcher
        before the job is accepted (nothing is built, solved or flown), so
        they answer the submission; run() runs them again on the worker. A
        source that is not set (fly_refusal), and ion ranges past the
        deck's ion count."""
        from ion_gym.engine.capabilities import fly_refusal
        if session.spec is None:
            # no deck: nothing to read here; the build refuses it by name
            return
        why = fly_refusal(session.spec)
        if why is not None:
            raise CommandRefused("fly.run", why)
        if self.ions is not None:
            # total_ions is the count the build births (generate_births'
            # own rule), checked again against the births after the build
            check_ion_count(self.ions, session.spec.source.total_ions()[0])

    def run(self, session):
        from ion_gym.io.run_provenance import run_provenance
        from ion_gym.physics.ensemble_driver import (IonResult, StopToken,
                                                     default_workers, run)
        # before the build: nothing is solved for a flight that cannot
        # start, and a range past the last ion is not refused only after a
        # stale field is solved
        self.before_job(session)
        b = ensure_build(session, "fly.run", self.seed, new_run=True)
        self.seed = b.seed
        cleared = []
        if self.replace_runs:
            # after the build, so a deck that cannot build keeps its runs
            cleared = list(session.runs)
            session.runs.clear()
            session.active = None
        # captured right after the build: the deck as flown, the seed the
        # build drew, the code versions
        prov = run_provenance(session.spec)
        if self.name is None:
            self.name = run_name(session, session.spec.name)
        n = int(b.births.shape[0])
        idx = (list(range(n)) if self.ions is None
               else ion_indices(self.ions, n))
        job = session.job
        token = StopToken()
        if job is not None:
            job.add_stop_hook(lambda reason: token.stop(reason))
        last = {"prog": None}
        live = None
        if job is not None:
            # the finished ions a front end draws while the flight runs
            from ion_gym.physics.sim_build import mz_of
            live = LiveFlight(name=self.name, order=idx,
                              keep_traj=self.keep_traj, cols=b.cols,
                              provenance=prov,
                              masses=sorted({float(mz_of(session.spec, i))
                                             for i in idx}))
            job.live = live

        def on_progress(prog):
            last["prog"] = prog
            if live is not None:
                # taken before the progress is published, so the count a
                # front end reads never runs ahead of the snapshot
                live.take(prog.results)
            if job is not None:
                job.latest = prog

        def fly_one(j):
            return b.fly(idx[j])

        fly_before = session.pipeline.state[Stage.FLY]
        session.pipeline.mark_running(Stage.FLY)
        try:
            prog = run(len(idx), fly_one, keep_traj=self.keep_traj,
                       n_workers=self.workers or default_workers(),
                       check_every=(self.check_every or max(
                           _PROGRESS_MIN_IONS, len(idx) // _PROGRESS_REPORTS)),
                       stop_token=token, on_progress=on_progress)
        except BaseException as e:
            # shown on the stage; the ions that flew are kept as a run (a
            # failed flight is inspectable); the exception goes on
            session.pipeline.mark_failed(Stage.FLY,
                                         f"{type(e).__name__}: {e}")
            p = last["prog"]
            if p is not None and p.results:
                part = sorted((IonResult(index=idx[r.index], traj=r.traj,
                                         summary=r.summary, full=r.full)
                               for r in p.results), key=lambda r: r.index)
                store_run(session, StoredRun(
                    name=f"{self.name} (failed)", results=part,
                    flight=dict(seed=b.seed, total=len(idx),
                                flown=len(part), stopped=False,
                                stop_reason=f"{type(e).__name__}: {e}",
                                elapsed_s=p.elapsed_s),
                    provenance=prov, cols=tuple(b.cols)))
            raise
        if not prog.stopped_early and len(prog.results) != len(idx):
            session.pipeline.mark_failed(
                Stage.FLY, f"{len(prog.results)} of {len(idx)} ions returned")
            raise RuntimeError(f"fly.run: {len(prog.results)} of {len(idx)} "
                               f"ions returned and the flight was not "
                               f"stopped")
        # back to the deck's own ion numbers, in order
        res = sorted((IonResult(index=idx[r.index], traj=r.traj,
                                summary=r.summary, full=r.full)
                      for r in prog.results), key=lambda r: r.index)
        if prog.stopped_early and not res:
            # stopped before any ion finished: there is no run to store and
            # nothing for a replay to fly (ions=[] names no ion, which a
            # replay refuses; no ranges would fly every ion). Ended as a
            # stop with nothing kept, so the command is not recorded and
            # the Fly stage is as it was before.
            from ion_gym.engine.jobs import JobStopped
            session.pipeline.state[Stage.FLY] = fly_before
            raise JobStopped(f"fly.run stopped before any ion finished "
                             f"({prog.stop_reason}); no run was stored")
        if prog.stopped_early:
            # record what actually flew, so the replay flies exactly that
            self.ions = index_ranges(r.index for r in res)
        session.results = res
        session.flight = dict(seed=b.seed, total=len(idx), flown=len(res),
                              stopped=bool(prog.stopped_early),
                              stop_reason=prog.stop_reason,
                              elapsed_s=prog.elapsed_s)
        store_run(session, StoredRun(name=self.name, results=res,
                                     flight=dict(session.flight),
                                     provenance=prov, cols=tuple(b.cols)))
        session.pipeline.mark_done([Stage.FLY], session.spec)
        from ion_gym.physics.ion_envelope import fate_name, summary_fate
        fates: dict = {}
        for r in session.results:
            k = summary_fate(r.summary)
            fates[k] = fates.get(k, 0) + 1
        return dict(session.flight, n_ions=n, ions=self.ions,
                    name=self.name, runs_cleared=cleared, fate_counts=fates,
                    fate_names={k: fate_name(k) for k in sorted(fates)})
