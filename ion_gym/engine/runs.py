"""The session's built field and flown ensemble.

A build is one build_run call: the solved (or cached) bases, the drive
weighting, the fly function and the births. It is made on the session's
LIVE deck, because the fly function build_run returns reads the live
deck when it flies (the planes a station edit changes are re-read on
every call). That is what lets a station edit reuse a build, and it is
why the build cannot be made on a copy.

Births depend on the run seed, so the seed is fixed when the build is
made and returned, so the command that asked for the build records it
and a replayed script reproduces the same births:
  * a seeded deck builds with its own seed; asking for another refuses
    (the fly function reads the deck's seed for every ion, so births of a
    different seed would not match the ions flown);
  * a random-mode deck (source.seed null) draws a fresh seed per build
    and build_run records it on the live deck (source._drawn_seed), where
    run provenance reads it;
  * a random-mode deck given a seed (a replay) builds with that seed
    (build_run's seed=, which records it as drawn) and never leaves
    random mode: the live deck's source.seed is not set, even while the
    build runs, and the build ends in the state a live draw leaves.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused


@dataclass
class Run:
    """One stored flight: its ions in ion order, how it ended (seed, total,
    flown, stopped, stop_reason, elapsed_s), the record needed to fly it
    again (io.run_provenance), and the recorded column names."""
    name: str
    results: list
    flight: dict
    provenance: object = None
    cols: tuple | None = None

    # the ensemble-progress names a stored run has always answered to
    @property
    def done(self) -> int:
        return int(self.flight["flown"])

    @property
    def total(self) -> int:
        return int(self.flight["total"])

    @property
    def stopped_early(self) -> bool:
        return bool(self.flight["stopped"])

    @property
    def stop_reason(self) -> str:
        return self.flight["stop_reason"] or ""

    @property
    def elapsed_s(self) -> float:
        return float(self.flight["elapsed_s"])


class LiveFlight:
    """A running fly.run's finished ions, for a front end to draw before
    the run is stored (view.paths live).

    The flight's progress hook hands each report's results to take(), on
    the flight's own thread while the ensemble driver is suspended between
    batches, so the driver's results list does not change while it is
    read. take() appends only ions it has not seen, as new result objects
    carrying the deck's own ion numbers, under a lock; a reader takes a
    snapshot under the same lock. Each result's trajectory is the driver's
    own copy, made before the ion was banked and never written again, so
    a snapshot never holds a half-written array.

    name: the run name the flight is stored under; order: the deck's ion
    numbers in the flight's order (the driver numbers ions by their place
    in it); keep_traj: whether trajectories are kept; cols: the recorded
    column names; provenance: the flight's run provenance; masses: every
    mass the flight flies, ascending (so a batch's mass colors are the
    stored run's)."""

    def __init__(self, *, name, order, keep_traj, cols, provenance, masses):
        import threading
        self.name = name
        self.order = list(order)
        self.total = len(self.order)
        self.keep_traj = bool(keep_traj)
        self.cols = tuple(cols)
        self.provenance = provenance
        self.masses = list(masses)
        self._lock = threading.Lock()
        self._seen: set = set()
        self._done: list = []         # (place in the flight, IonResult)
        self._fates: dict = {}        # fate code -> ions

    def take(self, results) -> int:
        """Add the ions of `results` (the driver's IonResults, numbered by
        their place in the flight) not taken before; the count added."""
        from ion_gym.physics.ensemble_driver import IonResult
        from ion_gym.physics.ion_envelope import summary_fate
        new = [r for r in results if r.index not in self._seen]
        rows = [(r.index, IonResult(index=self.order[r.index], traj=r.traj,
                                    summary=r.summary, full=r.full))
                for r in new]
        with self._lock:
            for place, res in rows:
                self._seen.add(place)
                self._done.append((place, res))
                k = summary_fate(res.summary)
                self._fates[k] = self._fates.get(k, 0) + 1
        return len(rows)

    def snapshot(self, since: int = 0) -> tuple:
        """(the finished ions from the since-th on, in the order they
        finished, as (place, IonResult); how many have finished; {fate
        name: ions} over all of them), read together under the lock."""
        from ion_gym.physics.ion_envelope import fate_name
        with self._lock:
            rows, n, counts = (list(self._done[since:]), len(self._done),
                               dict(self._fates))
        return rows, n, {fate_name(k): counts[k] for k in sorted(counts)}

    def tally(self) -> tuple:
        """(how many ions have finished, {fate name: ions} over them in
        fate code order, in the engine's fate words), read together under
        the lock."""
        _rows, n, fates = self.snapshot(since=self.total)
        return n, fates


def run_name(session, base: str) -> str:
    """A new run's name: the base and the time, made unique in the
    session's store."""
    import time
    name = f"{base} [{time.strftime('%H:%M:%S')}]"
    k, out = 2, name
    while out in session.runs:
        out, k = f"{name} #{k}", k + 1
    return out


def store_run(session, run: Run) -> None:
    """Keep a run under its name and make it the active one."""
    session.runs[run.name] = run
    session.active = run.name


def active_for_deck(session) -> None:
    """After the deck is replaced (a load, or an undo or redo across one):
    the run on display is one flown in the deck's geometry. The active run
    stays when it flew in it; else the newest stored run that did becomes
    active; else none is. Every run stays stored (run.select shows any of
    them, with the views saying why one from another geometry is not
    drawn). A run whose geometry is not known, and every run when the
    deck's field key cannot be computed, count as another geometry."""
    from ion_gym.engine.commands.view import flown_geometry
    from ion_gym.physics.sim_build import solved_field_key
    if session.spec is None:
        return
    try:
        key = solved_field_key(session.spec)
    except (ValueError, OSError):
        # the views refuse such a deck by name; no run is on display
        session.active = None
        return

    def flew_here(name):
        _flown, run_key, why = flown_geometry(session.runs[name])
        return why is None and run_key == key

    if session.active is not None and flew_here(session.active):
        return
    session.active = next((n for n in reversed(list(session.runs))
                           if flew_here(n)), None)


def no_active_why(session) -> str:
    """Why no run is on display: none is stored, or none of the stored
    runs flew in the loaded deck's geometry (active_for_deck)."""
    if not session.runs:
        return "no run is stored"
    return ("no run is on display (none of the stored runs flew in the "
            "loaded deck's geometry)")


def get_run(session, name, command_name) -> Run:
    """The named run, or the active one when name is empty; refuses by
    name."""
    key = name if name is not None else session.active
    if key is None and session.runs:
        raise CommandRefused(command_name, f"{no_active_why(session)}; name "
                                           f"one of {list(session.runs)}")
    if key is None:
        raise CommandRefused(command_name, no_active_why(session))
    if key not in session.runs:
        raise CommandRefused(command_name, f"no run {key!r}; stored: "
                                           f"{list(session.runs)}")
    return session.runs[key]


@dataclass
class Build:
    model: object
    fly: object
    cols: object
    births: object
    seed: int
    signature: str                # build_signature of the deck it was made at
    field_key: str                # solved_field_key of that deck (its labels)
    # the pipeline's Weights signature of that deck (pipeline.signatures):
    # the drive the field was weighted with; a drive edit moves it
    weights_signature: str = ""
    # the record RAM budget (GB, None: from the machine) the build checked
    # the deck's trajectory record against (build_run's record guard)
    record_budget_gb: float | None = None


def build_signature(spec) -> str:
    """Everything a build depends on: the whole deck except its stations,
    which the fly function reads from the live deck at flight time (a
    station edit re-flies; it never re-composes the field, which on a
    large deck takes minutes), and the contents of the births file it
    reads (pipeline.births_digest), which its JSON names but does not
    hold. Raises OSError when that file cannot be read."""
    from ion_gym.engine.pipeline import births_digest
    d = spec.to_dict()
    d.pop("stations", None)
    births = births_digest(spec)
    if births is not None:
        d["_births_sha256"] = births
    return hashlib.sha256(json.dumps(d, sort_keys=True,
                                     default=str).encode()).hexdigest()


def build_matches(b, spec) -> bool:
    """True when build `b` was made for `spec` as it is now: the same deck
    and births (build_signature) and the same solved field
    (sim_build.solved_field_key, which hashes the STL meshes the deck
    reads: the same JSON loaded beside other meshes is another field).
    False when a file either reads cannot be read: the build that follows
    reads it and refuses by name."""
    from ion_gym.physics.sim_build import solved_field_key
    if b is None:
        return False
    try:
        return (b.signature == build_signature(spec)
                and b.field_key == solved_field_key(spec))
    except OSError:
        # not provably current, so not reused; the build reads the same
        # file and raises its own error naming it
        return False


def build_is_current(session, seed=None, *, new_run=False) -> bool:
    """True when the session's build already answers this request: it was
    made for the deck as it is now (build_matches: its JSON, births file
    and solved field), with the asked-for seed, under the record RAM
    budget now in force, and (for a new flight on a random-mode deck with
    no seed given) no fresh draw is wanted. The one reuse rule
    ensure_build and every front end share."""
    b = getattr(session, "build", None)
    if b is None or session.spec is None:
        return False
    if new_run and seed is None and session.spec.source.seed is None:
        return False                      # random mode: a new draw per flight
    if seed is not None and int(seed) != b.seed:
        return False
    if b.record_budget_gb != session.build_options.get("record_budget_gb"):
        # the record guard runs in the build: a budget changed since
        # (session.set_options) is checked by building again (the field
        # comes from the solver's caches), so a lowered budget refuses
        return False
    return build_matches(b, session.spec)


def session_record_lever() -> str:
    """How a session takes a trajectory record past its budget on
    purpose, for build_run's refusal (sim_build.RecordTooLarge): the
    session's record budget (session.set_options, by the label the
    registry gives it) or the servers' start option."""
    import dataclasses

    from ion_gym.engine.commands.session_cmds import SetOptions
    label = next(f.metadata["label"] for f in dataclasses.fields(SetOptions)
                 if f.name == "record_budget_gb")
    return (f"To take this record deliberately, raise the session's {label}: "
            f"session.set_options record_budget_gb=<GB>, or start the "
            f"server with --record-budget-gb <GB>.")


def ensure_build(session, name, seed=None, *, force=False,
                 new_run=False) -> Build:
    """The session's build for its current deck and `seed`, made (through
    the solver's caches) when there is none, the deck has changed since,
    a different seed is asked for, or `force` is set. Marks raster, solve
    and weights done when it builds.

    new_run: a new flight is being asked for. On a random-mode deck
    (source.seed null) with no seed given, that means fresh births with a
    fresh seed, so the last build is not reused (the bases cache makes it
    a recompose, not a solve); otherwise every flight would replay the
    same ions."""
    spec = session.spec
    if spec is None:
        raise CommandRefused(name, "no deck is loaded")
    if (seed is not None and spec.source.seed is not None
            and int(seed) != int(spec.source.seed)):
        raise CommandRefused(
            name, f"the deck states seed {spec.source.seed}; a build with "
                  f"seed {seed} would not match the ions it flies. Change "
                  f"the deck's seed, or set it to null (random mode) to fly "
                  f"a chosen seed")
    if not force and build_is_current(session, seed, new_run=new_run):
        return session.build
    from ion_gym.io.telemetry import output_source
    from ion_gym.physics import multigrid3d
    from ion_gym.physics.ion_envelope import resolve_run_seed
    from ion_gym.physics.raster2d import cancel_scope
    from ion_gym.physics.sim_build import RecordTooLarge, build_run
    for st in (Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS):
        session.pipeline.mark_running(st)
    opts = session.build_options
    # stoppable when run as a job: stopping sets the solver's own stop
    # event, which the rasterizer and the multigrid both check, and the
    # build raises the core's interrupt. That event is process-wide, so
    # the hook is armed for THIS BUILD only: once the build ends (done,
    # failed or stopped) the hook is disarmed and the event cleared, under
    # one lock, so a stop that arrives later (a flight stopped after its
    # build) cannot leave the event set for the next solve in the process,
    # which would then stop before it starts. The flight itself stops on
    # the job's own flag.
    import threading
    hook_lock, hook_live = threading.Lock(), [True]

    def _stop_solver(_reason):
        with hook_lock:
            if hook_live[0]:
                multigrid3d.request_stop()

    multigrid3d.clear_stop()
    if session.job is not None:
        session.job.add_stop_hook(_stop_solver)
    try:
        # what the build prints is tagged "build" (the build log a front
        # end can filter on). A replayed seed on a random-mode deck goes
        # to build_run, which records it as the build's draw
        # (source._drawn_seed): the live deck's source.seed is never set,
        # so it stays null while the build runs, for any reader of the
        # session state.
        with cancel_scope(multigrid3d.stop_event()), output_source("build"):
            try:
                model, fly, cols, births = build_run(
                    spec, verbose=bool(opts.get("verbose")),
                    record_budget_gb=opts.get("record_budget_gb"),
                    seed=(None if seed is None else int(seed)))
            except RecordTooLarge as e:
                # the same refusal, with the session's lever in place of
                # build_run's (a session sets its budget as a setting)
                raise RecordTooLarge(e.reason, session_record_lever()) \
                    from None
    except BaseException as e:
        # the failure is shown on the stage and goes on to the caller
        session.pipeline.mark_failed(Stage.RASTER,
                                     f"{type(e).__name__}: {e}")
        raise
    finally:
        with hook_lock:
            hook_live[0] = False
            multigrid3d.clear_stop()
    from ion_gym.engine.pipeline import signatures
    sig = signatures(spec)
    session.build = Build(model=model, fly=fly, cols=cols, births=births,
                          seed=int(resolve_run_seed(spec)),
                          signature=build_signature(spec),
                          field_key=sig[Stage.SOLVE],
                          weights_signature=sig[Stage.WEIGHTS],
                          record_budget_gb=opts.get("record_budget_gb"))
    session.results = None
    session.pipeline.mark_done([Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS],
                               spec)
    return session.build
