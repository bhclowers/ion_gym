"""A session: one open instrument, the commands run on it, and their state.

The session owns the deck (a SimSpec), the pipeline state, the command
history and the undo stack. Every change goes through execute(), so the
history is a complete, replayable record of what was done.

Undo is by spec snapshot: before a deck-editing command runs, the deck is
saved as JSON; undo restores it and the pipeline state is re-derived from
the restored deck's signatures. No command needs its own inverse.
"""
from __future__ import annotations

import dataclasses
import threading
from collections import deque
from typing import NamedTuple

from ion_gym.engine.pipeline import (PipelineState, first_changed, has_unknown,
                                     stage_signatures)
from ion_gym.engine.registry import (REGISTRY, CommandRefused, Registry,
                                     is_dry_run)

# how many deck edits undo can step back through
UNDO_DEPTH_DEFAULT = 100


class _BaseKept:
    """A snapshot's base slot when the step it undoes left deck.changes'
    base as it was (an edit): undoing it keeps the base in force now,
    which a save since may have moved."""

    def __repr__(self) -> str:
        return "BASE_KEPT"


BASE_KEPT = _BaseKept()


class Snapshot(NamedTuple):
    """What undo, redo and a failed command restore: the deck's JSON, the
    file it was loaded from (spec._loaded_from, which its relative
    resources resolve against and JSON does not carry; None for a deck
    given as text), the open assembly (engine.assembly.snapshot; None
    when none is open), and deck.changes' base (session.deck_base) as it
    was, or BASE_KEPT when the step left the base alone."""
    deck: str
    loaded_from: object
    assembly: object
    base: object


def _recorded_args(obj) -> dict:
    """A command's arguments as the history records them: every argument
    except one left at an empty default (None or False), which replays to
    the same value when omitted. A section edit then reads as what
    changed, e.g. source.set {ke_lo: 50.0}, not fifteen fields."""
    out = {}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if (v is None or v is False) and f.default is v:
            continue
        out[f.name] = (dataclasses.asdict(obj)[f.name]
                       if dataclasses.is_dataclass(v) else v)
    return out


class Session:
    """One open instrument.

    spec      the deck (SimSpec), or None before deck.load
    pipeline  PipelineState: each stage fresh, pending, stale, running or
              failed
    history   [{"cmd": name, "args": {...}}, ...] in execution order: a
              script that replays this session (an entry may also carry
              a front end's `note`, note_history)
    """

    def __init__(self, spec=None, *, registry: Registry | None = None,
                 undo_depth: int = UNDO_DEPTH_DEFAULT,
                 front_end: str | None = None):
        if int(undo_depth) < 1:
            raise ValueError(f"undo_depth must be at least 1, got "
                             f"{undo_depth!r}")
        if front_end is not None and (not isinstance(front_end, str)
                                      or not front_end.strip()):
            raise ValueError(f"front_end names the front end and the "
                             f"protocol it speaks, as text; got "
                             f"{front_end!r}")
        self.spec = spec
        self.registry = registry or REGISTRY
        # the front end this session serves and the protocol it speaks
        # ("web protocol 1"), as the front end names it (the engine does
        # not import its front ends); None: the engine is used directly.
        # The diagnostics report states it.
        self.front_end = front_end
        self.build = None          # engine.runs.Build: the built field
        self.results = None        # [IonResult] of the last flight
        self.flight = None         # how the last flight ended (stopped?)
        self.runs: dict = {}       # name -> engine.runs.Run, in order
        self.active = None         # the run on display
        self.job = None            # engine.jobs.Job running, or None
        # machine settings for builds, not deck content (so not recorded in
        # scripts; session.set_options sets them): verbose solver output and
        # the record RAM budget in GB (None: derived from the machine)
        self.build_options = dict(verbose=False, record_budget_gb=None)
        # where commands write figure files (view.capture); None: the
        # outputs folder's figures/ (the MCP server names its own folder)
        self.figure_dir = None
        # view.field's last whole-field values ({key, build (a weak
        # reference), payload}), so moving a cut does not recompute the
        # field; tied to the build
        self.field_layer_cache = None
        # the folders a front end lets its client read and write
        # (engine.confine.Confinement), set by a server that confines
        # paths; None: the defaults (Confinement.default). files.list lists
        # these folders. When set, a deck entering the session may name
        # files (meshes, a births file) only there (deckfile.confine_deck);
        # None (the library, notebooks, the CLI) takes decks as they are.
        self.allowed = None
        # the folder a front end's upload door installs meshes in (the web
        # server's uploads folder): staged meshes and the meshes of decks
        # made from them live there, and deck.save treats a deck reading
        # it as one whose meshes are in the mesh cache. None: the uploads
        # folder's 'decks' (deckfile.uploads_folder)
        self.uploads = None
        # the folder a front end sends files to the browser from (the web
        # server's download folder): a save sent to this computer writes its
        # temporary file there (deckfile.SentFile). None: the engine's
        # download folder (io.paths.downloads_dir)
        self.sends = None
        # the deck the front end started with, as {text, name, loaded_from}
        # (mark_launch); None when it started with none.
        # session.revert_launch goes back to it.
        self.launch = None
        # the deck as last loaded or saved to a file, as {text, path, how}
        # ('loaded' or 'saved'); deck.changes lists what changed since
        self.deck_base = None
        # the open assembly (engine.assembly.Assembly), or None: its stage
        # being edited is the live deck
        self.assembly = None
        # how many times a command has replaced the deck with another
        # (registry new_deck: a load, not an edit and not an undo); it is
        # in the state, so every front end of the session sees a new deck,
        # whichever client loaded it, and can drop what it computed from
        # the deck replaced
        self.deck_serial = 0
        self.history: list[dict] = []
        # the log tail, recent failures and memory log a diagnostics
        # report reads (engine.diagnostics); close() stops the memory log
        from ion_gym.engine.diagnostics import Diagnostics
        self.diag = Diagnostics(self)
        self._undo: deque = deque(maxlen=int(undo_depth))
        self._redo: list = []
        self.pipeline = PipelineState()
        self.pipeline.refresh(spec)

    # ------------------------------------------------------------ running
    def execute(self, name: str, args: dict | None = None):
        """Run one registered command and return its result.

        A deck-editing command's undo snapshot is kept only when it
        succeeds. A command that changes an EARLIER pipeline stage than
        it declares is a defect in that command: the deck is restored and
        the call raises, naming both stages. A deck edit's dry run
        (registry dry_run) changes nothing, so it runs as call runs it:
        not recorded, no undo step."""
        spec_ = self.registry.get(name)
        if is_dry_run(spec_, args):
            return self.call(name, args)
        if spec_.edits_deck:
            self._refuse_under_job(name)
        obj = self.registry.build_args(name, args)
        snapshot = (self._snapshot()
                    if spec_.edits_deck and self.spec is not None else None)
        # the assembly open before the command: a command that replaces
        # the deck without opening an assembly of its own closes it
        assembly_before = self.assembly
        # a signature that cannot be computed (an STL file gone) is
        # unknown, not an error: the command runs, and the stages show
        # stale with the reason (pipeline.stage_signatures)
        before = stage_signatures(self.spec) if self.spec is not None else None
        try:
            result = obj.run(self)
            # inside the restore path: a deck whose signatures cannot be
            # computed after the command (a defect) is put back too
            after = (stage_signatures(self.spec)
                     if before is not None and self.spec is not None
                     else None)
        except BaseException as e:
            # a refusal or a defect: either way the deck goes back to how
            # it was, the stages are re-derived (none is left 'running'),
            # and the exception goes on unchanged; a failure is also kept
            # for the diagnostics report
            self._restore(snapshot)
            self.pipeline.refresh(self.spec)
            self._note_if_failure(name, e)
            raise
        # The command's declared stage is checked against what moved; an
        # unknown signature (before or after) cannot be compared, so that
        # check needs both known. Nothing passes as fresh meanwhile: the
        # stages stay stale with the unknown signature's reason.
        if after is not None and not has_unknown(before, after):
            changed = first_changed(before, after)
            if (changed is not None and spec_.invalidates is not None
                    and changed < spec_.invalidates):
                self._restore(snapshot)
                raise RuntimeError(
                    f"{name} declares it invalidates "
                    f"{spec_.invalidates.name.lower()} but changed "
                    f"{changed.name.lower()}; the deck was restored. Fix the "
                    f"command's declaration or what it edits.")
        if spec_.edits_deck:
            if snapshot is not None:
                # undoing this step puts the base back only when the step
                # moved it (a load); an edit's undo keeps the base in force
                self._undo.append(
                    snapshot if self.deck_base is not snapshot.base
                    else snapshot._replace(base=BASE_KEPT))
            self._redo.clear()
        if spec_.new_deck:
            if self.assembly is not None and self.assembly is assembly_before:
                # a single deck replaced the open assembly's live stage
                # (deck.load, deck.load_json, field.open, deck.from_meshes,
                # session.revert_launch): the assembly is closed, so a later
                # assembly.save cannot write this deck over that stage.
                # assembly.load opens a new assembly and keeps it. Undo
                # reopens the assembly (the snapshot holds it).
                self.assembly = None
            self.deck_serial += 1
            # nothing has run for the new deck yet: its stages are pending,
            # not stale, until they run (pipeline.PipelineState.new_deck)
            self.pipeline.new_deck()
            from ion_gym.engine.runs import active_for_deck
            active_for_deck(self)
        self.history.append(dict(cmd=name, args=_recorded_args(obj)))
        self.pipeline.refresh(self.spec)
        return result

    def _refuse_under_job(self, name: str) -> None:
        """Refuse, in `name`'s words, a change to the deck while a job runs
        on another thread (a deck edit, an undo or a redo): the job works
        on the deck as it was when it started. The job's own thread may
        change it (a command the job runs)."""
        job = self.job
        if (job is not None and threading.current_thread()
                is not getattr(job, "_thread", None)):
            raise CommandRefused(
                name, f"{job.name} is running; the deck cannot change "
                      f"under it (stop it or wait)")

    def note_history(self, name: str, note: str) -> None:
        """Add a front end's word on what became of a recorded command's
        result (a save's file sent to this computer) to that command's
        latest history entry, as its `note`. A replay reads only cmd and
        args. Raises when the history holds no entry of `name`: a front end
        noting a command that was not recorded is a defect in it."""
        for entry in reversed(self.history):
            if entry["cmd"] == name:
                entry["note"] = str(note)
                return
        raise RuntimeError(f"note_history: no {name} in the history to note "
                           f"{note!r} on")

    def call(self, name: str, args: dict | None = None):
        """Run a registered command as a QUERY: same checks and the same
        code as execute, but not recorded in the history. For reads that
        change nothing in the session (an export to bytes, an analysis
        figure) and for a session setting (session.set_options), which a
        script does not need to rebuild the session. A
        command that edits the deck refuses here; it goes through
        execute. Its dry run (registry dry_run) runs here: a dry run that
        changed the deck is a defect in the command, so the deck is put
        back and the call raises."""
        spec_ = self.registry.get(name)
        dry = is_dry_run(spec_, args)
        if spec_.edits_deck and not dry:
            raise CommandRefused(name, "edits the deck; run it with "
                                       "execute so it is recorded")
        obj = self.registry.build_args(name, args)
        before = (self._snapshot()
                  if dry and self.spec is not None else None)
        try:
            result = obj.run(self)
        except BaseException as e:
            # kept for the diagnostics report when it is a failure; the
            # exception goes on unchanged
            self._note_if_failure(name, e)
            raise
        if before is not None and (self.spec is None
                                   or self.spec.to_json() != before.deck):
            self._restore(before)
            self.pipeline.refresh(self.spec)
            raise RuntimeError(f"{name} changed the deck on a dry run, which "
                               f"changes nothing; the deck was restored. Fix "
                               f"the command's dry run.")
        return result

    def _note_if_failure(self, name: str, exc: BaseException) -> None:
        """Keep a command's failure (not a refusal or a stop) for the
        diagnostics report."""
        from ion_gym.engine.diagnostics import is_failure
        if is_failure(exc):
            self.diag.note_failure(name, exc)

    def options(self) -> dict:
        """The session settings (session.set_options): build_log,
        memory_log, memory_log_every_s, record_budget_gb and the record
        ceiling in force (engine.diagnostics.options)."""
        from ion_gym.engine.diagnostics import options
        return options(self)

    def close(self) -> None:
        """End what the session runs on its own threads (the memory log),
        waiting for each to stop. A front end calls it when it shuts
        down."""
        self.diag.close()

    def mark_launch(self) -> None:
        """Remember the loaded deck as the one this session started with,
        so session.revert_launch can go back to it: its JSON as it is now
        (a later save over its file does not change it) and the file it
        came from. A front end calls this once, after loading its start
        deck. Refuses when no deck is loaded."""
        if self.spec is None:
            raise CommandRefused("session.revert_launch",
                                 "no deck is loaded to mark as the launch "
                                 "deck")
        where = getattr(self.spec, "_loaded_from", None)
        self.launch = dict(text=self.spec.to_json(), name=self.spec.name,
                           loaded_from=(None if where is None
                                        else str(where)))

    def submit(self, name: str, args: dict | None = None):
        """Start a command on a worker thread and return its Job at once.
        One job at a time per session: a second submit while one runs is
        refused (stop it, or wait for it). The arguments are built (checked
        by type, choice and range) here, so a bad one refuses before the job
        is accepted, not on the worker. A worker thread that cannot start
        leaves no job behind: the error goes on and the next submit can
        run."""
        from ion_gym.engine.jobs import Job, run_job
        if self.job is not None:
            raise CommandRefused(name, f"{self.job.name} is already running")
        # an unknown name, or a bad argument, refuses here
        self.registry.build_args(name, args)
        job = Job(name, args)
        self.job = job
        job._thread = threading.Thread(target=run_job, args=(self, job),
                                       daemon=True, name=f"engine-{name}")
        try:
            job._thread.start()
        except BaseException:
            # never started, so run_job's own clean-up will not run
            self.job = None
            raise
        return job

    def stop(self, reason: str = "user requested") -> bool:
        """Stop the running job, if any; True when there was one. Job
        control, not a deck command, so it is not recorded in the history
        (a replayed script has nothing running to stop)."""
        job = self.job
        if job is None:
            return False
        job.stop(reason)
        return True

    def _snapshot(self, base=None) -> Snapshot:
        """What undo restores (Snapshot): the deck's JSON and the file it
        was loaded from, the open assembly, and deck.changes' base as it is
        now; `base` given (BASE_KEPT) in its place."""
        from ion_gym.engine.assembly import snapshot
        return Snapshot(deck=self.spec.to_json(),
                        loaded_from=getattr(self.spec, "_loaded_from", None),
                        assembly=snapshot(self),
                        base=self.deck_base if base is None else base)

    def _restore(self, snapshot: Snapshot | None):
        """Put the deck, its file, the assembly and (unless BASE_KEPT)
        deck.changes' base back as a snapshot holds them (None: there was
        no deck)."""
        if snapshot is None:
            return
        from ion_gym.engine.assembly import restore
        from ion_gym.io.sim_spec import SimSpec
        self.spec = SimSpec.from_json(snapshot.deck)
        if snapshot.loaded_from is not None:
            self.spec._loaded_from = snapshot.loaded_from
        restore(self, snapshot.assembly)
        if snapshot.base is not BASE_KEPT:
            self.deck_base = snapshot.base

    # --------------------------------------------------------------- undo
    # A step that moved deck.changes' base (a load) is undone with the base
    # it replaced, and redone with the base it made; an edit's undo and
    # redo keep the base in force (a save may have moved it since). Both
    # change the deck, so both refuse while a job runs, as a deck edit does.
    def undo(self):
        self._refuse_under_job("session.undo")
        if not self._undo:
            raise CommandRefused("session.undo", "nothing to undo")
        back = self._undo.pop()
        self._redo.append(self._snapshot(
            base=BASE_KEPT if back.base is BASE_KEPT else None))
        self._restore(back)
        if back.base is not BASE_KEPT:
            # across a load: the run on display is one of this deck's
            from ion_gym.engine.runs import active_for_deck
            active_for_deck(self)

    def redo(self):
        self._refuse_under_job("session.redo")
        if not self._redo:
            raise CommandRefused("session.redo", "nothing to redo")
        forth = self._redo.pop()
        self._undo.append(self._snapshot(
            base=BASE_KEPT if forth.base is BASE_KEPT else None))
        self._restore(forth)
        if forth.base is not BASE_KEPT:
            from ion_gym.engine.runs import active_for_deck
            active_for_deck(self)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    # -------------------------------------------------------------- state
    def state(self) -> dict:
        """Plain data for a front end: the pipeline (and the deck's stage
        signatures, which mark a stamped result current or stale),
        undo/redo availability, the loaded deck's capabilities, and the
        deck the session started with (launch: its name and file, or None:
        session.revert_launch refuses), the session settings (options) and,
        while the memory log runs, its latest reading (memory, else None;
        engine.diagnostics.Diagnostics.memory), the open assembly
        (engine.assembly.summary: its name, the stage being edited, its
        stages; None when none is open), deck_serial, which moves each
        time a command replaces the deck with another (a load; never an
        edit or an undo), and active_why: why no run is on display
        (runs.no_active_why; None while one is)."""
        from ion_gym.engine.assembly import summary
        from ion_gym.engine.capabilities import capabilities
        from ion_gym.engine.runs import no_active_why
        launch = (None if self.launch is None else
                  dict(name=self.launch["name"],
                       loaded_from=self.launch["loaded_from"]))
        return dict(
            options=self.options(), memory=self.diag.memory(),
            deck=(self.spec.name if self.spec is not None else None),
            deck_serial=self.deck_serial,
            launch=launch,
            pipeline=self.pipeline.as_dict(),
            signatures=self.pipeline.signatures_dict(),
            runs=list(self.runs), active=self.active,
            active_why=(None if self.active is not None
                        else no_active_why(self)),
            can_undo=self.can_undo, can_redo=self.can_redo,
            capabilities=(capabilities(self.spec)
                          if self.spec is not None else None),
            assembly=summary(self))
