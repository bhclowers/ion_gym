"""run.*: the session's stored runs (each flight, and each trajectory file
loaded): select, clear, save, load, export.

run.save and run.export with a path write files; they are effect
commands, which a replayed script skips unless asked.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine.deckfile import FILENAME_ARG
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.engine.runs import Run, get_run, run_name, store_run

EXPORT_KINDS = ("csv", "npz")
DTYPES = ("float64", "float32")

# help text shared by several commands' arguments
_RUN = {"label": "Run", "doc": "The stored run; empty: the active run.",
        "choices_from": "runs"}
_DTYPE = {"label": "Number type", "choices": DTYPES,
          "doc": "Precision of the trajectory file: float64 is exactly what "
                 "was flown; float32 keeps about 7 significant digits at "
                 "about half the size (the time column stays float64)."}


def _export_name(run, kind):
    """The file name a run export is offered under: the run's name with
    every character a file name cannot carry made '_', and the kind's
    suffix (a trajectory file's own .traj.npz for 'npz')."""
    import re
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", run).strip("_") or "run"
    return stem + {"csv": ".csv", "npz": ".traj.npz"}[kind]


def _check_dtype(name, dtype):
    if dtype not in DTYPES:
        raise CommandRefused(name, f"dtype must be one of {DTYPES}, got "
                                   f"{dtype!r}")


@command("run.select")
@dataclass
class Select:
    """Make a stored run the active one."""
    name: str = field(metadata={"label": "Run",
                                "doc": "The stored run to make active.",
                                "choices_from": "runs"})

    def run(self, session):
        get_run(session, self.name, "run.select")
        session.active = self.name
        return dict(active=self.name)


@command("run.clear", destructive=True)
@dataclass
class Clear:
    """Drop every stored run (and its trajectories' memory)."""

    def run(self, session):
        n = len(session.runs)
        session.runs.clear()
        session.active = None
        return dict(cleared=n)


@command("run.save", effect=True)
@dataclass
class Save:
    """Save a run's trajectories as a trajectory file (the active run when
    name is empty); returns the path written, the run and n_bytes (the
    file's size on disk; written lists it). path empty: the trajectories
    folder, named for the deck. A path whose name lacks .traj.npz gets it;
    one ending in another file kind's ending (.csv, .json, a field's .npz)
    is refused (deckfile.save_name). dtype: float64 (exact) or float32
    (half size; time kept float64). With send: the file is sent to this
    computer instead, as data (a deckfile.SentFile, the temporary file a
    front end streams) with filename (the name given in filename, its
    ending added; empty: the name the trajectories folder would give it)
    and n_bytes; refused with a path."""
    name: str | None = field(default=None, metadata=_RUN)
    label: str | None = field(default=None, metadata={
        "label": "Label",
        "doc": "Label stored in the file and used in its name; empty: "
               "none."})
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "File to write (.traj.npz, added when the name lacks it), in "
               "an existing folder; empty: the trajectories folder, named "
               "for the deck."})
    dtype: str = field(default="float64", metadata=_DTYPE)
    send: bool = field(default=False, metadata={
        "label": "Send to this computer",
        "doc": "Send the trajectory file to this computer (the browser "
               "saves it) instead of writing it into a folder."})
    filename: str | None = field(default=None, metadata=FILENAME_ARG)

    def run(self, session):
        from ion_gym.engine.deckfile import (save_folder, save_path,
                                             sent_name, written)
        from ion_gym.io import field_io
        _check_dtype("run.save", self.dtype)
        r = get_run(session, self.name, "run.save")
        if session.spec is None:
            raise CommandRefused("run.save", "no deck is loaded")
        # a filename without send is refused before anything is written
        sent_name("run.save", self.filename, self.send, "")
        if self.send:
            return self._send(session, r)
        target = None
        if self.path is not None:
            target = save_path(session, "run.save", self.path)
            # a path's folder must exist; with none, the trajectories
            # folder is the engine's own and is made on first use
            save_folder("run.save", target.parent)
        out = field_io.save_trajectories(
            list(r.results), session.spec,
            path=None if target is None else str(target), label=self.label,
            provenance=r.provenance, dtype=self.dtype, columns=r.cols)
        return dict(path=str(out), run=r.name, **written(out))

    def _send(self, session, r):
        """The trajectory file as a SentFile: written once to a temporary
        file in the send folder."""
        from ion_gym.engine.deckfile import (save_ending, send_target,
                                             sent_file, sent_name)
        from ion_gym.io import field_io
        if self.path is not None:
            raise CommandRefused("run.save", "give a path or send, not both: "
                                             "a file sent to this computer "
                                             "is written into no folder the "
                                             "engine knows")
        # the name is checked before anything is written
        given = sent_name("run.save", self.filename, True, None)
        _, ending = save_ending("run.save")
        target = send_target(session, ending)
        field_io.save_trajectories(
            list(r.results), session.spec, path=str(target),
            label=self.label, provenance=r.provenance, dtype=self.dtype,
            columns=r.cols)
        # with no filename, the name the trajectories folder would give it
        name = (given if given is not None else field_io.trajectory_file_name(
            field_io.read_trajectory_meta(str(target))))
        sent = sent_file(target, name)
        return dict(run=r.name, data=sent, filename=sent.filename,
                    n_bytes=sent.n_bytes)


def _confine_flown_deck(session, prov, path):
    """On a server (session.allowed set), refuse a run file whose
    provenance records a deck naming files outside the allowed folders
    (engine.deckfile.confine_deck): a stored run's analyses and its paths'
    field key read that deck at its recorded location, and the key hashes
    its meshes. A recorded deck that cannot be built is not checked here:
    its readers (analysis._flown_deck, view.flown_geometry) build it the
    same way and refuse it by name, so no file it names is read."""
    if session.allowed is None or not isinstance(prov, dict) \
            or prov.get("spec") is None:
        return
    import copy

    from ion_gym.engine.deckfile import confine_deck
    from ion_gym.io.run_provenance import with_location
    from ion_gym.io.sim_spec import SimSpec
    try:
        deck = SimSpec.from_dict(copy.deepcopy(prov["spec"]))
    except (ValueError, KeyError, TypeError, AttributeError):
        return          # not a deck: nothing in it is ever read (above)
    confine_deck(session, "run.load",
                 with_location(deck, prov.get("spec_loaded_from")),
                 where=f"the deck {path} records it flew")


@command("run.load")
@dataclass
class Load:
    """Load a trajectory file as a stored run and make it active. An ion
    with no stored summary loads with an empty one (its fate, mass and end
    point read as unknown, and are counted). A geometry that does not match
    the loaded deck warns and loads. name empty: 'loaded: <label>' and the
    time, recorded so a replay names it the same."""
    path: str = field(metadata={
        "label": "Run file",
        "doc": "The trajectory file (.traj.npz) to load."})
    name: str | None = field(default=None, metadata={
        "label": "Run name",
        "doc": "Name for the stored run; empty: 'loaded: <label>' and the "
               "time."})

    def run(self, session):
        import os

        from ion_gym.io import field_io
        from ion_gym.io.run_provenance import unrecorded
        from ion_gym.physics.ensemble_driver import IonResult
        try:
            trajs, meta, warn = field_io.load_trajectories(self.path,
                                                           session.spec)
        except (field_io.TrajectoryFormatError, OSError, ValueError) as e:
            raise CommandRefused("run.load", f"trajectories unreadable: "
                                             f"{e}") from e
        summs = list(meta.get("summaries") or [])
        results = [IonResult(index=i, traj=trajs[i],
                             summary=(summs[n] if n < len(summs) else {}))
                   for n, i in enumerate(sorted(trajs))]
        if self.name is None:
            self.name = run_name(
                session, f"loaded: {meta.get('label') or meta.get('spec_name')}")
        prov = (meta.get("provenance")
                or unrecorded(f"loaded from {os.path.basename(self.path)}, "
                              f"which carries no provenance"))
        _confine_flown_deck(session, prov, self.path)
        store_run(session, Run(
            name=self.name, results=results,
            flight=dict(seed=None, total=len(results), flown=len(results),
                        stopped=False, stop_reason="", elapsed_s=0.0),
            provenance=prov, cols=tuple(meta.get("columns") or ()) or None))
        return dict(name=self.name, n_ions=len(results),
                    n_without_summary=max(0, len(results) - len(summs)),
                    warning=warn)


@command("run.export", effect=True)
@dataclass
class Export:
    """A run as a file: kind 'csv' (one row per recorded step, full
    float64, with the ion index and fate) or 'npz' (the trajectory file,
    exactly what run.save writes). With a path, writes it and returns the
    path written and n_bytes (the file's size on disk; written lists it): a
    name lacking the kind's ending (.csv; .traj.npz for 'npz') gets it, one
    ending in another file kind's ending is refused
    (deckfile.save_name). Without one, returns the bytes with the file name
    they are offered under (a front end sends them to this computer): the
    name given in filename, with the kind's ending added as a path's name
    gets it; empty, the run's name with that ending."""
    kind: str = field(metadata={
        "label": "Format",
        "choices": EXPORT_KINDS,
        "doc": "'csv': one row per recorded step, full float64, with the "
               "ion index and fate; 'npz': the trajectory file run.save "
               "writes."})
    name: str | None = field(default=None, metadata=_RUN)
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "File to write (.csv or .traj.npz by format, added when the "
               "name lacks it), in an existing folder; empty: the bytes are "
               "returned instead."})
    dtype: str = field(default="float64", metadata=dict(
        _DTYPE, doc=_DTYPE["doc"] + " Read by kind 'npz' only."))
    filename: str | None = field(default=None, metadata=FILENAME_ARG)

    def run(self, session):
        from ion_gym.engine.deckfile import sent_name
        from ion_gym.io import field_io
        if self.kind not in EXPORT_KINDS:
            raise CommandRefused("run.export", f"kind must be one of "
                                               f"{EXPORT_KINDS}, got "
                                               f"{self.kind!r}")
        _check_dtype("run.export", self.dtype)
        r = get_run(session, self.name, "run.export")
        # the name sent, checked before the bytes are built
        sent = sent_name("run.export", self.filename, self.path is None,
                         _export_name(r.name, self.kind), self.kind)
        target = None
        if self.path is not None:
            from ion_gym.engine.deckfile import save_folder, save_path
            # the name and its folder before the bytes are built
            target = save_path(session, "run.export", self.path, self.kind)
            save_folder("run.export", target.parent)
        if r.cols is None:
            raise CommandRefused("run.export", f"run {r.name!r} has no "
                                               f"recorded column names")
        if self.kind == "csv":
            data = field_io.trajectories_csv(r.results, list(r.cols))
        else:
            if session.spec is None:
                raise CommandRefused("run.export", "no deck is loaded")
            data = field_io.trajectories_npz(
                r.results, session.spec, provenance=r.provenance,
                dtype=self.dtype, columns=r.cols)
        if target is None:
            return dict(run=r.name, kind=self.kind, data=data,
                        filename=sent, n_bytes=len(data))
        from ion_gym.engine.deckfile import written
        target.write_bytes(data)
        return dict(run=r.name, kind=self.kind, path=str(target),
                    **written(target))
