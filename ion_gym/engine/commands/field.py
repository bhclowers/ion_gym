"""field.*: build the field for the loaded deck; save, list, load and
relabel saved field files (io.field_io, the functions a notebook calls,
so a field saved by one front end opens in any other).

field.save and field.relabel write files; they are effect commands,
which a replayed script skips unless asked. field.load is recorded: a
script that loaded a saved field replays by loading it again.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.engine.runs import build_is_current, ensure_build


def _need_deck(session, name):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    return session.spec


@command("field.solve", job=True)
@dataclass
class Solve:
    """Solve (or load from cache) and weight the field for the loaded deck.
    seed fixes the births built with it; left empty, the deck's own seed
    is used, or a fresh one in random mode, and the one used is recorded
    here so a replayed script reproduces it. force rebuilds even when the
    last build still matches the deck. new_run: a new flight follows, so a
    random-mode deck with no seed draws fresh births (as each Fly does).
    Returns the seed, the ion count and field_source: 'session' (the
    session's build already matched; nothing was built), 'cache' (built
    from the solved field already in the disk cache), 'solved' (no disk
    entry before, one after: the field was solved now and cached), or
    'built' (no disk entry before or after: served from this process's
    memory cache, or a route that keeps no solved field on disk)."""
    seed: int | None = field(default=None,
                             metadata={"label": "Seed",
                                       "doc": "Run seed the births are built "
                                              "with; empty: the deck's own "
                                              "seed, or a fresh one in "
                                              "random mode."})
    force: bool = field(default=False, metadata={
        "label": "Solve again",
        "doc": "Rebuild even when the session's build already matches the "
               "deck (the solved field still comes from the cache when it "
               "is there)."})
    new_run: bool = field(default=False, metadata={
        "label": "For a new flight",
        "doc": "A new flight follows: a random-mode deck with no seed "
               "given draws fresh births, as each flight does."})

    def run(self, session):
        from ion_gym.io import fa_cache
        from ion_gym.physics.sim_build import solved_field_key
        spec = _need_deck(session, "field.solve")
        reused = (not self.force and build_is_current(
            session, self.seed, new_run=self.new_run))
        key = None if reused else solved_field_key(spec)
        before = key is not None and fa_cache.has(key)
        b = ensure_build(session, "field.solve", self.seed, force=self.force,
                         new_run=self.new_run)
        self.seed = b.seed
        if reused:
            source = "session"
        elif before:
            source = "cache"
        else:
            source = "solved" if fa_cache.has(key) else "built"
        return dict(seed=b.seed, n_ions=int(b.births.shape[0]),
                    field_source=source)


@command("field.list", query=True)
@dataclass
class List:
    """The saved field files (field_io.scan_fields): path, label, deck
    name, key, whether each matches the loaded deck's geometry, and any
    problem reading it (an unreadable file is a row, not a drop)."""
    directory: str | None = field(default=None, metadata={
        "label": "Folder",
        "doc": "Folder to scan; empty: the fields folder."})

    def run(self, session):
        from ion_gym.io import field_io
        return dict(fields=field_io.scan_fields(self.directory,
                                                spec=session.spec))


@command("field.save", effect=True)
@dataclass
class Save:
    """Save the loaded deck's solved field from the cache (never a
    re-solve) with its deck JSON beside it (field_io.save_field); the file
    names are the engine's (<deck>__<key8>.field.npz and .spec.json).
    Refuses when the deck has not been solved. Returns path (the field
    file), deck (the deck JSON, or None), n_bytes (both files' sizes on
    disk, in all), written ([{path, n_bytes}], the field file first) and
    notes: when the cache entry records no deck (an entry solved before
    entries recorded theirs, or from a deck with an empty name), no deck
    JSON is written, and the note says so. With send: the field file alone
    is sent to this computer instead (it carries its deck, so it opens
    alone; deckfile.FIELD_ONLY), as data (a deckfile.SentFile, the
    temporary file a front end streams), with filename, n_bytes and notes;
    no folder, label or deck JSON is written, and refused with a folder or
    a label (both belong to a folder the engine writes)."""
    label: str | None = field(default=None, metadata={
        "label": "Label",
        "doc": "Label stored with the saved field; empty: none."})
    directory: str | None = field(default=None, metadata={
        "label": "Folder",
        "doc": "Folder to save into, an existing one; empty: the fields "
               "folder."})
    send: bool = field(default=False, metadata={
        "label": "Send to this computer",
        "doc": "Send the field file to this computer (the browser saves "
               "it) instead of writing it into a folder."})

    def run(self, session):
        from ion_gym.engine.deckfile import save_folder, written
        from ion_gym.io import field_io
        spec = _need_deck(session, "field.save")
        if self.send:
            return self._send(session, spec)
        if self.directory is not None:
            # a folder given must exist; with none, the fields folder is
            # the engine's own and is made on first use
            save_folder("field.save", self.directory)
        try:
            path, deck = field_io.save_field(spec, self.directory,
                                             label=self.label)
        except field_io.FieldNotSolved as e:
            # a refusal; a disk error (OSError) is a failure and propagates
            # (its message ends "Solve it first, then save.")
            raise CommandRefused("field.save",
                                 f"nothing to save: {e}") from e
        notes = [] if deck is not None else [NO_DECK_NOTE]
        return dict(path=str(path), deck=(None if deck is None
                                          else str(deck)),
                    notes=notes, **written(path, deck))

    def _send(self, session, spec):
        """The field file as a SentFile: exported into a folder of its own
        inside the send folder, the deck JSON written beside it dropped,
        the field file moved to a temporary file, the folder removed."""
        import shutil
        import tempfile
        from pathlib import Path

        from ion_gym.engine.deckfile import (FIELD_ONLY, SEND_PREFIX,
                                             send_folder, send_target,
                                             sent_file)
        from ion_gym.io import field_io
        C = "field.save"
        given = [n for n, v in (("directory", self.directory),
                                ("label", self.label)) if v is not None]
        if given:
            raise CommandRefused(C, f"a field sent to this computer is "
                                    f"written into no folder the engine "
                                    f"knows, so it takes no "
                                    f"{' or '.join(given)}; leave "
                                    f"{'them' if len(given) > 1 else 'it'} "
                                    f"empty, or save into a folder")
        work = Path(tempfile.mkdtemp(prefix=SEND_PREFIX,
                                     dir=send_folder(session)))
        try:
            try:
                path, deck = field_io.save_field(spec, work)
            except field_io.FieldNotSolved as e:
                raise CommandRefused(C, f"nothing to save: {e}") from e
            target = send_target(session, field_io.FIELD_SUFFIX)
            Path(path).replace(target)
        finally:
            shutil.rmtree(work)
        notes = [FIELD_ONLY] if deck is not None else [NO_DECK_NOTE]
        sent = sent_file(target, Path(path).name)
        return dict(data=sent, filename=sent.filename,
                    n_bytes=sent.n_bytes, notes=notes)


# field.save's note when the cache entry records no deck, so none is
# written beside the field (field_io.export_field_bundle)
NO_DECK_NOTE = ("No deck JSON was written beside the field: its cache entry "
                "records no deck (an entry solved before entries recorded "
                "theirs, or from a deck with an empty name), so the field "
                "file records none either and field.open refuses it. Save "
                "the deck itself to keep it with the field; field.load "
                "reinstates the field for that deck.")


@command("field.load")
@dataclass
class Load:
    """Reinstate a saved field for the loaded deck (field_io.load_field),
    so its next build is a cache hit with no re-solve. Refuses unless the
    file's key equals the deck's."""
    path: str = field(metadata={
        "label": "Field file",
        "doc": "The saved field file (.field.npz); its key must equal the "
               "loaded deck's (same geometry and solve settings)."})

    def run(self, session):
        from ion_gym.io import field_io
        spec = _need_deck(session, "field.load")
        try:
            key = field_io.load_field(self.path, spec)
        except field_io.FieldMismatch as e:
            # a refusal; an unreadable file (OSError, ValueError) is a
            # failure and propagates
            raise CommandRefused("field.load", str(e)) from e
        return dict(key=key, path=self.path)


@command("field.open", invalidates=Stage.GEOMETRY, edits_deck=True,
         new_deck=True)
@dataclass
class Open:
    """Open a saved field file with its own deck: the deck the file
    records (field_io.read_spec_from_field) replaces the loaded one, and
    the file's field is reinstated for it (field_io.load_field), so its
    next build is a cache hit with no re-solve. Refuses a file that
    records no deck (saved before field files carried theirs), a deck that
    does not validate, and a field whose key is not its own deck's (the
    solver code changed since it was saved); the loaded deck is then
    unchanged."""
    path: str = field(metadata={
        "label": "Field file",
        "doc": "The saved field file (.field.npz) whose own deck to open."})

    def run(self, session):
        from ion_gym.engine.deckfile import confine_deck, set_base
        from ion_gym.io import field_io
        C = "field.open"
        try:
            spec, _meta = field_io.read_spec_from_field(self.path)
        except field_io.FieldMismatch as e:
            # a refusal; an unreadable file (OSError, ValueError) is a
            # failure and propagates
            raise CommandRefused(C, str(e)) from e
        # on a server, the files the recorded deck names lie in the allowed
        # folders, checked before its key (which hashes its meshes)
        confine_deck(session, C, spec, where=f"the deck in {self.path}")
        errs = spec.validate()
        if errs:
            raise CommandRefused(C, f"the deck in {self.path} is refused: "
                                    f"{errs}")
        try:
            key = field_io.load_field(self.path, spec)
        except field_io.FieldMismatch as e:
            raise CommandRefused(C, str(e)) from e
        session.spec = spec
        set_base(session, None, "loaded")
        return dict(name=spec.name, key=key, path=self.path)


@command("field.relabel", effect=True)
@dataclass
class Relabel:
    """Relabel a saved field in the local registry (field_io.set_label;
    never rewrites the field file)."""
    path: str = field(metadata={"label": "Field file",
                                "doc": "The saved field file."})
    label: str = field(metadata={
        "label": "Label",
        "doc": "The new display label (not empty); kept in the local "
               "registry, never written into the file."})
    directory: str | None = field(default=None, metadata={
        "label": "Folder",
        "doc": "The fields folder whose registry holds the label; empty: "
               "the default fields folder."})

    def run(self, session):
        from ion_gym.io import field_io
        if not self.label.strip():
            raise CommandRefused("field.relabel", "the label is empty")
        rows = {r["path"]: r for r in field_io.scan_fields(self.directory)}
        row = rows.get(self.path)
        if not row or not row.get("key"):
            raise CommandRefused("field.relabel",
                                 f"{self.path!r} is not a readable saved "
                                 f"field")
        field_io.set_label(row["key"], self.label.strip(), self.directory)
        return dict(path=self.path, label=self.label.strip())
