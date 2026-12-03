"""deck.*: open, replace and check the session's deck."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ion_gym.engine.deckfile import (FILENAME_ARG, confine_deck,
                                     line_of_message, need_deck, parse_deck,
                                     save_default, save_folder, save_path,
                                     sent_name, set_base, sizing_summary,
                                     text_or_path, uploads_folder,
                                     value_lines, written)
from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.io.stl_upload import PORTABLE_NOTE

# changes listed by deck.check and deck.changes; the count is always given
CHANGES_LISTED = 200
# changes deck.check gives a stage each (each costs a deck build from
# plain data and its signatures); the rest say they were not staged
CHANGES_STAGED = 40


def _refuse_invalid(name, spec):
    errs = spec.validate()
    if errs:
        raise CommandRefused(name, f"deck {spec.name!r} is refused: {errs}")


def _loadable_text(session, name, text, loaded_from):
    """(spec, document) of deck text that would load (deck.check passes
    it), refused in `name`'s words otherwise: text that is not a readable
    deck, files it names outside the allowed folders (checked before the
    mesh preflight reads any of them), a deck that does not validate and
    STL meshes that cannot be found or do not match the deck's manifest
    (io.stl_resolve.preflight_stls). Relative resources resolve against
    loaded_from."""
    # parse_deck, not SimSpec.from_json: from_json reads a string that
    # does not start with '{' as a file name, so text naming a file
    # would load that file
    spec, doc = parse_deck(name, text, loaded_from=loaded_from)
    confine_deck(session, name, spec)
    _refuse_invalid(name, spec)
    from ion_gym.io.stl_resolve import preflight_stls
    ok, report = preflight_stls(spec)
    if not ok:
        raise CommandRefused(name, report)
    return spec, doc


SOURCE_SET_BY_TEXT = ("the text changes the ion source of a deck whose "
                      "source was not set, so the source is now set "
                      "(source.is_set), as source.set sets it")


def source_set_by_text(session, spec) -> bool:
    """Whether deck text edits the source of the loaded deck while it is
    not set (SourceSpec.is_set): the loaded deck's source is not set, the
    text's says not set too, and the text's source differs from it. A
    source edit through the Deck JSON sets the source as source.set does;
    a deck whose source is not set loaded over one that states its source
    stays not set."""
    live = session.spec
    if live is None or live.source.is_set or spec.source.is_set:
        return False
    return live.source.to_dict() != spec.source.to_dict()


@command("deck.load", invalidates=Stage.GEOMETRY, edits_deck=True,
         new_deck=True)
@dataclass
class Load:
    """Open a deck from a JSON file."""
    path: str = field(metadata={"label": "Deck file",
                                "doc": "The deck JSON file to open."})

    def run(self, session):
        from ion_gym.io.sim_spec import SimSpec
        p = Path(self.path)
        if not p.is_file():
            raise CommandRefused("deck.load", f"no deck file at {p}")
        spec = SimSpec.from_json(str(p))
        # the files it names, on a server: inside the allowed folders
        confine_deck(session, "deck.load", spec)
        _refuse_invalid("deck.load", spec)
        session.spec = spec
        set_base(session, p, "loaded")
        return dict(name=spec.name)


@command("deck.load_json", invalidates=Stage.GEOMETRY, edits_deck=True,
         new_deck=True)
@dataclass
class LoadJson:
    """Replace the deck with one given as JSON text. loaded_from: the deck
    file the text came from, against which its relative resources (STL
    files) resolve; empty when it has none. The text is read as JSON only,
    never as a file name. Its STL meshes are checked
    before it replaces the deck (io.stl_resolve.preflight_stls): a mesh
    that cannot be found, or does not match the deck's manifest, refuses
    with the report naming it, and the loaded deck stays. Text that edits
    the source of a loaded deck whose source is not set sets it
    (source_set_by_text), and notes says so."""
    text: str = field(metadata={"label": "Deck JSON",
                                "doc": "The whole deck as JSON text."})
    loaded_from: str | None = field(default=None, metadata={
        "label": "Loaded from",
        "doc": "The deck file the text came from: its relative resources "
               "(STL files) resolve against it. Empty: none."})

    def run(self, session):
        spec, _doc = _loadable_text(session, "deck.load_json", self.text,
                                    self.loaded_from)
        notes = []
        if source_set_by_text(session, spec):
            spec.source.is_set = True
            notes.append(SOURCE_SET_BY_TEXT)
        session.spec = spec
        set_base(session, self.loaded_from, "loaded")
        return dict(name=spec.name, notes=notes)


@command("deck.examples", query=True)
@dataclass
class Examples:
    """The shipped example decks, for a front end's I/O workspace: each
    deck's path, its path inside the examples folder, its name, the first
    line of its notes, whole (summary; a deck whose notes are one
    paragraph gives all of it, and a front end shortens it for its
    layout), its solve coordinates and depth, and
    coords_label, how they are shown ('r-z', 'x-y' or '3-D',
    engine.display.coords_label). A JSON file there that is not a deck
    (no geometry) is not listed; one that cannot be read is listed with
    its problem, never dropped. A deck marked "_ui_hidden": true ships
    (notebooks and tests fly it) but is not offered as an example: it is
    left out of decks and named in hidden (its path inside the examples
    folder), so a front end can say how many are held back."""

    def run(self, session):
        import json

        from ion_gym.engine.display import coords_label
        from ion_gym.io.paths import examples_dir
        from ion_gym.io.sim_spec import SymmetrySpec
        root = Path(examples_dir())
        decks, hidden = [], []
        for p in sorted(root.rglob("*.json")):
            rel = str(p.relative_to(root))
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError) as e:
                decks.append(dict(path=str(p), rel=rel,
                                  problem=f"{type(e).__name__}: {e}"))
                continue
            if not isinstance(d, dict) or not isinstance(d.get("geometry"),
                                                         dict):
                continue
            if d.get("_ui_hidden") is True:
                # shipped for notebooks and tests, not offered as an example
                hidden.append(rel)
                continue
            g = d["geometry"]
            notes = str(d.get("notes") or "")
            # a deck that states no coordinates takes the schema's default
            coords = ((g.get("symmetry") or {}).get("coords")
                      or SymmetrySpec.coords)
            # the summary is the notes' first line, whole: a cut at the
            # first sentence would need an abbreviation model ("J. A.
            # Hogan", "J. Am. Soc.", "i.d.") and cut wherever it guessed
            # wrong; a front end shortens the line for its own layout
            lines = notes.strip().splitlines()
            row = dict(path=str(p), rel=rel, name=d.get("name"),
                       summary=lines[0].strip() if lines else "",
                       coords=coords, depth_mm=g.get("depth_mm"))
            try:
                row["coords_label"] = coords_label(coords, g.get("depth_mm"))
            except (TypeError, ValueError) as e:
                row["coords_label"] = None
                row["problem"] = f"{type(e).__name__}: {e}"
            decks.append(row)
        return dict(root=str(root), decks=decks, hidden=hidden)


@command("deck.show", query=True)
@dataclass
class Show:
    """The loaded deck as it is now (every edit and undo applied), as
    plain data: the whole deck, or one top-level section of it (source,
    geometry, stations, ...), with its name and coords_label, how its
    solve coordinates are shown ('r-z', 'x-y' or '3-D',
    engine.display.coords_label). Refuses an unknown section, naming the
    deck's sections."""
    section: str | None = field(default=None, metadata={
        "label": "Section",
        "doc": "One top-level section of the deck (source, geometry, "
               "stations, ...); empty: the whole deck.",
        "choices_from": "deck_sections"})

    def run(self, session):
        from ion_gym.engine.display import coords_label
        if session.spec is None:
            raise CommandRefused("deck.show", "no deck is loaded")
        d = session.spec.to_dict()
        g = session.spec.geometry
        try:
            label = coords_label(g.symmetry.coords, g.depth_mm)
        except ValueError as e:
            raise CommandRefused("deck.show", str(e)) from e
        if self.section is None:
            return dict(name=session.spec.name, coords_label=label, deck=d)
        if self.section not in d:
            raise CommandRefused("deck.show", f"no section {self.section!r}; "
                                              f"the deck has {sorted(d)}")
        return dict(name=session.spec.name, coords_label=label,
                    section=self.section, value=d[self.section])


@command("deck.validate", query=True)
@dataclass
class Validate:
    """Check the loaded deck; returns the list of refusals (empty when
    the deck is valid)."""

    def run(self, session):
        if session.spec is None:
            raise CommandRefused("deck.validate", "no deck is loaded")
        return dict(errors=list(session.spec.validate()))


@command("deck.advisories", query=True)
@dataclass
class Advisories:
    """The loaded deck's advisories (SimSpec.advisories): configurations
    that are legal but ill-advised, each stating its reason. A flight
    still runs; the build raises each as an advisory warning. Returns
    {advisories: [{text, level: 'advisory', scope: 'deck', label}]}
    (empty when there are none). A front end shows them with the view
    advisories view.scene returns (scope 'view': where the views are cut),
    each kind under its label."""

    def run(self, session):
        if session.spec is None:
            raise CommandRefused("deck.advisories", "no deck is loaded")
        return dict(advisories=[dict(text=str(t), level="advisory",
                                     scope="deck", label="Deck")
                                for t in session.spec.advisories()])


@command("deck.choices", query=True)
@dataclass
class Choices:
    """The values each dynamic argument may take now (engine.choices): for
    every source an argument names in its schema (x-choices-from), the
    names the commands accept, in the deck's own order where it has one.
    An empty source says why (no deck is loaded, no stored run). Returns
    {sources: {source: {values: [...], why: null or text}}}; masses also
    carries counts, the number of the active run's ions at each mass, in
    the order of values, and mode_labels, {label_mode: [each mass as
    ion_label names it in that mode, with the charge the run flew]};
    deck_masses carries labels, each of the deck's masses as m/z with its
    mass and charge, in the order of values."""

    def run(self, session):
        from ion_gym.engine.choices import values
        return dict(sources=values(session))


def _deck_text(spec, cache, target=None, doc=None):
    """(text, notes, meshes) of the deck as a file: the deck JSON with a
    mesh folder inside this machine's mesh cache (`cache`: the uploads
    folder, deckfile.uploads_folder) written as '.' (portable_stl_dir),
    meshes then listing [(file name, the file in the cache)] for each
    mesh the deck reads, which a save to a folder writes beside the JSON
    (_beside_plan); else meshes is []. For a file written to another
    folder than the deck's own, a relative stl_dir is rewritten to reach
    the same mesh folder from the new one (a path relative to it; the
    absolute folder when there is none, another drive), stated in a note;
    those meshes are not copied. doc: the deck's document as given (deck
    text), written in place of spec's own JSON."""
    import copy
    import json
    import os

    from ion_gym.io.stl_resolve import resolve_stl_dir
    from ion_gym.io.stl_upload import portable_stl_dir
    doc = (json.loads(spec.to_json()) if doc is None
           else copy.deepcopy(doc))
    notes, beside = [], []
    note = portable_stl_dir(doc, cache)
    if note:
        # the '.' it writes is the folder the meshes are written to beside
        # a saved file, so the relative rewrite below does not apply
        notes.append(note)
        here = resolve_stl_dir(spec)
        beside = [(n, here / n) for n in dict.fromkeys(
            el.get("stl") for el in doc["geometry"].get("electrodes", [])
            if isinstance(el, dict) and el.get("stl"))]
    stl_dir = (doc.get("geometry") or {}).get("stl_dir")
    src = getattr(spec, "_loaded_from", None)
    if (not beside and stl_dir and not Path(stl_dir).is_absolute()
            and target is not None and src is not None
            and Path(src).resolve().parent != Path(target).resolve().parent):
        meshes = resolve_stl_dir(spec).resolve()
        try:
            new = Path(os.path.relpath(meshes,
                                       Path(target).resolve().parent))
            how = "relative to the saved file's folder"
        except ValueError:
            # another drive: no relative path reaches it
            new = meshes
            how = "absolute: the saved file is on another drive"
        doc["geometry"]["stl_dir"] = new.as_posix()
        notes.append(f"stl_dir rewritten from {stl_dir!r} to "
                     f"{new.as_posix()!r} ({how}), so the saved deck reads "
                     f"the same meshes in {meshes}; they are not copied")
    return json.dumps(doc, indent=2), notes, beside


def save_plan(meshes) -> str | None:
    """What a save to a folder writes besides the deck, said before the
    save: None when the deck's meshes are not in the mesh cache."""
    if not meshes:
        return None
    n = len(meshes)
    return (f"Writes the deck and, beside it, the {n} mesh"
            f"{'es' if n != 1 else ''} it reads "
            f"({', '.join(name for name, _src in meshes)}). A mesh already "
            f"there with the same bytes is kept; a different file of the "
            f"same name refuses the save.")


def _beside_plan(name, target, meshes, allowed):
    """What a save of a deck to its file `target` writes beside it
    (deck.save to a folder, so the folder is the deck): each mesh in the
    cache copied to the same name in target's folder, a file already there
    with the same bytes kept. Returns (write, kept): [(destination, bytes)]
    and the names kept. Writes nothing: every destination is checked here,
    before the save writes anything. Refuses, naming every one: a mesh name
    that is not a bare file name (io.stl_upload.has_folder_part: a folder
    part, '..', an absolute path, a control character), since the meshes
    are written side by
    side and such a name would leave target's folder; a destination (or
    its .part) outside the session's allowed folders (`allowed`, the
    session's Confinement; None when the session is not confined) or
    inside the shipped examples, as a link in the folder can lead there; a
    file of the same name with other bytes; and a mesh missing from the
    cache."""
    from ion_gym.io.stl_upload import bare_name_problems
    folder = Path(target).parent
    foldered = bare_name_problems(n for n, _src in meshes)
    if foldered:
        raise CommandRefused(name, f"the deck names {len(foldered)} mesh "
                                   f"file(s) that are not bare file names: "
                                   f"{', '.join(foldered)}. A save writes "
                                   f"the meshes side by side beside the "
                                   f"deck's file, so each electrode's stl "
                                   f"must be a bare file name; nothing was "
                                   f"written")
    clash, gone, outside, kept, write = [], [], [], [], []
    for n, src in meshes:
        dst = folder / n
        tmp = dst.with_name(dst.name + ".part")
        outside += [w for w in (_unwritable(p, allowed) for p in (dst, tmp))
                    if w is not None]
        if not src.is_file():
            gone.append(f"{n} (no file at {src})")
            continue
        data = src.read_bytes()
        if dst.exists():
            if dst.is_file() and dst.read_bytes() == data:
                kept.append(n)
                continue
            clash.append(str(dst))
            continue
        write.append((dst, data))
    if outside:
        where = ("" if allowed is None else
                 f" the allowed folders {[str(a) for a in allowed.allowed]}")
        raise CommandRefused(name, f"a mesh the deck reads would be written "
                                   f"outside{where or ' a writable folder'}: "
                                   f"{outside}; save to another folder; "
                                   f"nothing was written")
    if gone:
        raise CommandRefused(name, f"the deck's meshes are not all in the "
                                   f"mesh cache: {gone}; nothing was written")
    if clash:
        raise CommandRefused(name, f"a different file of the same name as a "
                                   f"mesh the deck reads is already in "
                                   f"{folder}: {clash}; save to another "
                                   f"folder, or move those files; nothing "
                                   f"was written")
    return write, kept


def _unwritable(p, allowed):
    """Why a save may not write the file `p` (resolved: links and '..'
    followed): outside the allowed folders (`allowed`: the session's
    Confinement, None when it is not confined), or inside the shipped
    examples (read-only); None when it may."""
    from ion_gym.io.paths import is_shipped_example
    r = p.resolve()
    if allowed is not None and not allowed.allows(r):
        return f"{p} -> {r}"
    if is_shipped_example(r):
        return f"{p} -> {r} (the shipped examples, read-only)"
    return None


def _write_saved(name, target, text, write):
    """Write a save's meshes (_beside_plan's write list), then the deck's
    text to `target`: the meshes first, so the file is never there without
    them. A write that fails (OSError: a full disk, a folder gone since the
    checks) removes the meshes this save wrote and refuses, naming the
    file; nothing the save wrote is left."""
    from ion_gym.io.sim_spec import write_text_atomic
    done = []
    # the file being written and its own leftover on a failure (a mesh's
    # .part; write_text_atomic removes its temp file itself)
    at, part = Path(target), None
    try:
        for dst, data in write:
            at = dst
            part = dst.with_name(dst.name + ".part")
            part.write_bytes(data)
            part.replace(dst)
            done.append(dst)
        at, part = Path(target), None
        write_text_atomic(target, text)
    except OSError as e:
        # the meshes written, and a .part file the failed write left (not
        # a folder of that name that made it fail)
        for p in done + ([part] if part is not None and part.is_file()
                         else []):
            p.unlink(missing_ok=True)
        raise CommandRefused(name, f"could not write {at}: {e}; nothing "
                                   f"was written") from e


def _beside_note(target, meshes, kept):
    """The note a save with its meshes beside it states."""
    n = len(meshes)
    note = (f"saved {target} and its {n} mesh{'es' if n != 1 else ''} "
            f"beside it ({', '.join(m for m, _s in meshes)}); the deck reads "
            f"them as \".\". Move or zip the folder and it loads anywhere.")
    if kept:
        note += (f" {len(kept)} {'was' if len(kept) == 1 else 'were'} "
                 f"already there with the same bytes, kept: "
                 f"{', '.join(kept)}.")
    return note


@command("deck.save", effect=True)
@dataclass
class Save:
    """Write the loaded deck (every edit and undo applied) as a deck JSON
    file. With a path: writes that file, .json added when its name lacks
    it, refusing a name ending in another file kind's ending (.csv, .npz;
    deckfile.save_name), a path inside the shipped
    examples (read-only) and a folder that does not exist; the deck then
    counts as saved there
    (deck.changes). Without one: returns the bytes and the file name, for
    a front end to send to this computer (the name given in filename,
    .json added when it lacks it; empty, deck.changes' save_default name);
    the deck does not count as saved, since the engine cannot read that
    file back. A mesh folder inside this machine's mesh cache (the
    uploads folder) is written as '.' (io.stl_upload.portable_stl_dir);
    with a path, the meshes it reads are then written beside the file
    (one with the same bytes already there is kept). Every destination is
    checked before anything is written, and the save refuses by name: a
    different file of the same name, a mesh name that is not a bare file
    name, and a destination outside the allowed folders; a write that
    fails leaves nothing this save wrote. The notes say so, as
    deck.changes' save_default plan says before
    the save; sent to this computer, the deck and those meshes go as one
    zip laid out the same way (deckfile.zip_name_of: the deck's name with
    .zip), as data (a deckfile.SentFile, the temporary file a front end
    streams). A relative mesh folder in a
    deck written to another folder than its own is rewritten to reach the
    same meshes from there (not copied); every such rewrite is stated in
    notes. With text: that deck text is written (or returned) instead of
    the loaded deck, refused unless deck.check passes it (deck.load_json's
    refusals); as given, unless a mesh folder is rewritten, then as its
    JSON with the rewrite stated. The loaded deck and the file it counts
    as saved to stay as they are; the download's name is the loaded deck's
    file name with '_edited' (deck.changes save_text_default). Returns
    {path, n_bytes, written, notes} (path: the file written; n_bytes: every
    byte the save wrote, the meshes written beside the deck included;
    written: [{path, n_bytes}], the deck first, measured on disk) or
    {data, filename, n_bytes, notes}."""
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "The deck file to write (.json, added when the name lacks "
               "it); empty: the bytes are returned for a download "
               "instead."})
    text: str | None = field(default=None, metadata={
        "label": "Deck text",
        "doc": "Write this deck text instead of the loaded deck (the Deck "
               "JSON tab's edited text), refused unless deck.check passes "
               "it; the loaded deck and the file it counts as saved to are "
               "unchanged."})
    filename: str | None = field(default=None, metadata=FILENAME_ARG)

    def run(self, session):
        C = "deck.save"
        if self.text is not None:
            return self._text(session)
        spec = need_deck(session, C)
        cache = uploads_folder(session)
        name = sent_name(C, self.filename, self.path is None,
                         save_default(session)["name"])
        if self.path is None:
            text, notes, beside = _deck_text(spec, cache)
            return _sent_deck(session, name, text, notes, beside)
        p = _save_target(session, C, self.path)
        text, notes, beside = _deck_text(spec, cache, target=p)
        write = []
        if beside:
            # every destination checked before anything is written
            write, kept = _beside_plan(C, p, beside, session.allowed)
            notes = [n for n in notes if n != PORTABLE_NOTE] + [
                _beside_note(p, beside, kept)]
        _write_saved(C, p, text, write)
        set_base(session, p, "saved")
        return dict(path=str(p), notes=notes,
                    **written(p, *(dst for dst, _data in write)))

    def _text(self, session):
        """deck.save of the given text: checked as deck.load_json would
        load it (relative files resolve against the loaded deck's file, as
        Apply JSON reads them), written or returned; never set_base."""
        C = "deck.save"
        name = sent_name(C, self.filename, self.path is None,
                         save_default(session, suffix=TEXT_SUFFIX)["name"])
        where = (session.deck_base or {}).get("path")
        spec, doc = _loadable_text(session, C, self.text, where)
        p = (None if self.path is None
             else _save_target(session, C, self.path))
        text, notes, beside = _deck_text(spec, uploads_folder(session),
                                         target=p, doc=doc)
        # the text as given, unless a mesh folder had to be rewritten
        out = text if notes else self.text
        write = []
        if p is not None and beside:
            # every destination checked before anything is written
            write, kept = _beside_plan(C, p, beside, session.allowed)
            notes = [n for n in notes if n != PORTABLE_NOTE] + [
                _beside_note(p, beside, kept)]
        notes = notes + [SAVED_TEXT_NOTE]
        if p is None:
            return _sent_deck(session, name, out, notes, beside)
        _write_saved(C, p, out, write)
        return dict(path=str(p), notes=notes,
                    **written(p, *(dst for dst, _data in write)))


def _sent_deck(session, name, text, notes, meshes):
    """deck.save's answer without a path: the deck text's bytes under
    `name`; or, when the deck reads meshes in the mesh cache (`meshes`,
    _deck_text's list), the deck and those meshes as one zip (_deck_zip),
    its note in place of the portable-folder note."""
    if not meshes:
        data = text.encode("utf-8")
        return dict(data=data, filename=name, n_bytes=len(data), notes=notes)
    sent = _deck_zip(session, "deck.save", name, text, meshes)
    n = len(meshes)
    zip_note = (f"sent {sent.filename}: {name} and its {n} "
                f"mesh{'es' if n != 1 else ''} beside it "
                f"({', '.join(m for m, _src in meshes)}); the deck reads them "
                f"as \".\". Load takes no zip: unzip it, then load {name}.")
    notes = [zip_note if t == PORTABLE_NOTE else t for t in notes]
    return dict(data=sent, filename=sent.filename, n_bytes=sent.n_bytes,
                notes=notes)


def _deck_zip(session, command, json_name, text, meshes):
    """The deck sent to this computer with its meshes, as one zip (a
    deckfile.SentFile): the deck text under `json_name` and each mesh in
    the cache beside it under its own name, as a save into a folder lays
    them out. Refuses, naming each, a mesh name that is not a bare file
    name, one that is the deck's own name, and a mesh missing from the
    cache; nothing is sent then."""
    import zipfile

    from ion_gym.engine.deckfile import send_target, sent_file, zip_name_of
    from ion_gym.io.stl_upload import bare_name_problems
    foldered = bare_name_problems(n for n, _src in meshes)
    if foldered:
        raise CommandRefused(command, f"the deck names {len(foldered)} mesh "
                                      f"file(s) that are not bare file names: "
                                      f"{', '.join(foldered)}. The zip lays "
                                      f"the meshes side by side beside the "
                                      f"deck, so each electrode's stl must be "
                                      f"a bare file name; nothing was sent")
    if any(n == json_name for n, _src in meshes):
        raise CommandRefused(command, f"a mesh the deck reads is named "
                                      f"{json_name}, the deck's own file "
                                      f"name; give the deck another name; "
                                      f"nothing was sent")
    gone = [f"{n} (no file at {src})" for n, src in meshes
            if not src.is_file()]
    if gone:
        raise CommandRefused(command, f"the deck's meshes are not all in the "
                                      f"mesh cache: {gone}; nothing was sent")
    target = send_target(session, ".zip")
    try:
        with zipfile.ZipFile(target, "w",
                             compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr(json_name, text)
            for n, src in meshes:
                z.write(src, arcname=n)
    except OSError as e:
        target.unlink(missing_ok=True)
        raise CommandRefused(command, f"could not write the zip: {e}; "
                                      f"nothing was sent") from e
    return sent_file(target, zip_name_of(json_name))


# deck.save of a deck text: what its notes say, and the suffix of the file
# name it is offered under (never the loaded deck's own file)
SAVED_TEXT_NOTE = ("wrote the edited text, not the loaded deck: Apply JSON "
                   "loads it")
TEXT_SUFFIX = "_edited"


def _save_target(session, name, path):
    """The deck file a save writes: `path`, with .json added when its name
    lacks it (deckfile.save_path), refused in `name`'s words: a name ending
    in another file kind's ending, a path inside the shipped examples
    (read-only) and a folder that does not exist."""
    from ion_gym.io.paths import is_shipped_example
    p = save_path(session, name, path)
    if is_shipped_example(p):
        raise CommandRefused(name, f"{p} is inside the shipped examples, "
                                   f"which are read-only; write under "
                                   f"another folder")
    save_folder(name, p.parent)
    return p


def _parse_problem(text):
    """The parse refusal of `text` as deck.load_json words it, with the line
    and column where JSON reading stopped (None, None when the JSON reads
    but the deck does not)."""
    import json
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        return (f"the text is not a readable deck: {e}", e.lineno, e.colno)
    try:
        parse_deck("deck.check", text)
    except CommandRefused as e:
        return (str(e).split(": ", 1)[1], None, None)
    return None


def _spec_from(doc, loaded_from=None):
    """A deck from its plain document (SimSpec.from_dict), at the file it
    came from (loaded_from), against which its relative files (STL meshes)
    resolve as they do for the deck itself."""
    from ion_gym.io.sim_spec import SimSpec
    spec = SimSpec.from_dict(doc)
    if loaded_from is not None:
        spec._loaded_from = loaded_from
    return spec


def _change_stage(loaded_doc, loaded_sig, candidate_doc, path,
                  loaded_from=None):
    """(stage, None) of the earliest pipeline stage a single change makes
    stale (the loaded deck, whose signatures are loaded_sig, with only
    `path` set to the candidate's value; at the loaded deck's file,
    loaded_from), or (None, why) when that single change does not make a
    deck by itself (a mesh it names that cannot be read included)."""
    import copy

    from ion_gym.engine.deckfile import get_path, set_path
    from ion_gym.engine.pipeline import first_changed, signatures
    one = copy.deepcopy(loaded_doc)
    try:
        set_path(one, path, copy.deepcopy(get_path(candidate_doc, path)))
        st = first_changed(loaded_sig,
                           signatures(_spec_from(one, loaded_from)))
    except (KeyError, IndexError, TypeError, ValueError,
            AttributeError, OSError) as e:
        return None, (f"this change alone does not make a deck "
                      f"({type(e).__name__}: {e})")
    return (None if st is None else st.name.lower()), None


@command("deck.check", query=True)
@dataclass
class Check:
    """Check a deck given as text or as a file without loading it: does it
    parse, the refusals deck.load_json would meet, its advisories, what
    solving it costs (sim_build.sizing_for) and what differs from the
    loaded deck, each with the line of the text it sits on (None when it
    names no value of the text). passes: it parses and nothing refuses it,
    so Apply would load it. Each change gives the earliest pipeline stage
    it alone makes stale (raster, solve, weights, fly); text that edits
    the source of a loaded deck whose source is not set lists
    source.is_set false to true, as Apply sets it. A deck file's
    relative resources (STL files) resolve beside it; text's beside
    loaded_from, as deck.load_json reads them, and against the working
    folder without one."""
    text: str | None = field(default=None, metadata={
        "label": "Deck JSON",
        "doc": "The deck as JSON text; give this or path."})
    path: str | None = field(default=None, metadata={
        "label": "Deck file",
        "doc": "A deck JSON file to check; give this or text."})
    loaded_from: str | None = field(default=None, metadata={
        "label": "Loaded from",
        "doc": "With text: the deck file the text came from, against which "
               "its relative resources (STL files) resolve, as "
               "deck.load_json takes it. Empty: none. Refused with path, "
               "whose resources resolve beside that file."})
    min_feature_mm: float | None = field(default=None, metadata={
        "label": "Smallest feature", "unit": "mm", "exclusive_minimum": 0.0,
        "doc": "The narrowest gap that matters; sizes it in cells at the "
               "deck's pitch. Empty: not sized."})

    def run(self, session):
        from ion_gym.engine.commands.session_cmds import deck_changes
        C = "deck.check"
        text, path = text_or_path(C, self.text, self.path)
        if path is not None and self.loaded_from is not None:
            raise CommandRefused(C, "loaded_from goes with text: a deck "
                                    "file's relative resources resolve "
                                    "beside that file; give one of them")
        problems = []
        out = dict(path=path, name=None, parses=False, valid=False,
                   passes=False, problems=problems, size=None,
                   size_why=None, changes=[], n_changes=None,
                   compared_to=(session.spec.name
                                if session.spec is not None else None),
                   in_sync=None, invalidates=None)
        parse = _parse_problem(text)
        if parse is not None:
            message, line, col = parse
            problems.append(dict(kind="parse", line=line, column=col,
                                 text=message))
            out["size_why"] = "not sized: the text does not parse"
            return out
        spec, doc = parse_deck(C, text, loaded_from=(
            path if path is not None else self.loaded_from))
        lines = value_lines(text)
        out.update(parses=True, name=spec.name)
        # what Apply (deck.load_json) does with text that edits a source
        # that is not set: it sets it, and the change says so
        sets_source = path is None and source_set_by_text(session, spec)
        if sets_source:
            spec.source.is_set = True
        # on a server, files the deck names outside the allowed folders:
        # deck.load_json's first refusal, and nothing here reads them (no
        # sizing, no signatures, no advisories)
        outside = None
        try:
            confine_deck(session, C, spec)
        except CommandRefused as e:
            outside = str(e).split(": ", 1)[1]
            problems.append(dict(kind="refusal",
                                 line=line_of_message(lines, outside),
                                 column=None, text=outside))
        errs = list(spec.validate())
        for e in errs:
            problems.append(dict(kind="refusal", line=line_of_message(lines, e),
                                 column=None, text=str(e)))
        # its STL meshes, read as deck.load_json reads them before the deck
        # replaces the loaded one (a mesh missing, or not the manifest's,
        # refuses with the preflight's report); nothing below reads them
        # then
        meshes = None
        if not errs and not outside:
            from ion_gym.io.stl_resolve import preflight_stls
            ok, report = preflight_stls(spec)
            if not ok:
                meshes = report
                problems.append(dict(kind="refusal",
                                     line=line_of_message(lines, report),
                                     column=None, text=report))
        # advisories read a deck that validates (a refused one can divide
        # by its own zero pitch)
        for a in ([] if errs or outside else spec.advisories()):
            problems.append(dict(kind="advisory",
                                 line=line_of_message(lines, str(a)),
                                 column=None, text=str(a)))
        out.update(valid=not errs,
                   passes=not errs and not outside and meshes is None)
        if outside:
            out["refusal"] = outside
            out["size_why"] = ("not sized: the deck names files outside the "
                               "allowed folders")
        elif errs:
            out["refusal"] = f"deck {spec.name!r} is refused: {errs}"
            out["size_why"] = "not sized: the deck is refused"
        elif meshes is not None:
            out["refusal"] = meshes
            out["size_why"] = "not sized: its STL meshes are refused"
        else:
            out["size"] = sizing_summary(spec,
                                         min_feature_mm=self.min_feature_mm)
            out["size"]["line"] = lines.get("geometry.mm_per_gu")
        if session.spec is None:
            return out
        from ion_gym.engine.pipeline import signatures
        loaded = session.spec.to_dict()
        candidate = spec.to_dict()
        if sets_source:
            # written as a change from false to true (a set source is not
            # written to the deck's JSON)
            candidate["source"]["is_set"] = True
        diff = deck_changes(loaded, candidate, limit=CHANGES_LISTED)
        # the loaded deck's plain document read at its own file, so its
        # relative meshes are the ones it reads
        where = getattr(session.spec, "_loaded_from", None)
        loaded_sig = signatures(_spec_from(loaded, where))
        for i, ch in enumerate(diff["changes"]):
            if outside:
                # a change's stage hashes the files it names
                stage, why = None, ("not staged: the deck names files "
                                    "outside the allowed folders")
            elif i < CHANGES_STAGED:
                stage, why = _change_stage(loaded, loaded_sig, candidate,
                                           ch["path"], where)
            else:
                stage, why = None, (f"not staged: only the first "
                                    f"{CHANGES_STAGED} changes are")
            out["changes"].append(dict(ch, line=lines.get(ch["path"]),
                                       stage=stage, stage_why=why))
        out["n_changes"] = diff["n_changes"]
        out["in_sync"] = diff["n_changes"] == 0
        if not errs and not outside and meshes is None:
            from ion_gym.engine.pipeline import first_changed, signatures
            st = first_changed(signatures(session.spec), signatures(spec))
            out["invalidates"] = None if st is None else st.name.lower()
        return out


# the argument that names the object a keyed setter edits, beyond the
# section commands' own keys (sections.SECTIONS)
_KEY_ARG = {"drive.set_dc": "electrode", "station.set": "name"}


def _shown_value(v, meta):
    """A value as deck.changes writes it in a summary: a number with its
    unit (a display form applied, engine.display), a list joined, None as
    'none'."""
    from ion_gym.engine.display import display_for, shown
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "on" if v else "off"
    if isinstance(v, (int, float)):
        form = display_for(meta)
        if form is not None:
            n, unit = shown(float(v), form)
            return f"{n:g} {unit}"
        unit = meta.get("unit")
        return f"{v:g} {unit}" if unit else f"{v:g}"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_shown_value(x, {}) for x in v) + "]"
    if isinstance(v, dict):
        return "{…}"
    return str(v)


def _summaries(session, base_spec, cmd, args):
    """[{label, before, after, text}] for each changed argument of one edit
    command: the argument's label, its value in the deck as loaded (read
    the way deck.values reads it; None when the setter reads none) and the
    new value."""
    import dataclasses

    from ion_gym.engine.commands.sections import SECTIONS, SETTERS
    from ion_gym.engine.session import Session
    spec_ = session.registry.get(cmd)
    metas = {f.name: f.metadata for f in dataclasses.fields(spec_.args_cls)}
    key = (SECTIONS[cmd][1] if cmd in SECTIONS else _KEY_ARG.get(cmd))
    before = {}
    if cmd in SETTERS:
        scratch = Session(spec=base_spec, registry=session.registry)
        q = {"command": cmd}
        if key is not None:
            q["name"] = args.get(key)
        try:
            before = scratch.call("deck.values", q)["values"]
        except CommandRefused:
            # the object is new since the load (a station added): it had
            # no value before, which is what the summary says
            before = {}
    out = []
    for name, v in args.items():
        if name == key:
            continue
        meta = metas.get(name, {})
        label = meta.get("label", name)
        b = before.get(name)
        if cmd in SETTERS and name in before:
            text = (f"{label} {_shown_value(b, meta)} → "
                    f"{_shown_value(v, meta)}")
        else:
            text = f"{label} {_shown_value(v, meta)}"
        out.append(dict(label=label, before=b, after=v, text=text))
    return out


@command("deck.changes", query=True)
@dataclass
class Changes:
    """What changed in the loaded deck since it was loaded from, or last
    saved to, a file: as the edit commands that make the change
    (sections.edit_commands), each with its object and what changed from
    what, and n_changes, the count of changed values. When those commands
    do not reproduce the deck exactly (an electrode's shapes, a reordered
    list), reproduces is false and other lists the values they leave out.
    Also where Save deck writes unless told otherwise (save_default: the
    deck's own folder unless that is the shipped examples, then the
    outputs folder), whether a file is already there and its plan (what a
    save to a folder writes besides the deck: the meshes it reads, when
    they are in the mesh cache; None otherwise), and the same for the
    Deck JSON tab's text (save_text_default: the file name with
    '_edited', deck.save text)."""

    def run(self, session):
        from ion_gym.engine.commands.sections import edit_commands
        from ion_gym.engine.commands.session_cmds import deck_changes
        from ion_gym.engine.session import Session
        from ion_gym.io.sim_spec import SimSpec
        C = "deck.changes"
        spec = need_deck(session, C)
        default = save_default(session)
        default["exists"] = Path(default["path"]).exists()
        default["plan"] = save_plan(
            _deck_text(spec, uploads_folder(session))[2])
        text_default = save_default(session, suffix=TEXT_SUFFIX)
        text_default["exists"] = Path(text_default["path"]).exists()
        base = session.deck_base
        if base is None:
            return dict(base=None, n_changes=None, commands=[],
                        reproduces=None, other=[], refused=[],
                        save_default=default,
                        save_text_default=text_default,
                        why="the deck was not loaded from text or a file "
                            "this session knows of")
        base_spec = SimSpec.from_json(base["text"])
        where = getattr(spec, "_loaded_from", None)
        if where is not None:
            base_spec._loaded_from = where
        diff = deck_changes(base_spec.to_dict(), spec.to_dict(),
                            limit=CHANGES_LISTED)
        cmds = edit_commands(base_spec, spec)
        scratch = Session(spec=SimSpec.from_json(base["text"]),
                          registry=session.registry)
        reproduces, refused = True, []
        for c, a in cmds:
            try:
                scratch.execute(c, a)
            except CommandRefused as e:
                # reported in the result, not dropped: the list cannot
                # rebuild the deck
                reproduces = False
                refused.append(str(e))
        rows = [dict(command=c, args=a,
                     namespace=c.split(".", 1)[0],
                     parts=_summaries(session, base_spec, c, a))
                for c, a in cmds]
        other = []
        if scratch.spec.to_json() != spec.to_json():
            reproduces = False
            rest = deck_changes(scratch.spec.to_dict(), spec.to_dict(),
                                limit=CHANGES_LISTED)
            other = rest["changes"]
        return dict(base=dict(path=base["path"], how=base["how"],
                              name=base_spec.name),
                    n_changes=diff["n_changes"], commands=rows,
                    reproduces=reproduces, other=other, refused=refused,
                    save_default=default, save_text_default=text_default,
                    why=None)
