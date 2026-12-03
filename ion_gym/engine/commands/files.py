"""files.list: every file a front end can open in the allowed folders (or
in one folder inside them), one row per file, with what it is, whether it
fits the loaded deck, and the commands that open it (each with the reason
it would refuse, stated before anyone tries it).

files.folders: the folders a save may be pointed at, for a folder picker:
the allowed folders (the places), one folder inside them with its
subfolders and the files a save could replace (by name only, nothing
opened), and whether the server can write there, in the engine's words.
files.make_folder makes one new folder inside them. files.save_name says
what file a save writes for a name given (its ending added), or why the
save would refuse the name, before the save, and what a front end says
and asks before sending that file to this computer instead.

Kinds, by name and content: a deck (a JSON document with a geometry
section), an assembly (a JSON document of schema ion_gym.assembly/1), a
field (an .npz other than a trajectory file: field_io.read_field_meta), a
run file (.traj.npz: field_io.read_trajectory_meta) and an export (a
run's CSV). Other files are not listed; a file of a listed kind that
cannot be read is a row with its problem, never dropped. Temporary files
of a save in progress (dot-prefixed names) are skipped. The shipped
examples are scanned through their subfolders, as deck.examples does;
every other folder one level deep.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from ion_gym.engine.deckfile import (SAVE_FILE, confinement, engine_places,
                                     folder_check, folders, parse_deck,
                                     save_ending, save_name, zip_name_of,
                                     zip_words)
from ion_gym.engine.registry import CommandRefused, command

KINDS = ("deck", "assembly", "field", "run", "export")
KIND_LABEL = {"deck": "Deck", "assembly": "Assembly", "field": "Field",
              "run": "Run file", "export": "Export"}
KIND_PLURAL = {"deck": "Decks", "assembly": "Assemblies", "field": "Fields",
               "run": "Run files", "export": "Exports"}
ASSEMBLY_SCHEMA = "ion_gym.assembly/1"
# files read per folder; past it the listing says how many were left out
FILES_PER_FOLDER = 500


def _kind_of(name: str):
    """The kind a file name can be, or None for a file not listed. A
    .json file is a deck or an assembly only once read."""
    low = name.lower()
    if name.startswith("."):
        return None
    if low.endswith(".traj.npz"):
        return "run"
    if low.endswith(".npz"):
        return "field"
    if low.endswith(".json"):
        return "json"
    if low.endswith(".csv"):
        return "export"
    return None


def _action(label, command_name, args, disabled=None, *, primary=False,
            needs=()):
    """One row action: the command it runs with these arguments, or the
    reason it would refuse (disabled), and the arguments the user still
    gives (needs)."""
    return dict(label=label, command=command_name, args=args,
                disabled=disabled, primary=primary, needs=list(needs))


class _Context:
    """What every row is compared with, read once per listing."""

    def __init__(self, session):
        from ion_gym.engine.commands.session_cmds import deck_changes
        self.session = session
        self.spec = session.spec
        self.registry = session.registry
        base = session.deck_base or {}
        self.base_path = (str(Path(base["path"]).resolve())
                          if base.get("path") else None)
        self.base_how = base.get("how")
        self.n_changes = None
        if self.spec is not None and base.get("text") is not None:
            self.n_changes = deck_changes(json.loads(base["text"]),
                                          self.spec.to_dict())["n_changes"]
        self.field_key, self.field_key_why = self._key(self._field_key)
        self.geometry_key, self.geometry_key_why = self._key(
            self._geometry_key)

    def _key(self, fn):
        if self.spec is None:
            return None, "no deck is loaded"
        try:
            return fn(), None
        except (OSError, ValueError) as e:
            # the deck's key cannot be computed (a mesh it names is
            # missing): every row says so instead of claiming a match
            return None, (f"the loaded deck's key cannot be computed "
                          f"({type(e).__name__}: {e})")

    def _field_key(self):
        from ion_gym.io import field_io
        return field_io.field_key(self.spec)

    def _geometry_key(self):
        from ion_gym.io import basis_cache, fa_cache
        return fa_cache.spec_key(basis_cache.geometry_key_dict(self.spec))


def _json_row(p: Path, ctx):
    """(kind, extra) of a JSON file, or None when it is neither a deck nor
    an assembly."""
    from ion_gym.engine.display import coords_label
    from ion_gym.io.sim_spec import SymmetrySpec
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return "deck", dict(problem=f"{type(e).__name__}: {e}")
    if not isinstance(d, dict):
        return None
    if d.get("schema") == ASSEMBLY_SCHEMA:
        n = len(d.get("stages") or [])
        return "assembly", dict(label=d.get("name"), n_stages=n)
    if not isinstance(d.get("geometry"), dict):
        return None
    g = d["geometry"]
    coords = ((g.get("symmetry") or {}).get("coords") or SymmetrySpec.coords)
    try:
        cl = coords_label(coords, g.get("depth_mm"))
    except (TypeError, ValueError) as e:
        return "deck", dict(label=d.get("name"),
                            problem=f"{type(e).__name__}: {e}")
    return "deck", dict(label=d.get("name"), coords_label=cl)


IMPORT_LABEL = "Import drive groups"
IMPORT_NOTE = ("Replaces the loaded deck's RF groups and DC ladders with "
               "this deck's; every electrode's group membership is cleared, "
               "its DC kept (Undo brings them back). An imported DC ladder "
               "has no members, so the deck will not validate until "
               "electrodes are assigned to it.")
IMPORT_OWN_NOTE = ("this is the loaded deck's file: importing its groups "
                   "changes nothing but the memberships")


def _import_action(path, ctx, loaded, problem=None):
    """A deck row's Import drive groups (drive.import_groups), with its
    note: what importing this deck's groups does, or the reason it would
    refuse."""
    why = ("no deck is loaded" if ctx.spec is None else
           f"drive.import_groups would refuse: the file cannot be read "
           f"({problem})" if problem else None)
    a = _action(IMPORT_LABEL, "drive.import_groups", {"path": path}, why,
                primary=True)
    a["note"] = IMPORT_OWN_NOTE if loaded else IMPORT_NOTE
    return a


def _deck_row(row, p, extra, ctx):
    path = str(p.resolve())
    row["label"] = extra.get("label")
    loaded = path == ctx.base_path and ctx.spec is not None
    row["loaded"] = loaded
    row["import_action"] = _import_action(path, ctx, loaded,
                                          extra.get("problem"))
    if extra.get("problem"):
        return _unreadable(row, extra["problem"])
    if loaded:
        n = ctx.n_changes or 0
        how = ctx.base_how or "loaded"
        row["chip"] = dict(text="loaded", tone="info")
        why = (f"this is the loaded deck's file; opening it again drops the "
               f"{n} change{'s' if n != 1 else ''} made since it was {how}"
               if n else f"this is the loaded deck's file, unchanged since "
                         f"it was {how}")
        row["note"] = dict(text=(f"Loaded now, with {n} change"
                                 f"{'s' if n != 1 else ''} not saved; Save "
                                 f"deck writes them." if n else
                                 f"Loaded now, unchanged since it was "
                                 f"{how}."), tone="info")
        row["actions"] = [_action("Open deck", "deck.load", {"path": path},
                                  why, primary=True)]
        return row
    row["chip"] = dict(text=extra.get("coords_label") or "deck", tone="plain")
    row["note"] = dict(text=("Opening replaces the loaded deck (Undo brings "
                             "it back); the stored runs stay."
                             if ctx.spec is not None else
                             "Opening loads this deck."), tone="info")
    row["actions"] = [_action("Open deck", "deck.load", {"path": path},
                              primary=True)]
    return row


def _assembly_row(row, p, extra, ctx):
    n = extra["n_stages"]
    row["label"] = extra.get("label")
    row["chip"] = dict(text=f"{n} stage{'s' if n != 1 else ''}",
                       tone="plain")
    have = "assembly.load" in ctx.registry.names()
    row["note"] = dict(text=f"An {ASSEMBLY_SCHEMA} document of {n} "
                            f"stage{'s' if n != 1 else ''}.", tone="info")
    row["actions"] = [_action(
        "Open assembly", "assembly.load", {"path": str(p.resolve())},
        None if have else "this version has no command that opens an "
                          "assembly (assembly.load)", primary=True)]
    return row


def _unreadable(row, problem):
    row.update(problem=problem, chip=dict(text="unreadable", tone="err"),
               note=dict(text=f"Unreadable: {problem}", tone="err"),
               actions=[])
    return row


def _field_row(row, p, ctx):
    from ion_gym.io import field_io
    path = str(p.resolve())
    try:
        meta = field_io.read_field_meta(path)
    except (field_io.FieldMismatch, OSError, ValueError, KeyError) as e:
        return _unreadable(row, f"{type(e).__name__}: {e}")
    key8 = meta["key"][:8]
    row["key"] = meta["key"]
    row["label"] = (field_io.get_label(meta["key"], str(p.parent))
                    or meta["spec_name"])
    row["deck_name"] = meta["spec_name"]
    has_deck = meta["spec"] is not None
    if ctx.field_key is None:
        load_why = f"field.load would refuse: {ctx.field_key_why}"
        chip = dict(text=meta["spec_name"] or "no deck inside",
                    tone="plain" if has_deck else "warn")
        note = dict(text=(f"Key {key8}; {ctx.field_key_why}."), tone="info")
    else:
        why = field_io.key_mismatch(path, meta, ctx.field_key)
        load_why = None if why is None else f"field.load would refuse: {why}"
        if why is None:
            chip = dict(text="matches this deck", tone="ok")
            note = dict(text=(f"Key {key8} equals the loaded deck's: Load "
                              f"field reinstates it in the cache, so the "
                              f"next solve is a cache hit."), tone="ok")
        elif has_deck:
            chip = dict(text="other geometry", tone="plain")
            note = dict(text=(f"Another geometry (key {key8}, deck "
                              f"{meta['spec_name']!r}). Open deck and field "
                              f"opens its own deck and reinstates this field "
                              f"for it."), tone="info")
        else:
            chip = dict(text="no deck inside", tone="warn")
            note = dict(text=(f"No deck inside: it loads only into a deck "
                              f"with key {key8}."), tone="warn")
    open_why = None
    if not has_deck:
        try:
            field_io.read_spec_from_field(path)
        except field_io.FieldMismatch as e:
            open_why = f"field.open would refuse: {e}"
    row.update(chip=chip, note=note, actions=[
        _action("Load field", "field.load", {"path": path}, load_why,
                primary=True),
        _action("Open deck and field", "field.open", {"path": path},
                open_why),
        _action("Relabel…", "field.relabel",
                {"path": path, "directory": str(p.parent)},
                needs=("label",))])
    return row


def _run_row(row, p, ctx):
    from ion_gym.io import field_io
    path = str(p.resolve())
    try:
        meta = field_io.read_trajectory_meta(path)
    except (field_io.TrajectoryFormatError, OSError, ValueError,
            KeyError) as e:
        return _unreadable(row, f"{type(e).__name__}: {e}")
    n = len(meta.get("ion_index") or [])
    row["label"] = meta.get("label") or meta.get("spec_name")
    row["deck_name"] = meta.get("spec_name")
    row["n_ions"] = n
    if ctx.geometry_key is None:
        row["chip"] = dict(text=f"{n} ion{'s' if n != 1 else ''}",
                           tone="plain")
        row["note"] = dict(text=f"{ctx.geometry_key_why}; run.load loads "
                                f"it as it is.", tone="info")
    elif meta.get("geometry_key") == ctx.geometry_key:
        row["chip"] = dict(text="same geometry", tone="ok")
        row["note"] = dict(text=("Same geometry as the loaded deck. Load as "
                                 "run stores it as a run and makes it "
                                 "active."), tone="ok")
    else:
        row["chip"] = dict(text="other geometry", tone="plain")
        row["note"] = dict(text=("Another geometry: run.load loads it with a "
                                 "warning, and its paths are not drawn over "
                                 "this deck's metal."), tone="warn")
    row["actions"] = [_action("Load as run", "run.load", {"path": path},
                              primary=True)]
    return row


def _export_row(row, p):
    row["chip"] = dict(text="CSV", tone="plain")
    row["note"] = dict(text=("A run export (CSV, one row per recorded "
                             "step). Read by notebooks and spreadsheets; "
                             "ion_gym does not load CSV."), tone="info")
    row["actions"] = []
    return row


def _files_in(folder: dict):
    """(paths, left out) of the files to look at in one allowed folder."""
    root = Path(folder["path"])
    if not root.is_dir():
        return [], 0
    if folder["role"] == "examples":
        found = sorted(q for q in root.rglob("*") if q.is_file())
    else:
        found = sorted(q for q in root.iterdir() if q.is_file())
    found = [q for q in found if _kind_of(q.name) is not None]
    return found[:FILES_PER_FOLDER], max(0, len(found) - FILES_PER_FOLDER)


@command("files.list", query=True)
@dataclass
class List:
    """Every file of a listed kind in the allowed folders (or one of
    them), one row each: path, name, folder, kind, size in bytes, when it
    was last written (seconds since the epoch), its label, a chip saying
    whether it fits the loaded deck (text and tone: ok, info, warn, err or
    plain), a note, any problem reading it, and its actions (the command
    that opens it with its arguments, or the reason that command would
    refuse). A deck row also says whether it is the loaded deck's file
    (loaded) and carries import_action: Import drive groups
    (drive.import_groups) with its note, for the import picker; it is not
    one of the row's actions. Also the folders with their roles and the
    count of each kind. A file listed twice (a folder inside another) is
    listed once. A folder inside an allowed folder is listed one level
    deep, as the allowed folders are (the shipped examples through their
    subfolders)."""
    kind: str | None = field(default=None, metadata={
        "label": "Kind of file", "choices": KINDS,
        "choice_labels": KIND_PLURAL,
        "doc": "List only this kind; empty: every kind."})
    directory: str | None = field(default=None, metadata={
        "label": "Folder",
        "doc": "List only this folder: an allowed folder or any folder "
               "inside one; empty: every allowed folder."})

    def run(self, session):
        C = "files.list"
        all_folders = folders(session)
        chosen = all_folders
        if self.directory is not None:
            chosen = [_folder_under(C, session, all_folders, self.directory)]
        ctx = _Context(session)
        rows, seen, left_out = [], set(), []
        for fo in chosen:
            paths, n_left = _files_in(fo)
            if n_left:
                left_out.append(dict(folder=fo["label"], n=n_left))
            for p in paths:
                key = str(p.resolve())
                if key in seen:
                    continue
                seen.add(key)
                row = self._row(p, fo, ctx)
                if row is not None:
                    rows.append(row)
        order = {k: i for i, k in enumerate(KINDS)}
        rows.sort(key=lambda r: (order[r["kind"]], r["name"].lower()))
        counts = {k: sum(r["kind"] == k for r in rows) for k in KINDS}
        if self.kind is not None:
            rows = [r for r in rows if r["kind"] == self.kind]
        return dict(folders=all_folders, files=rows,
                    kinds=[dict(kind=k, label=KIND_LABEL[k],
                                plural=KIND_PLURAL[k], count=counts[k])
                           for k in KINDS],
                    left_out=left_out)

    @staticmethod
    def _row(p: Path, fo: dict, ctx):
        kind = _kind_of(p.name)
        st = p.stat()
        row = dict(path=str(p.resolve()), name=p.name, folder=fo["label"],
                   folder_path=fo["path"], read_only=fo["read_only"],
                   size_bytes=int(st.st_size), modified=float(st.st_mtime),
                   label=None, problem=None, chip=None, note=None,
                   actions=[], loaded=False, import_action=None)
        if kind == "json":
            got = _json_row(p, ctx)
            if got is None:
                return None
            kind, extra = got
            row.update(kind=kind, kind_label=KIND_LABEL[kind])
            if kind == "assembly":
                return _assembly_row(row, p, extra, ctx)
            return _deck_row(row, p, extra, ctx)
        row.update(kind=kind, kind_label=KIND_LABEL[kind])
        if kind == "field":
            return _field_row(row, p, ctx)
        if kind == "run":
            return _run_row(row, p, ctx)
        if kind == "export":
            return _export_row(row, p)
        raise ValueError(f"files.list: no row for kind {kind!r} of "
                         f"{os.fspath(p)}")


# ---------------------------------------------------------------- folders
# the endings of the files each save writes: files.folders lists the files
# of a save's endings in a folder, so a name the save would replace is in
# sight (by name only; nothing is opened)
SAVE_ENDINGS = {"deck.save": (".json",), "assembly.save": (".json",),
                "field.save": (".npz",), "run.save": (".traj.npz",),
                "run.export": (".csv", ".traj.npz"),
                "cache.export": (".npz", ".json")}
SAVE_LABEL = {"deck.save": "Save deck", "assembly.save": "Save instrument",
              "field.save": "Save solved field", "run.save": "Save run",
              "run.export": "Export run", "cache.export": "Export from the "
                                                          "field cache"}
# why New folder… waits: no folder is shown yet
PICK_FOLDER_FIRST = "open a folder first"


def _kinds_text(endings) -> str:
    """The files of a save's endings, as a sentence names them ('.csv and
    .npz files')."""
    return " and ".join(endings) + " files"


def _place_of(conf, p: Path):
    """The outermost allowed folder `p` (resolved) lies in, or None: a
    folder's path is named from there down, so Up walks to it."""
    inside = [a for a in conf.allowed if p.is_relative_to(a)]
    return min(inside, key=lambda a: len(a.parts)) if inside else None


def _sub_label(place_row: dict, p: Path) -> str:
    """A folder's label: its place's label, then its path inside it."""
    base = Path(place_row["path"])
    if p == base:
        return place_row["label"]
    return f"{place_row['label']}/{p.relative_to(base).as_posix()}"


def _place_row(places: list, place: Path) -> dict:
    """The row deckfile.folders gives for the allowed folder `place`."""
    for f in places:
        if Path(f["path"]) == place:
            return f
    raise ValueError(f"{place} is an allowed folder with no row among "
                     f"{[f['path'] for f in places]}")


def _folder_under(command, session, places, directory) -> dict:
    """The folder `directory` names, as files.list lists it: an allowed
    folder's own row, or a row of the same shape for a folder inside one
    (its label under the place's, its place's role); refused, naming the
    allowed folders by label, when it lies in none."""
    conf = confinement(session)
    want = Path(directory).resolve()
    place = _place_of(conf, want)
    if place is None:
        raise CommandRefused(command, f"{want} is not one of the allowed "
                                      f"folders or a folder inside one "
                                      f"({conf.labels()})")
    for f in places:
        if Path(f["path"]) == want:
            return f
    row = _place_row(places, place)
    writable, why = folder_check(conf, want)
    return dict(path=str(want), label=_sub_label(row, want), note=None,
                role=row["role"], read_only=conf.is_read_only(want),
                exists=want.is_dir(), writable=writable, why=why)


def _here(command, conf, places, directory) -> dict:
    """The folder files.folders shows: its path, label, the place it lies
    in, the crumbs from that place down, whether the server can write there
    (and why not; a note when it can), and Up (or why there is none)."""
    p = Path(directory).resolve()
    place = _place_of(conf, p)
    if place is None:
        raise CommandRefused(command, conf.outside_words(p))
    row = _place_row(places, place)
    crumbs, cur = [dict(label=row["label"], path=str(place))], place
    for part in p.relative_to(place).parts:
        cur = cur / part
        crumbs.append(dict(label=part, path=str(cur)))
    label = _sub_label(row, p)
    writable, why = folder_check(conf, p)
    at_place = p == place
    return dict(path=str(p), label=label, place=str(place), crumbs=crumbs,
                exists=p.is_dir(), writable=writable, why=why,
                note=_can_write(label) if writable else None,
                up=None if at_place else str(p.parent),
                up_why=(f"{label} is an allowed folder; nothing above it is "
                        f"listed") if at_place else None)


def _folder_row(conf, q: Path, here_label: str) -> dict:
    """A subfolder as the picker lists it: its name, its path (links
    followed), its label, whether it opens (a link out of the allowed
    folders does not) and whether the server can write there."""
    r = q.resolve()
    writable, why = folder_check(conf, r)
    opens = conf.allows(r)
    label = f"{here_label}/{q.name}"
    return dict(name=q.name, path=str(r), label=label, opens=opens,
                open_why=None if opens else conf.outside_words(r),
                writable=writable, why=why, note=_can_write(label)
                if writable else None)


def _can_write(label: str) -> str:
    """What a folder the server can write in says of itself."""
    return f"{label}: the server can write here."


@command("files.folders", query=True)
@dataclass
class Folders:
    """The folders a save may be pointed at, for a folder picker: places
    (the allowed folders, read-only last, each with path, label, note,
    role, read_only, exists, writable and why), and with a directory, here
    (that folder: path, label, place, crumbs from the place down, exists,
    writable, why, note, up and up_why), its folders (name, path, label,
    opens and open_why, writable, why and note; links followed, dot
    folders left out, by name), and the files there of the save's endings (for_command:
    names only, nothing opened), with files_note, empty (the sentence when
    the folder holds nothing listed), left_out and left_out_text past the
    listing limit, kinds_text and make_folder_why (why files.make_folder
    would refuse here, or None). writable is False, with why in the
    engine's words, outside the allowed folders, inside the read-only
    examples, for a file, for a folder that does not exist (the engine's
    own places excepted: the first save makes them) and for one the server
    may not write in."""
    directory: str | None = field(default=None, metadata={
        "label": "Folder",
        "doc": "The folder to show: an allowed folder or any folder inside "
               "one; empty: the allowed folders alone."})
    for_command: str | None = field(default=None, metadata={
        "label": "For the save", "choices": tuple(SAVE_ENDINGS),
        "choice_labels": SAVE_LABEL,
        "doc": "The save the folder is for: the files of its endings are "
               "listed, by name; empty: folders only."})

    def run(self, session):
        C = "files.folders"
        conf = confinement(session)
        places = folders(session)
        # for_command is one of SAVE_ENDINGS: the registry refuses any other
        # value of a fixed choice before run
        endings = (None if self.for_command is None
                   else SAVE_ENDINGS[self.for_command])
        kinds = None if endings is None else _kinds_text(endings)
        out = dict(places=places, for_command=self.for_command,
                   kinds_text=kinds, here=None, folders=[], files=[],
                   files_note=None, empty=None, left_out=0,
                   left_out_text=None, make_folder_why=PICK_FOLDER_FIRST)
        if self.directory is None:
            return out
        here = _here(C, conf, places, self.directory)
        p = Path(here["path"])
        dirs, names = self._entries(C, conf, p, here["label"], endings)
        shown_dirs = dirs[:FILES_PER_FOLDER]
        shown = names[:FILES_PER_FOLDER - len(shown_dirs)]
        left = len(dirs) + len(names) - len(shown_dirs) - len(shown)
        out.update(here=here, folders=shown_dirs, files=shown, left_out=left,
                   left_out_text=f"{left} more not listed" if left else None,
                   files_note=self._files_note(kinds, shown_dirs, shown),
                   empty=self._empty(here, kinds, shown_dirs, shown),
                   make_folder_why=here["why"])
        return out

    @staticmethod
    def _entries(command, conf, p: Path, label: str, endings) -> tuple:
        """(folder rows, file names) in `p`, each by name, case
        insensitive; dot names left out (a save in progress writes a dot
        file). A folder that does not exist yet holds nothing."""
        if not p.is_dir():
            return [], []
        try:
            entries = sorted((q for q in p.iterdir()
                              if not q.name.startswith(".")),
                             key=lambda q: q.name.lower())
        except OSError as e:
            raise CommandRefused(command, f"{p} cannot be listed: "
                                          f"{type(e).__name__}: {e}") from e
        dirs = [_folder_row(conf, q, label) for q in entries if q.is_dir()]
        names = ([] if endings is None else
                 [q.name for q in entries
                  if q.is_file() and q.name.lower().endswith(endings)])
        return dirs, names

    @staticmethod
    def _files_note(kinds, dirs, names):
        """The line over the files listed, or the line saying there are
        none (with folders listed), or None (no save named, or nothing
        listed at all: empty says so)."""
        if kinds is None:
            return None
        if names:
            return f"{kinds} here (a save of the same name replaces one)"
        if dirs:
            return f"No {kinds} here."
        return None

    @staticmethod
    def _empty(here, kinds, dirs, names):
        """The sentence for a folder that lists nothing, or None."""
        if dirs or names:
            return None
        if not here["exists"]:
            return (f"{here['label']} is not made yet; the first save into "
                    f"it makes it." if here["writable"] else here["why"])
        return (f"{here['label']} holds no folder and no {kinds}."
                if kinds is not None else f"{here['label']} holds no "
                                          f"folder.")


# the saves that write a file under a name a person gives (the others name
# their own files): files.save_name answers for these
NAMED_SAVES = tuple(dict.fromkeys(c for c, _k in SAVE_FILE))
NAMED_KINDS = tuple(sorted({k for _c, k in SAVE_FILE if k is not None}))
# the files a front end sends to this computer under a name the engine
# gives: the solved field (field.save names its own file), a file sent from
# the allowed folders ("download": its own name), and the CSV exports of the
# field layer and the PE surface (named by the command that writes them)
SENT_AS_NAMED = ("field.save", "download", "view.field",
                 "physics.pe_surface")


@command("files.save_name", query=True)
@dataclass
class SaveName:
    """The file name a save writes for a name given, before the save: name
    with the save's ending added when it lacks it (a deck or an assembly
    .json, a run's trajectory file .traj.npz, run.export's csv .csv and npz
    .traj.npz, view.capture .png, view.field_export .csv), or the reason
    the save would refuse it (a name ending in another file kind's ending,
    or an empty one), in the save's own words. Returns {for_command, kind,
    given, name, ending, what, added, problem, local} (what: the file as a
    sentence names it; added: the ending was added): name None when problem
    is not. The save itself applies the same rule (deckfile.save_name), so
    the name a front end shows is the name written.

    local: what a front end says and asks before it sends the file to this
    computer instead (deckfile.local_block: the file sent, the system Save
    dialog's type filter and id, the line with and without that dialog, the
    outcome words), None when the name is refused. The file sent is the
    named file, except: deck.save of a deck whose meshes are in the mesh
    cache sends one zip (the loaded deck's, or text's when given); field.save
    sends its field file, named by the engine (name empty), refused when the
    deck has no solved field; "download", view.field and
    physics.pe_surface send a file under the name given, as it is."""
    for_command: str = field(metadata={
        "label": "For the save", "choices": NAMED_SAVES + SENT_AS_NAMED,
        "doc": "The save the name is for; download: a file sent from the "
               "allowed folders."})
    name: str | None = field(default=None, metadata={
        "label": "File name",
        "doc": "The file name as given, without its folder; empty for "
               "field.save, which names its own file."})
    kind: str | None = field(default=None, metadata={
        "label": "Format", "choices": NAMED_KINDS,
        "doc": "run.export's format (csv or npz); empty for every other "
               "save."})
    text: str | None = field(default=None, metadata={
        "label": "Deck text",
        "doc": "deck.save of this deck text (the Deck JSON tab's): whether "
               "its meshes go with it in a zip; empty: the loaded deck's."})

    def run(self, session):
        C = "files.save_name"
        if self.for_command in SENT_AS_NAMED:
            return self._sent_as_named(session, C)
        if (self.for_command, self.kind) not in SAVE_FILE:
            raise CommandRefused(C, f"{self.for_command} takes "
                                    f"{_kinds_words(self.for_command)}; "
                                    f"got kind {self.kind!r}")
        if self.text is not None and self.for_command != "deck.save":
            raise CommandRefused(C, f"text is deck.save's deck text; "
                                    f"{self.for_command} takes none")
        given = self._given(C)
        what, ending = save_ending(self.for_command, self.kind)
        new, why = save_name(self.for_command, given, self.kind)
        return dict(for_command=self.for_command, kind=self.kind,
                    given=given, name=new, ending=ending, what=what,
                    added=new is not None and new != given,
                    problem=why,
                    local=(None if new is None
                           else self._local(session, C, new)))

    def _given(self, C) -> str:
        """The name given, refused when missing or holding a folder."""
        if self.name is None:
            raise CommandRefused(C, f"{self.for_command} needs a name")
        if "/" in self.name or "\\" in self.name:
            raise CommandRefused(C, f"name is a file name without its "
                                    f"folder; got {self.name!r}")
        return self.name

    def _local(self, session, C, new):
        """The local block of a named save's file `new`; for deck.save, the
        zip when the deck's meshes are in the mesh cache."""
        from ion_gym.engine.deckfile import local_block
        if self.for_command != "deck.save" or session.spec is None:
            # every other named save sends the named file itself; a deck
            # save with no deck loaded is refused by deck.save itself
            return local_block(self.for_command, new)
        meshes = _cached_meshes(session, C, self.text)
        if not meshes:
            return local_block(self.for_command, new)
        zip_name = zip_name_of(new)
        return local_block(self.for_command, zip_name,
                           several=zip_words(zip_name, meshes))

    def _sent_as_named(self, session, C):
        """files.save_name of a file the engine names (SENT_AS_NAMED)."""
        from ion_gym.engine.deckfile import FIELD_ONLY, local_block
        if self.kind is not None or self.text is not None:
            raise CommandRefused(C, f"{self.for_command} takes no kind and "
                                    f"no text")
        several = None
        if self.for_command == "field.save":
            if self.name is not None:
                raise CommandRefused(C, "field.save names its own file; "
                                        "give no name")
            new = _field_file_name(session, C)
            several = FIELD_ONLY
        else:
            new = self._given(C)
        return dict(for_command=self.for_command, kind=None, given=self.name,
                    name=new, ending=Path(new).suffix, what=None,
                    added=False, problem=None,
                    local=local_block(self.for_command, new,
                                      several=several))


def _cached_meshes(session, C, text):
    """The meshes deck.save would send beside the deck (deck._deck_text):
    the loaded deck's, or the deck text's when given; [] when none is in
    the mesh cache. A text that is not a readable deck is refused in
    deck.load_json's words."""
    from ion_gym.engine.commands.deck import _deck_text
    from ion_gym.engine.deckfile import uploads_folder
    spec, doc = session.spec, None
    if text is not None:
        spec, doc = parse_deck(C, text,
                               (session.deck_base or {}).get("path"))
    return _deck_text(spec, uploads_folder(session), doc=doc)[2]


def _field_file_name(session, C):
    """The name field.save sends the loaded deck's solved field under;
    refused when no deck is loaded or it has no solved field."""
    from ion_gym.io import field_io
    if session.spec is None:
        raise CommandRefused(C, "no deck is loaded")
    try:
        return field_io.field_file_name(session.spec)
    except field_io.FieldNotSolved as e:
        raise CommandRefused(C, f"nothing to save: {e}") from e


def _kinds_words(command: str) -> str:
    """The kinds `command` takes, for a refusal: 'no kind' or 'kind csv or
    npz'."""
    kinds = [k for c, k in SAVE_FILE if c == command and k is not None]
    return "no kind" if not kinds else f"kind {' or '.join(kinds)}"


def _name_problem(name: str):
    """Why `name` cannot be a new folder's name, or None."""
    if not name.strip():
        return "give the new folder a name"
    if name != name.strip():
        return (f"a folder name does not start or end with a space; got "
                f"{name!r}")
    if "/" in name or "\\" in name:
        return (f"a folder name holds no '/' or '\\' (one folder at a "
                f"time); got {name!r}")
    if name.startswith("."):
        return (f"a folder name does not start with '.' (such folders are "
                f"not listed, and '..' is the folder above); got {name!r}")
    if "\0" in name:
        return "a folder name holds no NUL character"
    return None


@command("files.make_folder", effect=True)
@dataclass
class MakeFolder:
    """Make one new folder, name, inside directory (an allowed folder or a
    folder inside one); returns its path, name and directory. Refuses an
    empty name, one with a space at either end, one holding '/' or '\\',
    one starting with '.' ('.' and '..' included: such folders are not
    listed), a name already taken there, and a directory the server may not
    write in (files.folders' words: read-only, missing, a file, its
    permissions). One of the engine's own places not made yet is made
    first."""
    directory: str = field(metadata={
        "label": "In folder",
        "doc": "The folder to make the new one in: an allowed folder or "
               "any folder inside one."})
    name: str = field(metadata={
        "label": "New folder name",
        "doc": "The new folder's name: one folder, no '/'."})

    def run(self, session):
        C = "files.make_folder"
        conf = confinement(session)
        parent = Path(self.directory).resolve()
        if not conf.allows(parent):
            raise CommandRefused(C, conf.outside_words(parent))
        bad = _name_problem(self.name)
        if bad is not None:
            raise CommandRefused(C, bad)
        writable, why = folder_check(conf, parent)
        if not writable:
            raise CommandRefused(C, why)
        if not parent.exists() and parent in engine_places():
            # one of the engine's own places, not made yet: folder_check
            # calls it writable because a save makes it, and so does this
            parent.mkdir(parents=True, exist_ok=True)
        new = parent / self.name
        taken = (f"{self.name!r} is taken in {parent}; choose another "
                 f"name")
        if new.exists() or new.is_symlink():
            raise CommandRefused(C, taken)
        try:
            new.mkdir()
        except FileExistsError as e:
            raise CommandRefused(C, taken) from e
        return dict(path=str(new), name=self.name, directory=str(parent))
