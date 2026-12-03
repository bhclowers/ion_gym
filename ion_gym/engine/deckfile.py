"""What the file commands share (deck.save, deck.check, deck.changes,
files.list, geometry.sizing): where a deck stands against the file it came
from, where a value sits in a deck's JSON text, what a solve at a pitch
costs, and which folders a front end allows.

    value_lines(text)       {deck path: line} for every value in JSON text,
                            the paths spelled as session_cmds.deck_changes
                            spells them ('geometry.electrodes[1].dc')
    line_of_message(...)    the line a refusal or advisory names, or None
    sizing_summary(spec)    the solve size and cost (sim_build.sizing_for)
                            as plain data with its display text
    set_base(...)           record the deck as loaded or saved
    save_default(session)   where Save deck writes unless told otherwise
    uploads_folder(session) where the upload door installs meshes
    folders(session)        the allowed folders, each with its role
    folder_check(conf, p)   whether the server can write in a folder, and
                            why not
    save_folder(cmd, p)     the folder a save writes into, refused when it
                            does not exist (the engine's own places are
                            made on first use)
    save_name(cmd, name)    the file name a save writes for a name given:
                            its ending added, or why the name is refused
    save_path(...)          the same for a path, refused in the save's words
    written(*paths)         the bytes a save wrote, per file and in all
    confine_deck(...)       refuse a deck entering a confined session that
                            names files outside its allowed folders
    SentFile, send_target   a file a save sends to this computer instead of
                            writing it into a folder: written once to a
                            temporary file the front end streams and deletes
    local_block(...)        what a front end says and asks before sending a
                            save's file to this computer (the file sent, its
                            type filter, the picker id, the sentences)
    sent_words(...)         History's line for a save sent to this computer

Imports only the standard library at module level; the core is imported
inside the functions that need it.
"""
from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass
from pathlib import Path

from ion_gym.engine.registry import CommandRefused

_WS = re.compile(r"[ \t\n\r]*")
_TOKEN = re.compile(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][-+]?\d+)?"
                    r"|true|false|null|NaN|-?Infinity")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PATH_PART = re.compile(r"([^.\[\]]+)|\[(\d+)\]")

# how the solvers are named where a solve size is shown
SOLVER_LABEL = {"lu": "LU", "mg": "multigrid"}
# a solve estimate under this many seconds is shown as "< 1 s"
EST_FLOOR_S = 1.0
GB = 1024 ** 3


# ------------------------------------------------------------ JSON lines
def value_lines(text: str) -> dict:
    """{path: line} for every key and item of a JSON document (line 1 is
    the first). A key's line is where the key is written; an item's, where
    it starts. Refuses (ValueError, naming the character) text that is not
    JSON; the caller parses it with json first, so that is a defect."""
    from json.decoder import scanstring
    newlines = [i for i, c in enumerate(text) if c == "\n"]
    out: dict = {}

    def line(i):
        return bisect.bisect_left(newlines, i) + 1

    def skip(i):
        return _WS.match(text, i).end()

    def value(i, path):
        i = skip(i)
        out.setdefault(path, line(i))
        c = text[i] if i < len(text) else ""
        if c == "{":
            i = skip(i + 1)
            if text[i] == "}":
                return i + 1
            while True:
                i = skip(i)
                key_at = i
                key, i = scanstring(text, i + 1)
                sub = f"{path}.{key}" if path else key
                out.setdefault(sub, line(key_at))
                i = skip(i)
                if text[i] != ":":
                    raise ValueError(f"no ':' after key {key!r} at char {i}")
                i = skip(value(i + 1, sub))
                if text[i] == ",":
                    i += 1
                    continue
                if text[i] == "}":
                    return i + 1
                raise ValueError(f"no ',' or '}}' at char {i}")
        if c == "[":
            i = skip(i + 1)
            if text[i] == "]":
                return i + 1
            k = 0
            while True:
                i = skip(value(i, f"{path}[{k}]"))
                k += 1
                if text[i] == ",":
                    i += 1
                    continue
                if text[i] == "]":
                    return i + 1
                raise ValueError(f"no ',' or ']' at char {i}")
        if c == '"':
            return scanstring(text, i + 1)[1]
        m = _TOKEN.match(text, i)
        if m is None:
            raise ValueError(f"no JSON value at char {i}")
        return m.end()

    value(0, "")
    out.pop("", None)
    return out


def _keys_of(path: str) -> list:
    """The key names of a path, list indices left out."""
    return [m.group(1) for m in _PATH_PART.finditer(path) if m.group(1)]


def line_of_message(lines: dict, message: str):
    """The line of the value a refusal or advisory names: among the paths
    whose last key is a word of the message, the one with the most of its
    keys named there (the earliest line on a tie). None when the message
    names no key of the document: the message is then shown with no line,
    never placed on a guessed one."""
    words = set(_WORD.findall(message))
    best = None
    for path, ln in lines.items():
        keys = _keys_of(path)
        if not keys or keys[-1] not in words:
            continue
        score = sum(k in words for k in keys)
        if best is None or (score, -ln) > (best[0], -best[1]):
            best = (score, ln)
    return None if best is None else best[1]


def get_path(doc, path: str):
    """The value at a deck path ('geometry.electrodes[1].dc') of a plain
    JSON document; KeyError or IndexError naming the step that is
    missing."""
    v = doc
    for m in _PATH_PART.finditer(path):
        v = v[m.group(1)] if m.group(1) else v[int(m.group(2))]
    return v


def set_path(doc, path: str, value) -> None:
    """Set the value at a deck path of a plain JSON document in place."""
    parts = [m.group(1) if m.group(1) else int(m.group(2))
             for m in _PATH_PART.finditer(path)]
    target = doc
    for p in parts[:-1]:
        target = target[p]
    target[parts[-1]] = value


# --------------------------------------------------------------- sizing
def sizing_notes(proposal) -> list:
    """A SizingProposal's information (its notes: cost advice, never a
    warning) as a front end shows a note: [{text, tone 'info'}]."""
    return [dict(text=str(n), tone="info") for n in proposal.notes]


def sizing_summary(spec, *, min_feature_mm=None) -> dict:
    """What solving `spec` at its own pitch costs (sim_build.sizing_for):
    the grid, the nodes, the solver, the estimate (est_range_s and a range
    in est_text when the machine's solve records are far smaller than the
    grid), the bases' memory,
    the estimator's warnings and its notes (information, sizing_notes),
    with `text`, the one line a front end shows
    ('41 × 11 = 451 nodes at 0.5 mm, LU, est. < 1 s, bases 0.00 GB')."""
    from ion_gym.physics.sim_build import sizing_for
    from ion_gym.physics.sizing import fmt_time
    p = sizing_for(spec, min_feature_mm=min_feature_mm)
    dims = [int(d) for d in p.dims]
    shown = dims[:2] + [d for d in dims[2:] if d > 1]
    grid = " × ".join(str(d) for d in shown)

    def timed(s):
        return f"< {EST_FLOOR_S:g} s" if s < EST_FLOOR_S else fmt_time(s)

    est = float(p.est_solve_s)
    est_text = timed(est)
    # the records far smaller than the grid: the estimate names its range
    # (sizing.solve_seconds)
    rng = (None if p.est_range_s is None
           else [float(p.est_range_s[0]), float(p.est_range_s[1])])
    if rng is not None:
        est_text += f" (range {timed(rng[0])} to {timed(rng[1])})"
    solver = SOLVER_LABEL[p.solver]
    mem = f"{p.mem_bases_bytes / GB:.2f} GB"
    cells = (None if not min_feature_mm
             else float(min_feature_mm) / float(p.pitch))
    return dict(
        pitch_mm=float(p.pitch), dims=dims, grid_text=grid,
        n_nodes=int(p.n_voxels), n_nodes_solved=int(p.n_voxels_solved),
        solver=p.solver, solver_label=solver, est_solve_s=est,
        est_range_s=rng, est_text=est_text, rate_note=p.rate_note,
        mem_bases_bytes=int(p.mem_bases_bytes), mem_bases_text=mem,
        n_electrodes=int(p.n_electrodes), fold=p.fold,
        mirror_stored=p.mirror_stored,
        min_feature_mm=(None if not min_feature_mm
                        else float(min_feature_mm)),
        min_feature_cells=cells, warnings=list(p.warnings),
        notes=sizing_notes(p),
        text=(f"{grid} = {int(p.n_voxels):,} nodes at {float(p.pitch):g} mm, "
              f"{solver}, est. {est_text}, bases {mem}"))


# ----------------------------------------------------------- deck base
def set_base(session, path, how: str) -> None:
    """Record the loaded deck as it is now as the one deck.changes compares
    against: `how` it got there ('loaded' or 'saved') and the file (None
    for a deck given as text with no file)."""
    if how not in ("loaded", "saved"):
        raise ValueError(f"set_base: how must be 'loaded' or 'saved', got "
                         f"{how!r}")
    session.deck_base = dict(text=session.spec.to_json(),
                             path=(None if path is None else str(path)),
                             how=how)


def confinement(session):
    """The session's allowed folders: the front end's own, else the
    defaults a server starts with (engine.confine)."""
    from ion_gym.engine.confine import Confinement
    return (session.allowed if session.allowed is not None
            else Confinement.default())


def uploads_folder(session) -> Path:
    """The folder the front end's upload door installs meshes in
    (Session.uploads: the web server's uploads folder); without one, the
    uploads folder's 'decks' (io.paths.uploads_dir), where the web server
    installs them by default. Staged meshes, the meshes of a deck made
    from them and an uploaded deck's meshes all live there: deck.save
    treats a deck reading this folder as one whose meshes are in the
    mesh cache."""
    if session.uploads is not None:
        return Path(session.uploads)
    from ion_gym.io.paths import uploads_dir
    return Path(uploads_dir("decks"))


def confine_deck(session, command: str, spec, where: str = "the deck"):
    """Refuse, in `command`'s name, a deck entering a confined session (a
    server set session.allowed: the web or MCP server) that names a file
    outside its allowed folders inside its own JSON (engine.confine.
    deck_files: the STL meshes, source.births_file, import_path). Called
    before anything reads those files. A session no server confines (the
    library, notebooks, the CLI: allowed is None) takes decks from
    the user's own disk as they are."""
    if session.allowed is not None:
        session.allowed.check_deck(command, spec, where=where)


def _slug_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "_", (name or "deck").strip()).strip("_")
    return (s or "deck") + ".json"


def save_default(session, suffix: str = "") -> dict:
    """Where Save deck writes unless told otherwise: the folder of the
    deck's own file (as last loaded or saved) when that folder is allowed
    and is not inside the shipped examples, which are read-only; else the
    outputs folder. The name is the file's own, else the deck's name, with
    `suffix` before its .json (the deck text's '_edited', so its default
    is never the loaded deck's own file). Returns {folder, name, path,
    why}."""
    from ion_gym.io.paths import is_shipped_example, outputs_dir
    conf = confinement(session)
    base = session.deck_base or {}
    src = base.get("path")
    name = (Path(src).name if src else
            _slug_name(session.spec.name if session.spec else "deck"))
    if suffix:
        name = Path(name).stem + suffix + ".json"
    if src is not None:
        folder = Path(src).resolve().parent
        if is_shipped_example(folder):
            why = ("the deck came from the shipped examples, which are "
                   "read-only: the outputs folder instead")
        elif not any(folder.is_relative_to(a) for a in conf.allowed):
            why = (f"the deck's folder {folder} is not an allowed folder: "
                   f"the outputs folder instead")
        else:
            return dict(folder=str(folder), name=name,
                        path=str(folder / name), why="the deck's own folder")
    else:
        why = "the deck has no file: the outputs folder"
    out = Path(outputs_dir()).resolve()
    return dict(folder=str(out), name=name, path=str(out / name), why=why)


# -------------------------------------------------------------- folders
# what a place's note says: the folder of the deck the front end started
# with, and a folder nothing may be written to
LAUNCH_NOTE = "the launch deck's folder"
READ_ONLY_NOTE = "read-only"


def engine_places() -> list:
    """The folders the engine writes to by itself (the saved fields, the
    saved trajectories, the outputs folder), resolved: each is made on its
    first use, so a save into one that does not exist yet is not refused."""
    from ion_gym.io import paths
    return [Path(fn()).resolve() for fn in (paths.fields_dir,
                                            paths.trajectories_dir,
                                            paths.outputs_dir)]


def no_folder_words(folder) -> str:
    """Why a save into `folder` is refused: there is no such folder. One
    wording for every save (deck.save, assembly.save, run.save, run.export,
    field.save, cache.export, view.field_export) and for files.folders'
    check."""
    return f"no folder {folder}; choose an existing folder"


def save_folder(command: str, folder) -> Path:
    """The folder a save writes into, as given: refused in `command`'s
    words (no_folder_words) when it is not an existing folder, except one of
    the engine's own places (engine_places), which is made on first use.
    A typo in a folder name is never turned into a new folder."""
    p = Path(folder)
    if p.is_dir():
        return p
    if not p.exists() and p.resolve() in engine_places():
        p.mkdir(parents=True, exist_ok=True)
        return p
    raise CommandRefused(command, no_folder_words(p))


# ---------------------------------------------------------- file endings
# The file each save writes from a name it is given, by (command, kind):
# what the file is called in a sentence, and the ending it is written with.
# Only run.export has kinds (its format); the others take kind None. A name
# without the ending gets it, so a typed "myrun" is written as
# myrun.traj.npz and I/O › Files lists it as what it is.
SAVE_FILE = {
    ("deck.save", None): ("a deck file", ".json"),
    ("assembly.save", None): ("an assembly file", ".json"),
    ("run.save", None): ("a trajectory file", ".traj.npz"),
    ("run.export", "csv"): ("a run's CSV export", ".csv"),
    ("run.export", "npz"): ("a trajectory file", ".traj.npz"),
    ("view.capture", None): ("a view capture", ".png"),
    ("view.field_export", None): ("a field export", ".csv"),
}
# Every ending a file the engine writes or lists carries, longest first (a
# trajectory file's .traj.npz before .npz). A name ending in one of them
# other than the save's own is refused, not given a second ending: "run.csv"
# saved as a trajectory file would become run.csv.traj.npz, which reads as
# a CSV to a person, and an npz named .csv would be listed as an export.
KNOWN_ENDINGS = (".traj.npz", ".field.npz", ".npz", ".json", ".csv", ".png")


def save_ending(command: str, kind=None) -> tuple:
    """(what the file is called, its ending) for `command`'s file of
    `kind` (run.export's format; None for the others). Raises ValueError
    for a pair SAVE_FILE does not hold: the caller passed a command that
    names no file of that kind."""
    try:
        return SAVE_FILE[(command, kind)]
    except KeyError:
        raise ValueError(f"no file ending is recorded for {command!r} of "
                         f"kind {kind!r}; recorded: {sorted(SAVE_FILE)}") \
            from None


def save_name(command: str, name: str, kind=None) -> tuple:
    """(the file name `command` writes for `name`, None) or (None, why it
    is refused). A name ending in the save's ending (any case) is kept as
    given; one ending in another of KNOWN_ENDINGS is refused, naming the
    ending expected; any other gets the ending appended."""
    what, ending = save_ending(command, kind)
    if not name.strip():
        return None, f"give {what} a name"
    low = name.lower()
    if low.endswith(ending):
        return name, None
    other = next((e for e in KNOWN_ENDINGS if low.endswith(e)), None)
    if other is not None:
        return None, (f"{what} ends in {ending}; {name!r} ends in {other}, "
                      f"another kind of file's ending: end the name in "
                      f"{ending}, or leave the ending off and {command} adds "
                      f"it")
    return name + ending, None


def save_path(session, command: str, path, kind=None) -> Path:
    """The file `command` writes for `path`: its name as save_name gives it,
    in the same folder; refused in `command`'s words when save_name refuses
    the name. On a confined session (a server) a name the ending changed is
    checked again as the dispatcher checked the path given: the file it
    names may be a link out of the allowed folders, or lie in a read-only
    one."""
    p = Path(path)
    new, why = save_name(command, p.name, kind)
    if why is not None:
        raise CommandRefused(command, why)
    out = p.with_name(new)
    conf = getattr(session, "allowed", None)
    if out != p and conf is not None:
        if not conf.allows(out):
            raise CommandRefused(command, conf.outside_words(out.resolve()))
        if conf.is_read_only(out):
            raise CommandRefused(command, conf.read_only_words(out.resolve()))
    return out


def written(*paths) -> dict:
    """What a save wrote, measured on disk: n_bytes, the total of every file
    (None entries skipped), and written, [{path, n_bytes}] per file, the
    file the save is named for first."""
    rows = [dict(path=str(p), n_bytes=int(Path(p).stat().st_size))
            for p in paths if p is not None]
    return dict(n_bytes=sum(r["n_bytes"] for r in rows), written=rows)


# ------------------------------------------------- sent to this computer
# A save asked for no folder sends its file to this computer: the browser
# saves it where the person chooses, and the engine never learns where.
# Small saves return their bytes; a save whose file is large or made of
# several files (a solved field, a run's trajectory file, a deck with its
# meshes in one zip) writes it once to a temporary file in the session's
# send folder and returns a SentFile, which the front end streams from disk
# and deletes once sent. Either way the result's `data` holds it.
@dataclass(frozen=True)
class SentFile:
    """A temporary file a save made to send: where it is (path), the name
    it is sent under (filename) and its size (n_bytes)."""
    path: str
    filename: str
    n_bytes: int


# the start of every temporary file's name in the send folder, so a front
# end cleaning the folder touches only these
SEND_PREFIX = "send_"


def send_folder(session) -> Path:
    """The folder a save writes its temporary SentFile into: the front
    end's own (Session.sends: the web server's download folder), else the
    engine's download folder (io.paths.downloads_dir). Made when missing."""
    from ion_gym.io.paths import downloads_dir
    folder = Path(session.sends if session.sends is not None
                  else downloads_dir())
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def send_target(session, ending: str) -> Path:
    """A new, empty temporary file in the send folder whose name ends in
    `ending` (the file type shows in a listing of the folder)."""
    import os
    import tempfile
    fd, p = tempfile.mkstemp(prefix=SEND_PREFIX, suffix=ending,
                             dir=send_folder(session))
    os.close(fd)
    return Path(p)


def sent_file(path, filename: str) -> SentFile:
    """The SentFile of a temporary file a save has written, sent as
    `filename`, its size measured on disk."""
    return SentFile(path=str(path), filename=str(filename),
                    n_bytes=int(Path(path).stat().st_size))


# The type a system Save dialog's filter names, by a file's ending (the
# longest that fits, as KNOWN_ENDINGS orders them), and the media type the
# filter is declared with, by its last ending (the filter matches that one:
# .npz for a .traj.npz).
FILE_TYPE = {".traj.npz": "ion_gym trajectory file",
             ".field.npz": "ion_gym field", ".npz": "NumPy archive",
             ".json": "JSON document", ".csv": "Comma-separated values",
             ".png": "PNG image", ".zip": "Zip archive"}
# a .json file a save writes is a deck or an assembly; elsewhere (a file
# sent from the allowed folders) it is named by its ending only
SAVE_TYPE = {("deck.save", ".json"): "ion_gym deck",
             ("assembly.save", ".json"): "ion_gym assembly"}
MEDIA_TYPE = {".npz": "application/octet-stream", ".json": "application/json",
              ".csv": "text/csv", ".png": "image/png",
              ".zip": "application/zip"}
# what a file of no ending above is called, and its media type
OTHER_TYPE = ("File", "application/octet-stream")
# The system Save dialog remembers the folder it last saved into per id:
# one id per kind of save, so a deck goes where decks went last and a run's
# export where exports went. "download" is a file sent from the allowed
# folders (I/O › Files).
PICKER_ID = {"deck.save": "ion_gym_deck", "assembly.save": "ion_gym_instrument",
             "field.save": "ion_gym_field", "run.save": "ion_gym_run",
             "run.export": "ion_gym_export", "view.field": "ion_gym_export",
             "physics.pe_surface": "ion_gym_export",
             "download": "ion_gym_files"}

# The words a front end shows around a file sent to this computer. The
# engine cannot see the browser, so it gives both sentences (with the
# system's Save dialog, and without it) and the front end picks one by the
# feature it finds; the other words name the outcomes.
TO_COMPUTER = "to this computer"
SAVED_HEAD = "Saved to this computer"
SAVED_TEXT = "in the folder you chose."
HANDED_HEAD = "Handed to the browser"
HANDED_TEXT = ("is the browser's now: its downloads list shows the progress "
               "and where it went.")
REFUSED_HEAD = "Not saved: this computer refused the write"
REFUSED_LEAD = "The folder you chose cannot be written. The browser says:"
REFUSED_TAIL = "Nothing was written; choose another folder."


def file_type(command: str, name: str) -> tuple:
    """(what the type filter calls the file, its last ending, its media
    type) for the file `name` that `command` sends."""
    low = name.lower()
    ending = next((e for e in FILE_TYPE if low.endswith(e)), None)
    last = Path(name).suffix.lower()
    if ending is None:
        what, media = OTHER_TYPE
        return what, last, media
    what = SAVE_TYPE.get((command, ending), FILE_TYPE[ending])
    return what, last, MEDIA_TYPE[last]


def local_block(command: str, sends: str, several=None) -> dict:
    """What a front end says and asks before it sends `command`'s file,
    named `sends`, to this computer: sends; description, ending and
    media_type, the system Save dialog's type filter; picker_id (one per
    kind of save, PICKER_ID); with_picker and without_picker, the line
    before the click when the browser has the system Save dialog and when
    it does not, and picker_refused, when it has one but would not open it;
    several, what one file stands for when the save writes several (None
    otherwise); and the outcome words (saved, saved_text, handed,
    handed_text, refused_head, refused_lead, refused_tail, history)."""
    if command not in PICKER_ID:
        raise ValueError(f"no picker id is recorded for {command!r}; "
                         f"recorded: {sorted(PICKER_ID)}")
    what, ending, media = file_type(command, sends)
    return dict(
        sends=sends, description=what, ending=ending, media_type=media,
        picker_id=PICKER_ID[command],
        with_picker=(f"Opens your system's Save dialog with {sends}; you "
                     f"choose the folder. The engine never learns where it "
                     f"went."),
        without_picker=(f"This browser saves {sends} to its Downloads "
                        f"folder, or asks where, depending on its "
                        f"settings."),
        picker_refused=(f"This browser has a Save dialog but would not open "
                        f"it here, so it saves {sends} to its Downloads "
                        f"folder, or asks where, depending on its "
                        f"settings."),
        several=several, saved=SAVED_HEAD, saved_text=SAVED_TEXT,
        handed=HANDED_HEAD, handed_text=HANDED_TEXT,
        refused_head=REFUSED_HEAD, refused_lead=REFUSED_LEAD,
        refused_tail=REFUSED_TAIL, history=TO_COMPUTER)


def sent_words(filename: str, n_bytes: int) -> str:
    """History's line for a save sent to this computer: what was sent and
    its size, never a folder (the engine does not learn it)."""
    from ion_gym.engine.commands.cache import size_text
    return f"{TO_COMPUTER}: {filename} ({size_text(n_bytes)})"


# the argument naming a file sent to this computer (deck.save,
# assembly.save, run.save and run.export share it)
FILENAME_ARG = {
    "label": "File name",
    "doc": "The name the file is sent to this computer under, without a "
           "folder (its ending added when it lacks it); empty: the engine's "
           "own name for it. Only for a file sent, not one written into a "
           "folder."}


def sent_name(command: str, filename, sending: bool, default,
              kind=None):
    """The name `command`'s file is sent to this computer under: `filename`
    with the save's ending added (save_name, refused as a save into a folder
    refuses it, and a folder part refused by name), or `default` when no
    filename is given. A filename when nothing is sent (`sending` False: a
    path names the file) is refused."""
    if filename is None:
        return default
    if not sending:
        raise CommandRefused(command, "filename names a file sent to this "
                                      "computer; with a path, the path names "
                                      "the file")
    if "/" in filename or "\\" in filename:
        raise CommandRefused(command, f"filename is a file name without a "
                                      f"folder; got {filename!r}")
    new, why = save_name(command, filename, kind)
    if why is not None:
        raise CommandRefused(command, why)
    return new


# what one file stands for when a save would write several (said before
# the click and in the result's notes)
FIELD_ONLY = ("Sends the field file only: it carries its deck, so I/O opens "
              "it alone. Save also writes the deck JSON beside it.")


def zip_name_of(json_name: str) -> str:
    """The zip a deck with its meshes is sent in, named for the deck's
    file: 'quad.json' -> 'quad.zip'."""
    return Path(json_name).stem + ".zip"


def zip_words(zip_name: str, meshes) -> str:
    """The line for a deck sent as one zip with its meshes."""
    n = len(meshes)
    return (f"Sends one zip, {zip_name}: the deck JSON and its {n} "
            f"mesh{'es' if n != 1 else ''}, laid out as Save writes them "
            f"beside each other.")


def folder_check(conf, folder) -> tuple:
    """(writable, why) of a folder a save may be pointed at, under the
    confinement `conf`: why is None when the server can write there, else
    the reason in the engine's words: outside the allowed folders, inside
    the read-only examples, a file and not a folder, no folder (one of the
    engine's own places not made yet is writable: the first save makes
    it), or not writable by the server's own permissions."""
    import os
    p = Path(folder).resolve()
    if not conf.allows(p):
        return False, conf.outside_words(p)
    if conf.is_read_only(p):
        return False, conf.read_only_words(p)
    if p.exists() and not p.is_dir():
        return False, f"{p} is a file, not a folder; choose a folder"
    if not p.exists():
        if p in engine_places():
            return True, None
        return False, no_folder_words(p)
    if not os.access(p, os.W_OK | os.X_OK):
        return False, (f"{p} is not writable by the server (its "
                       f"permissions); choose another folder")
    return True, None


def folders(session) -> list:
    """The allowed folders as [{path, label, note, role, read_only, exists,
    writable, why}], read-only last: role is 'examples', 'fields',
    'trajectories', 'outputs', 'launch' (the folder of the deck the front
    end started with) or 'allowed' (one the front end added, such as the
    uploads folder or --allow-dir). The label is the path under the output
    root when it lies there (engine.confine.place_label); the note says
    what else a person should know of it (LAUNCH_NOTE, READ_ONLY_NOTE), or
    is None. writable and why: folder_check."""
    from ion_gym.engine.confine import place_label
    from ion_gym.io import paths
    conf = confinement(session)
    roles = {}
    for role, fn in (("examples", paths.examples_dir),
                     ("fields", paths.fields_dir),
                     ("trajectories", paths.trajectories_dir),
                     ("outputs", paths.outputs_dir)):
        roles[Path(fn()).resolve()] = role
    launch = (session.launch or {}).get("loaded_from")
    launch_dir = Path(launch).resolve().parent if launch else None
    out = []
    for a in conf.ordered():
        role = roles.get(a) or ("launch" if a == launch_dir else "allowed")
        ro = conf.is_read_only(a)
        notes = ([LAUNCH_NOTE] if role == "launch" else []) + (
            [READ_ONLY_NOTE] if ro else [])
        writable, why = folder_check(conf, a)
        out.append(dict(path=str(a), label=place_label(a),
                        note="; ".join(notes) or None, role=role,
                        read_only=ro, exists=a.is_dir(), writable=writable,
                        why=why))
    return out


def need_deck(session, command: str):
    if session.spec is None:
        raise CommandRefused(command, "no deck is loaded")
    return session.spec


def text_or_path(command: str, text, path) -> tuple:
    """(text, path) of a command that takes a deck as text or as a file:
    exactly one of them. Refuses both, neither, and a path that is not a
    readable file, by name."""
    if (text is None) == (path is None):
        raise CommandRefused(command, "give the deck as text or as a path, "
                                      "exactly one of them")
    if path is None:
        return text, None
    p = Path(path)
    if not p.is_file():
        raise CommandRefused(command, f"no deck file at {p}")
    try:
        return p.read_text(encoding="utf-8"), str(p)
    except (OSError, UnicodeDecodeError) as e:
        raise CommandRefused(command, f"{p} cannot be read as UTF-8 text: "
                                      f"{e}") from e


def parse_deck(command: str, text: str, loaded_from=None):
    """(spec, document) of a deck given as text; refuses, in deck.load_json's
    words, text that is not a readable deck. Validation is the caller's."""
    from ion_gym.io.sim_spec import SimSpec
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise CommandRefused(command,
                             f"the text is not a readable deck: {e}") from e
    if not isinstance(doc, dict):
        raise CommandRefused(command, f"the text is not a readable deck: a "
                                      f"deck is a JSON object, got "
                                      f"{type(doc).__name__}")
    try:
        spec = SimSpec.from_dict(doc)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        # a section of the wrong shape: SimSpec.from_dict's own error,
        # named, as the refusal Apply would meet
        raise CommandRefused(command, f"the text is not a readable deck: "
                                      f"{type(e).__name__}: {e}") from e
    if loaded_from is not None:
        spec._loaded_from = loaded_from
    return spec, doc
