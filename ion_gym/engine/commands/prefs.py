"""The viewer's preference profiles (io.preferences): read the profiles,
save the active one's preferences and layout, and make, rename, duplicate,
delete, switch, export and import a profile.

Every command here is a setting (registry): it changes no deck and no
result, a front end runs it with Session.call, and it is neither recorded
in History nor undoable. Each one that writes declares effect (it writes
the preferences file, or a profile file), so a read-only MCP server leaves
it out, and a path it is given is confined as a write. Each answers with
what it did in words (note) and, but for prefs.save, the profiles as
prefs.profiles gives them, so a front end shows the outcome and the active
profile's preferences from the one answer.

What a profile holds (prefs, layout) is the front end's record, stored as
given within io.preferences' size limit; the front end that wrote it
validates it when it reads it back (io.preferences says why).

The preferences file is read afresh by every command, so two front ends of
one computer see each other's changes on their next read. A file that
cannot be used is reported by name in every answer (problem), the defaults
stand in, and every write refuses until prefs.reset sets the file aside.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ion_gym.engine.registry import CommandRefused, command
from ion_gym.io import preferences as PF

PROFILE_HELP = ("The profile's id, as prefs.profiles lists it (each "
                "profile's id is beside its name).")
NAME_HELP = (f"The name shown for the profile: up to {PF.MAX_NAME_CHARS} "
             f"characters, unique among the profiles regardless of case.")
# what an exported profile file's name ends with
EXPORT_SUFFIX = ".json"


def _book(cmd: str, *, writing: bool) -> PF.Book:
    """The preferences file as read; a write refuses, naming the file and
    its problem, while the file cannot be used."""
    book = PF.read_book()
    if writing and book.problem is not None:
        raise CommandRefused(cmd, f"{book.problem}. It is kept as it is and "
                                  f"nothing is written over it; "
                                  f"prefs.reset sets it aside (it is "
                                  f"renamed, every byte kept) so a new file "
                                  f"can start")
    return book


def _write(cmd: str, book: PF.Book) -> None:
    """Write the book's document, refusing in cmd's words when it is not
    valid or the disk refuses (the file named either way)."""
    try:
        PF.write_book(book.doc, book.path)
    except PF.PreferencesError as e:
        raise CommandRefused(cmd, f"{book.path} was not written: {e}") from e
    except OSError as e:
        raise CommandRefused(cmd, f"{book.path} could not be written ({e}); "
                                  f"the file before this change is kept") \
            from e


def _profile(cmd: str, book: PF.Book, pid) -> str:
    """The id of the profile `pid` names (None: the active one); refused,
    naming the profiles, when there is none."""
    profiles = book.doc["profiles"]
    if pid is None:
        return book.doc["active"]
    if pid not in profiles:
        known = ", ".join(f"{k!r} ({v['name']})" for k, v in profiles.items())
        raise CommandRefused(cmd, f"no profile {pid!r}; the profiles are "
                                  f"{known}", arg="profile")
    return pid


def _name(cmd: str, name, book: PF.Book, *, besides=None) -> str:
    """A profile name checked (io.preferences.check_name) and not already
    another profile's (`besides`: the id it may share a name with, its
    own)."""
    try:
        out = PF.check_name(name)
    except PF.PreferencesError as e:
        raise CommandRefused(cmd, str(e), arg="name") from e
    for pid, prof in book.doc["profiles"].items():
        if pid != besides and prof["name"].casefold() == out.casefold():
            raise CommandRefused(cmd, f"profile {pid!r} is already named "
                                      f"{prof['name']!r}; choose another "
                                      f"name", arg="name")
    return out


def _room(cmd: str, book: PF.Book) -> None:
    """Refuse a new profile when the file holds the most it keeps."""
    n = len(book.doc["profiles"])
    if n >= PF.MAX_PROFILES:
        raise CommandRefused(cmd, f"there are {n} profiles, the most one "
                                  f"preferences file keeps; delete one first")


def export_path(pid: str) -> str:
    """Where Export suggests writing a profile: the outputs folder,
    <id>.profile.json."""
    from ion_gym.io.paths import outputs_dir
    return str(outputs_dir() / f"{pid}.profile{EXPORT_SUFFIX}")


def listing(book: PF.Book, note: str) -> dict:
    """The profiles as every command but prefs.save answers: file (the
    preferences file), found (it exists), problem (why it cannot be used,
    or None), active (the active profile's id), profiles ([{id, name,
    active}] in the order they were made), prefs and layout (the active
    profile's, None when it has saved none: the front end's defaults
    apply), export_path (where Export suggests writing the active profile)
    and note (what the command did)."""
    doc = book.doc
    active = doc["active"]
    prof = doc["profiles"][active]
    return dict(file=str(book.path), found=book.found, problem=book.problem,
                active=active,
                profiles=[dict(id=k, name=v["name"], active=k == active)
                          for k, v in doc["profiles"].items()],
                prefs=prof["prefs"], layout=prof["layout"],
                export_path=export_path(active), note=note)


@command("prefs.profiles", query=True)
@dataclass
class Profiles:
    """The preference profiles: the active one's preferences and layout,
    and every profile by id and name. Reads the preferences file (under
    ION_GYM_CONFIG, else ~/.ion_gym) and writes nothing. When there is no
    file yet, one profile, Default, holding nothing (the front end's
    defaults apply), with found false; when the file cannot be read or is
    not a valid preferences file, the same, with problem naming the file
    and what is wrong (the file is kept; prefs.reset sets it aside)."""

    def run(self, session):
        book = PF.read_book()
        if book.problem is not None:
            note = (f"{book.problem}. The defaults apply; changes are not "
                    f"kept until prefs.reset sets the file aside")
        elif not book.found:
            note = (f"no preferences file yet ({book.path}): the defaults "
                    f"apply, and the first change saved starts it")
        else:
            name = book.doc["profiles"][book.doc["active"]]["name"]
            note = (f"{len(book.doc['profiles'])} profile(s) in {book.path}; "
                    f"{name} is active")
        return listing(book, note)


@command("prefs.save", setting=True, effect=True)
@dataclass
class Save:
    """Save the active profile's preferences, its layout, or both, as the
    front end's own records (JSON objects, each at most 256 KB as JSON),
    replacing what the profile held. A front end saves as changes are made.
    Starts the preferences file when there is none. Refuses when neither is
    given, when one is not an object or is too large, and while the file
    cannot be used (prefs.reset). Returns the profile saved, what was saved
    and the file."""
    prefs: dict | None = field(default=None, metadata={
        "label": "Preferences",
        "doc": "The front end's preferences record, saved whole into the "
               "active profile; empty: left as it is."})
    layout: dict | None = field(default=None, metadata={
        "label": "Layout",
        "doc": "The front end's panel layout record, saved whole into the "
               "active profile; empty: left as it is."})

    def run(self, session):
        C = "prefs.save"
        if self.prefs is None and self.layout is None:
            raise CommandRefused(C, "nothing to save: give prefs, layout or "
                                    "both")
        book = _book(C, writing=True)
        active = book.doc["active"]
        prof = book.doc["profiles"][active]
        saved = []
        for what in ("prefs", "layout"):
            value = getattr(self, what)
            if value is None:
                continue        # not given: the profile keeps what it holds
            try:
                prof[what] = PF.check_section(value, what)
            except PF.PreferencesError as e:
                raise CommandRefused(C, str(e), arg=what) from e
            saved.append(what)
        _write(C, book)
        return dict(file=str(book.path), profile=active, name=prof["name"],
                    saved=saved,
                    note=f"saved {' and '.join(saved)} to {prof['name']} in "
                         f"{book.path}")


@command("prefs.new", setting=True, effect=True)
@dataclass
class New:
    """Make a new profile holding nothing (the front end's defaults apply)
    and make it the active one. Refuses a name another profile has, and
    while the preferences file cannot be used. Returns the profiles, the
    new one active."""
    name: str = field(metadata={"label": "Name", "doc": NAME_HELP})

    def run(self, session):
        C = "prefs.new"
        book = _book(C, writing=True)
        _room(C, book)
        name = _name(C, self.name, book)
        pid = PF.profile_id(name, book.doc["profiles"])
        book.doc["profiles"][pid] = {"name": name, "prefs": None,
                                     "layout": None}
        book.doc["active"] = pid
        _write(C, book)
        book.found = True
        return listing(book, f"made {name}, holding the defaults; it is the "
                             f"active profile")


@command("prefs.rename", setting=True, effect=True)
@dataclass
class Rename:
    """Rename a profile; its id stays. Refuses a name another profile has.
    Returns the profiles."""
    profile: str = field(metadata={"label": "Profile", "doc": PROFILE_HELP})
    name: str = field(metadata={"label": "New name", "doc": NAME_HELP})

    def run(self, session):
        C = "prefs.rename"
        book = _book(C, writing=True)
        pid = _profile(C, book, self.profile)
        old = book.doc["profiles"][pid]["name"]
        name = _name(C, self.name, book, besides=pid)
        book.doc["profiles"][pid]["name"] = name
        _write(C, book)
        book.found = True
        return listing(book, f"renamed {old} to {name}")


@command("prefs.duplicate", setting=True, effect=True)
@dataclass
class Duplicate:
    """Copy a profile (its preferences and layout) under a new name and make
    the copy the active profile. Returns the profiles, the copy active."""
    profile: str = field(metadata={"label": "Profile", "doc": PROFILE_HELP})
    name: str | None = field(default=None, metadata={
        "label": "Name", "empty": "<name> copy",
        "doc": NAME_HELP + " Empty: the profile's name and 'copy'."})

    def run(self, session):
        C = "prefs.duplicate"
        book = _book(C, writing=True)
        _room(C, book)
        pid = _profile(C, book, self.profile)
        src = book.doc["profiles"][pid]
        if self.name is None:
            name = PF.unique_name(f"{src['name']} copy", book.doc["profiles"])
        else:
            name = _name(C, self.name, book)
        new = PF.profile_id(name, book.doc["profiles"])
        book.doc["profiles"][new] = {"name": name, "prefs": src["prefs"],
                                     "layout": src["layout"]}
        book.doc["active"] = new
        _write(C, book)
        book.found = True
        return listing(book, f"copied {src['name']} to {name}; {name} is the "
                             f"active profile")


@command("prefs.delete", setting=True, effect=True, destructive=True)
@dataclass
class Delete:
    """Delete a profile; its preferences and layout cannot be got back
    (Export keeps a copy). Refuses the last profile. Deleting the active
    profile makes the first one left active. Returns the profiles."""
    profile: str = field(metadata={"label": "Profile", "doc": PROFILE_HELP})

    def run(self, session):
        C = "prefs.delete"
        book = _book(C, writing=True)
        pid = _profile(C, book, self.profile)
        profiles = book.doc["profiles"]
        name = profiles[pid]["name"]
        if len(profiles) == 1:
            raise CommandRefused(C, f"{name} is the only profile; one is "
                                    f"always kept (make another first, or "
                                    f"change this one)", arg="profile")
        del profiles[pid]
        note = f"deleted {name}"
        if book.doc["active"] == pid:
            book.doc["active"] = next(iter(profiles))
            note += (f"; {profiles[book.doc['active']]['name']} is now the "
                     f"active profile")
        _write(C, book)
        book.found = True
        return listing(book, note)


@command("prefs.activate", setting=True, effect=True)
@dataclass
class Activate:
    """Make a profile the active one: a front end applies its preferences
    and layout at once, and changes save to it from then on. Returns the
    profiles, with the profile's preferences and layout."""
    profile: str = field(metadata={"label": "Profile", "doc": PROFILE_HELP})

    def run(self, session):
        C = "prefs.activate"
        book = _book(C, writing=True)
        pid = _profile(C, book, self.profile)
        name = book.doc["profiles"][pid]["name"]
        if book.doc["active"] == pid and book.found:
            return listing(book, f"{name} is already the active profile")
        book.doc["active"] = pid
        _write(C, book)
        book.found = True
        return listing(book, f"{name} is the active profile")


@command("prefs.export", setting=True, effect=True)
@dataclass
class Export:
    """Write one profile to a profile file (a .json file holding its name,
    preferences and layout), to keep a copy or to import it on another
    computer. Refuses a name that does not end in .json, a file that
    exists unless replace is on, and a path inside the shipped examples.
    Returns the profiles, with the file written."""
    path: str = field(metadata={
        "label": "File",
        "doc": "The profile file to write: a path ending in .json, in an "
               "allowed folder."})
    profile: str | None = field(default=None, metadata={
        "label": "Profile", "empty": "the active profile",
        "doc": PROFILE_HELP + " Empty: the active profile."})
    replace: bool = field(default=False, metadata={
        "label": "Replace",
        "doc": "Write over a file already at the path; off: such a file is "
               "refused, and left as it is."})

    def run(self, session):
        from ion_gym.io.paths import is_shipped_example
        from ion_gym.io.sim_spec import write_text_atomic
        C = "prefs.export"
        book = PF.read_book()
        if book.problem is not None:
            raise CommandRefused(C, f"{book.problem}, so it holds no profile "
                                    f"to export (prefs.reset sets it aside)")
        pid = _profile(C, book, self.profile)
        p = Path(self.path).expanduser()
        if p.suffix.lower() != EXPORT_SUFFIX:
            raise CommandRefused(C, f"{p.name} does not end in "
                                    f"{EXPORT_SUFFIX}; a profile file is "
                                    f"JSON", arg="path")
        if is_shipped_example(p):
            raise CommandRefused(C, f"{p} is inside the shipped examples, "
                                    f"which are read-only; write under "
                                    f"another allowed folder", arg="path")
        if p.exists() and not self.replace:
            raise CommandRefused(C, f"{p} exists; turn on replace to write "
                                    f"over it, or choose another name",
                                 arg="path")
        if not p.parent.is_dir():
            raise CommandRefused(C, f"no folder {p.parent} to write "
                                    f"{p.name} in", arg="path")
        prof = book.doc["profiles"][pid]
        try:
            write_text_atomic(p, PF.export_profile(prof))
        except OSError as e:
            raise CommandRefused(C, f"{p} could not be written ({e})",
                                 arg="path") from e
        return dict(listing(book, f"exported {prof['name']} to {p}"),
                    written=str(p))


@command("prefs.import", setting=True, effect=True)
@dataclass
class Import:
    """Add the profile a profile file holds (one prefs.export wrote) and
    make it the active profile. The file is checked whole first: one that
    is not a profile file, or holds a bad name or record, is refused by
    name and nothing is added. A name another profile has gets " (2)"
    after it. Returns the profiles, the new one active."""
    path: str = field(metadata={
        "label": "File",
        "doc": "The profile file to read: one prefs.export wrote, in an "
               "allowed folder."})
    name: str | None = field(default=None, metadata={
        "label": "Name", "empty": "the file's profile name",
        "doc": NAME_HELP + " Empty: the name the file gives."})

    def run(self, session):
        C = "prefs.import"
        book = _book(C, writing=True)
        _room(C, book)
        try:
            got = PF.read_profile_file(Path(self.path).expanduser())
        except PF.PreferencesError as e:
            raise CommandRefused(C, str(e), arg="path") from e
        if self.name is None:
            name = PF.unique_name(got["name"], book.doc["profiles"])
        else:
            name = _name(C, self.name, book)
        pid = PF.profile_id(name, book.doc["profiles"])
        book.doc["profiles"][pid] = dict(got, name=name)
        book.doc["active"] = pid
        _write(C, book)
        book.found = True
        return listing(book, f"imported {name} from {self.path}; it is the "
                             f"active profile")


@command("prefs.reset", setting=True, effect=True)
@dataclass
class Reset:
    """Set aside a preferences file that cannot be used: it is renamed
    beside itself (preferences.unreadable-<n>.json, every byte kept) so a
    new file can start, holding the defaults. Refuses when the file is
    fine or missing: nothing needs setting aside. Returns the profiles
    (the defaults) and the backup's path."""

    def run(self, session):
        C = "prefs.reset"
        book = PF.read_book()
        if book.problem is None:
            state = "can be used" if book.found else "does not exist yet"
            raise CommandRefused(C, f"{book.path} {state}; there is nothing "
                                    f"to set aside")
        try:
            backup = PF.set_aside(book.path)
        except OSError as e:
            raise CommandRefused(C, f"{book.path} could not be set aside "
                                    f"({e}); it is left as it is") from e
        fresh = PF.read_book(book.path)
        return dict(listing(fresh, f"set {book.path} aside as {backup}; the "
                                   f"defaults apply, and the next change "
                                   f"saved starts a new file"),
                    backup=str(backup))
