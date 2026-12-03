"""The viewer's preferences file: named profiles, one of them active, each
holding a front end's preferences and its panel layout, so they stay the
same from one session to the next and every front end (the web client, the
MCP server, a desktop shell) reads and writes one set.

    <config_root>/preferences.json      (io.paths.config_root)
    {"version": 1,
     "active": "<profile id>",
     "profiles": {"<profile id>": {"name": "<shown name>",
                                   "prefs": {...} or null,
                                   "layout": {...} or null}}}

A profile id is lower-case letters, digits, '-' and '_' (made from the name
when the profile is made, and kept when it is renamed); a name is what a
person reads, unique among the profiles regardless of case. The profiles
keep the order they were made in.

What a profile holds is stored as the front end gave it: each of prefs and
layout is a JSON object of at most MAX_SECTION_BYTES, or null (nothing
saved yet: the front end's defaults apply). This module does not look
inside them. Their schema belongs to the front end that writes them (the
web client's preferences and layout records, with their own versions and
migrations, validated where they are defined, and refused there by name
when a value is not one it reads); a copy of that schema here would be a
second authority that drifts from the first. The ids inside them that
name the engine's own choices (themes, palettes, scales) are checked where
they are used: the engine refuses an unknown one by name when a request
carries it.

Reading never writes. A missing file is the start state: one profile,
DEFAULT_NAME, holding nothing, not yet on disk. A file that cannot be read
or is not a valid preferences file is reported by name (Book.problem) and
the start state stands in for it; the file is left exactly as it is, and
every write refuses, naming it, until set_aside moves it to a named backup
beside it (preferences.unreadable-<n>.json). So a file written by a newer
version, or edited by hand and broken, is never overwritten.

Writes replace the file atomically (a temporary file in the same folder,
then os.replace), so a full disk or a killed process never leaves half a
file. Two processes writing at once: the last write wins, whole.

A profile file (export_profile, read_profile_file) carries one profile, to
move it between computers or keep a copy:

    {"kind": PROFILE_KIND, "version": 1,
     "profile": {"name": ..., "prefs": ..., "layout": ...}}
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ion_gym.io import paths

FILE_NAME = "preferences.json"
VERSION = 1
DEFAULT_ID = "default"
DEFAULT_NAME = "Default"
# the largest prefs or layout object a profile keeps, as JSON text (bytes):
# the web client's records are a few KB; this bounds a file any front end
# writes, so a runaway record is refused by name rather than stored
MAX_SECTION_BYTES = 256 * 1024
# the longest profile name, in characters
MAX_NAME_CHARS = 60
# the most profiles one file keeps
MAX_PROFILES = 100
# what a profile file says it is, so an unrelated JSON file is refused by
# name on import
PROFILE_KIND = "ion_gym preference profile"
# the backup an unreadable preferences file is moved to: <stem>.unreadable-<n>
BACKUP_TAG = "unreadable"

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_BOOK_KEYS = ("version", "active", "profiles")
_PROFILE_KEYS = ("name", "prefs", "layout")
_SECTIONS = ("prefs", "layout")


class PreferencesError(ValueError):
    """A preferences file, a profile file or a value for one is not valid;
    the message names the file or the value and what did not line up."""


def preferences_path() -> Path:
    """The preferences file: config_root()'s preferences.json."""
    return paths.config_root() / FILE_NAME


def start_book() -> dict:
    """The start state: one profile, DEFAULT_NAME, holding nothing."""
    return {"version": VERSION, "active": DEFAULT_ID,
            "profiles": {DEFAULT_ID: {"name": DEFAULT_NAME, "prefs": None,
                                      "layout": None}}}


@dataclass
class Book:
    """The preferences file as read. doc: its contents, valid (the start
    state when the file is missing or has a problem); found: the file
    exists; problem: why it could not be used (None: it was read, or is
    missing); path: the file."""
    doc: dict
    found: bool
    problem: str | None
    path: Path


def read_book(path=None) -> Book:
    """The preferences file at `path` (default preferences_path()), read and
    checked. Never writes and never raises for the file's own content: a
    missing file gives the start state with found False; a file that cannot
    be read, is not UTF-8 JSON, or is not a valid preferences file gives
    the start state with the problem in words that name the file."""
    p = Path(path) if path is not None else preferences_path()
    try:
        text = p.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Book(start_book(), False, None, p)
    except (OSError, UnicodeDecodeError) as e:
        return Book(start_book(), True, f"{p} cannot be read ({e})", p)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        return Book(start_book(), True, f"{p} is not JSON ({e})", p)
    try:
        check_book(doc)
    except PreferencesError as e:
        return Book(start_book(), True, f"{p} is not a valid preferences "
                                        f"file: {e}", p)
    return Book(doc, True, None, p)


def check_book(doc) -> None:
    """Refuse (PreferencesError) a preferences document that is not valid,
    naming the first thing wrong: the keys, the version, each profile's id,
    name and sections, the names' uniqueness, the count, the active id."""
    if not isinstance(doc, dict):
        raise PreferencesError(f"the file holds {type(doc).__name__}, not "
                               f"an object")
    keys = sorted(doc)
    if keys != sorted(_BOOK_KEYS):
        raise PreferencesError(f"its keys are {keys}; a preferences file has "
                               f"exactly {list(_BOOK_KEYS)}")
    if isinstance(doc["version"], bool) or doc["version"] != VERSION:
        raise PreferencesError(f"it is version {doc['version']!r}; this "
                               f"ion_gym reads version {VERSION} (a newer "
                               f"ion_gym may have written it)")
    profiles = doc["profiles"]
    if not isinstance(profiles, dict) or not profiles:
        raise PreferencesError("'profiles' is not an object holding at least "
                               "one profile")
    if len(profiles) > MAX_PROFILES:
        raise PreferencesError(f"it holds {len(profiles)} profiles; at most "
                               f"{MAX_PROFILES}")
    seen = {}
    for pid, prof in profiles.items():
        if not _ID.match(pid):
            raise PreferencesError(f"profile id {pid!r} is not lower-case "
                                   f"letters, digits, '-' and '_' (up to 64, "
                                   f"starting with a letter or digit)")
        if not isinstance(prof, dict) or sorted(prof) != sorted(_PROFILE_KEYS):
            got = sorted(prof) if isinstance(prof, dict) else type(prof).__name__
            raise PreferencesError(f"profile {pid!r} holds {got}; a profile "
                                   f"has exactly {list(_PROFILE_KEYS)}")
        name = check_name(prof["name"], f"profile {pid!r}'s name")
        if name != prof["name"]:
            raise PreferencesError(f"profile {pid!r}'s name {prof['name']!r} "
                                   f"has spaces at an end")
        if name.casefold() in seen:
            raise PreferencesError(f"profiles {seen[name.casefold()]!r} and "
                                   f"{pid!r} are both named {name!r}")
        seen[name.casefold()] = pid
        for what in _SECTIONS:
            check_section(prof[what], f"profile {pid!r}'s {what}")
    if doc["active"] not in profiles:
        raise PreferencesError(f"the active profile {doc['active']!r} is not "
                               f"one of its profiles {list(profiles)}")


def check_name(name, what="the profile name") -> str:
    """The name with spaces at its ends removed, or PreferencesError: not
    text, empty, longer than MAX_NAME_CHARS, or holding a control
    character."""
    if not isinstance(name, str):
        raise PreferencesError(f"{what} is {type(name).__name__} "
                               f"{name!r}, not text")
    out = name.strip()
    if not out:
        raise PreferencesError(f"{what} is empty")
    if len(out) > MAX_NAME_CHARS:
        raise PreferencesError(f"{what} is {len(out)} characters; at most "
                               f"{MAX_NAME_CHARS}")
    bad = [c for c in out if ord(c) < 32 or ord(c) == 127]
    if bad:
        raise PreferencesError(f"{what} {out!r} holds a control character "
                               f"({bad[0]!r})")
    return out


def check_section(value, what) -> dict | None:
    """A profile's prefs or layout as given: None, or a JSON object of at
    most MAX_SECTION_BYTES; PreferencesError otherwise, naming `what`."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise PreferencesError(f"{what} is {type(value).__name__}, not an "
                               f"object (or null)")
    try:
        n = len(json.dumps(value, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError) as e:
        raise PreferencesError(f"{what} is not plain JSON ({e})") from e
    if n > MAX_SECTION_BYTES:
        raise PreferencesError(f"{what} is {n:,} bytes as JSON; at most "
                               f"{MAX_SECTION_BYTES:,}")
    return value


def write_book(doc: dict, path=None) -> Path:
    """Write a preferences document to `path` (default preferences_path()),
    checked first (PreferencesError, nothing written) and atomically (the
    file is whole before and after); its folder is made when missing. The
    path written."""
    from ion_gym.io.sim_spec import write_text_atomic
    check_book(doc)
    p = Path(path) if path is not None else preferences_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(p, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return p


def set_aside(path=None) -> Path:
    """Move the preferences file at `path` (default preferences_path()) to
    the first free <stem>.unreadable-<n><suffix> beside it, keeping every
    byte; the backup's path. Raises FileNotFoundError when there is no
    file to move."""
    p = Path(path) if path is not None else preferences_path()
    if not p.exists():
        raise FileNotFoundError(f"no preferences file at {p} to set aside")
    n = 1
    while True:
        backup = p.with_name(f"{p.stem}.{BACKUP_TAG}-{n}{p.suffix}")
        if not backup.exists():
            break
        n += 1
    p.rename(backup)
    return backup


def profile_id(name: str, taken) -> str:
    """A new profile's id from its name: lower-case letters and digits, the
    rest as '-', at most 40 characters ('profile' when nothing is left),
    with -2, -3, ... when the id is taken."""
    base = re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")[:40]
    base = base.strip("-") or "profile"
    out, n = base, 2
    while out in taken:
        out, n = f"{base}-{n}", n + 1
    return out


def unique_name(name: str, profiles: dict) -> str:
    """`name`, or `name (2)`, `name (3)`, ... when a profile already has it
    (regardless of case), within MAX_NAME_CHARS."""
    used = {p["name"].casefold() for p in profiles.values()}
    out, n = name, 2
    while out.casefold() in used:
        tail = f" ({n})"
        out, n = name[:MAX_NAME_CHARS - len(tail)].rstrip() + tail, n + 1
    return out


def export_profile(profile: dict) -> str:
    """One profile as a profile file's text."""
    return json.dumps({"kind": PROFILE_KIND, "version": VERSION,
                       "profile": {k: profile[k] for k in _PROFILE_KEYS}},
                      indent=1, ensure_ascii=False) + "\n"


def read_profile_file(path) -> dict:
    """The profile a profile file at `path` holds, {name, prefs, layout},
    checked; PreferencesError naming the file and what is wrong (not
    readable, not JSON, not a profile file, a bad name or section)."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        raise PreferencesError(f"{p} cannot be read ({e})") from e
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise PreferencesError(f"{p} is not JSON ({e})") from e
    if not isinstance(doc, dict) or doc.get("kind") != PROFILE_KIND:
        raise PreferencesError(f"{p} is not a preference profile file (its "
                               f"'kind' is not {PROFILE_KIND!r})")
    if sorted(doc) != ["kind", "profile", "version"]:
        raise PreferencesError(f"{p}: its keys are {sorted(doc)}; a profile "
                               f"file has exactly ['kind', 'profile', "
                               f"'version']")
    if isinstance(doc["version"], bool) or doc["version"] != VERSION:
        raise PreferencesError(f"{p} is version {doc['version']!r}; this "
                               f"ion_gym reads version {VERSION}")
    prof = doc["profile"]
    if not isinstance(prof, dict) or sorted(prof) != sorted(_PROFILE_KEYS):
        got = sorted(prof) if isinstance(prof, dict) else type(prof).__name__
        raise PreferencesError(f"{p}: its profile holds {got}; a profile "
                               f"has exactly {list(_PROFILE_KEYS)}")
    try:
        name = check_name(prof["name"], "its profile's name")
        out = {"name": name}
        for what in _SECTIONS:
            out[what] = check_section(prof[what], f"its profile's {what}")
    except PreferencesError as e:
        raise PreferencesError(f"{p}: {e}") from e
    return out
