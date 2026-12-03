"""session.*: undo and redo, and the revert to the deck the session
started with, as commands so a replayed script reproduces them (each
returns what it changed in the deck); the session settings
(session.set_options, not recorded), the diagnostics report
(session.diagnostics, a query) and what the About window shows
(session.about, a query: the About texts, the version line and the
license documents)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ion_gym.engine import diagnostics as D
from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command

# changes listed in an undo or redo result; the count is always given
CHANGES_SHOWN = 20


def deck_changes(before: dict, after: dict, limit: int = CHANGES_SHOWN):
    """What differs between two decks as plain data, leaf by leaf:
    {"n_changes": N, "changes": [{"path", "before", "after"}, ...]} with
    at most `limit` changes listed. A path reads like
    'geometry.electrodes[1].V'; a list whose length differs is one
    change at its own path (its lengths are given, not its items)."""
    out: list = []

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in list(a) + [k for k in b if k not in a]:
                sub = f"{path}.{k}" if path else str(k)
                if k not in a:
                    out.append(dict(path=sub, before=None, after=b[k]))
                elif k not in b:
                    out.append(dict(path=sub, before=a[k], after=None))
                else:
                    walk(a[k], b[k], sub)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                out.append(dict(path=path, before=f"<{len(a)} items>",
                                after=f"<{len(b)} items>"))
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    walk(x, y, f"{path}[{i}]")
        elif a != b:
            out.append(dict(path=path, before=a, after=b))

    walk(before, after, "")
    return dict(n_changes=len(out), changes=out[:limit])


def _undo_or_redo(session, step):
    before = session.spec.to_dict() if session.spec is not None else {}
    step()
    return deck_changes(before, session.spec.to_dict())


@command("session.undo", invalidates=Stage.GEOMETRY)
@dataclass
class Undo:
    """Restore the deck as it was before the last deck edit. Returns what
    that changed: each differing deck field with its value before and
    after (n_changes, and the first changes)."""

    def run(self, session):
        return _undo_or_redo(session, session.undo)


@command("session.redo", invalidates=Stage.GEOMETRY)
@dataclass
class Redo:
    """Re-apply the deck edit the last undo took back. Returns what that
    changed, as session.undo does."""

    def run(self, session):
        return _undo_or_redo(session, session.redo)


@command("session.revert_launch", invalidates=Stage.GEOMETRY,
         edits_deck=True, destructive=True, new_deck=True)
@dataclass
class RevertLaunch:
    """Return to the deck the session started with, as it was then (a
    later save over its file does not change it), and drop every stored
    run, which Undo does not bring back (the deck itself can be undone).
    The launch deck's text is recorded here, so a replayed script reverts
    to the same deck. Refuses in a session that started with no deck.
    Returns the deck's name, the runs dropped and what changed in the
    deck."""
    text: str | None = field(default=None, metadata={
        "label": "Launch deck JSON",
        "doc": "The launch deck as JSON; empty: the one this session "
               "started with (recorded here)."})
    loaded_from: str | None = field(default=None, metadata={
        "label": "Loaded from",
        "doc": "The launch deck's file, against which its relative "
               "resources resolve; empty: the one this session started "
               "with."})

    def run(self, session):
        from ion_gym.engine.deckfile import confine_deck, parse_deck, set_base
        C = "session.revert_launch"
        if self.text is None:
            if session.launch is None:
                raise CommandRefused(C, "this session started with no deck, "
                                        "so there is none to go back to; "
                                        "open one from I/O")
            self.text = session.launch["text"]
            self.loaded_from = session.launch["loaded_from"]
        # the text is JSON, never a file name (SimSpec.from_json would read
        # one); on a server, the files it names lie in the allowed folders
        spec, _doc = parse_deck(C, self.text, loaded_from=self.loaded_from)
        confine_deck(session, C, spec, where="the launch deck")
        errs = spec.validate()
        if errs:
            raise CommandRefused(C, f"the launch deck {spec.name!r} is "
                                    f"refused: {errs}")
        before = session.spec.to_dict() if session.spec is not None else {}
        dropped = list(session.runs)
        session.runs.clear()
        session.active = None
        session.spec = spec
        set_base(session, self.loaded_from, "loaded")
        return dict(name=spec.name, runs_dropped=dropped,
                    **deck_changes(before, spec.to_dict()))


BUILD_LOG_HELP = (
    "Verbose: the engine prints what each build does and why (reuse or "
    "rebuild and the reason, the solver's progress, the cache) into the "
    "session's log, as source \"build\". Quiet: a build reports "
    "only its outcome. A session setting: it changes no result and is not "
    "recorded in History.")
MEMORY_LOG_HELP = (
    f"Log this server's memory every {D.MEMORY_LOG_EVERY_S:g} s into the "
    f"session's log, as source \"memory\", for catching growth "
    f"over a long session; the latest reading is in the session state. "
    f"The quantity is the process footprint on macOS (what Activity "
    f"Monitor shows) and RSS elsewhere. Diagnostic only: it records use, "
    f"it does not limit it (that is the record RAM budget). It runs on its "
    f"own thread, so it keeps recording while the engine is busy. Off by "
    f"default; a session setting, not recorded in History.")

RECORD_BUDGET_HELP = (
    "The memory a flight's trajectory record may use, in GB: the next "
    "build refuses a deck whose record would be larger, before anything "
    "is built, and warns at half of it. Empty: derived from this "
    "machine's RAM. A ceiling for this machine, not part of the deck: a "
    "session setting, not recorded in History; a server takes it at "
    "start with --record-budget-gb.")

# what each setting's value does, for the feedback line
_BUILD_LOG_SAYS = {"quiet": "a build reports only its outcome",
                   "verbose": "a build prints what it does and why, as "
                              "source \"build\""}
# the settings session.set_options sets, in the order it reports them
_SETTINGS = ("build_log", "memory_log", "record_budget_gb")


@command("session.set_options", setting=True)
@dataclass
class SetOptions:
    """Set the session's settings: the build log (quiet or verbose), the
    memory log (off or on) and the record RAM budget (GB). A session
    setting: it changes no deck, result or file, is not recorded in
    History, and resets when the server restarts. Returns the settings as
    they now are (with the record ceiling in force), which ones changed,
    and a line saying what each does. Refuses a call that sets none, and
    a budget that is not a positive, finite number of GB."""
    build_log: str | None = field(default=None, metadata={
        "label": "Build log", "choices": D.BUILD_LOG,
        "choice_labels": {"quiet": "Quiet", "verbose": "Verbose"},
        "doc": BUILD_LOG_HELP})
    memory_log: str | None = field(default=None, metadata={
        "label": "Memory log", "choices": D.MEMORY_LOG,
        "choice_labels": {"off": "Off", "on": "On"},
        "doc": MEMORY_LOG_HELP})
    record_budget_gb: float | None = field(default=None, metadata={
        "label": "Record RAM budget", "unit": "GB",
        "doc": RECORD_BUDGET_HELP})

    def run(self, session):
        from ion_gym.physics.sizing import check_record_budget_gb
        C = "session.set_options"
        if all(getattr(self, k) is None for k in _SETTINGS):
            raise CommandRefused(C, f"nothing to set: give build_log "
                                    f"{list(D.BUILD_LOG)}, memory_log "
                                    f"{list(D.MEMORY_LOG)} or "
                                    f"record_budget_gb (GB)")
        budget = None
        if self.record_budget_gb is not None:
            # checked before anything is set, so a refused call changes
            # no setting
            try:
                budget = check_record_budget_gb(self.record_budget_gb)
            except ValueError as e:
                raise CommandRefused(C, str(e)) from e
        before = session.options()
        if self.build_log is not None:
            session.build_options["verbose"] = self.build_log == "verbose"
        if self.memory_log is not None:
            session.diag.set_memory_log(self.memory_log == "on")
        if budget is not None:
            session.build_options["record_budget_gb"] = budget
        now = session.options()
        changed = [k for k in _SETTINGS if now[k] != before[k]]
        mem = ("on, a line every "
               f"{now['memory_log_every_s']:g} s, as source \"memory\""
               if now["memory_log"] == "on" else "off")
        # the record ceiling is stated when the call set the budget (the
        # session state always carries it); a log toggle's line stays short
        record = (f" Record RAM ceiling — {now['record_ceiling']['text']}."
                  if budget is not None else "")
        note = (f"Build log {now['build_log']}: "
                f"{_BUILD_LOG_SAYS[now['build_log']]}. Memory log {mem}."
                + record
                + ("" if changed else " Nothing changed: the settings "
                                      "were already these."))
        return dict(options=now, changed=changed, note=note)


@command("session.diagnostics", query=True)
@dataclass
class DiagnosticsReport:
    """The session's diagnostics report, to read and to copy into a bug
    report: versions, the deck and its file, coordinates, pipeline states
    and reasons, the field key, the settings, memory, the recent failures
    with their type and short traceback, the last log lines and the last
    History steps. Returns it as text (the report as it is copied) and as
    data. A front end's own log lines, which never reached the engine, are
    added under their own heading."""
    client_lines: list = field(default_factory=list, metadata={
        "label": "Client lines", "items": str,
        "doc": f"This front end's own log lines (its notes on reads that "
               f"failed, its error reports), one text each; the last "
               f"{D.LOG_SHOWN} are added to the report."})

    def run(self, session):
        return D.report(session, client_lines=self.client_lines)


# ---------------------------------------------------------------- about
# The documents session.about can open, in the order it offers them: id,
# label, the folder it ships in, and its file name. LICENSE and the
# third-party notices ship beside the ion_gym package (the top level of a
# checkout and of the release zip; a wheel carries LICENSE in its metadata
# only, so an installed package may have neither); the web client's
# package licenses and the font license ship in its static folder.
ABOUT_DOCUMENTS = (
    ("license", "Full license text", "top", "LICENSE"),
    ("notices", "Third-party notices", "top", "THIRD_PARTY_NOTICES.md"),
    ("web_licenses", "Web client package licenses", "static",
     "THIRD_PARTY_LICENSES.md"),
    ("inter_license", "Inter font license", "static",
     "INTER_FONT_LICENSE.txt"),
)
# the About window's links: each opens its first document, the others one
# tab away
ABOUT_LINKS = (("license", ("license",)),
               ("notices", ("notices", "web_licenses", "inter_license")))
# where each folder is, said when its file is missing
_SHIPS_IN = {
    "top": ("It ships at the top level of the release zip and of a "
            "checkout, beside the ion_gym package, not inside it."),
    "static": ("It ships with the web client's build, in the ion_gym "
               "package's web/static folder."),
}
_DOCS = {d[0]: d for d in ABOUT_DOCUMENTS}
_DOC_LABEL = {d[0]: d[1] for d in ABOUT_DOCUMENTS}
# bytes in the KB a document's size is given in
_KB = 1024


def _package_dir():
    """The folder of the ion_gym package this engine was imported from."""
    import ion_gym
    return Path(ion_gym.__file__).resolve().parent


def _about_folder(where: str):
    if where == "top":
        return _package_dir().parent
    if where == "static":
        return _package_dir() / "web" / "static"
    raise ValueError(f"about: unknown document folder {where!r}; expected "
                     f"one of {sorted(_SHIPS_IN)}")


def _about_document(doc_id: str, with_text: bool) -> dict:
    """One document as session.about gives it: id, label, file, path,
    found; when found, lines, size_kb and line (the file, its lines, its
    size and its path, the line shown above the text) and, with_text, the
    text as the file reads; when missing, why (the refusal's words)."""
    if doc_id not in _DOCS:
        raise CommandRefused("session.about", f"no document {doc_id!r}; "
                                              f"one of {list(_DOCS)}")
    _id, label, where, name = _DOCS[doc_id]
    path = _about_folder(where) / name
    out = dict(id=doc_id, label=label, file=name, path=str(path),
               found=path.is_file())
    if not out["found"]:
        out["why"] = (f"{name} is not in this installation: no file {path}. "
                      f"{_SHIPS_IN[where]}")
        return out
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        raise CommandRefused("session.about", f"{path} is not UTF-8 text "
                                              f"({e}), so it cannot be "
                                              f"shown as it reads") from e
    n = len(text.splitlines())
    size_kb = round(len(raw) / _KB, 1)
    out.update(lines=n, size_kb=size_kb,
               line=f"{name} · {n} line{'' if n == 1 else 's'} · "
                    f"{size_kb:.1f} KB · {path}")
    if with_text:
        out["text"] = text
    return out


def about_summary() -> dict:
    """session.about's answer without a document: the title, the package's
    name and its docstring's first line, the versions and their line (as
    the diagnostics report gives them), the three texts as blocks ({id,
    heading, paragraphs}), the documents ({id, label, file, path, found,
    lines, size_kb, line, why}) and the links that open them ({id, label,
    documents})."""
    import ion_gym
    head = ion_gym.__doc__.strip().splitlines()[0]
    name, _sep, tagline = head.partition(" — ")
    v = D.versions()
    blocks = [dict(id=i, heading=h, paragraphs=list(p)) for i, (h, p) in (
        ("copyright", ion_gym.COPYRIGHT),
        ("acknowledgment", ion_gym.ACKNOWLEDGMENT),
        ("license", ion_gym.LICENSE_NOTICE))]
    return dict(
        title=f"About {ion_gym.__name__}", name=name,
        tagline=tagline.rstrip("."), versions=v,
        version_line=D.version_line(v), blocks=blocks,
        documents=[_about_document(d[0], with_text=False)
                   for d in ABOUT_DOCUMENTS],
        links=[dict(id=i, label=_DOC_LABEL[docs[0]], documents=list(docs))
               for i, docs in ABOUT_LINKS])


@command("session.about", query=True)
@dataclass
class About:
    """What the About window shows: ion_gym's name and one-line
    description, the version line as the diagnostics report gives it, the
    copyright, acknowledgment and license texts, and the documents it
    opens (the full license text, the third-party notices and the two
    license files they point to), each with its file's path, lines and
    size, or why it is missing. With document: that document's text as the
    file reads, unchanged, with the line about it; refused, naming the
    path looked at, when the file is not in this installation. Needs no
    deck."""
    document: str | None = field(default=None, metadata={
        "label": "Document", "choices": tuple(d[0] for d in ABOUT_DOCUMENTS),
        "choice_labels": dict(_DOC_LABEL),
        "doc": "One document to read whole, as the file reads; empty: the "
               "About summary."})

    def run(self, session):
        if self.document is None:
            return about_summary()
        doc = _about_document(self.document, with_text=True)
        if not doc["found"]:
            raise CommandRefused("session.about", doc["why"])
        return dict(document=doc)
