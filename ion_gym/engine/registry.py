"""The command registry: every user action is a registered command.

A command is a dataclass whose fields are its arguments and whose run()
does the work, registered under a dotted name:

    @command("drive.set_dc", invalidates=Stage.WEIGHTS, edits_deck=True)
    @dataclass
    class SetDC:
        electrode: str = field(metadata={"label": "Electrode"})
        volts: float = field(metadata={"label": "DC", "unit": "V"})

        def run(self, session):
            ...

Every argument carries a short label a front end shows for it
(metadata={"label": "Time step"}: sentence case, no unit), and
registering an argument without one refuses, naming it. Every physical
argument names its unit in field metadata
(metadata={"unit": "V"}); an argument with a fixed set of values names
them (metadata={"choices": ("csv", "npz")}), and a value outside them is
refused; it may give each value the short name a front end shows for it
(metadata={"choice_labels": {"csv": "CSV", "npz": "NumPy"}}: every choice
named, no other key), so no front end keeps its own table of those
names. An argument that names something in the loaded deck or the
session (an electrode, a stored run) names where its values come from
(metadata={"choices_from": "electrodes"}, one of engine.choices.SOURCES;
for a list, each item); those values change with the deck, so the
command, not the registry, refuses a bad one. An optional argument whose
empty value means something too long to show in a selector names a short
form of it (metadata={"empty": "mass, or ion for one mass"}); the full
meaning stays in its help text. A plain list argument names the type of
its items (metadata={"items": float}) and, when it holds a fixed number of
values, what each one is (metadata={"parts": ("x", "y", "z")}): a call
with another count, or an item of another type, refuses by name. An
argument a front end's short form shows names how it shows there
(metadata={"simple": {"label": "Energy", "sets_also": ["ke_hi"]}}: its
label there, the row it shares with others, a note, the arguments it sets
to the same value); one that is read only under a condition names it and
the reason (metadata={"applies": {"when": {"distribution": ["box"]},
"note": "box only"}}, the condition on another argument's value or on a
capability of the loaded deck); one whose short name changes with another
argument's value names those names (metadata={"label_when": {"kind":
{"aperture_plate": "Opening"}}}: the other argument has fixed choices and
each value is one of them). A list of inclusive [first, last] pairs of
whole numbers names that form (metadata={"list": "ranges"}), so a front end
writes it "0-99, 200-299" and sends the pairs. An argument a front end shows
with a note about the loaded deck names where the note is read
(metadata={"note_from": {"command": "source.set", "derived":
"total_ions"}}: the note of that deck.values derived value). A command whose arguments a front end
sets from a table of objects may carry the table's own short texts
(command(..., texts={"section": "planes that ...", "window": "..."})):
"section" says what the objects are, at the head of the table, and an
argument's name keys a note a front end shows about that argument with
the table; every text is non-empty and no other key is taken, so no front
end keeps its own words for them. A number argument with a valid range names
it (metadata={"minimum": 0.0, "maximum": 100.0}; "exclusive_minimum" or
"exclusive_maximum" for an open end, at most one bound per end): a value
outside it refuses by name, with the range and the unit. A float argument
(and each item of a float list) is always a finite number: NaN and
infinity refuse by name. The schema of each command
(names, types, units, choices, value sources, defaults) is generated from
the dataclass, as plain data (schema) or as
JSON Schema (json_schema), so every front end builds its forms and
validation from the same source. A command that cannot do what was asked raises
CommandRefused naming what did not line up; it never falls back to a
default.

Importing this module registers nothing but what it defines; the
commands themselves live in ion_gym.engine.commands.
"""
from __future__ import annotations

import dataclasses
import inspect
import math
import re
import types
import typing
from dataclasses import dataclass

from ion_gym.engine.choices import SOURCES
from ion_gym.engine.display import display_for
from ion_gym.engine.pipeline import Stage

_NAME = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")


class CommandRefused(ValueError):
    """A command could not do what was asked. The message names the
    value, the setting or the input that did not line up. `arg` is the
    name of the one argument the refusal concerns, when it concerns one,
    so a front end can show it beside that argument's field; None when it
    concerns the call as a whole or the deck."""

    def __init__(self, command: str, message: str, arg: str | None = None):
        if arg is not None and (not isinstance(arg, str) or not arg):
            raise TypeError(f"CommandRefused arg must be an argument name "
                            f"or None, got {arg!r}")
        super().__init__(f"{command}: {message}")
        self.command = command
        # the refusal without the command's name before it, for an answer
        # that already names the command (a dry run's refusals, a field)
        self.reason = message
        self.arg = arg


@dataclass(frozen=True)
class CommandSpec:
    """One registered command."""
    name: str
    args_cls: type
    invalidates: Stage | None     # earliest stage made stale; None: none
    edits_deck: bool              # the session keeps undo data for it
    doc: str                      # the full docstring, dedented

    @property
    def summary(self) -> str:
        """The docstring's first line."""
        return self.doc.splitlines()[0] if self.doc else ""
    # writes outside the session (a file, the cache); a replayed script
    # skips it unless asked, so a replay does not overwrite files. A write
    # by content address that cannot replace different bytes (field.solve's
    # field cache, deck.from_meshes' installed meshes) is not an effect.
    effect: bool = False
    # reads only: changes neither the session nor any file, so a front end
    # runs it with Session.call (not recorded) and may offer it freely
    query: bool = False
    # deletes what cannot be got back (cache entries, stored runs); a front
    # end asks before running it
    destructive: bool = False
    # runs long (a solve, a flight): a front end submits it as a job
    # (Session.submit) and reports its progress
    job: bool = False
    # a setting: a session setting (how much the session logs), which
    # changes neither the deck, a result nor a file and resets when the
    # session ends; or the viewer's preferences (prefs.*), kept in the
    # preferences file (io.preferences), which also declare effect (and
    # destructive for a delete). Either way a front end runs it with
    # Session.call and it is not recorded (a replayed script computes the
    # same without it)
    setting: bool = False
    # replaces the deck with another (a load, a field file's own deck, the
    # launch deck again): the session's deck_serial moves, so every front
    # end of the session can tell a new deck from an edit (an undo of it
    # is not a new deck)
    new_deck: bool = False
    # the short texts of the table a front end sets the command's arguments
    # from: "section" (what the objects are) and notes keyed by argument
    # name; None when the command gives none (not hashed: a mapping)
    texts: dict | None = dataclasses.field(default=None, hash=False)
    # a deck edit that takes a bool argument `dry_run` (default False): a
    # call with dry_run true answers what the edit would do and changes
    # nothing, so it runs as a query (Session.call, not recorded, no undo
    # step) and the session refuses it, restoring the deck, if the deck
    # changed under it
    dry_run: bool = False


class Registry:
    """Commands by name. One process-wide REGISTRY holds the package's
    commands; a test may build its own."""

    def __init__(self):
        self._by_name: dict[str, CommandSpec] = {}

    def register(self, spec: CommandSpec) -> None:
        if not _NAME.match(spec.name):
            raise ValueError(
                f"command name {spec.name!r} is not dotted lower_case "
                f"('namespace.action')")
        if spec.name in self._by_name:
            raise ValueError(f"command {spec.name!r} is already registered "
                             f"(by {self._by_name[spec.name].args_cls.__name__})")
        if not dataclasses.is_dataclass(spec.args_cls):
            raise TypeError(f"command {spec.name!r}: {spec.args_cls.__name__} "
                            f"is not a dataclass")
        if not callable(getattr(spec.args_cls, "run", None)):
            raise TypeError(f"command {spec.name!r}: {spec.args_cls.__name__} "
                            f"has no run(session) method")
        if spec.query and (spec.edits_deck or spec.effect or spec.destructive
                           or spec.job or spec.invalidates is not None):
            raise ValueError(f"command {spec.name!r}: a query reads only; it "
                             f"cannot also edit the deck, write, delete or "
                             f"invalidate a stage")
        if spec.setting and (spec.query or spec.edits_deck or spec.job
                             or spec.invalidates is not None):
            raise ValueError(f"command {spec.name!r}: a setting changes "
                             f"only how the session runs or the viewer's "
                             f"preferences; it cannot also be a query, edit "
                             f"the deck, run as a job or invalidate a stage")
        if spec.new_deck and not spec.edits_deck:
            raise ValueError(f"command {spec.name!r}: a command that "
                             f"replaces the deck edits it; declare "
                             f"edits_deck too")
        _check_dry_run(spec)
        _check_texts(spec)
        for f in dataclasses.fields(spec.args_cls):
            label = f.metadata.get("label")
            if not isinstance(label, str) or not label.strip():
                raise ValueError(f"command {spec.name!r}: argument "
                                 f"{f.name!r} has no label (metadata "
                                 f"'label': the short name a front end "
                                 f"shows for it); every argument needs one")
            empty = f.metadata.get("empty")
            if empty is not None:
                if not isinstance(empty, str) or not empty.strip():
                    raise ValueError(f"command {spec.name!r}: argument "
                                     f"{f.name!r} has an 'empty' that is not "
                                     f"text: {empty!r}")
                if (f.default is dataclasses.MISSING
                        and f.default_factory is dataclasses.MISSING):
                    raise ValueError(f"command {spec.name!r}: argument "
                                     f"{f.name!r} is required, so it is never "
                                     f"empty; it cannot carry an 'empty' label")
            items = f.metadata.get("items")
            if items is not None and items not in _ITEM_TYPES:
                raise ValueError(f"command {spec.name!r}: argument "
                                 f"{f.name!r} has items {items!r}; one of "
                                 f"{[t.__name__ for t in _ITEM_TYPES]}")
            parts = f.metadata.get("parts")
            if parts is not None and (
                    not isinstance(parts, (tuple, list)) or not parts
                    or not all(isinstance(p, str) and p.strip()
                               for p in parts)):
                raise ValueError(f"command {spec.name!r}: argument "
                                 f"{f.name!r} has parts {parts!r}; a "
                                 f"non-empty list of names")
            _check_list_form(spec, f, typing.get_type_hints(spec.args_cls))
            _check_note_from(spec, f)
            _check_simple(spec, f)
            _check_applies(spec, f)
            _check_label_when(spec, f)
            _check_choice_labels(spec, f)
            _check_range_metadata(spec, f)
            src = f.metadata.get("choices_from")
            if src is None:
                continue
            if src not in SOURCES:
                raise ValueError(f"command {spec.name!r}: argument "
                                 f"{f.name!r} names choice source {src!r}; "
                                 f"the sources are {list(SOURCES)}")
            if f.metadata.get("choices") is not None:
                raise ValueError(f"command {spec.name!r}: argument "
                                 f"{f.name!r} has both fixed choices and a "
                                 f"choice source; it takes one or the other")
        self._by_name[spec.name] = spec

    def get(self, name: str) -> CommandSpec:
        try:
            return self._by_name[name]
        except KeyError:
            raise CommandRefused(
                name, f"no such command; registered: "
                      f"{sorted(self._by_name)}") from None

    def names(self) -> list[str]:
        return sorted(self._by_name)

    def schema(self, name: str) -> dict:
        """The command's arguments as plain data, for building forms:
        name, label (the short name a front end shows), type, unit (or
        None), display (how to show the value:
        engine.display, or None), required, default, choices (a fixed
        list, or None), choice_labels (each choice's short name, in the
        choices' order, or None), choices_from (a source in
        engine.choices, or None), empty (the short form of what an empty
        value means, or None), parts (what each value of a fixed-length list is, or None),
        simple (how a short form shows it, or None), applies (when it is
        read, or None), range (its valid range: the bounds it has of
        minimum, exclusive_minimum, maximum and exclusive_maximum, or None)
        and doc; and the command's table texts (texts, or None)."""
        spec = self.get(name)
        hints = typing.get_type_hints(spec.args_cls)
        args = []
        for f in dataclasses.fields(spec.args_cls):
            required = (f.default is dataclasses.MISSING
                        and f.default_factory is dataclasses.MISSING)
            choices = f.metadata.get("choices")
            args.append(dict(
                name=f.name, label=f.metadata["label"],
                type=_type_name(hints[f.name]),
                unit=f.metadata.get("unit"),
                display=display_for(f.metadata), required=required,
                default=None if required else _default(f),
                choices=None if choices is None else list(choices),
                choice_labels=_choice_labels(f),
                choices_from=f.metadata.get("choices_from"),
                empty=f.metadata.get("empty"),
                parts=(None if f.metadata.get("parts") is None
                       else list(f.metadata["parts"])),
                simple=_plain(f.metadata.get("simple")),
                applies=_plain(f.metadata.get("applies")),
                range=({k: f.metadata[k] for k in _RANGE_KEYS
                        if k in f.metadata} or None),
                doc=f.metadata.get("doc", "")))
        return dict(name=spec.name, doc=spec.doc, args=args,
                    invalidates=(spec.invalidates.name.lower()
                                 if spec.invalidates is not None else None),
                    edits_deck=spec.edits_deck, effect=spec.effect,
                    query=spec.query, destructive=spec.destructive,
                    job=spec.job, setting=spec.setting,
                    texts=None if spec.texts is None else dict(spec.texts))

    def build_args(self, name: str, args: dict | None):
        """The command's argument object from plain data. Unknown and
        missing arguments refuse by name; an int is accepted for a float."""
        spec = self.get(name)
        args = dict(args or {})
        hints = typing.get_type_hints(spec.args_cls)
        fields = {f.name: f for f in dataclasses.fields(spec.args_cls)}
        unknown = sorted(set(args) - set(fields))
        if unknown:
            raise CommandRefused(name, f"unknown argument(s) {unknown}; "
                                       f"expected {sorted(fields)}")
        for fname, f in fields.items():
            if fname not in args:
                if (f.default is dataclasses.MISSING
                        and f.default_factory is dataclasses.MISSING):
                    raise CommandRefused(name, f"missing argument {fname!r}",
                                         arg=fname)
                continue
            args[fname] = _coerce(name, fname, hints[fname], args[fname])
            if isinstance(args[fname], list):
                _check_list(name, fname, f.metadata, args[fname])
            _check_range(name, fname, f.metadata, args[fname])
            choices = f.metadata.get("choices")
            if (choices is not None and args[fname] is not None
                    and args[fname] not in choices):
                raise CommandRefused(name, f"argument {fname!r} must be one "
                                           f"of {list(choices)}, got "
                                           f"{args[fname]!r}", arg=fname)
        return spec.args_cls(**args)

    def json_schema(self, name: str) -> dict:
        """The command's arguments as a JSON Schema object (draft 2020-12
        vocabulary): one property per argument with its type, default,
        enum (from choices), "x-choice-labels" (each choice's short name
        a front end shows, when the argument gives them), "x-choices-from"
        naming its value source (engine.choices; on the property itself
        for a list), "x-label" (the short name a front end shows), "x-unit"
        (the unit, when it has one), "x-display" (how a front end shows
        it, engine.display, when it has a form), "x-empty" (the short form
        of what an empty value means, for a selector), for a plain list
        "items" (its item type) and, at a fixed length, "minItems",
        "maxItems" and "x-parts" (what each value is), "x-simple" (how a
        front end's short form shows it) and "x-applies" (when it is read,
        and the reason a front end shows when it is not), "x-label-when"
        (the short name a front end shows while another argument holds a
        given value: {argument: {value: label}}), "x-list" (a list's
        written form: "ranges", with "items" the [first, last] pair),
        "x-note-from" (the deck.values derived value whose note a front end
        shows with it), the valid range
        of a number ("minimum", "exclusiveMinimum", "maximum",
        "exclusiveMaximum", when it has one), and a description
        carrying the help text and the unit; the required list; no other
        properties. Types this module does not
        model (a nested structure) are left untyped for the command's
        run() to judge, as build_args leaves them."""
        spec = self.get(name)
        hints = typing.get_type_hints(spec.args_cls)
        props, required = {}, []
        for f in dataclasses.fields(spec.args_cls):
            p = _json_type(hints[f.name])
            unit, doc = f.metadata.get("unit"), f.metadata.get("doc", "")
            desc = " ".join(s for s in (doc, f"unit: {unit}" if unit else "")
                            if s)
            if desc:
                p["description"] = desc
            # the short name a front end shows (help stays in description)
            p["x-label"] = f.metadata["label"]
            if f.metadata.get("choices") is not None:
                p["enum"] = list(f.metadata["choices"])
                if None in _json_none(hints[f.name]):
                    p["enum"].append(None)
            labels = _choice_labels(f)
            if labels is not None:
                # each value's short name, for a selector or a segmented
                # control; the meaning of each stays in the description
                p["x-choice-labels"] = labels
            if f.metadata.get("choices_from") is not None:
                p["x-choices-from"] = f.metadata["choices_from"]
            if unit:
                # the unit as data, so a client never parses it out of the
                # description (which also carries the help text)
                p["x-unit"] = unit
            display = display_for(f.metadata)
            if display is not None:
                # how to show the value; the value itself stays in `unit`
                p["x-display"] = display
            if f.metadata.get("empty") is not None:
                # what an empty value means, short enough for a selector;
                # the full meaning is in the description
                p["x-empty"] = f.metadata["empty"]
            if f.metadata.get("items") is not None:
                p["items"] = {"type": _JSON_TYPES[f.metadata["items"]]}
            if f.metadata.get("parts") is not None:
                # a fixed count: what each value is, for a front end's
                # field ("3 values: x, y, z")
                parts = list(f.metadata["parts"])
                p["minItems"] = p["maxItems"] = len(parts)
                p["x-parts"] = parts
            if f.metadata.get("simple") is not None:
                p["x-simple"] = _plain(f.metadata["simple"])
            if f.metadata.get("applies") is not None:
                p["x-applies"] = _plain(f.metadata["applies"])
            if f.metadata.get("label_when") is not None:
                p["x-label-when"] = _plain(f.metadata["label_when"])
            if f.metadata.get("list") == "ranges":
                # written "0-99, 200-299" by a front end; sent as pairs
                p["x-list"] = "ranges"
                p["items"] = {"type": "array",
                              "items": {"type": "integer", "minimum": 0},
                              "minItems": 2, "maxItems": 2}
            if f.metadata.get("note_from") is not None:
                p["x-note-from"] = dict(f.metadata["note_from"])
            for k in _RANGE_KEYS:
                if k in f.metadata:
                    # the valid range, in JSON Schema's own keywords
                    p[_RANGE_JSON[k]] = f.metadata[k]
            if (f.default is dataclasses.MISSING
                    and f.default_factory is dataclasses.MISSING):
                required.append(f.name)
            else:
                p["default"] = _default(f)
            props[f.name] = p
        out = {"type": "object", "properties": props,
               "additionalProperties": False}
        if required:
            out["required"] = required
        return out


def _default(f):
    return (f.default if f.default is not dataclasses.MISSING
            else f.default_factory())


_JSON_TYPES = {bool: "boolean", int: "integer", float: "number",
               str: "string", dict: "object", list: "array"}

# the item types a plain list argument may name (metadata "items")
_ITEM_TYPES = (float, int, str)

# a number argument's valid range (metadata), in its JSON Schema keyword
_RANGE_KEYS = ("minimum", "exclusive_minimum", "maximum", "exclusive_maximum")
_RANGE_JSON = {"minimum": "minimum", "exclusive_minimum": "exclusiveMinimum",
               "maximum": "maximum", "exclusive_maximum": "exclusiveMaximum"}

# the keys of metadata "simple": the label a short form shows, the row it
# shares with other arguments, a note beside it, and the arguments it sets
# to the same value (one Energy field setting ke_lo and ke_hi)
_SIMPLE_KEYS = ("label", "group", "note", "sets_also")


def _plain(v):
    """Metadata as plain data (tuples to lists, recursively)."""
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _check_simple(spec, f):
    simple = f.metadata.get("simple")
    if simple is None:
        return
    names = {g.name for g in dataclasses.fields(spec.args_cls)}
    bad = (not isinstance(simple, dict)
           or set(simple) - set(_SIMPLE_KEYS)
           or any(not isinstance(simple[k], str) or not simple[k].strip()
                  for k in ("label", "group", "note") if k in simple)
           or not set(simple.get("sets_also", ())) <= names - {f.name})
    if bad:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"simple {simple!r}; a dict of {_SIMPLE_KEYS}, "
                         f"texts, sets_also naming other arguments")


# the forms a list argument may be written in (metadata "list"): "ranges",
# inclusive [first, last] pairs of whole numbers, typed "0-99, 200-299"
_LIST_FORMS = ("ranges",)


def _check_list_form(spec, f, hints):
    """Refuse a list form that is not one of _LIST_FORMS, or on an
    argument that is not a list."""
    form = f.metadata.get("list")
    if form is None:
        return
    tp = hints[f.name]
    opts = [t for t in typing.get_args(tp) if t is not type(None)] or [tp]
    is_list = all(t is list or typing.get_origin(t) is list for t in opts)
    if form not in _LIST_FORMS or not is_list:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"list {form!r}; one of {list(_LIST_FORMS)}, on a "
                         f"list argument")


def _check_note_from(spec, f):
    """Refuse a note source that is not {'command': a setter's name,
    'derived': the derived value whose note it shows}."""
    src = f.metadata.get("note_from")
    if src is None:
        return
    if (not isinstance(src, dict) or set(src) != {"command", "derived"}
            or not all(isinstance(v, str) and v.strip()
                       for v in src.values())):
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"note_from {src!r}; {{'command': a setter, "
                         f"'derived': the deck.values derived value whose "
                         f"note a front end shows with it}}")


def _check_dry_run(spec):
    """Refuse a dry-run declaration on a command that edits no deck, or
    whose arguments have no bool `dry_run` that defaults to False."""
    if not spec.dry_run:
        return
    f = next((g for g in dataclasses.fields(spec.args_cls)
              if g.name == "dry_run"), None)
    hint = typing.get_type_hints(spec.args_cls).get("dry_run")
    if not spec.edits_deck or f is None or hint is not bool \
            or f.default is not False:
        raise ValueError(f"command {spec.name!r}: a dry run is declared by a "
                         f"deck edit whose arguments include dry_run: bool = "
                         f"False")


def is_dry_run(spec: CommandSpec, args: dict | None) -> bool:
    """True when a call of the command asks for its dry run: the command
    declares one and the call's dry_run is exactly True (any other value
    is left to the argument check, which refuses it by name)."""
    return spec.dry_run and (args or {}).get("dry_run") is True


def _check_texts(spec):
    """Refuse table texts that are not a mapping of "section" or an
    argument's name to a non-empty text."""
    texts = spec.texts
    if texts is None:
        return
    keys = {"section"} | {f.name for f in dataclasses.fields(spec.args_cls)}
    if (not isinstance(texts, dict) or not texts or set(texts) - keys
            or not all(isinstance(v, str) and v.strip()
                       for v in texts.values())):
        raise ValueError(f"command {spec.name!r}: texts {texts!r}; a "
                         f"non-empty text for 'section' or an argument "
                         f"({sorted(keys - {'section'})}) and no other key")


def _check_choice_labels(spec, f):
    """Refuse choice labels that do not name exactly the fixed choices,
    each with a text."""
    labels = f.metadata.get("choice_labels")
    if labels is None:
        return
    choices = f.metadata.get("choices")
    if choices is None:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"choice_labels but no fixed choices to name")
    if (not isinstance(labels, dict) or set(labels) != set(choices)
            or not all(isinstance(v, str) and v.strip()
                       for v in labels.values())):
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"choice_labels {labels!r}; a text for each of its "
                         f"choices {list(choices)} and no other key")


def _choice_labels(f):
    """The argument's choice labels in the order of its choices, or None."""
    labels = f.metadata.get("choice_labels")
    if labels is None:
        return None
    return {c: labels[c] for c in f.metadata["choices"]}


def _check_range_metadata(spec, f):
    """Refuse range metadata that is not a number, that gives both bounds
    for one end, or whose bounds leave no value."""
    given = {k: f.metadata[k] for k in _RANGE_KEYS if k in f.metadata}
    if not given:
        return
    bad = [k for k, v in given.items()
           if isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v)]
    if bad:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"range metadata {given!r}; each bound is a finite "
                         f"number")
    for a, b in (("minimum", "exclusive_minimum"),
                 ("maximum", "exclusive_maximum")):
        if a in given and b in given:
            raise ValueError(f"command {spec.name!r}: argument {f.name!r} "
                             f"has both {a!r} and {b!r}; one bound per end")
    lo = given.get("minimum", given.get("exclusive_minimum"))
    hi = given.get("maximum", given.get("exclusive_maximum"))
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"range metadata {given!r}, which no value meets")


def _range_text(metadata) -> str:
    """The valid range of an argument in words, with its unit: 'at least
    1', 'more than 0 ns', 'from 0 to 100'."""
    unit = metadata.get("unit")
    u = f" {unit}" if unit else ""
    lo_in, lo_ex = metadata.get("minimum"), metadata.get("exclusive_minimum")
    hi_in, hi_ex = metadata.get("maximum"), metadata.get("exclusive_maximum")
    if lo_in is not None and hi_in is not None:
        return f"from {lo_in:g} to {hi_in:g}{u}"
    parts = []
    if lo_in is not None:
        parts.append(f"at least {lo_in:g}{u}")
    if lo_ex is not None:
        parts.append(f"more than {lo_ex:g}{u}")
    if hi_in is not None:
        parts.append(f"at most {hi_in:g}{u}")
    if hi_ex is not None:
        parts.append(f"less than {hi_ex:g}{u}")
    return " and ".join(parts)


def _check_range(cmd, fname, metadata, value):
    """Refuse a float that is not finite (NaN, infinity), and a number
    outside the argument's range metadata, by name, with the range and the
    unit."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return
    label = metadata.get("label")
    named = f"{fname!r} ({label})" if label else repr(fname)
    has_range = any(k in metadata for k in _RANGE_KEYS)
    if isinstance(value, float) and not math.isfinite(value):
        within = f" and {_range_text(metadata)}" if has_range else ""
        raise CommandRefused(cmd, f"argument {named} must be "
                                  f"finite{within}, got {value!r}", arg=fname)
    if not has_range:
        return
    lo_in, lo_ex = metadata.get("minimum"), metadata.get("exclusive_minimum")
    hi_in, hi_ex = metadata.get("maximum"), metadata.get("exclusive_maximum")
    inside = ((lo_in is None or value >= lo_in)
              and (lo_ex is None or value > lo_ex)
              and (hi_in is None or value <= hi_in)
              and (hi_ex is None or value < hi_ex))
    if not inside:
        raise CommandRefused(cmd, f"argument {named} must be "
                                  f"{_range_text(metadata)}, got {value!r}",
                             arg=fname)


def _check_applies(spec, f):
    applies = f.metadata.get("applies")
    if applies is None:
        return
    when = applies.get("when") if isinstance(applies, dict) else None
    note = applies.get("note") if isinstance(applies, dict) else None
    if (not isinstance(when, dict) or not when
            or not all(isinstance(k, str) and isinstance(v, (list, tuple))
                       and v for k, v in when.items())
            or not isinstance(note, str) or not note.strip()
            or set(applies) - {"when", "note"}):
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"applies {applies!r}; {{'when': {{argument or "
                         f"capability: [values]}}, 'note': text}}")


def _check_label_when(spec, f):
    """label_when: {argument: {value: label}}, the short name a front end
    shows for this argument while another argument of the same command,
    one with fixed choices, holds one of those values (a station's window
    reads as the opening on an aperture plate). Refused unless the named
    argument exists, each value is one of its choices and each label is
    text."""
    lw = f.metadata.get("label_when")
    if lw is None:
        return
    shape = (f"{{argument: {{value: label}}}}, the argument one of "
             f"{spec.name!r}'s with fixed choices")
    if not isinstance(lw, dict) or not lw:
        raise ValueError(f"command {spec.name!r}: argument {f.name!r} has "
                         f"label_when {lw!r}; {shape}")
    others = {g.name: g for g in dataclasses.fields(spec.args_cls)}
    for arg, labels in lw.items():
        choices = (others[arg].metadata.get("choices")
                   if arg in others and arg != f.name else None)
        if (choices is None or not isinstance(labels, dict) or not labels
                or not all(v in choices and isinstance(t, str) and t.strip()
                           for v, t in labels.items())):
            raise ValueError(f"command {spec.name!r}: argument {f.name!r} "
                             f"has label_when {lw!r}; {shape}")


def _check_list(cmd, fname, metadata, value):
    """Refuse a list argument whose count or items do not match its
    metadata "parts" and "items", by name."""
    parts = metadata.get("parts")
    if parts is not None and len(value) != len(parts):
        raise CommandRefused(cmd, f"argument {fname!r} takes {len(parts)} "
                                  f"values ({', '.join(parts)}), got "
                                  f"{len(value)}: {value!r}", arg=fname)
    items = metadata.get("items")
    if items is None:
        return
    for v in value:
        ok = (not isinstance(v, bool)
              and (isinstance(v, (int, float)) if items is float
                   else isinstance(v, items)))
        if not ok:
            raise CommandRefused(cmd, f"argument {fname!r} takes "
                                      f"{_JSON_TYPES[items]} values, got "
                                      f"{v!r} in {value!r}", arg=fname)
        if items is float and not math.isfinite(v):
            raise CommandRefused(cmd, f"argument {fname!r} must be finite: "
                                      f"it takes finite numbers, got {v!r} "
                                      f"in {value!r}", arg=fname)


def _json_none(tp):
    """[None] when tp admits None, else []."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        return [None] if type(None) in typing.get_args(tp) else []
    return []


def _json_type(tp) -> dict:
    """JSON Schema for a field type: the simple types, list[...] and
    Optional[...] of them; {} (any) for a type not modelled."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        opts = [t for t in typing.get_args(tp) if t is not type(None)]
        inner = _json_type(opts[0]) if len(opts) == 1 else {}
        if "type" not in inner:
            return {}
        return dict(inner, type=[inner["type"], "null"])
    if origin is list:
        (item,) = typing.get_args(tp) or (None,)
        out = {"type": "array"}
        if item is not None and "type" in _json_type(item):
            out["items"] = _json_type(item)
        return out
    if tp in _JSON_TYPES:
        return {"type": _JSON_TYPES[tp]}
    return {}


def _type_name(tp) -> str:
    return getattr(tp, "__name__", None) or str(tp).replace("typing.", "")


def _coerce(cmd, fname, tp, value):
    """Check a plain value against a field's type: bool, int, float, str,
    dict, list, and Optional[...] of them. Anything else is passed
    through for the command's run() to judge."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        opts = [t for t in typing.get_args(tp) if t is not type(None)]
        if value is None:
            if len(opts) < len(typing.get_args(tp)):
                return None
            raise CommandRefused(cmd, f"argument {fname!r} may not be None",
                                 arg=fname)
        if len(opts) == 1:
            return _coerce(cmd, fname, opts[0], value)
        return value
    if tp is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CommandRefused(cmd, f"argument {fname!r} must be a number, "
                                      f"got {value!r}", arg=fname)
        return float(value)
    if tp is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise CommandRefused(cmd, f"argument {fname!r} must be an "
                                      f"integer, got {value!r}", arg=fname)
        return value
    for simple in (bool, str, dict, list):
        if tp is simple:
            if not isinstance(value, simple):
                raise CommandRefused(
                    cmd, f"argument {fname!r} must be {simple.__name__}, "
                         f"got {type(value).__name__} {value!r}", arg=fname)
            return value
    # a type this checker does not model (a nested dataclass, a Literal):
    # passed through deliberately; the command's run() validates it
    return value


REGISTRY = Registry()


def command(name: str, *, invalidates: Stage | None = None,
            edits_deck: bool = False, effect: bool = False,
            query: bool = False, destructive: bool = False,
            job: bool = False, setting: bool = False,
            new_deck: bool = False, texts: dict | None = None,
            dry_run: bool = False, registry: Registry | None = None):
    """Class decorator: register a dataclass as a command. effect: the
    command writes outside the session (a file, the cache). query: it
    reads only. destructive: it deletes what cannot be got back. job: it
    runs long and is submitted as a job. setting: it changes a session
    setting or the viewer's preferences only and is not recorded (with
    effect when it writes the preferences file or a profile file). new_deck: it replaces the deck with
    another (a load), which moves the session's deck_serial. texts: the
    short texts of the table a front end sets its arguments from. dry_run:
    a deck edit whose dry_run argument, true, answers what it would do and
    changes nothing (run as a query)."""
    def deco(cls):
        (registry or REGISTRY).register(CommandSpec(
            name=name, args_cls=cls, invalidates=invalidates,
            edits_deck=edits_deck, effect=effect, query=query,
            destructive=destructive, job=job, setting=setting,
            new_deck=new_deck, texts=texts, dry_run=dry_run,
            doc=inspect.cleandoc(cls.__doc__) if cls.__doc__ else ""))
        return cls
    return deco
