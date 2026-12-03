"""The theme registry: one JSON file per whole theme, in themes/ beside
this module. ion_gym.viz.theme reads every theme through it; the tokens
the themes share (fonts, sizes, line weights, the words) stay in
theme_tokens.json, and the color maps a viewer chooses among are one file
each in colormaps/ (ion_gym.viz.colormap_registry).

A theme file, themes/<id>.json, holds:

  id       the theme's id: the file's name without .json ('light')
  label    its name as a person reads it ('Electric Bugaloo')
  about    what it is, in words (optional)
  order    its place in every list of themes, an integer no other theme
           holds. The folder is the list (a new theme is one new file), so
           the order is in the files rather than in an index to keep in
           step with them.
  base     the id of the theme it is drawn on, or null for a root theme
  system   'light' or 'dark' for the theme the computer's light or dark
           preference picks (Follow the system), else null; exactly one
           theme of each. The 'light' one is the default (default_id).
  source   {name, author, license}: where the theme comes from
  imported (optional) {file, project}: set on a theme imported from an
           outside scheme and shipped unreviewed: file, its source file as
           it ships
           under sources/ beside this module (unchanged, with its
           project's license); project, the project in words. Such a theme
           is held to no check: its note states every check it misses
           (theme_checks.noted), and the core themes, which carry no
           'imported', keep the board rule and their stated misses.
  ...      its slots

These fields are the file's own: a theme never inherits them.

The slots hold what theme_tokens.json held per theme before the themes
had files, at the same path with the theme's id left out (and the 'modes'
level that held only the ids); a list of theme ids became true or false
in each theme:

  colors              the theme's colors (was modes.<id>, less its label
                      and about, which are the file's own fields)
  lighting_3d.metal   the lit metal's {ambient, key}
  scales.dc_voltage_versions  its DC voltage scale: three anchors through
                      the electrode neutral, or 11 stops
  scales.hotspot      the hot-spot map's cut of its cmap
  pe_sheet            the PE surface's look, 'topo' or 'magnitude' (was
                      pe_sheet.modes.<id>)
  ui.glow.px          the glow's blur in px (0: none)
  theme_checks.noted  whether its Preferences note states the checks it
                      fails (was the list theme_checks.noted)
  theme_checks.band   the series palette's OKLCH lightness band
  theme_checks.electrode_fills.stated_misses  the fills' contrast miss it
                      states, or null
  electrode_neutrals  the electrode neutrals it offers ({order, default,
                      choices}), or null for none (was
                      electrode_neutrals.modes.<id>)
  electrode_schemes   whether it offers the electrode schemes (was the
                      list electrode_schemes.modes)

The color maps a viewer chooses among (field scales, electrode DC scales
and fill sets, plot palettes) keep their per-theme versions in their own
files (colormaps/<id>.json), keyed by theme id; a theme a map leaves out
takes the version of the nearest theme in its base chain (chain).

The slot set is the root themes': every root theme states every slot
(null where it has none), and the roots state the same slots. A theme
with a base states only the slots it changes, each one of that set; it is
its base's resolved slots with its own laid over them key by key (lists
and the WHOLE slots replace; null replaces too, meaning none).

The registry refuses, naming the file and the key of each problem in one
ValueError: a file that is not JSON, a missing or malformed field, an id
that is not the file's name, an order another theme holds, a slot outside
the set (or a root theme without one), a color that is not '#rrggbb', a
base that is not a theme, a base chain that loops, and a system preference
no theme or two themes answer.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

THEMES_DIR = Path(__file__).with_name("themes")
# the source files of imported themes and color maps, as they ship
SOURCES_DIR = Path(__file__).with_name("sources")
# the fields every theme file states, and those it may leave out
REQUIRED = ("id", "label", "order", "base", "system", "source")
OPTIONAL = ("about", "imported")
SOURCE_KEYS = ("name", "author", "license")
IMPORTED_KEYS = ("file", "project")


def imported_problems(where: str, v) -> list:
    """What is wrong with a theme or color-map file's 'imported' field
    ({file, project}; file a path under sources/ that exists)."""
    if not isinstance(v, dict) or set(v) != set(IMPORTED_KEYS) \
            or not all(isinstance(v[k], str) and v[k] for k in IMPORTED_KEYS):
        return [f"{where}: imported must be {{{', '.join(IMPORTED_KEYS)}}} "
                f"as words, got {v!r}"]
    p = (SOURCES_DIR / v["file"]).resolve()
    if not p.is_relative_to(SOURCES_DIR.resolve()) or not p.is_file():
        return [f"{where}: imported.file {v['file']!r} is not a file under "
                f"ion_gym/viz/sources/ (an imported file ships its source)"]
    return []
# the computer's preferences a theme may answer (system)
SYSTEM_KINDS = ("light", "dark")
# Slots that are one value each, replaced whole by a theme that states
# them, never merged key by key: their forms differ from theme to theme (a
# DC scale's three anchors or its 11 stops; a hot-spot cut 'from' or
# 'to'), or their keys are the theme's own (the ids of its neutrals).
WHOLE = ("scales.dc_voltage_versions", "scales.hotspot", "electrode_neutrals")


def _hex_ok(v) -> bool:
    return (isinstance(v, str) and len(v) == 7 and v[0] == "#"
            and all(c in "0123456789abcdefABCDEF" for c in v[1:]))


def _slots(d: dict, prefix: str = ""):
    """(path, value) of each slot in a theme's slots: a dict is walked
    into, except a WHOLE slot; anything else is one slot."""
    for k, v in d.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and path not in WHOLE:
            yield from _slots(v, path + ".")
        else:
            yield path, v


def _bad_colors(path: str, v) -> list:
    """The values in one slot that are not '#rrggbb' colors: under
    'colors' every value must be one (a list of them, or one); elsewhere
    every text that starts with '#' must be."""
    def leaves(x):
        if isinstance(x, list):
            for y in x:
                yield from leaves(y)
        elif isinstance(x, dict):
            for y in x.values():
                yield from leaves(y)
        else:
            yield x
    if path.startswith("colors."):
        return [x for x in leaves(v) if not _hex_ok(x)]
    return [x for x in leaves(v)
            if isinstance(x, str) and x.startswith("#") and not _hex_ok(x)]


def _merge(base: dict, own: dict, prefix: str = "") -> dict:
    """`own` laid over `base`, key by key: a dict merges into the base's
    dict, except a WHOLE slot; a list, a value and null replace."""
    out = copy.deepcopy(base)
    for k, v in own.items():
        path = f"{prefix}{k}"
        if isinstance(v, dict) and path not in WHOLE \
                and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v, path + ".")
        else:
            out[k] = copy.deepcopy(v)
    return out


def _read(path: Path) -> dict:
    """One theme file's JSON; a file that is not JSON is refused by name."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"themes/{path.name} is not JSON: {e}") from e


def _field_problems(where: str, stem: str, d) -> list:
    """What is wrong with a theme file's own fields."""
    if not isinstance(d, dict):
        return [f"{where} must hold one JSON object"]
    out = [f"{where}: missing required field {k!r}" for k in REQUIRED
           if k not in d]
    if "id" in d and d["id"] != stem:
        out.append(f"{where}: id {d['id']!r} is not the file's name "
                   f"{stem!r}")
    if "label" in d and (not isinstance(d["label"], str) or not d["label"]):
        out.append(f"{where}: label must be words, got {d['label']!r}")
    if "about" in d and not isinstance(d["about"], str):
        out.append(f"{where}: about must be words, got {d['about']!r}")
    if "order" in d and (isinstance(d["order"], bool)
                         or not isinstance(d["order"], int)):
        out.append(f"{where}: order must be an integer, got {d['order']!r}")
    if "base" in d and d["base"] is not None \
            and not isinstance(d["base"], str):
        out.append(f"{where}: base must be a theme id or null, got "
                   f"{d['base']!r}")
    if "system" in d and d["system"] is not None \
            and d["system"] not in SYSTEM_KINDS:
        out.append(f"{where}: system must be one of {list(SYSTEM_KINDS)} "
                   f"or null, got {d['system']!r}")
    if "source" in d:
        s = d["source"]
        if not isinstance(s, dict):
            out.append(f"{where}: source must be {{{', '.join(SOURCE_KEYS)}}}"
                       f", got {s!r}")
        else:
            out += [f"{where}: source.{k} missing or not words"
                    for k in SOURCE_KEYS
                    if not isinstance(s.get(k), str) or not s[k]]
            out += [f"{where}: source.{k} is not a source field (they are "
                    f"{list(SOURCE_KEYS)})" for k in s if k not in SOURCE_KEYS]
    if "imported" in d:
        out += imported_problems(where, d["imported"])
    return out


@lru_cache(maxsize=1)
def registry() -> dict:
    """Every theme in themes/, checked and resolved: {order: [ids, in
    order], default, system {light, dark}, themes {id: {id, label, about,
    order, base, system, source, declared (its own slots), slots (resolved
    on its base chain)}}}. Refuses every problem at once, each by file and
    key (the module docstring lists them)."""
    files = sorted(THEMES_DIR.glob("*.json"))
    if not files:
        raise ValueError(f"{THEMES_DIR} holds no theme file")
    raw = {p.stem: _read(p) for p in files}
    problems = []
    for stem, d in raw.items():
        problems += _field_problems(f"themes/{stem}.json", stem, d)
    if not all(isinstance(d, dict) for d in raw.values()):
        raise ValueError("the theme registry refuses:\n  "
                         + "\n  ".join(problems))
    fields = set(REQUIRED) | set(OPTIONAL)
    own = {t: {k: v for k, v in d.items() if k not in fields}
           for t, d in raw.items()}

    # the slot set: the root themes', which must agree (a file without a
    # base field is neither: its missing field is named above)
    roots = [t for t, d in raw.items() if "base" in d and d["base"] is None]
    if not roots:
        problems.append("no root theme (one with base null): the slot set "
                        "is the root themes'")
    paths = {t: dict(_slots(own[t])) for t in raw}
    slot_set = set().union(*(paths[t] for t in roots)) if roots else set()
    for t in roots:
        problems += [f"themes/{t}.json: missing slot {s!r} (a root theme "
                     f"states every slot, null where it has none)"
                     for s in sorted(slot_set - set(paths[t]))]
    for t in raw:
        where = f"themes/{t}.json"
        problems += [f"{where}: unknown slot {s!r}"
                     for s in paths[t] if s not in slot_set]
        for s, v in paths[t].items():
            bad = _bad_colors(s, v)
            if bad:
                problems.append(f"{where}: {s} holds {bad}, not '#rrggbb' "
                                f"colors")

    # bases, chains and the order (each read where its field is well formed;
    # a malformed one is named above)
    def base_of(t):
        b = raw[t].get("base")
        return b if isinstance(b, str) else None
    for t in raw:
        b = base_of(t)
        if b is not None and b not in raw:
            problems.append(f"themes/{t}.json: base {b!r} is not a theme "
                            f"(the themes are {sorted(raw)})")
    for t in raw:
        seen = [t]
        b = base_of(t)
        while b is not None and b in raw:
            if b in seen:
                problems.append(f"themes/{t}.json: its base chain loops: "
                                f"{' -> '.join(seen + [b])}")
                break
            seen.append(b)
            b = base_of(b)
    by_order = {}
    for t, d in raw.items():
        if isinstance(d.get("order"), int) \
                and not isinstance(d["order"], bool):
            by_order.setdefault(d["order"], []).append(t)
    problems += [f"themes/{t}.json: order {o} is also "
                 f"{', '.join(f'themes/{u}.json' for u in ts if u != t)}'s"
                 for o, ts in by_order.items() if len(ts) > 1 for t in ts]
    system = {}
    for k in SYSTEM_KINDS:
        ts = [t for t, d in raw.items() if d.get("system") == k]
        if len(ts) != 1:
            problems.append(f"system {k!r}: exactly one theme answers the "
                            f"computer's {k} preference, got "
                            f"{[f'themes/{t}.json' for t in ts]}")
        else:
            system[k] = ts[0]
    if problems:
        raise ValueError("the theme registry refuses:\n  "
                         + "\n  ".join(problems))

    order = sorted(raw, key=lambda t: raw[t]["order"])
    resolved = {}

    def resolve(t):
        if t not in resolved:
            b = raw[t]["base"]
            resolved[t] = (copy.deepcopy(own[t]) if b is None
                           else _merge(resolve(b), own[t]))
        return resolved[t]
    themes = {}
    for t in order:
        d = raw[t]
        themes[t] = dict(id=t, label=d["label"], about=d.get("about"),
                         order=d["order"], base=d["base"],
                         system=d["system"], source=dict(d["source"]),
                         imported=copy.deepcopy(d.get("imported")),
                         declared=own[t], slots=resolve(t))
    return dict(order=order, default=system["light"], system=system,
                themes=themes)


def ids() -> tuple:
    """The theme ids, in their order."""
    return tuple(registry()["order"])


def default_id() -> str:
    """The theme drawn when a caller names none: the one the computer's
    light preference picks."""
    return registry()["default"]


def system_id(kind: str) -> str:
    """The theme the computer's `kind` preference ('light' or 'dark')
    picks."""
    if kind not in SYSTEM_KINDS:
        raise ValueError(f"system preference {kind!r}: one of "
                         f"{list(SYSTEM_KINDS)}")
    return registry()["system"][kind]


def _theme(theme_id: str) -> dict:
    t = registry()["themes"].get(theme_id)
    if t is None:
        raise ValueError(f"theme mode must be one of {ids()}, got "
                         f"{theme_id!r}")
    return t


def info(theme_id: str) -> dict:
    """A theme's own fields (id, label, about, order, base, system,
    source, imported: None for a core theme), a copy."""
    t = _theme(theme_id)
    return {k: copy.deepcopy(t[k]) for k in ("id", "label", "about", "order",
                                             "base", "system", "source",
                                             "imported")}


def imported_ids() -> tuple:
    """The imported themes' ids (a file with 'imported'), in their order."""
    return tuple(t for t in ids() if registry()["themes"][t]["imported"])


def slots(theme_id: str) -> dict:
    """A theme's resolved slots (its own over its base's), a copy."""
    return copy.deepcopy(_theme(theme_id)["slots"])


def slot(theme_id: str, path: str):
    """One resolved slot of a theme at a dotted path ('ui.glow.px'), a
    copy; a path the theme does not hold is refused by name."""
    v = _theme(theme_id)["slots"]
    for k in path.split("."):
        if not isinstance(v, dict) or k not in v:
            raise ValueError(f"theme {theme_id!r} (themes/{theme_id}.json "
                             f"and its bases) has no slot {path!r}")
        v = v[k]
    return copy.deepcopy(v)


def declared(theme_id: str) -> dict:
    """The slots a theme's file states itself, a copy."""
    return copy.deepcopy(_theme(theme_id)["declared"])


def chain(theme_id: str) -> tuple:
    """The theme and its bases, nearest first ('bugaloo', 'dark')."""
    out = [theme_id]
    b = _theme(theme_id)["base"]
    while b is not None:
        out.append(b)
        b = _theme(b)["base"]
    return tuple(out)


def check_document(doc) -> dict:
    """A theme document (a theme file's JSON, read) checked as if it were
    themes/<its id>.json beside the themes the folder holds, and resolved
    on its base: what registry() would hold for it ({id, label, about,
    order, base, system, source, declared, slots}). Nothing is written or
    registered. Every problem is refused at once, in the registry's words,
    naming the file it would be and the key: its fields; an id a theme
    already has; a slot outside the slot set (or, for a root theme, one it
    leaves out); a color that is not '#rrggbb'; a base that is not a theme;
    an order a theme holds; a system preference a theme already answers.
    A base chain cannot loop here: the base is a theme of a checked folder,
    and no theme names this one."""
    reg = registry()
    themes = reg["themes"]
    stem = (doc["id"] if isinstance(doc, dict) and isinstance(doc.get("id"),
                                                                str)
            else "<no id>")
    where = f"themes/{stem}.json"
    problems = _field_problems(where, stem, doc)
    if not isinstance(doc, dict):
        raise ValueError("the theme registry refuses:\n  "
                         + "\n  ".join(problems))
    if stem in themes:
        problems.append(f"{where}: id {stem!r} is already a theme")
    fields = set(REQUIRED) | set(OPTIONAL)
    own = {k: v for k, v in doc.items() if k not in fields}
    paths = dict(_slots(own))
    slot_set = set().union(*(dict(_slots(t["declared"])) for t in
                             themes.values() if t["base"] is None))
    if "base" in doc and doc["base"] is None:
        problems += [f"{where}: missing slot {s!r} (a root theme states "
                     f"every slot, null where it has none)"
                     for s in sorted(slot_set - set(paths))]
    problems += [f"{where}: unknown slot {s!r}" for s in paths
                 if s not in slot_set]
    for s, v in paths.items():
        bad = _bad_colors(s, v)
        if bad:
            problems.append(f"{where}: {s} holds {bad}, not '#rrggbb' colors")
    b = doc.get("base")
    if isinstance(b, str) and b not in themes:
        problems.append(f"{where}: base {b!r} is not a theme (the themes are "
                        f"{sorted(themes)})")
    o = doc.get("order")
    if isinstance(o, int) and not isinstance(o, bool):
        problems += [f"{where}: order {o} is also themes/{t}.json's"
                     for t, d in themes.items() if d["order"] == o]
    k = doc.get("system")
    if k in SYSTEM_KINDS:
        answers = [f"themes/{reg['system'][k]}.json", where]
        problems.append(f"system {k!r}: exactly one theme answers the "
                        f"computer's {k} preference, got {answers}")
    if problems:
        raise ValueError("the theme registry refuses:\n  "
                         + "\n  ".join(problems))
    return dict(id=stem, label=doc["label"], about=doc.get("about"),
                order=o, base=b, system=k, source=dict(doc["source"]),
                imported=copy.deepcopy(doc.get("imported")),
                declared=copy.deepcopy(own),
                slots=(copy.deepcopy(own) if b is None
                       else _merge(themes[b]["slots"], own)))
