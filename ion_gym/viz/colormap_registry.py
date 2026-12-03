"""The color-map registry: one JSON file per color map or palette a viewer
chooses, in colormaps/ beside this module. ion_gym.viz.theme reads every
map through it. The menus' own words (each menu's label, help, default,
foot and about texts) stay in theme_tokens.json, at the place MENUS names
for each menu; the words a legend names a library by are theme_tokens.json
colormaps.libraries.

The menus (MENUS), by the ids ion_gym.viz.theme gives them:

  magnitude  the field's Magnitude scale (|E|, and the PE surface's
             Magnitude look); sequential maps
  signed     the field's Signed scale (potential, E axial); diverging
  dc         the electrodes' DC voltage scale; diverging
  fills      the electrodes' fill set; categorical
  palettes   the plot palette (the series colors of the plots, and the
             path palette's choices after 'same'); categorical

A color-map file, colormaps/<id>.json, holds:

  id        the map's id: the file's name without .json ('plasma')
  label     its name as a person reads it ('Blue–red')
  kind      'sequential', 'diverging' or 'categorical': the kind of every
            menu that offers it
  menus     the menus that offer it, {menu id: {order, as}}: its place in
            that menu's list, an integer no other map in the menu holds,
            and the choice id it is offered as there ('as'; the file's id
            when absent: the Teal–orange DC scale and fill set are both
            offered as 'teal'). The folder is the list (a new map is one
            new file), so the order is in the files rather than in an index
            to keep in step with them.
  source    {name, author, license, library}: where the map comes from;
            library is a key of theme_tokens.json colormaps.libraries (the
            words a legend names it after), or null for a set taken from no
            library (a dc or fills map names one)
  versions  its version for each theme, keyed by theme id: every root
            theme states one, and a theme it leaves out takes the version
            of the nearest theme in its base chain (version); or, for a map
            whose versions are the themes' own, the dotted path of the
            theme slot that holds them (its menu's theme_slot:
            'scales.dc_voltage_versions', 'colors.groups',
            'colors.categorical')
  blurb     the words shown beside it in its menu (a palette's blurb, a
            field scale's note); the palettes menu needs one
  about     what it is and how it was made, in words; dc and fills need
            one (a library map's names the library's map it was sampled
            from; the default's is stated in its note)
  density   magnitude only, required: its path density versions, keyed
            as versions are, in the scale form
  direction dc only, required: its poles in words ('blue to red')
  stated_misses  dc and fills, optional: {theme id: {gate: words}}, the
            electrode fill gates it misses and states (theme.
            electrode_scheme_checks names the gates)
  imported  optional, {file, project}: a map imported from an outside set
            and shipped unreviewed, its source file as it ships under
            sources/ (as a
            theme's: theme_registry.imported_problems), or under the
            library it names ('matplotlib/<cmap>' for a map matplotlib
            ships, so no copy); its menus list it apart from the core maps
  left_out  fills only, optional: the library's colors the set leaves out

A version's form is its menu's (MENUS form):
  scale    {cmap, from, to}: a matplotlib cmap sampled from 'from' (0) to
           'to' (1), or {stops}: STOP_COUNT explicit stops
  dc       {cut, stops}: STOP_COUNT stops sampled between a cut at each end
  fills    {fills, lifted}: one or more fills, and how many the dark
           version lifted (optional)
  palette  a list of one or more colors

The registry refuses, naming the file and the key of each problem in one
ValueError: a file that is not JSON, a missing or unknown field, an id
that is not the file's name, a kind that is not its menus', a menu that is
not a menu, a field none of its menus takes or one a menu needs left out,
a version that is not its menu's form, a theme id that is not a theme (or
a root theme left out), a theme slot that is not its menu's, a color that
is not '#rrggbb', a library that is not one, an order or a choice id
another map in the same menu holds, a menu no map offers, and a menu's
default (theme_tokens.json) that it does not offer.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from ion_gym.viz import theme_registry

COLORMAPS_DIR = Path(__file__).with_name("colormaps")
TOKENS_PATH = Path(__file__).with_name("theme_tokens.json")
# the stops a stored scale version holds (theme.SCALE_STOP_COUNT)
STOP_COUNT = 11
KINDS = ("sequential", "diverging", "categorical")
# Each menu: the kind of map it offers, its version form, where its words
# (label, help, default) are in theme_tokens.json, the theme slot that
# holds the versions of a map that is the themes' own (None: no map is),
# the fields only its maps take and those it needs, and whether its maps
# name a library (a legend names a scheme after its library).
MENUS = {
    "magnitude": dict(kind="sequential", form="scale",
                      words="scales.choices.magnitude", theme_slot=None,
                      fields=("density",), needs=("density",),
                      library=False),
    "signed": dict(kind="diverging", form="scale",
                   words="scales.choices.signed", theme_slot=None,
                   fields=(), needs=(), library=False),
    "dc": dict(kind="diverging", form="dc", words="electrode_schemes.dc",
               theme_slot="scales.dc_voltage_versions",
               fields=("direction", "stated_misses"),
               needs=("about", "direction"), library=True),
    "fills": dict(kind="categorical", form="fills",
                  words="electrode_schemes.fills", theme_slot="colors.groups",
                  fields=("stated_misses", "left_out"), needs=("about",),
                  library=True),
    "palettes": dict(kind="categorical", form="palette", words="palettes",
                     theme_slot="colors.categorical", fields=(),
                     needs=("blurb",), library=False),
}
# the fields every color-map file states, and those any may leave out
REQUIRED = ("id", "label", "kind", "menus", "source", "versions")
OPTIONAL = ("blurb", "about", "imported")
SOURCE_KEYS = ("name", "author", "license", "library")
MENU_ENTRY_KEYS = ("order", "as")
# the keys a version of each form may hold, and those it must
FORM_KEYS = {"scale": ({"cmap", "from", "to", "stops"}, set()),
             "dc": ({"cut", "stops"}, {"cut", "stops"}),
             "fills": ({"fills", "lifted"}, {"fills"})}


def _hex_ok(v) -> bool:
    return (isinstance(v, str) and len(v) == 7 and v[0] == "#"
            and all(c in "0123456789abcdefABCDEF" for c in v[1:]))


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _words(v) -> bool:
    return isinstance(v, str) and bool(v)


def _read(path: Path):
    """One color-map file's JSON; a file that is not JSON is refused by
    name."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"colormaps/{path.name} is not JSON: {e}") from e


def _at(d: dict, path: str):
    """The value at a dotted path of theme_tokens.json, or None."""
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _bad_colors(v) -> list:
    """Every text in `v` that starts with '#' but is not '#rrggbb'."""
    if isinstance(v, list):
        return [x for y in v for x in _bad_colors(y)]
    if isinstance(v, dict):
        return [x for y in v.values() for x in _bad_colors(y)]
    return [v] if isinstance(v, str) and v.startswith("#") \
        and not _hex_ok(v) else []


def _colors_problem(v, n=None):
    """What is wrong with a list of colors (n of them, or one or more), or
    None."""
    if not isinstance(v, list) or not v:
        return "must be a list of '#rrggbb' colors"
    if n is not None and len(v) != n:
        return f"holds {len(v)} colors, not {n}"
    bad = [x for x in v if not _hex_ok(x)]
    return f"holds {bad}, not '#rrggbb' colors" if bad else None


def _version_problems(where: str, form: str, v) -> list:
    """What is wrong with one version of the form `form`."""
    if form == "palette":
        p = _colors_problem(v)
        return [f"{where} {p}"] if p else []
    if not isinstance(v, dict):
        return [f"{where} must be a {form} version, got {v!r}"]
    allowed, needed = FORM_KEYS[form]
    out = [f"{where}.{k} is not a {form} version's field (they are "
           f"{sorted(allowed)})" for k in v if k not in allowed]
    out += [f"{where}: missing {k!r}" for k in sorted(needed - set(v))]
    if form == "scale":
        if ("cmap" in v) == ("stops" in v):
            out.append(f"{where} names a cmap or stops, one of the two")
        if "cmap" in v and not _words(v["cmap"]):
            out.append(f"{where}.cmap must name a matplotlib cmap, got "
                       f"{v['cmap']!r}")
        out += [f"{where}.{k} must be a number, got {v[k]!r}"
                for k in ("from", "to") if k in v and not _number(v[k])]
    if "cut" in v and not _number(v["cut"]):
        out.append(f"{where}.cut must be a number, got {v['cut']!r}")
    if "stops" in v:
        p = _colors_problem(v["stops"], STOP_COUNT)
        if p:
            out.append(f"{where}.stops {p}")
    if "fills" in v:
        p = _colors_problem(v["fills"])
        if p:
            out.append(f"{where}.fills {p}")
    if "lifted" in v and (not isinstance(v["lifted"], int)
                          or isinstance(v["lifted"], bool)
                          or v["lifted"] < 0):
        out.append(f"{where}.lifted must be a count, got {v['lifted']!r}")
    return out


def _versions_problems(where: str, form: str, v, themes, roots) -> list:
    """What is wrong with a {theme id: version} table."""
    if not isinstance(v, dict) or not v:
        return [f"{where} must be {{theme id: version}}"]
    out = [f"{where}.{t}: {t!r} is not a theme (the themes are "
           f"{list(themes)})" for t in v if t not in themes]
    out += [f"{where}: missing the root theme {t!r} (every root theme "
            f"states a version)" for t in roots if t not in v]
    for t, x in v.items():
        out += _version_problems(f"{where}.{t}", form, x)
    return out


def _imported_problems(where: str, v) -> list:
    """An imported map's 'imported' field: as a theme's, except that a map
    matplotlib ships names it 'matplotlib/<cmap>' (nothing copied: the
    installed matplotlib carries it and its license)."""
    if isinstance(v, dict) and isinstance(v.get("file"), str) \
            and v["file"].startswith("matplotlib/"):
        from matplotlib import colormaps
        name = v["file"].split("/", 1)[1]
        if set(v) != {"file", "project"} or not isinstance(
                v.get("project"), str) or not v["project"]:
            return [f"{where}: imported must be {{file, project}} as words, "
                    f"got {v!r}"]
        return [] if name in colormaps else [
            f"{where}: imported.file {v['file']!r} names no matplotlib cmap"]
    return theme_registry.imported_problems(where, v)


def _file_problems(stem: str, d, themes, roots, libraries) -> list:
    """What is wrong with one color-map file on its own."""
    where = f"colormaps/{stem}.json"
    if not isinstance(d, dict):
        return [f"{where} must hold one JSON object"]
    menu_fields = {f for m in MENUS.values() for f in m["fields"]}
    known = set(REQUIRED) | set(OPTIONAL) | menu_fields
    out = [f"{where}: missing required field {k!r}" for k in REQUIRED
           if k not in d]
    out += [f"{where}: unknown field {k!r}" for k in d if k not in known]
    if "id" in d and d["id"] != stem:
        out.append(f"{where}: id {d['id']!r} is not the file's name "
                   f"{stem!r}")
    if "label" in d and not _words(d["label"]):
        out.append(f"{where}: label must be words, got {d['label']!r}")
    for k in ("blurb", "about", "direction"):
        if k in d and not _words(d[k]):
            out.append(f"{where}: {k} must be words, got {d[k]!r}")
    if "kind" in d and d["kind"] not in KINDS:
        out.append(f"{where}: kind must be one of {list(KINDS)}, got "
                   f"{d['kind']!r}")

    # its menus, and what they ask of it
    menus = d.get("menus")
    offered = []
    if "menus" in d:
        if not isinstance(menus, dict) or not menus:
            out.append(f"{where}: menus must be {{menu id: {{order, as}}}}"
                       f" with one menu or more, got {menus!r}")
        else:
            for m, e in menus.items():
                w = f"{where}: menus.{m}"
                if m not in MENUS:
                    out.append(f"{w}: {m!r} is not a menu (the menus are "
                               f"{list(MENUS)})")
                    continue
                offered.append(m)
                if not isinstance(e, dict):
                    out.append(f"{w} must be {{order, as}}, got {e!r}")
                    continue
                out += [f"{w}.{k} is not a menu entry's field (they are "
                        f"{list(MENU_ENTRY_KEYS)})"
                        for k in e if k not in MENU_ENTRY_KEYS]
                if not isinstance(e.get("order"), int) \
                        or isinstance(e.get("order"), bool):
                    out.append(f"{w}.order must be an integer, got "
                               f"{e.get('order')!r}")
                if "as" in e and not _words(e["as"]):
                    out.append(f"{w}.as must be a choice id, got "
                               f"{e['as']!r}")
                if "kind" in d and d["kind"] in KINDS \
                        and d["kind"] != MENUS[m]["kind"]:
                    out.append(f"{w}: the {m} menu offers "
                               f"{MENUS[m]['kind']} maps; this map's kind is "
                               f"{d['kind']!r}")
    forms = sorted({MENUS[m]["form"] for m in offered})
    if len(forms) > 1:
        out.append(f"{where}: its menus {offered} take versions of different "
                   f"forms {forms}; a map's menus share one form")
    takes = {f for m in offered for f in MENUS[m]["fields"]}
    out += [f"{where}: field {k!r} is not one its menus {offered} take"
            for k in sorted(menu_fields - takes) if k in d]
    for m in offered:
        out += [f"{where}: missing field {k!r} (the {m} menu needs it)"
                for k in MENUS[m]["needs"] if k not in d]

    # its source
    if "source" in d:
        s = d["source"]
        if not isinstance(s, dict):
            out.append(f"{where}: source must be {{{', '.join(SOURCE_KEYS)}}}"
                       f", got {s!r}")
        else:
            out += [f"{where}: source.{k} missing or not words"
                    for k in ("name", "author", "license")
                    if not _words(s.get(k))]
            out += [f"{where}: source.{k} is not a source field (they are "
                    f"{list(SOURCE_KEYS)})" for k in s if k not in SOURCE_KEYS]
            lib = s.get("library")
            if "library" not in s:
                out.append(f"{where}: source.library missing (a library of "
                           f"{list(libraries)}, or null)")
            elif lib is not None and lib not in libraries:
                out.append(f"{where}: source.library {lib!r} is not a "
                           f"library (theme_tokens.json colormaps.libraries:"
                           f" {list(libraries)})")
            elif lib is None:
                out += [f"{where}: source.library is null; the {m} menu's "
                        f"maps name a library" for m in offered
                        if MENUS[m]["library"]]

    # its versions, in its menus' form
    if len(forms) == 1:
        form = forms[0]
        v = d.get("versions")
        if isinstance(v, str):
            slots = {MENUS[m]["theme_slot"] for m in offered}
            if slots != {v}:
                out.append(f"{where}: versions names the theme slot {v!r}; "
                           f"the {offered} menu's theme slot is "
                           f"{sorted(map(str, slots))}")
        elif "versions" in d:
            out += _versions_problems(f"{where}: versions", form, v, themes,
                                      roots)
        if "density" in d:
            out += _versions_problems(f"{where}: density", "scale",
                                      d["density"], themes, roots)
    if "stated_misses" in d:
        sm = d["stated_misses"]
        if not isinstance(sm, dict):
            out.append(f"{where}: stated_misses must be {{theme id: {{gate: "
                       f"words}}}}, got {sm!r}")
        else:
            for t, g in sm.items():
                if t not in themes:
                    out.append(f"{where}: stated_misses.{t}: {t!r} is not a "
                               f"theme (the themes are {list(themes)})")
                if not isinstance(g, dict) \
                        or not all(_words(x) for x in g.values()):
                    out.append(f"{where}: stated_misses.{t} must be {{gate: "
                               f"words}}, got {g!r}")
    if "left_out" in d:
        p = _colors_problem(d["left_out"])
        if p:
            out.append(f"{where}: left_out {p}")
    if "imported" in d:
        out += _imported_problems(where, d["imported"])
    # every other text that starts with '#' (the color lists are checked
    # above, in their form)
    for k, v in d.items():
        bad = [] if k in ("versions", "density", "left_out") \
            else _bad_colors(v)
        if bad:
            out.append(f"{where}: {k} holds {bad}, not '#rrggbb' colors")
    return out


@lru_cache(maxsize=1)
def registry() -> dict:
    """Every map in colormaps/, checked: {maps {id: the file's fields},
    menus {menu id: {order [choice ids, in order], default, maps {choice
    id: map id}}}, libraries {key: words}}. Refuses every problem at once,
    each by file and key (the module docstring lists them)."""
    files = sorted(COLORMAPS_DIR.glob("*.json"))
    if not files:
        raise ValueError(f"{COLORMAPS_DIR} holds no color-map file")
    tokens = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    themes = theme_registry.ids()
    roots = [t for t in themes if theme_registry.info(t)["base"] is None]
    problems = []
    libraries = _at(tokens, "colormaps.libraries")
    if not isinstance(libraries, dict) or not libraries \
            or not all(_words(x) for x in libraries.values()):
        problems.append(f"{TOKENS_PATH.name}: colormaps.libraries must be "
                        f"{{key: words}}, got {libraries!r}")
        libraries = {}
    raw = {p.stem: _read(p) for p in files}
    for stem, d in raw.items():
        problems += _file_problems(stem, d, themes, roots, libraries)

    # each menu: its choices' ids and orders apart, offered by a map, and
    # its default among them
    menus = {}
    for m, spec in MENUS.items():
        entries = []
        for stem, d in raw.items():
            e = d.get("menus", {}).get(m) if isinstance(d, dict) \
                and isinstance(d.get("menus"), dict) else None
            if isinstance(e, dict) and isinstance(e.get("order"), int) \
                    and not isinstance(e["order"], bool):
                entries.append((e["order"], e.get("as", stem), stem))
        for key, name in ((0, "order"), (1, "choice id")):
            held = {}
            for x in entries:
                held.setdefault(x[key], []).append(x[2])
            problems += [f"colormaps/{s}.json: menus.{m}: {name} {k!r} is "
                         f"also "
                         f"{', '.join(f'colormaps/{u}.json' for u in ss if u != s)}"
                         f"'s" for k, ss in held.items() if len(ss) > 1
                         for s in ss]
        entries.sort()
        order = [x[1] for x in entries]
        if not order:
            problems.append(f"menu {m!r}: no color-map file offers it")
        default = _at(tokens, f"{spec['words']}.default")
        if default is None:
            problems.append(f"{TOKENS_PATH.name}: {spec['words']}.default "
                            f"missing (the {m} menu's default)")
        elif default not in order:
            problems.append(f"{TOKENS_PATH.name}: {spec['words']}.default "
                            f"{default!r} is not offered: the {m} menu's "
                            f"choices are {order}")
        menus[m] = dict(order=order, default=default,
                        maps={x[1]: x[2] for x in entries})
    if problems:
        raise ValueError("the colormap registry refuses:\n  "
                         + "\n  ".join(problems))
    return dict(maps=raw, menus=menus, libraries=libraries)


def _menu(menu_id: str) -> dict:
    m = registry()["menus"].get(menu_id)
    if m is None:
        raise ValueError(f"color-map menu {menu_id!r}: one of {list(MENUS)}")
    return m


def choice_ids(menu_id: str) -> list:
    """The choice ids a menu offers, in its order."""
    return list(_menu(menu_id)["order"])


def default(menu_id: str) -> str:
    """The choice a menu takes until the viewer picks one (theme_tokens.json,
    at the menu's words)."""
    return _menu(menu_id)["default"]


def choice(menu_id: str, choice_id: str) -> dict:
    """The map a menu offers as `choice_id`: its file's fields, a copy; a
    choice the menu does not offer is refused by name."""
    m = _menu(menu_id)
    if choice_id not in m["maps"]:
        raise ValueError(f"the {menu_id} menu offers no {choice_id!r}; its "
                         f"choices are {m['order']}")
    return copy.deepcopy(registry()["maps"][m["maps"][choice_id]])


def map_ids() -> tuple:
    """Every map's id (its file's name), in file name order."""
    return tuple(registry()["maps"])


def library(key: str) -> str:
    """The words a legend names a library by ('ColorBrewer, matplotlib')."""
    libs = registry()["libraries"]
    if key not in libs:
        raise ValueError(f"library {key!r}: one of {list(libs)}")
    return libs[key]


def version(entry: dict, theme_id: str, part: str = "versions"):
    """A map's version for a theme (`part` 'versions', or 'density' for a
    Magnitude map's path density): its own, or for a theme it leaves out
    the version of the nearest theme on that theme's base chain (Electric
    Bugaloo keeps a map's dark version unless the map states one), a copy.
    A map whose versions are a theme slot is refused: the theme holds
    them."""
    table = entry.get(part)
    if not isinstance(table, dict):
        raise ValueError(f"colormaps/{entry.get('id')}.json: its {part} are "
                         f"the theme slot {table!r}, read from the theme")
    for t in theme_registry.chain(theme_id):
        if t in table:
            return copy.deepcopy(table[t])
    raise ValueError(f"colormaps/{entry.get('id')}.json has no {part} for "
                     f"{theme_id!r} or its bases")
