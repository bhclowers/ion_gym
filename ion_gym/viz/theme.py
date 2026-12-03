"""ion_gym theme: one token file, the theme files and the color-map files,
every renderer.

theme_tokens.json (beside this module) holds the fonts, sizes, line
weights, margins and the words the themes share; each whole theme is one
file in themes/ (its colors and everything else it holds per theme), read
through ion_gym.viz.theme_registry, which documents a theme file; each
color map and palette a viewer chooses (field scales, electrode DC scales
and fill sets, plot palettes) is one file in colormaps/, read through
ion_gym.viz.colormap_registry, which documents a color-map file. This
module reads them and hands each renderer the form it needs:

  plotly_template(mode)  a plotly.graph_objects.layout.Template
  pin_template(fig, mode) sets it as one figure's own template
  mpl_rcparams(mode)     a dict for matplotlib.rcParams.update
  text_scale_range()     the plot text scale's range and the smallest size
  scaled_font_sizes(s)   the font sizes at plot text scale s, floored
  viz_style(mode)        the viz_core.STYLE keys the tokens set (for set_style)
  ui_css()               the web client's tokens as CSS custom properties
  view_colors()        the viewport's fixed colors, light and dark
  drive_colors(n, neutral, fills) the electrode drive colors (slots, dashes,
                         the neutral past the fill set)
  check_neutral(n), neutral_hex(mode, id) the electrode neutral chosen per mode
  check_scheme(s), scheme_words(s) the electrode schemes chosen (DC, fills)
  dc_voltage_stops(mode, id, scheme) the DC scale's stops through a neutral
  electrode_neutral_menu() Preferences' Electrode neutral: choices and notes
  electrode_scheme_menu() Preferences' Electrode colors: schemes and notes
  picked_color_checks(c, first) a color picked for an electrode, checked
  lighting_3d()          the 3-D views' ambient and key light, the metal's per mode
  fate_color(kind, mode) the colour of an ion fate, THE one table
  palettes()             the plot palettes, light and dark (the schemes)
  path_palettes()        the path palette choices ('same' and the palettes)
  scale_stops(kind, choice, mode) a field scale choice's 11 stops
  density_stops(choice, mode) a Magnitude choice's path density version
  field_controls()       the field layer's controls (shading, contours)
  pe_sheet()             the PE surface's look per mode, its opacity steps
  pe_drape_contrast(c, mode) a draped path's color against the PE sheet
  pe_mesh_step(n, s)     the PE landscape mesh's step in solved nodes
  field_colors()         the field scales, path palette and PE look, resolved
  theme_checks(mode)     the validator's checks run on a mode's own tokens
  electrode_fill_checks(mode) the electrode fills' checks (no color-blind gate)
  theme_note(mode)       a noted mode's failed checks, in words
  theme_notes_json()     the noted modes' notes, as the client's file
  themes_json()          every theme resolved on its base, as the client's file
  plot_palettes_json()   the plot palettes in every theme, as the client's file

mode is a theme's id (MODES: the theme files in themes/, in their order;
'light', 'dark' and 'bugaloo', Electric Bugaloo); anything else is refused.
DEFAULT_MODE is the theme the package draws in when a caller names none
(the registry's default, the one the computer's light preference picks).
Importing this module registers nothing and changes no default: applying
the theme is the caller's decision.
"""
from __future__ import annotations

import copy
import itertools
import json
from functools import lru_cache
from pathlib import Path

from ion_gym.viz import colormap_registry, theme_registry

TOKENS_PATH = Path(__file__).with_name("theme_tokens.json")
MODES = theme_registry.ids()
DEFAULT_MODE = theme_registry.default_id()


@lru_cache(maxsize=1)
def _load():
    data = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    missing = [k for k in ("font", "line", "layout", "scales", "ui",
                           "palettes", "field") if k not in data]
    if missing:
        raise ValueError(f"{TOKENS_PATH.name} lacks {missing}")
    return data


def _slot(mode: str, path: str):
    """One resolved slot of a theme (theme_registry.slot), a copy."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    return theme_registry.slot(mode, path)


def _system_mode(kind: str) -> str:
    """The theme the computer's light or dark preference picks: the light
    and the dark a two-mode note or file compares."""
    return theme_registry.system_id(kind)


def mode_label(mode: str) -> str:
    """The name a person reads for a theme mode ('Electric Bugaloo')."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    return theme_registry.info(mode)["label"]


@lru_cache(maxsize=1)
def _shared_as_before() -> dict:
    """theme_tokens.json's 'scales' and 'ui' as tokens() has always handed
    them out: with the entries each theme file now holds gathered back
    under the theme's id, as each file states them (scales.
    dc_voltage_versions, scales.hotspot, ui.glow.px), and the field scale
    choices each color-map file now holds gathered back under
    scales.choices (each kind's order, and per choice its label, note,
    versions by theme id and a Magnitude choice's density). The lookups
    read the themes and the color maps; this keeps tokens()'s shape.
    Cached: a caller gets a copy (tokens)."""
    d = _load()
    scales, ui = copy.deepcopy(d["scales"]), copy.deepcopy(d["ui"])
    for kind in SCALE_KINDS:
        words = scales["choices"][kind]
        words["order"] = colormap_registry.choice_ids(kind)
        for cid in words["order"]:
            c = colormap_registry.choice(kind, cid)
            words[cid] = dict(
                label=c["label"],
                **({"note": c["blurb"]} if "blurb" in c else {}),
                **c["versions"],
                **({"density": c["density"]} if "density" in c else {}))
    own = {m: theme_registry.declared(m) for m in MODES}
    scales["dc_voltage_versions"] = {
        m: own[m]["scales"]["dc_voltage_versions"] for m in MODES
        if "dc_voltage_versions" in own[m].get("scales", {})}
    scales["hotspot"].update({m: own[m]["scales"]["hotspot"] for m in MODES
                              if "hotspot" in own[m].get("scales", {})})
    glow = {}
    for k, v in ui["glow"].items():
        glow[k] = v
        if k == "about":
            glow["px"] = {m: own[m]["ui"]["glow"]["px"] for m in MODES
                          if "px" in own[m].get("ui", {}).get("glow", {})}
    ui["glow"] = glow
    return dict(scales=scales, ui=ui)


def tokens(mode: str = "light") -> dict:
    """All tokens for one mode, flattened: the shared groups plus that
    mode's colours under 'colors' (its label and about, then its colors
    resolved on its base). A copy, so a caller cannot edit the source of
    truth."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    d = _load()
    out = {k: copy.deepcopy(d[k]) for k in ("font", "line", "layout")}
    out.update(copy.deepcopy(_shared_as_before()))
    info = theme_registry.info(mode)
    out["colors"] = dict(label=info["label"],
                         **({} if info["about"] is None
                            else {"about": info["about"]}),
                         **theme_registry.slot(mode, "colors"))
    return out


def plotly_template(mode: str = "light"):
    """The Plotly template for `mode`: fonts and sizes, surface, axis and
    grid greys, margins, colour bar width, the categorical colourway and
    the continuous colour scale. Every axis grows the margin it sits in
    until its tick labels and title fit (automargin), so the margins are
    a floor: a larger font, a long tick label or a figure that sets tight
    margins of its own never pushes a title off the figure."""
    import plotly.graph_objects as go
    t = tokens(mode)
    c, f, ln, lay = t["colors"], t["font"], t["line"], t["layout"]
    axis = dict(automargin=True,
                color=c["axis"], linecolor=c["axis"], gridcolor=c["grid"],
                zerolinecolor=c["grid"], linewidth=ln["axis_width"],
                gridwidth=ln["grid_width"], ticks="outside",
                ticklen=lay["tick_len_px"], showline=True, mirror=False,
                title=dict(font=dict(size=f["size"]["axis_label"],
                                     color=c["text"])),
                tickfont=dict(size=f["size"]["tick"], color=c["axis"]))
    return go.layout.Template(layout=dict(
        font=dict(family=f["family"], size=f["size"]["tick"],
                  color=c["text"]),
        title=dict(font=dict(size=f["size"]["title"], color=c["text"])),
        paper_bgcolor=c["surface"], plot_bgcolor=c["surface"],
        colorway=c["categorical"],
        colorscale=dict(sequential=t["scales"]["continuous"]),
        coloraxis=dict(colorbar=dict(thickness=lay["colorbar_px"])),
        margin=lay["margin_px"], xaxis=axis, yaxis=axis,
        legend=dict(font=dict(size=f["size"]["annotation"])),
        annotationdefaults=dict(font=dict(size=f["size"]["annotation"]))))


def pin_template(fig, mode: str = DEFAULT_MODE):
    """Give `fig` the ion_gym Plotly template for `mode` as its own
    layout.template, and return it. A Plotly figure takes
    plotly.io.templates.default when it is created, which any code in the
    process may have set, so a figure that is handed to a front end
    carries its template explicitly: the same call then gives the same
    figure in every process. Assignment replaces the template (an update
    would merge it into the one taken at creation). Changes no default."""
    fig.layout.template = plotly_template(mode)
    return fig


def mpl_rcparams(mode: str = "light") -> dict:
    """matplotlib rcParams for `mode`, for rcParams.update or an
    rc_context."""
    from cycler import cycler
    t = tokens(mode)
    c, f, ln = t["colors"], t["font"], t["line"]
    return {
        "font.family": "sans-serif",
        "font.sans-serif": [s.strip() for s in f["family"].split(",")],
        "font.size": f["size"]["tick"],
        "axes.titlesize": f["size"]["title"],
        "axes.labelsize": f["size"]["axis_label"],
        "xtick.labelsize": f["size"]["tick"],
        "ytick.labelsize": f["size"]["tick"],
        "legend.fontsize": f["size"]["annotation"],
        "figure.titlesize": f["size"]["title"],
        "figure.facecolor": c["surface"],
        "axes.facecolor": c["surface"],
        "savefig.facecolor": c["surface"],
        "text.color": c["text"],
        "axes.labelcolor": c["text"],
        "axes.edgecolor": c["axis"],
        "xtick.color": c["axis"],
        "ytick.color": c["axis"],
        "grid.color": c["grid"],
        "grid.linewidth": ln["grid_width"],
        "axes.linewidth": ln["axis_width"],
        "lines.linewidth": ln["trajectory_width"],
        "axes.prop_cycle": cycler(color=c["categorical"]),
        "image.cmap": t["scales"]["continuous"],
    }


def text_scale_range() -> dict:
    """The plot text scale a front end offers and a capture takes (font.
    text_scale): min, max, step and default, as factors; and the smallest
    size any scaled text is drawn at (font.size_min)."""
    f = _load()["font"]
    r, floor = f.get("text_scale"), f.get("size_min")
    if not isinstance(r, dict) or set(r) != {"min", "max", "step", "default"} \
            or not r["min"] <= r["default"] <= r["max"] or r["step"] <= 0:
        raise ValueError(f"{TOKENS_PATH.name}: font.text_scale needs min <= "
                         f"default <= max and a positive step, got {r!r}")
    if not isinstance(floor, (int, float)) or floor <= 0:
        raise ValueError(f"{TOKENS_PATH.name}: font.size_min must be a "
                         f"positive size, got {floor!r}")
    return dict(r, size_min=floor)


def scaled_font_sizes(scale: float) -> dict:
    """The theme's font sizes (font.size: title, axis_label, tick,
    annotation) times the plot text `scale`, to 0.1, none under
    font.size_min. A scale outside font.text_scale is refused, naming the
    range."""
    r = text_scale_range()
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) \
            or not r["min"] <= scale <= r["max"]:
        raise ValueError(f"text_scale must be {r['min']:.1f} to "
                         f"{r['max']:.1f} "
                         f"(the plot text scale; 1 draws the theme's own "
                         f"sizes), got {scale!r}")
    return {role: max(float(r["size_min"]), round(size * scale, 1))
            for role, size in _load()["font"]["size"].items()}


def viz_style(mode: str = "light") -> dict:
    """The viz_core.STYLE keys the tokens decide, for viz_core.set_style:
    the neutral metal grey, the continuous field scale, the static
    renderer's DC voltage scale (scales.dc_voltage), the drive colors (its
    outlines) and the neutral a group takes past them (group_none); and the
    mode itself, which the static renderer reads for its surface, label
    boxes and series colors."""
    t = tokens(mode)
    # a cut face is the section itself: the metal, edged in axis ink (the
    # static renderer draws one edge color)
    return {"mode": mode,
            "metal": t["colors"]["metal"],
            "schematic": t["colors"]["metal"],
            "metal_cut_fill": t["colors"]["metal"],
            "metal_cut_edge": t["colors"]["axis"],
            "field": t["scales"]["continuous"],
            "cmap": t["scales"]["dc_voltage"],
            "groups": list(t["colors"]["groups"]),
            "group_none": _drive_none_hex(mode)}


def _token_at(path: str):
    """The value at a dotted path of the token file ('field.contours'), or
    of a theme's colors where the path is 'modes.<id>.<key>' (the name the
    tokens give a theme's colors: 'modes.dark.groups' is themes/dark.json's
    colors.groups, resolved on its base)."""
    parts = path.split(".")
    if parts[0] == "modes" and len(parts) > 2:
        if parts[1] not in MODES:
            raise ValueError(f"{TOKENS_PATH.name} has no token {path!r}: "
                             f"{parts[1]!r} is not a theme ({MODES})")
        return _slot(parts[1], "colors." + ".".join(parts[2:]))
    v = _load()
    for k in parts:
        if not isinstance(v, dict) or k not in v:
            raise ValueError(f"{TOKENS_PATH.name} has no token {path!r}")
        v = v[k]
    return v


def _drive_tokens() -> dict:
    """The tokens' 'drive' block, checked against the 'groups' palette it
    applies (max_slots colors in each mode) and its none token (a color in
    every mode; the electrode neutral wherever a mode offers a choice of
    neutral, since the viewer's choice stands in for that token)."""
    d = _load()
    drv = d.get("drive")
    if not isinstance(drv, dict):
        raise ValueError(f"{TOKENS_PATH.name} has no 'drive' block")
    for m in MODES:
        n = len(_slot(m, "colors.groups"))
        if n != drv["max_slots"]:
            raise ValueError(f"{TOKENS_PATH.name}: mode '{m}' has {n} groups "
                             f"colors; drive.max_slots says "
                             f"{drv['max_slots']}")
        none = _token_at(f"modes.{m}.{drv['none_token']}")
        if not _hex_ok(none):
            raise ValueError(f"{TOKENS_PATH.name}: drive.none_token "
                             f"{drv['none_token']!r} is {none!r} in mode "
                             f"'{m}', not a '#rrggbb' color")
        if _neutral_spec(m) is not None and drv["none_token"] != NEUTRAL_TOKEN:
            raise ValueError(f"{TOKENS_PATH.name}: mode '{m}' offers a choice "
                             f"of electrode neutral, so drive.none_token must "
                             f"be {NEUTRAL_TOKEN!r}, got {drv['none_token']!r}")
    return drv


def _drive_none_hex(mode, neutral=None):
    """The none color (drive.none_token: the neutral an electrode in no
    group, or a group past the palette, is filled with) in `mode`: the
    viewer's choice of neutral for the mode (`neutral`, as check_neutral
    returns it) where one is given, else the token's."""
    choice = (neutral or {}).get(mode)
    if choice is not None:
        return neutral_hex(mode, choice)
    return _token_at(f"modes.{mode}.{_drive_tokens()['none_token']}")


# ------------------------------------------------------- electrode neutral
# The electrodes' neutral (an electrode at 0 V under DC voltage, in no group
# under a drive choice): a theme's colors.electrode.neutral, and where the
# theme offers a choice, its electrode_neutrals (the viewer picks one in
# Preferences › Appearance, each theme its own; electrode.neutral is the
# default's color).
NEUTRAL_TOKEN = "electrode.neutral"
# the DC scale's middle anchor that names the neutral in force
NEUTRAL_ANCHOR = "neutral"


def _neutrals_block() -> dict:
    """The tokens' electrode_neutrals block (its words), checked for a
    label and help."""
    b = _load().get("electrode_neutrals")
    if not isinstance(b, dict) or not all(k in b for k in ("label", "help")):
        raise ValueError(f"{TOKENS_PATH.name}: electrode_neutrals needs a "
                         f"label and help")
    return b


def _neutral_spec(mode):
    """The theme's electrode_neutrals, checked (an order of its choices, a
    default among them whose color is its colors.electrode.neutral, each
    choice a label and a '#rrggbb' hex), or None for a theme that offers no
    choice."""
    e = _slot(mode, "colors.electrode")
    if not isinstance(e, dict) or not _hex_ok(e.get("neutral")):
        raise ValueError(f"themes/{mode}.json: colors.electrode.neutral "
                         f"must be a '#rrggbb' color")
    n = _slot(mode, "electrode_neutrals")
    if n is None:
        return None
    where = f"themes/{mode}.json (or its base): electrode_neutrals"
    ch = n.get("choices") if isinstance(n, dict) else None
    if not isinstance(ch, dict) or not n.get("order") \
            or sorted(n["order"]) != sorted(ch) \
            or n.get("default") not in n["order"]:
        raise ValueError(f"{where} needs an order of its choices and a "
                         f"default among them")
    for cid in n["order"]:
        c = ch[cid]
        if not isinstance(c, dict) or "label" not in c \
                or not _hex_ok(c.get("hex")):
            raise ValueError(f"{where}.choices.{cid} needs a label and a "
                             f"'#rrggbb' hex")
    if ch[n["default"]]["hex"].lower() != e["neutral"].lower():
        raise ValueError(f"{where}: the default {n['default']!r} is "
                         f"{ch[n['default']]['hex']} but electrode.neutral is "
                         f"{e['neutral']}: the two name one color")
    return n


def neutral_choice_ids(mode: str) -> list:
    """The electrode neutrals `mode` offers, in the order shown; [] for a
    mode that offers none (its neutral is fixed)."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    spec = _neutral_spec(mode)
    return [] if spec is None else list(spec["order"])


def neutral_fixed_reason(mode: str) -> str:
    """Why `mode` offers no choice of electrode neutral, in words."""
    offered = [mode_label(m) for m in MODES if neutral_choice_ids(m)]
    return (f"{mode_label(mode)} keeps its own electrode neutral, "
            f"{_token_at(f'modes.{mode}.{NEUTRAL_TOKEN}')}: the choice is "
            f"offered in {and_words(offered)}")


def and_words(items) -> str:
    """Names in words: 'A', 'A and B', 'A, B and C'."""
    items = list(items)
    return items[0] if len(items) == 1 else \
        f"{', '.join(items[:-1])} and {items[-1]}"


def check_neutral(neutral) -> dict:
    """The viewer's choice of electrode neutral, {mode: choice id}, checked:
    each mode one that offers a choice, each id one of its choices. None or
    {} is the defaults. Refuses anything else by name."""
    if neutral is None:
        return {}
    if not isinstance(neutral, dict):
        raise ValueError(f"neutral is {{mode: choice}} (for example "
                         f"{{'light': 'graphite'}}), got {neutral!r}")
    out = {}
    for m, cid in neutral.items():
        if m not in MODES:
            raise ValueError(f"neutral names mode {m!r}; the modes are "
                             f"{list(MODES)}")
        ids = neutral_choice_ids(m)
        if not ids:
            raise ValueError(f"neutral {cid!r} for {mode_label(m)}: "
                             f"{neutral_fixed_reason(m)}")
        if cid not in ids:
            raise ValueError(f"electrode neutral {cid!r} is not offered in "
                             f"{mode_label(m)}; its choices are {ids}")
        out[m] = cid
    return out


def neutral_hex(mode: str, choice=None) -> str:
    """The electrode neutral's color in `mode`: the offered choice named, or
    with none named the mode's default (electrode.neutral). A choice the
    mode does not offer is refused by name."""
    if choice is None:
        return _token_at(f"modes.{mode}.{NEUTRAL_TOKEN}")
    ids = neutral_choice_ids(mode)
    if choice not in ids:
        raise ValueError(f"electrode neutral {choice!r} is not offered in "
                         f"{mode_label(mode)}; its choices are {ids}")
    return _neutral_spec(mode)["choices"][choice]["hex"].lower()


def neutral_label(mode: str, choice=None) -> str:
    """The name of the electrode neutral in force in `mode` (the default's
    with none named); a mode that offers no choice names its color."""
    spec = _neutral_spec(mode)
    if spec is None:
        return _token_at(f"modes.{mode}.{NEUTRAL_TOKEN}")
    return spec["choices"][choice or spec["default"]]["label"]


# ------------------------------------------------------- electrode schemes
# The electrodes' DC voltage scale and fill set (electrode_schemes): two
# choices a viewer makes apart in Preferences › Appearance › Electrode
# colors, one for every theme that offers them, each theme drawing its own
# version; the default of both is the tokens' own Teal–orange.
SCHEME_KINDS = ("dc", "fills")
# the gates each kind of scheme is checked against (electrode_scheme_checks)
SCHEME_GATES = {"dc": ("slot1", "hue", "contrast", "neutral"),
                "fills": ("slot1", "hue", "contrast", "neutral", "neighbors")}


def _schemes_block() -> dict:
    """The tokens' electrode_schemes block, checked: its words, the foot's
    words and the gates' words. The schemes themselves are color-map files
    (colormap_registry: the dc and fills menus); the themes that offer a
    choice say so in their files (scheme_modes)."""
    b = _load().get("electrode_schemes")
    keys = ("label", "scope", "foot", "gates", *SCHEME_KINDS)
    if not isinstance(b, dict) or not all(k in b for k in keys) \
            or not all(k in b["foot"] for k in ("lead", "link", "title")) \
            or not set(itertools.chain(*SCHEME_GATES.values())) \
            <= set(b["gates"]):
        raise ValueError(f"{TOKENS_PATH.name}: electrode_schemes needs "
                         f"{list(keys)}, a foot (lead, link, title) and "
                         f"words for every gate")
    return b


def _scheme_kind(kind) -> dict:
    """A kind of electrode scheme, its words from electrode_schemes.<kind>
    (a label and help; its default the registry's) and its schemes from
    the color-map files its menu offers (colormap_registry, which checks
    each file): {label, help, order, default, choices {id: the map's
    fields}}. Checked here against the theme: a scheme whose versions are
    its own (not the themes': the default's) states one for every mode
    that offers a choice of scheme; a DC scale's stored middle is the
    mode's default neutral (the stored scale is centered on it); a fill
    set holds at most drive.max_slots fills, as many in every mode; a
    scheme's stated misses name modes that offer the choice and gates of
    its kind."""
    if kind not in SCHEME_KINDS:
        raise ValueError(f"scheme kind {kind!r}: one of {list(SCHEME_KINDS)}")
    w = _schemes_block()[kind]
    if not isinstance(w, dict) or not all(x in w for x in ("label", "help")):
        raise ValueError(f"{TOKENS_PATH.name}: electrode_schemes.{kind} "
                         f"needs a label and help")
    order = colormap_registry.choice_ids(kind)
    k = dict(label=w["label"], help=w["help"], order=order,
             default=colormap_registry.default(kind),
             choices={cid: colormap_registry.choice(kind, cid)
                      for cid in order})
    n_max = int(_load()["drive"]["max_slots"])
    mid = (SCALE_STOP_COUNT - 1) // 2
    imported = set(theme_registry.imported_ids())
    for cid in order:
        c = k["choices"][cid]
        where = f"colormaps/{c['id']}.json"
        if isinstance(c["versions"], str):
            continue
        counts = set()
        for m in scheme_modes():
            v = c["versions"].get(m)
            # an imported theme takes its base's version (it keeps its
            # base's neutrals, so the version is drawn through them)
            if v is None and m in imported:
                v = c["versions"][m] = colormap_registry.version(c, m)
            if v is None:
                raise ValueError(f"{where}: versions has none for {m!r}, a "
                                 f"mode that offers a choice of scheme")
            if kind == "dc" and v["stops"][mid].lower() \
                    != neutral_hex(m).lower():
                raise ValueError(f"{where}: versions.{m}: the stored middle "
                                 f"{v['stops'][mid]} is not the mode's "
                                 f"default neutral {neutral_hex(m)}")
            if kind == "fills":
                if len(v["fills"]) > n_max:
                    raise ValueError(f"{where}: versions.{m} holds "
                                     f"{len(v['fills'])} fills; at most "
                                     f"{n_max} (drive.max_slots)")
                counts.add(len(v["fills"]))
        if len(counts) > 1:
            raise ValueError(f"{where}: its versions hold {sorted(counts)} "
                             f"fills; every mode holds as many")
        sm = c.get("stated_misses", {})
        if not set(sm) <= set(scheme_modes()) \
                or not all(set(g) <= set(SCHEME_GATES[kind])
                           for g in sm.values()):
            raise ValueError(f"{where}: stated_misses is {{mode: {{gate: "
                             f"words}}}} with modes of {scheme_modes()} and "
                             f"gates of {list(SCHEME_GATES[kind])}")
    return k


def scheme_choice_ids(kind: str) -> list:
    """The schemes of a kind ('dc' or 'fills') offered, in the order shown."""
    return list(_scheme_kind(kind)["order"])


def default_scheme() -> dict:
    """The schemes in force until the viewer picks any: {dc, fills}."""
    return {k: _scheme_kind(k)["default"] for k in SCHEME_KINDS}


def scheme_modes() -> list:
    """The theme modes that offer a choice of electrode scheme (a theme
    file's electrode_schemes), in their order."""
    out = []
    for m in MODES:
        v = _slot(m, "electrode_schemes")
        if not isinstance(v, bool):
            raise ValueError(f"themes/{m}.json (or its base): "
                             f"electrode_schemes must be true or false, got "
                             f"{v!r}")
        if v:
            out.append(m)
    return out


def scheme_fixed_reason(mode: str) -> str:
    """Why `mode` offers no choice of electrode scheme, in words."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    return (f"{mode_label(mode)} keeps its own electrode colors, its fills "
            f"and DC voltage scale: the schemes are offered in "
            f"{and_words([mode_label(m) for m in scheme_modes()])}")


def check_scheme(scheme) -> dict:
    """The viewer's electrode schemes, {dc, fills}, checked: each a scheme
    of its kind offered; a kind left out (and None or {}) takes its
    default. Returns both kinds; refuses anything else by name."""
    out = default_scheme()
    if scheme is None:
        return out
    if not isinstance(scheme, dict):
        raise ValueError(f"electrode_scheme is {{dc, fills}} (for example "
                         f"{{'dc': 'coolwarm'}}), got {scheme!r}")
    for kind, sid in scheme.items():
        if kind not in SCHEME_KINDS:
            raise ValueError(f"electrode_scheme names {kind!r}; its kinds "
                             f"are {list(SCHEME_KINDS)}")
        ids = scheme_choice_ids(kind)
        if sid not in ids:
            raise ValueError(f"{_scheme_kind(kind)['label']} {sid!r} is not "
                             f"offered; the choices are {ids}")
        out[kind] = sid
    return out


def _scheme_choice(kind, sid):
    """A scheme's color-map fields; None names the kind's default."""
    k = _scheme_kind(kind)
    sid = k["default"] if sid is None else sid
    if sid not in k["order"]:
        raise ValueError(f"{k['label']} {sid!r} is not offered; the choices "
                         f"are {list(k['order'])}")
    return sid, k["choices"][sid]


def scheme_name(kind: str, sid=None) -> str:
    """A scheme's name as a legend and a capture state it: its label and,
    in brackets, its library ('coolwarm (matplotlib)', 'Plotly
    (plotly)')."""
    _sid, c = _scheme_choice(kind, sid)
    return f"{c['label']} ({colormap_registry.library(c['source']['library'])})"


def _own(c) -> bool:
    """Whether a scheme's versions are the themes' own (a theme slot: the
    default's), not stated in its file."""
    return isinstance(c["versions"], str)


def scheme_fills(mode: str, sid=None) -> list:
    """The fills of a fill set in `mode`, in order: the tokens' own groups
    for the default and in a mode that offers no choice (Electric Bugaloo's
    neon), else the set's version for the mode."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    _sid, c = _scheme_choice("fills", sid)
    if _own(c) or mode not in scheme_modes():
        return list(tokens(mode)["colors"]["groups"])
    return [f.lower() for f in c["versions"][mode]["fills"]]


def scheme_fill_count(sid=None) -> int:
    """How many colors a fill set gives (its light version's; every offered
    mode holds as many): drive.max_slots for the tokens' own."""
    _sid, c = _scheme_choice("fills", sid)
    if _own(c):
        return drive_slot_count()
    return len(c["versions"][scheme_modes()[0]]["fills"])


def recenter_stops(stops, neutral: str) -> list:
    """A DC scale's stops re-centered on `neutral`: stop i moves in OKLab
    by (the neutral − the scale's own middle) × (1 − |i − mid| / mid), so
    the poles stay, the middle becomes the neutral, and a scale straight
    from pole to middle becomes the OKLab mix from pole to the neutral.
    Unchanged when the neutral is the middle already."""
    n = len(stops)
    if n < 3 or (n - 1) % 2:
        raise ValueError(f"a DC scale of {n} stops has no middle stop")
    half = (n - 1) // 2
    if stops[half].lower() == neutral.lower():
        return [s.lower() for s in stops]

    def lab(h):
        return _oklab_of_linear(tuple(_linear(x) for x in _rgb(h)))
    shift = [b - a for a, b in zip(lab(stops[half]), lab(neutral))]
    out = []
    for i, s in enumerate(stops):
        w = 1.0 - abs(i - half) / half
        # a pole does not move: kept as stored, not re-encoded
        out.append(s.lower() if w == 0 else _from_oklab(tuple(
            x + w * d for x, d in zip(lab(s), shift))))
    return out


def dash_px(text: str) -> list:
    """A dash token ("7px,3px") as its lengths in CSS px ([7.0, 3.0])."""
    parts = [p.strip() for p in str(text).split(",")]
    if len(parts) < 2 or not all(p.endswith("px") for p in parts):
        raise ValueError(f"dash token {text!r} is not a list of px lengths "
                         f"such as '7px,3px'")
    return [float(p[:-2]) for p in parts]


def slot_colors(n, palette, none) -> list:
    """THE rule for how n drive groups take colors: group k (from 0) takes
    palette[k] while the palette lasts; past it, the `none` gray. A color
    is never generated or repeated.
    drive_colors (the engine) and the matplotlib renderers
    (viz_core.group_outline_colors, on STYLE) both apply it."""
    pal = list(palette)
    return [pal[k] if k < len(pal) else none for k in range(int(n))]


def drive_none(neutral=None) -> dict:
    """The fill of an electrode in no group of the chosen drive dimension
    (and of a group past the palette): the mode's neutral, {token, <mode>:
    color for every mode}; `neutral` the viewer's choice (check_neutral),
    the defaults for a mode it leaves out."""
    tok = _drive_tokens()["none_token"]
    return dict(token=tok, **{m: _drive_none_hex(m, neutral) for m in MODES})


def drive_colors(n, neutral=None, fills=None) -> list:
    """The colors of n drive groups in deck order: THE one function the
    viewport colors drives (and Each electrode) with. Each is {slot,
    token, light, dark, bugaloo, dash_px}: group k (from 1) takes slot k of
    the fill set (`fills`, the viewer's electrode fill set, check_scheme;
    the default's 'groups' palette when None; scheme_fills per mode) while k
    is within the set's count (drive.max_slots for the default), its edge
    drawn solid for slots below drive.tier2_from_slot and with
    line.drive_tier2_dash (dash_px, CSS px) from it; the groups past the set
    take the none color (the neutral, `neutral` the viewer's choice), solid,
    with slot None (named in a legend, never given a generated color)."""
    drv = _drive_tokens()
    tier2 = dash_px(_load()["line"]["drive_tier2_dash"])
    count = scheme_fill_count(fills)
    sid, _c = _scheme_choice("fills", fills)
    cols = {m: slot_colors(n, scheme_fills(m, sid)[:count],
                           _drive_none_hex(m, neutral)) for m in MODES}
    out = []
    for k in range(int(n)):
        if k < count:
            slot = k + 1
            out.append(dict(slot=slot,
                            token=(f"groups.{k}" if sid == default_scheme()[
                                "fills"] else f"electrode_schemes.fills."
                                              f"{sid}.{k}"),
                            **{m: cols[m][k] for m in MODES},
                            dash_px=(list(tier2) if slot >= drv[
                                "tier2_from_slot"] else None)))
        else:
            out.append(dict(slot=None, token=drv["none_token"],
                            **{m: cols[m][k] for m in MODES},
                            dash_px=None))
    return out


def lighting_3d() -> dict:
    """The 3-D views' lights (lighting_3d), checked: views {ambient, key},
    the factors every 3-D view takes unless a look gives its own, and
    metal {<mode>: {ambient, key}} for every mode, the lit metal's (each
    theme file's lighting_3d.metal). Each factor is a fraction of full,
    above 0."""
    lt = _load().get("lighting_3d")

    def ok(v):
        return (isinstance(v, dict) and set(v) == {"ambient", "key"}
                and all(isinstance(x, (int, float)) and not isinstance(
                    x, bool) and 0 < x <= 1 for x in v.values()))
    if not isinstance(lt, dict) or not ok(lt.get("views")):
        raise ValueError(f"{TOKENS_PATH.name}: lighting_3d needs views "
                         f"{{ambient, key}} in (0, 1]")
    metal = {m: _slot(m, "lighting_3d.metal") for m in MODES}
    bad = [m for m, v in metal.items() if not ok(v)]
    if bad:
        raise ValueError(f"themes/{bad[0]}.json (or its base): "
                         f"lighting_3d.metal must be {{ambient, key}} in "
                         f"(0, 1], got {metal[bad[0]]!r}")
    return dict(views=dict(lt["views"]), metal=metal)


def drive_kinds() -> dict:
    """The drive kinds a deck's electrodes carry, from the tokens: {kind:
    {label, slot}} in the tokens' order (RF, traveling wave, DC ladder,
    fixed DC); slot is the kind's fixed drive slot, None for fixed DC (the
    none gray)."""
    k = _drive_tokens()["kinds"]
    return {kid: dict(label=k[kid]["label"], slot=k[kid]["slot"])
            for kid in k["order"]}


def drive_dimensions() -> dict:
    """The drive dimensions a front end colors electrodes by, from the
    tokens: {id: label} in the order shown ('kind', 'rf_group', 'tw_phase',
    'dc_ladder')."""
    c = _drive_tokens()["color_by"]
    return {d: c[d]["label"] for d in c["order"]}


def authored_line() -> dict:
    """How the authored overlay is drawn: width (CSS px) and dash_px (CSS
    px), from the line tokens; its color is view_colors()['authored']."""
    ln = _load()["line"]
    return dict(width=float(ln["authored_width"]),
                dash_px=dash_px(ln["authored_dash"]))


def drive_slot_count() -> int:
    """How many drive groups of one dimension get a color of their own
    (drive.max_slots); later ones take the none gray."""
    return int(_drive_tokens()["max_slots"])


def drive_split_px() -> float:
    """The length (CSS px) of each color's segment along the outline of an
    electrode in two or more groups of the chosen dimension."""
    return float(_load()["line"]["drive_split_px"])


def glow() -> dict:
    """The glow (ui.glow), checked: its blur in px per mode (0 where it
    draws nothing; each theme file's ui.glow.px), and the ion paths' halo
    width (px) and opacity."""
    g = _shared_as_before()["ui"].get("glow")
    px = {m: _slot(m, "ui.glow.px") for m in MODES}
    if not isinstance(g, dict) \
            or not all(isinstance(v, (int, float)) and not isinstance(
                v, bool) and v >= 0 for v in px.values()) \
            or not g.get("path_width_px", 0) > 0 \
            or not 0 < g.get("path_alpha", 0) <= 1:
        raise ValueError(f"{TOKENS_PATH.name}: ui.glow needs a positive "
                         f"path_width_px and a path_alpha in (0, 1], and "
                         f"each theme's ui.glow.px 0 or more, got {px}")
    out = copy.deepcopy(g)
    out["px"] = px
    return out


def _color_scheme(mode: str) -> str:
    """The browser's color-scheme for a theme ('light' or 'dark', its
    form controls and scroll bars): its root theme's system kind (Paper
    on Light, Slate CAD on Dark), else its surface's OKLCH lightness."""
    root = theme_registry.chain(mode)[-1]
    kind = theme_registry.info(root)["system"]
    if kind in theme_registry.SYSTEM_KINDS:
        return kind
    return "dark" if oklch(tokens(mode)["colors"]["surface"])[0] < 0.5 \
        else "light"


def ui_css() -> str:
    """The web client's tokens as CSS custom properties: the shared UI
    sizes and the colours of the theme the system's light preference picks
    (Light) on :root, those of the theme its dark preference picks (Dark)
    both under the system preference (unless the page pins light) and under
    an explicit data-theme="<its id>", and every other theme's colours
    under data-theme="<its id>" only, in the themes' order (Electric
    Bugaloo: the system preference never picks it). Each mode's block sets
    the glow's blur (--ig-ui-glow, 0px where the mode has none). The web
    client's src/theme/tokens.css is this text, written by the token writer
    and held equal to it by a test, so the client and the Python renderers
    read one source."""
    light, dark = _system_mode("light"), _system_mode("dark")
    t_light, t_dark = tokens(light), tokens(dark)
    u = t_light["ui"]
    glow_px = glow()["px"]

    def colours(t, mode):
        c = t["colors"]
        out = [f"  --ig-ui-{k.replace('_', '-')}: {v};"
               for k, v in c["ui"].items()]
        out += [f"  --ig-{k.replace('_', '-')}: {v};"
                for k, v in c["semantic"].items()]
        out += [f"  --ig-series-{i}: {v};"
                for i, v in enumerate(c["categorical"], start=1)]
        out.append(f"  --ig-ui-glow: {glow_px[mode]:g}px;")
        return out

    sizes = [f"  --ig-ui-font: {u['font_family']};",
             f"  --ig-ui-space: {u['space']}px;",
             f"  --ig-ui-panel-padding: {u['panel_padding']}px;",
             f"  --ig-ui-rail-width: {u['rail_width']}px;",
             f"  --ig-ui-inspector-width: {u['inspector_width']}px;",
             f"  --ig-plot-size-min: {text_scale_range()['size_min']}px;"]
    for group, prefix in (("font_size", "size"), ("radius", "radius"),
                          ("control_height", "control"),
                          ("motion_ms", "motion")):
        unit = "ms" if group == "motion_ms" else "px"
        sizes += [f"  --ig-ui-{prefix}-{k}: {v}{unit};"
                  for k, v in u[group].items()]
    dark_lines = colours(t_dark, dark)
    others = "".join(f":root[data-theme=\"{m}\"] {{\n"
                     + "\n".join(colours(tokens(m), m)) + "\n}\n"
                     for m in MODES if m not in (light, dark))
    # each theme's color-scheme (_color_scheme), one rule per kind
    for kind in theme_registry.SYSTEM_KINDS:
        ms = [m for m in MODES if _color_scheme(m) == kind]
        others += (",\n".join(f":root[data-theme=\"{m}\"]" for m in ms)
                   + f" {{\n  color-scheme: {kind};\n}}\n")
    return ("/* Generated from ion_gym/viz/theme_tokens.json by "
            "ion_gym.viz.theme.ui_css; do not edit. */\n"
            + ":root {\n" + "\n".join(sizes + colours(t_light, light))
            + "\n}\n"
            + "@media (prefers-color-scheme: dark) {\n"
            + f"  :root:not([data-theme=\"{light}\"]) {{\n"
            + "\n".join("  " + ln for ln in dark_lines) + "\n  }\n}\n"
            + f":root[data-theme=\"{dark}\"] {{\n" + "\n".join(dark_lines)
            + "\n}\n"
            + others
            + "@media (prefers-reduced-motion: reduce) {\n"
            + "  :root {\n    --ig-ui-motion-fast: 0ms;\n"
            + "    --ig-ui-motion-normal: 0ms;\n  }\n}\n")


def _plot_palette_ids() -> list:
    """The plot palettes' ids (the color-map files the palettes menu
    offers), in their order, checked: the first is the default (theme_tokens
    palettes.default), the theme's own categorical palette (THEME_SCHEME),
    as a front end takes the first for the default."""
    ids = colormap_registry.choice_ids("palettes")
    if ids[0] != THEME_SCHEME or colormap_registry.default("palettes") \
            != THEME_SCHEME:
        raise ValueError(f"the plot palettes must start with the default, "
                         f"{THEME_SCHEME} (colormaps/, palettes order 1; "
                         f"{TOKENS_PATH.name} palettes.default); got {ids} "
                         f"and {colormap_registry.default('palettes')!r}")
    return ids


def palettes() -> list:
    """The plot palettes a front end offers, in their order (the first is
    the default): id, label, blurb, and the series colors in every mode. A
    palette whose versions are a theme slot (ion_gym) is the modes'
    categorical palette; one that states colors but no version for a theme
    takes its base's (colormap_registry.version: Okabe-Ito and Deep keep
    their dark versions in Electric Bugaloo)."""
    out = []
    for pid in _plot_palette_ids():
        c = colormap_registry.choice("palettes", pid)
        out.append(dict(
            id=pid, label=c["label"], blurb=c["blurb"],
            **{m: list(_slot(m, c["versions"]) if _own(c)
                       else colormap_registry.version(c, m))
               for m in MODES}))
    return out


def plot_palettes_json() -> str:
    """The plot palettes (palettes) as the text of the web client's
    generated file (plotPalettes.json, written by the token writer): each
    palette's id, label, blurb and its series colors resolved for every
    theme, so the client resolves no version itself."""
    return json.dumps(dict(
        about=("Generated from ion_gym/viz/colormaps/ by "
               "ion_gym.viz.theme.plot_palettes_json; do not edit."),
        palettes=palettes()), indent=1, ensure_ascii=False) + "\n"


# The analysis color schemes: the theme's own palettes (the categorical
# one first), then Plotly's named qualitative palettes.
THEME_SCHEME = "ion_gym"
PALETTE_SCHEMES = tuple(_plot_palette_ids())
PLOTLY_SCHEMES = ("Plotly", "D3", "G10", "T10", "Dark24", "Set1", "Set2",
                  "Bold", "Safe", "Vivid")
SCHEMES = PALETTE_SCHEMES + PLOTLY_SCHEMES


def scheme_colors(name: str, mode: str = DEFAULT_MODE) -> list:
    """A named categorical color scheme as a list of colors: a theme
    palette in `mode`, or a Plotly qualitative palette. Refuses a name
    SCHEMES does not offer."""
    if name in PALETTE_SCHEMES:
        if mode not in MODES:
            raise ValueError(f"theme mode must be one of {MODES}, got "
                             f"{mode!r}")
        return next(p[mode] for p in palettes() if p["id"] == name)
    if name not in PLOTLY_SCHEMES:
        raise ValueError(f"unknown color scheme {name!r}; known: "
                         f"{list(SCHEMES)}")
    import plotly.colors as pc
    return list(getattr(pc.qualitative, name))


def fate_color(kind, mode: str = DEFAULT_MODE) -> str:
    """Colour for an ion fate code. THE one table: every figure that
    colours by fate reads it here.

    Fate k takes categorical slot k, so the named fates
    (ion_envelope.FATE_NAME, codes 0 to 7) never share a colour. The
    unknown fate, and any code the vocabulary does not name, takes the
    'unknown' grey. A named fate with no slot left is refused rather
    than given a repeated colour."""
    from ion_gym.physics.ion_envelope import FATE_NAME, UNKNOWN_FATE
    c = tokens(mode)["colors"]
    k = int(kind)
    if k == UNKNOWN_FATE or k not in FATE_NAME:
        return c["semantic"]["unknown"]
    if 0 <= k < len(c["categorical"]):
        return c["categorical"][k]
    raise ValueError(
        f"fate {k} ({FATE_NAME[k]}) has no color: the categorical palette "
        f"has {len(c['categorical'])} slots for fates 0 to "
        f"{len(c['categorical']) - 1}")


def _both(path, token):
    """{token, light, dark, bugaloo} for one color, read at `path` in each
    mode."""
    out = dict(token=token)
    for m in MODES:
        v = tokens(m)["colors"]
        for k in path:
            v = v[k]
        out[m] = v
    return out


def view_colors() -> dict:
    """The viewport's fixed colors, each {token, <mode>: color for every
    mode}: metal (the
    cut faces too: they are the section itself, edged in the drive
    colors), the authored overlay (the text ink), the axis ink (hover and
    pick marks, the cut plane and its handle), kill bounds, grid
    electrodes, each station kind (station_<kind>), the field layer's
    inks (field_contour, path_casing, cut_frame, stale_hatch), and a staged
    assembly's seam (the accent). A front end
    picks the value for its theme and changes nothing else."""
    out = dict(metal=_both(("metal",), "metal"),
               authored=_both(("text",), "text"),
               axis=_both(("axis",), "axis"),
               kill_bound=_both(("semantic", "kill_bound"),
                                "semantic.kill_bound"),
               grid_electrode=_both(("semantic", "grid_electrode"),
                                    "semantic.grid_electrode"))
    for kind in tokens(DEFAULT_MODE)["colors"]["stations"]:
        out[f"station_{kind}"] = _both(("stations", kind), f"stations.{kind}")
    for ink, name in (("contour", "field_contour"),
                      ("path_casing", "path_casing"),
                      ("cut_frame", "cut_frame"),
                      ("stale_hatch", "stale_hatch")):
        out[name] = _both(("field", ink), f"field.{ink}")
    # a staged assembly's seam (the View's whole assembly), dashed in the
    # accent the boards draw it in
    out["seam"] = _both(("ui", "accent"), "ui.accent")
    return out


def metal_words() -> dict:
    """The words and steps of how the views draw the metal (paths.metal):
    the Metal menu's Draw, Fill, Opacity and Lines, the Show overlay's
    words for each drawing, and the Colors menu's own choices (DC voltage,
    Each electrode), checked: Draw's default is one of its choices, the
    opacity steps rise to 1.0 and hold the see-through default under it,
    and the Lines default is one of those steps (the edges' opacity takes
    the same steps, so a line opacity that follows the See-through fill is
    always a Lines step) and Follow the fill's default is on or off."""
    m = copy.deepcopy(_load()["paths"]["metal"])
    ids = [c["id"] for c in m["draw"]["choices"]]
    if m["draw"]["default"] not in ids:
        raise ValueError(f"{TOKENS_PATH.name}: paths.metal.draw.default "
                         f"{m['draw']['default']!r} is not one of {ids}")
    steps = [float(s) for s in m["opacity"]["steps"]]
    if steps != sorted(steps) or steps[-1] != 1.0 or not steps[0] > 0:
        raise ValueError(f"{TOKENS_PATH.name}: paths.metal.opacity.steps "
                         f"{steps} must rise from above 0 to 1.0")
    if float(m["opacity"]["see_through_default"]) not in steps[:-1]:
        raise ValueError(f"{TOKENS_PATH.name}: paths.metal.opacity."
                         f"see_through_default is not a step under 1.0")
    if float(m["lines"]["default"]) not in steps:
        raise ValueError(f"{TOKENS_PATH.name}: paths.metal.lines.default "
                         f"{m['lines']['default']!r} is not one of the "
                         f"opacity steps {steps}")
    if not isinstance(m["lines"]["follow"]["default"], bool):
        raise ValueError(f"{TOKENS_PATH.name}: paths.metal.lines.follow."
                         f"default {m['lines']['follow']['default']!r} is "
                         f"not true or false")
    return m


def dc_voltage_stops(mode: str, choice=None, scheme=None) -> list:
    """The DC voltage scale's SCALE_STOP_COUNT stops in `mode`, its middle
    the electrode neutral `choice` (the mode's default when None), so 0 V is
    always the neutral in force. `scheme` is the viewer's DC voltage scale
    (electrode_schemes.dc; the default when None). A library scale (in a
    mode that offers the choice) is its stored stops re-centered on the
    neutral (recenter_stops). The default, and every scheme in a mode that
    offers none, is the theme's scales.dc_voltage_versions (its file's, or
    its base's): a version's explicit stops, or its three anchors (minus,
    'neutral', plus) mixed through the neutral, each arm in OKLab
    (mix_oklab), which is the same rule applied to a scale straight from
    each pole to the middle."""
    sid, c = _scheme_choice("dc", scheme)
    if not _own(c) and mode in scheme_modes():
        return recenter_stops(c["versions"][mode]["stops"],
                              neutral_hex(mode, choice))
    v = _slot(mode, "scales.dc_voltage_versions")
    file = f"themes/{mode}.json (or its base)"
    where = f"{file}: scales.dc_voltage_versions"
    if not isinstance(v, dict):
        raise ValueError(f"{where} must be {{anchors}} or {{stops}}, got "
                         f"{v!r}")
    if "anchors" not in v:
        _check_version(v, "scales.dc_voltage_versions", file)
        return _sampled(v)
    a = v["anchors"]
    if not isinstance(a, list) or len(a) != 3 or a[1] != NEUTRAL_ANCHOR \
            or not _hex_ok(a[0]) or not _hex_ok(a[2]):
        raise ValueError(f"{where}.anchors must be [minus '#rrggbb', "
                         f"{NEUTRAL_ANCHOR!r}, plus '#rrggbb'], got {a!r}")
    if (SCALE_STOP_COUNT - 1) % 2:
        raise ValueError(f"{where}: {SCALE_STOP_COUNT} stops have no middle "
                         f"stop for the neutral")
    mid = neutral_hex(mode, choice)
    half = (SCALE_STOP_COUNT - 1) // 2
    return ([mix_oklab(a[0], mid, i / half) for i in range(half + 1)]
            + [mix_oklab(mid, a[2], i / half) for i in range(1, half + 1)])


def dc_voltage_scale(neutral=None, scheme=None) -> dict:
    """The DC voltage scale in every mode: {token, rule, <mode>:
    SCALE_STOP_COUNT stops (dc_voltage_stops)}, the viewer's DC voltage
    scale `scheme` (electrode_schemes.dc; the default,
    scales.dc_voltage_versions, when None), its middle the electrode neutral
    in force (`neutral`, the viewer's choice as check_neutral returns it;
    the defaults for a mode it leaves out)."""
    chosen = neutral or {}
    sid, c = _scheme_choice("dc", scheme)
    out = dict(token=("scales.dc_voltage_versions" if _own(c)
                      else f"electrode_schemes.dc.{sid}"),
               rule="symmetric about 0 V: from minus to plus the largest "
                    "|V| over the deck's electrodes")
    for m in MODES:
        out[m] = dc_voltage_stops(m, chosen.get(m), sid)
    return out


def dc_voltage_poles(mode: str, scheme=None) -> tuple:
    """The DC voltage scale's two ends in `mode` (minus, plus)."""
    stops = dc_voltage_stops(mode, None, scheme)
    return stops[0], stops[-1]


def _from_oklab(lab) -> str:
    """The '#rrggbb' of an OKLab (L, a, b): its linear sRGB clipped to the
    gamut, encoded, and each channel rounded half up."""
    L, a, b = lab
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    lin = (4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
           -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
           -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_)
    out = []
    for c in lin:
        c = min(1.0, max(0.0, c))
        e = 12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        out.append(min(255, max(0, int(e * 255.0 + 0.5))))
    return "#" + "".join(f"{v:02x}" for v in out)


def mix_oklab(a: str, b: str, t: float) -> str:
    """The color a fraction t (0 to 1) of the way from `a` to `b`, mixed in
    OKLab (the DC scale's arms)."""
    p = _oklab_of_linear(tuple(_linear(x) for x in _rgb(a)))
    q = _oklab_of_linear(tuple(_linear(x) for x in _rgb(b)))
    return _from_oklab(tuple(x + (y - x) * float(t) for x, y in zip(p, q)))


def scale_color(stops, t: float) -> str:
    """The color at t (0 to 1, clipped) along equally spaced stops,
    interpolated linearly in sRGB between the two neighbors, as a front end
    interpolates a scale: '#rrggbb'."""
    n = len(stops) - 1
    if n < 1:
        raise ValueError(f"a scale needs two or more stops, got {len(stops)}")
    x = min(max(float(t), 0.0), 1.0) * n
    i = min(int(x), n - 1)
    f = x - i
    a, b = _rgb(stops[i]), _rgb(stops[i + 1])
    return "#" + "".join(f"{min(255, max(0, int(p + (q - p) * f + 0.5))):02x}"
                         for p, q in zip(a, b))


# ------------------------------------------------------------ field colors
# The field scales and the path palette a viewer chooses (Preferences >
# Appearance), resolved from the tokens: each scale choice's stops in each
# mode, the contour ink over each stop at each shading opacity, and the
# opacity note's contrasts. A front end reads these and computes no color.

SCALE_KINDS = ("magnitude", "signed")
# the stops a field scale is sent as (equally spaced; a front end
# interpolates linearly between them)
SCALE_STOP_COUNT = colormap_registry.STOP_COUNT
# the targets the scale choices were validated to, which the opacity note
# checks: the end that recedes into the surface reads as a mark in dark
# (2:1 and normal-vision dE 15); the strong ends 3:1 in both modes
RECEDE_CONTRAST = 2.0
RECEDE_DELTA_E = 15.0
STRONG_CONTRAST = 3.0


def _rgb(hexv):
    return tuple(int(hexv[i:i + 2], 16) for i in (1, 3, 5))


def _linear(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def contrast_ratio(a: str, b: str) -> float:
    """The WCAG 2 contrast ratio of two '#rrggbb' colors (1 to 21)."""
    def lum(h):
        r, g, b_ = (_linear(x) for x in _rgb(h))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b_
    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def blend(color: str, surface: str, alpha: float) -> str:
    """`color` drawn at opacity `alpha` over `surface`, in sRGB, rounded to
    the nearest '#rrggbb' (halves up), as the shading reads on screen."""
    out = []
    for c, s in zip(_rgb(color), _rgb(surface)):
        v = alpha * c + (1.0 - alpha) * s
        out.append(min(255, max(0, int(v + 0.5))))
    return "#" + "".join(f"{v:02x}" for v in out)


def delta_e(a: str, b: str) -> float:
    """The normal-vision color difference of two '#rrggbb' colors: the
    Euclidean distance in OKLab, times 100."""
    def oklab(h):
        r, g, b_ = (_linear(x) for x in _rgb(h))
        lms = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b_,
               0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b_,
               0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b_)
        l_, m_, s_ = (abs(v) ** (1.0 / 3.0) * (1 if v >= 0 else -1)
                      for v in lms)
        return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)
    p, q = oklab(a), oklab(b)
    return 100.0 * sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5


def _check_version(v, where, file=None):
    """A scale version names a cmap (with an optional 'from' and 'to') or
    SCALE_STOP_COUNT explicit stops, one of the two. `file` is where it is
    stated (the token file when None)."""
    file = file or TOKENS_PATH.name
    if not isinstance(v, dict) or ("cmap" in v) == ("stops" in v):
        raise ValueError(f"{file}: {where} names a cmap or stops, one of "
                         f"the two")
    if "stops" in v and len(v["stops"]) != SCALE_STOP_COUNT:
        raise ValueError(f"{file}: {where} has {len(v['stops'])} stops, not "
                         f"{SCALE_STOP_COUNT}")


def _scale_choices() -> dict:
    """The field scale kinds, each {label, applies, help, default, order,
    choices {id: the map's fields}}: its words from scales.choices.<kind>
    and its choices from the color-map files its menu offers
    (colormap_registry, which checks each file: a label, a version for each
    root theme, Light and Dark, a cmap with an optional 'from' and 'to' or
    SCALE_STOP_COUNT stops, and optionally one for a theme with a base,
    Electric Bugaloo, which otherwise takes its base's; a magnitude choice
    a path density version the same way)."""
    ch = _load()["scales"].get("choices")
    if not isinstance(ch, dict):
        raise ValueError(f"{TOKENS_PATH.name} has no scales.choices")
    out = {}
    for kind in SCALE_KINDS:
        w = ch.get(kind)
        if not isinstance(w, dict) \
                or not all(x in w for x in ("label", "applies", "help")):
            raise ValueError(f"{TOKENS_PATH.name}: scales.choices.{kind} "
                             f"needs a label, applies and help")
        order = colormap_registry.choice_ids(kind)
        out[kind] = dict(label=w["label"], applies=w["applies"],
                         help=w["help"], order=order,
                         default=colormap_registry.default(kind),
                         choices={cid: colormap_registry.choice(kind, cid)
                                  for cid in order})
    return out


def _sampled(v) -> list:
    """A scale version's SCALE_STOP_COUNT stops: its explicit stops, or its
    cmap sampled at equally spaced points from 'from' (0) to 'to' (1)."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    if "stops" in v:
        return [str(s).lower() for s in v["stops"]]
    cmap = colormaps[v["cmap"]]
    t0, t1 = float(v.get("from", 0.0)), float(v.get("to", 1.0))
    n = SCALE_STOP_COUNT - 1
    return [to_hex(cmap(t0 + (t1 - t0) * i / n)) for i in range(n + 1)]


def scale_choice_ids(kind: str) -> list:
    """The ids of a field scale kind's choices, in the order shown."""
    if kind not in SCALE_KINDS:
        raise ValueError(f"scale kind {kind!r}: one of {list(SCALE_KINDS)}")
    return list(_scale_choices()[kind]["order"])


def default_scale(kind: str) -> str:
    """The choice a field scale kind takes until the viewer picks one."""
    if kind not in SCALE_KINDS:
        raise ValueError(f"scale kind {kind!r}: one of {list(SCALE_KINDS)}")
    return _scale_choices()[kind]["default"]


def scale_stops(kind: str, choice: str, mode: str) -> list:
    """A field scale choice's SCALE_STOP_COUNT equally spaced stops in
    `mode`: its cmap sampled from 'from' (0 when absent) to 1, or its
    explicit stops; in a theme the choice leaves out, its base's version
    (_version). An unknown kind, choice or mode is refused by name."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    order = scale_choice_ids(kind)
    if choice not in order:
        raise ValueError(f"{kind} scale {choice!r}: one of {order}")
    return _sampled(colormap_registry.version(
        _scale_choices()[kind]["choices"][choice], mode))


def density_stops(choice: str, mode: str) -> list:
    """The path density's version of a Magnitude choice in `mode`
    (view.density): SCALE_STOP_COUNT stops from the least ion-time (next
    to the surface) to the most; in a theme the choice leaves out, its
    base's version. An unknown choice or mode is refused by name."""
    if mode not in MODES:
        raise ValueError(f"theme mode must be one of {MODES}, got {mode!r}")
    order = scale_choice_ids("magnitude")
    if choice not in order:
        raise ValueError(f"magnitude scale {choice!r}: one of {order}")
    return _sampled(colormap_registry.version(
        _scale_choices()["magnitude"]["choices"][choice], mode, "density"))


def hotspot_scale() -> dict:
    """The hot-spot map's scale (scales.hotspot): its label, its about
    text and its SCALE_STOP_COUNT stops in every mode (each theme file's
    scales.hotspot, or its base's: Electric Bugaloo takes the dark cut),
    from the floor to the hottest cell. Refuses a token entry without a
    label and a theme's cut that is not a scale version."""
    s = _load()["scales"]
    e = s.get("hotspot")
    if not isinstance(e, dict) or "label" not in e:
        raise ValueError(f"{TOKENS_PATH.name} has no scales.hotspot with a "
                         f"label")
    cuts = {m: _slot(m, "scales.hotspot") for m in MODES}
    for m, v in cuts.items():
        _check_version(v, "scales.hotspot", f"themes/{m}.json (or its base)")
    return dict(label=e["label"], about=s.get("hotspot_about", ""),
                stops={m: _sampled(v) for m, v in cuts.items()})


def hotspot_checks(mode: str) -> list:
    """The hot-spot scale's stops in `mode` through the validator's ordinal
    checks (ramp_checks; ids hotspot_*), each passed or its miss stated."""
    stops = hotspot_scale()["stops"][mode]
    return [dict(x, id=x["id"].replace("magnitude_", "hotspot_"))
            for x in ramp_checks(stops, mode, "hot-spot map")]


def field_controls() -> dict:
    """The field layer's controls from the tokens' 'field' block (a copy),
    checked: shading and contours each with a label, a key and an on/off
    default; the opacity and the line count each with steps and a default
    among them."""
    f = copy.deepcopy(_load()["field"])
    for part, stepped in (("shading", "opacity"), ("contours", "lines")):
        p = f.get(part)
        if not isinstance(p, dict) or not isinstance(p.get("default"), bool) \
                or not all(k in p for k in ("label", "key", stepped)):
            raise ValueError(f"{TOKENS_PATH.name}: field.{part} needs a "
                             f"label, a key, an on/off default and "
                             f"{stepped}")
        s = p[stepped]
        if not s.get("steps") or s.get("default") not in s["steps"]:
            raise ValueError(f"{TOKENS_PATH.name}: field.{part}.{stepped} "
                             f"needs steps and a default among them")
    return f


def contour_inks(stops, mode: str, alpha: float) -> list:
    """The ink of a contour line over each stop drawn at opacity `alpha`
    on `mode`'s surface: of the inks field.contours.inks names, the one
    that contrasts more with the blended stop (the first on a tie)."""
    surface = tokens(mode)["colors"]["surface"]
    inks = [_token_at(p) for p in field_controls()["contours"]["inks"]]
    out = []
    for s in stops:
        bg = blend(s, surface, alpha)
        out.append(max(inks, key=lambda ink: contrast_ratio(ink, bg)))
    return out


def _scale_ends(kind, stops, surface):
    """(the end that recedes into the surface, the strong ends) of a scale:
    a signed scale's neutral and its two poles; a magnitude scale's end
    with the lower contrast against the surface and the other end."""
    if kind == "signed":
        return stops[len(stops) // 2], [stops[0], stops[-1]]
    lo, hi = stops[0], stops[-1]
    if contrast_ratio(lo, surface) <= contrast_ratio(hi, surface):
        return lo, [hi]
    return hi, [lo]


def scale_checks(kind: str, choice: str, mode: str, alpha: float) -> dict:
    """The validator's checks of a scale choice blended at `alpha` over
    `mode`'s surface: the receding end's contrast and dE, the weakest
    strong end's contrast, and the worst contour ink's contrast."""
    surface = tokens(mode)["colors"]["surface"]
    stops = scale_stops(kind, choice, mode)
    near, strong = _scale_ends(kind, stops, surface)
    nb = blend(near, surface, alpha)
    inks = contour_inks(stops, mode, alpha)
    return dict(
        near=round(contrast_ratio(nb, surface), 2),
        near_delta_e=round(delta_e(nb, surface), 1),
        far=round(min(contrast_ratio(blend(s, surface, alpha), surface)
                      for s in strong), 2),
        ink=round(min(contrast_ratio(i, blend(s, surface, alpha))
                      for i, s in zip(inks, stops)), 2))


def opacity_note(kind: str, choice: str, alpha: float) -> dict:
    """The Field menu's note on the shading at `alpha` for a scale choice:
    the receding end (dark, against its target; light, recorded) and the
    strong ends in both modes, with a warning naming each target missed.
    Light and dark are the themes the system's light and dark preferences
    pick; another theme's own note is mode_opacity_note."""
    d = scale_checks(kind, choice, _system_mode("dark"), alpha)
    lt = scale_checks(kind, choice, _system_mode("light"), alpha)
    label = _scale_choices()[kind]["choices"][choice]["label"]
    warn = []
    if kind == "magnitude":
        if d["near"] < RECEDE_CONTRAST or d["near_delta_e"] < RECEDE_DELTA_E:
            warn.append("dark low end under 2:1")
        if d["far"] < STRONG_CONTRAST or lt["far"] < STRONG_CONTRAST:
            warn.append("far end under 3:1")
        text = (f"{label} at {alpha:g}: dark low end {d['near']:.2f}:1 "
                f"(ΔE {d['near_delta_e']:.1f}) · light top end "
                f"{lt['near']:.2f}:1 (recorded) · far ends {d['far']:.2f} "
                f"and {lt['far']:.2f}:1")
    else:
        if d["near"] < RECEDE_CONTRAST or d["near_delta_e"] < RECEDE_DELTA_E:
            warn.append("dark neutral under 2:1")
        if d["far"] < STRONG_CONTRAST or lt["far"] < STRONG_CONTRAST:
            which = (f"light {lt['far']:.2f}" if lt["far"] < STRONG_CONTRAST
                     else f"dark {d['far']:.2f}")
            warn.append(f"a pole under 3:1 ({which}:1)")
        text = (f"{label} at {alpha:g}: dark neutral {d['near']:.2f}:1 "
                f"(ΔE {d['near_delta_e']:.1f}) · light neutral "
                f"{lt['near']:.2f}:1 (recorded) · weaker pole "
                f"{d['far']:.2f} dark, {lt['far']:.2f} light")
    text += (". Under target: " + "; ".join(warn) + ".") if warn else "."
    return dict(text=text, warn=bool(warn))


def mode_opacity_note(kind: str, choice: str, alpha: float,
                      mode: str) -> dict:
    """The Field menu's note on the shading at `alpha` in a noted mode
    (theme_checks.noted: Electric Bugaloo), whose version the light and
    dark note does not cover: its receding end (a magnitude scale's low
    end, a signed scale's neutral) and its strong ends on the mode's own
    surface, against the targets the dark versions keep, each miss named."""
    c = scale_checks(kind, choice, mode, alpha)
    label = _scale_choices()[kind]["choices"][choice]["label"]
    near = "low end" if kind == "magnitude" else "neutral"
    warn = []
    if c["near"] < RECEDE_CONTRAST or c["near_delta_e"] < RECEDE_DELTA_E:
        warn.append(f"{near} under {RECEDE_CONTRAST:g}:1")
    if c["far"] < STRONG_CONTRAST:
        warn.append(f"far end under {STRONG_CONTRAST:g}:1")
    text = (f"{label} at {alpha:g}, {mode_label(mode)}: {near} "
            f"{c['near']:.2f}:1 (ΔE {c['near_delta_e']:.1f}) · far "
            f"end{'s' if kind == 'signed' else ''} {c['far']:.2f}:1")
    text += (". Under target: " + "; ".join(warn) + ".") if warn else "."
    return dict(text=text, warn=bool(warn))


def path_palettes() -> dict:
    """The path palette choices (palettes.paths) in the order shown: 'same'
    (follows the plot palette) first, then every plot palette by id in its
    order, each with its label and blurb; the default; the row's label and
    help."""
    p = _load()["palettes"].get("paths")
    if not isinstance(p, dict) \
            or not all(k in p for k in ("label", "help", "default", "same")):
        raise ValueError(f"{TOKENS_PATH.name}: palettes.paths needs a "
                         f"label, help, a default and the words of 'same'")
    choices = [dict(id="same", label=p["same"]["label"],
                    blurb=p["same"]["blurb"], same=True)]
    choices += [dict(id=x["id"], label=x["label"], blurb=x["blurb"],
                     same=False) for x in palettes()]
    ids = [c["id"] for c in choices]
    if p["default"] not in ids:
        raise ValueError(f"{TOKENS_PATH.name}: palettes.paths.default "
                         f"{p['default']!r} is not one of {ids}")
    return dict(label=p["label"], help=p["help"], default=p["default"],
                choices=choices)


def path_scheme(choice: str, plot_scheme: str) -> str:
    """The palette the path palette `choice` colors paths by mass with:
    the plot scheme for 'same', else the chosen palette. A choice that is
    not offered is refused by name."""
    ids = [c["id"] for c in path_palettes()["choices"]]
    if choice not in ids:
        raise ValueError(f"path palette {choice!r}: one of {ids}")
    return plot_scheme if choice == "same" else choice


PE_SHEET_LOOKS = ("topo", "magnitude")


def _hex_ok(v) -> bool:
    return (isinstance(v, str) and len(v) == 7 and v[0] == "#"
            and all(c in "0123456789abcdefABCDEF" for c in v[1:]))


def is_hex(v) -> bool:
    """Whether `v` is a '#rrggbb' color."""
    return _hex_ok(v)


def pe_sheet() -> dict:
    """The PE surface's look from the tokens' 'pe_sheet' block, checked
    and resolved: each mode's look ('topo' or 'magnitude', each theme
    file's pe_sheet), the topo look (its label, stops from the lowest PE
    to the highest, mesh and contour inks, the map's contour width, the
    landscape's lighting), the most mesh lines per axis, the landscape's
    opacity (label, help, the steps its steps_token names, a default among
    them) and the viewer's choice (scales.choices.pe_surface: label, help,
    default, choices in order)."""
    p = copy.deepcopy(_load().get("pe_sheet"))
    where = f"{TOKENS_PATH.name}: pe_sheet"
    if not isinstance(p, dict):
        raise ValueError(f"{TOKENS_PATH.name} has no pe_sheet")
    modes = {m: _slot(m, "pe_sheet") for m in MODES}
    bad = [m for m, v in modes.items() if v not in PE_SHEET_LOOKS]
    if bad:
        raise ValueError(f"themes/{bad[0]}.json (or its base): pe_sheet "
                         f"names a look of {PE_SHEET_LOOKS}, got "
                         f"{modes[bad[0]]!r}")
    topo = p.get("topo")
    light = (topo or {}).get("lighting", {})
    if not isinstance(topo, dict) or "label" not in topo \
            or len(topo.get("stops", [])) < 2 \
            or not all(_hex_ok(s) for s in topo["stops"]) \
            or not _hex_ok(topo.get("mesh")) \
            or not _hex_ok(topo.get("contour")) \
            or not isinstance(topo.get("contour_width"), (int, float)) \
            or not all(isinstance(light.get(k), (int, float))
                       for k in ("ambient", "key")):
        raise ValueError(f"{where}.topo needs a label, two or more "
                         f"'#rrggbb' stops, mesh and contour inks, a "
                         f"contour_width and lighting (ambient, key)")
    n = p.get("mesh_lines_max")
    if not isinstance(n, int) or n < 2:
        raise ValueError(f"{where}.mesh_lines_max must be an integer of 2 "
                         f"or more, got {n!r}")
    op = p.get("opacity")
    if not isinstance(op, dict) or "steps_token" not in op:
        raise ValueError(f"{where}.opacity needs a label, help, "
                         f"steps_token and a default")
    steps = list(_token_at(op.pop("steps_token")))
    if op.get("default") not in steps:
        raise ValueError(f"{where}.opacity.default {op.get('default')!r} is "
                         f"not one of its steps {steps}")
    op["steps"] = steps
    ch = _load()["scales"]["choices"].get("pe_surface")
    if not isinstance(ch, dict) or not ch.get("order") \
            or ch.get("default") not in ch["order"] \
            or set(ch["order"]) != set(PE_SHEET_LOOKS):
        raise ValueError(f"{TOKENS_PATH.name}: scales.choices.pe_surface "
                         f"needs an order of {PE_SHEET_LOOKS} and a default "
                         f"in it")
    dr = p.get("drape")
    ids = [c.get("id") for c in (dr or {}).get("choices", [])
           if isinstance(c, dict)]
    if not isinstance(dr, dict) \
            or not all(k in dr for k in ("label", "title", "head", "scope",
                                         "color_label")) \
            or set(ids) != set(PE_DRAPE_CHOICES) \
            or dr.get("default") not in ids \
            or not isinstance((dr.get("halo") or {}).get("default"), bool) \
            or not isinstance(dr.get("sheet_samples"), int) \
            or dr["sheet_samples"] < 2 \
            or not isinstance(dr.get("warn_below"), (int, float)):
        raise ValueError(f"{where}.drape needs label, title, head, scope, "
                         f"color_label, the choices {list(PE_DRAPE_CHOICES)} "
                         f"with a default among them, a halo with an on/off "
                         f"default, sheet_samples (2 or more) and warn_below")
    return dict(
        modes=modes, topo=topo, mesh_lines_max=n, opacity=op,
        choice=dict(label=ch["label"], help=ch["help"],
                    default=ch["default"],
                    choices=[dict(id=c, label=ch[c]["label"])
                             for c in ch["order"]]),
        drape=dr)


# the PE drape's color choices (pe_sheet.drape.choices)
PE_DRAPE_CHOICES = ("ink", "species", "slot", "custom")


def pe_sheet_stops(mode: str, look_choice=None, magnitude=None) -> dict:
    """The PE sheet as drawn in `mode`: {look ('topo' or 'magnitude'),
    label (the sheet's name in words), stops (low PE to high), lighting
    (ambient, key: the landscape's)}: the topo look where the mode's look is
    topo and the viewer keeps it (`look_choice`, scales.choices.pe_surface;
    its default when None), else the viewer's Magnitude scale (`magnitude`;
    its default when None) under the views' light."""
    p = pe_sheet()
    look_choice = look_choice or p["choice"]["default"]
    if look_choice not in PE_SHEET_LOOKS:
        raise ValueError(f"PE surface look {look_choice!r}: one of "
                         f"{list(PE_SHEET_LOOKS)}")
    if p["modes"][mode] == "topo" and look_choice == "topo":
        t = p["topo"]
        return dict(look="topo", label=f"the {t['label'].lower()} sheet",
                    stops=list(t["stops"]), lighting=dict(t["lighting"]))
    magnitude = magnitude or default_scale("magnitude")
    label = _scale_choices()["magnitude"]["choices"][magnitude]["label"] \
        if magnitude in scale_choice_ids("magnitude") else magnitude
    return dict(look="magnitude",
                label=f"the {_scale_choices()['magnitude']['label']} scale "
                      f"({label})",
                stops=scale_stops("magnitude", magnitude, mode),
                lighting=dict(lighting_3d()["views"]))


def pe_drape_contrast(color: str, mode: str, look_choice=None,
                      magnitude=None) -> dict:
    """A draped path's color against the PE sheet drawn in `mode`
    (pe_sheet_stops), at the worst point of each figure: on the Map the
    sheet's colors at pe_sheet.drape.sheet_samples points; on the Landscape
    its darkest, brightest and middle lit faces blended over the surface at
    each opacity step (pe_sheet.opacity). Each figure bare (the line alone)
    and with the halo (the path_casing token at line.path_casing_alpha over
    the sheet: the better of the line and the halo at each point).
    Returns {sheet, map {bare, halo}, landscape [{opacity, bare, halo}]}."""
    if not _hex_ok(color):
        raise ValueError(f"color {color!r} is not #rrggbb")
    p = pe_sheet()
    sheet = pe_sheet_stops(mode, look_choice, magnitude)
    n = p["drape"]["sheet_samples"]
    cols = [scale_color(sheet["stops"], i / (n - 1)) for i in range(n)]
    c = tokens(mode)["colors"]
    surface, casing = c["surface"], c["field"]["path_casing"]
    alpha = float(_load()["line"]["path_casing_alpha"])
    lit = sheet["lighting"]
    views = lighting_3d()["views"]
    lo = float(lit["ambient"])
    # the brightest face measured: the look's ambient and key together, at
    # most the views' own brightest face (their ambient and key together)
    hi = min(float(views["ambient"]) + float(views["key"]),
             lo + float(lit["key"]))

    def worst(under):
        bare = min(contrast_ratio(color, u) for u in under)
        halo = min(max(contrast_ratio(blend(casing, u, alpha), u),
                       contrast_ratio(color, u)) for u in under)
        return dict(bare=round(bare, 2), halo=round(halo, 2))
    land = []
    for a in p["opacity"]["steps"]:
        faces = [blend(shade(s, f), surface, float(a))
                 for s in cols for f in (lo, hi, (lo + hi) / 2)]
        land.append(dict(opacity=float(a), **worst(faces)))
    return dict(sheet=dict(look=sheet["look"], label=sheet["label"]),
                map=worst(cols), landscape=land)


def pe_mesh_step(n_max: int, stride: int) -> int:
    """The landscape mesh's step in solved nodes for a sheet whose longer
    axis holds n_max nodes drawn every `stride` nodes: the smallest
    multiple of the stride that keeps every axis at pe_sheet's
    mesh_lines_max lines or fewer (lines at nodes 0, step, 2 step, ...
    and at the last node, so the mesh closes the sheet's edge)."""
    if n_max < 1 or stride < 1:
        raise ValueError(f"a sheet of {n_max} nodes drawn every {stride}: "
                         f"both must be 1 or more")
    m = pe_sheet()["mesh_lines_max"]

    def lines(step):
        return (n_max - 1) // step + 1 + (1 if (n_max - 1) % step else 0)
    step = stride
    while lines(step) > m:
        step += stride
    return step


def field_colors() -> dict:
    """Everything a front end needs to color the field layer and the paths
    without computing a color: per scale kind its label, help, default
    and choices, each choice with its stops in every mode, the contour
    ink over each stop at each shading opacity step (inks[mode][step]),
    the opacity note at each step (light and dark) and a noted mode's own
    (mode_notes[mode][step]: Electric Bugaloo), each Magnitude choice also
    with its path density version (density[mode]); the opacity steps; the
    path palettes; the field controls; the PE surface's look (pe_sheet,
    its drape's words among it); the 3-D views' lights (lighting_3d); the
    electrode neutral's choices per mode (electrode_neutral_menu); and the
    electrode schemes' rows (electrode_scheme_menu). The web client reads
    this as a generated file (fieldColors.json, written by the token
    writer)."""
    fc = field_controls()
    steps = list(fc["shading"]["opacity"]["steps"])
    ch = _scale_choices()
    noted = noted_modes()
    scales = {}
    for kind in SCALE_KINDS:
        k = ch[kind]
        choices = []
        for cid in k["order"]:
            st = {m: scale_stops(kind, cid, m) for m in MODES}
            c = k["choices"][cid]
            choices.append(dict(
                id=cid, label=c["label"], note=c.get("blurb"),
                imported=c.get("imported"),
                **st,
                inks={m: [contour_inks(st[m], m, a) for a in steps]
                      for m in MODES},
                opacity_notes=[opacity_note(kind, cid, a) for a in steps],
                mode_notes={m: [mode_opacity_note(kind, cid, a, m)
                                for a in steps] for m in noted},
                **({"density": {m: density_stops(cid, m) for m in MODES}}
                   if kind == "magnitude" else {})))
        scales[kind] = dict(label=k["label"], applies=k["applies"],
                            help=k["help"], default=k["default"],
                            choices=choices)
    return dict(
        about=("Generated from ion_gym/viz/theme_tokens.json by "
               "ion_gym.viz.theme.field_colors; do not edit."),
        opacity_steps=steps, scales=scales, paths=path_palettes(),
        field=fc, pe_sheet=pe_sheet(), lighting_3d=lighting_3d(),
        electrode_neutral=electrode_neutral_menu(),
        electrode_schemes=electrode_scheme_menu())


def field_colors_json() -> str:
    """field_colors() as the text of the web client's generated file."""
    return json.dumps(field_colors(), indent=1, ensure_ascii=False) + "\n"


# ------------------------------------------------------------ theme checks
# The dataviz validator's rules and thresholds (its categorical checks and
# its ordinal ramp checks) and the WCAG contrasts, run on a mode's own
# tokens. A noted mode's note in Preferences lists the checks it fails, in
# these words (theme_checks.noted in the tokens: Electric Bugaloo).
TEXT_CONTRAST = 4.5      # WCAG 2.1 AA, normal text
MARK_CONTRAST = 3.0      # WCAG 1.4.11 marks; the validator's series floor
CHROMA_FLOOR = 0.10      # OKLCH C: under it a hue reads as gray
CVD_TARGET = 8.0         # OKLab dE x100, simulated protan and deutan
NORMAL_FLOOR = 15.0      # OKLab dE x100, unsimulated vision
ORDINAL_MIN_DL = 0.06    # OKLCH L between a ramp's neighbor steps
# Machado, Oliveira & Fernandes (2009) dichromat transforms at severity
# 1.0, on linear sRGB: the simulation the validator's CVD thresholds are
# calibrated to
_MACHADO = {
    "protan": ((0.152286, 1.052583, -0.204868),
               (0.114503, 0.786281, 0.099216),
               (-0.003882, -0.048116, 1.051998)),
    "deutan": ((0.367322, 0.860646, -0.227968),
               (0.280085, 0.672501, 0.047413),
               (-0.011820, 0.042940, 0.968881)),
}
CVD_KINDS = tuple(_MACHADO)


def _oklab_of_linear(rgb):
    """OKLab (L, a, b) of a linear-sRGB triple."""
    r, g, b_ = rgb
    lms = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b_,
           0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b_,
           0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b_)
    l_, m_, s_ = (abs(v) ** (1.0 / 3.0) * (1 if v >= 0 else -1)
                  for v in lms)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def oklch(hexv: str) -> tuple:
    """(L, C) of a '#rrggbb' color in OKLCH: its lightness and chroma."""
    lab = _oklab_of_linear(tuple(_linear(x) for x in _rgb(hexv)))
    return lab[0], (lab[1] ** 2 + lab[2] ** 2) ** 0.5


def cvd_delta_e(a: str, b: str, kind: str) -> float:
    """The color difference of two '#rrggbb' colors as a dichromat sees
    them (kind 'protan' or 'deutan', the validator's simulation): OKLab
    distance times 100."""
    m = _MACHADO[kind]

    def seen(h):
        lin = [_linear(x) for x in _rgb(h)]
        return _oklab_of_linear(tuple(
            min(1.0, max(0.0, sum(row[i] * lin[i] for i in range(3))))
            for row in m))
    p, q = seen(a), seen(b)
    return 100.0 * sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5


def _check_spec() -> dict:
    """theme_checks in the tokens, checked: the text and mark pairs (ui
    token names). Each theme's own (noted, its lightness band, its stated
    fill miss) are in its file: noted_modes, _band, _fill_spec."""
    s = _load().get("theme_checks")
    if not isinstance(s, dict) or not all(k in s for k in ("text", "marks")):
        raise ValueError(f"{TOKENS_PATH.name}: theme_checks needs text and "
                         f"marks")
    return s


def noted_modes() -> list:
    """The modes whose note in Preferences states their failed checks (a
    theme file's theme_checks.noted), in their order."""
    out = []
    for m in MODES:
        v = _slot(m, "theme_checks.noted")
        if not isinstance(v, bool):
            raise ValueError(f"themes/{m}.json (or its base): theme_checks."
                             f"noted must be true or false, got {v!r}")
        if v:
            out.append(m)
    return out


def _band(mode: str) -> list:
    """The series palette's OKLCH lightness band in `mode` (a theme file's
    theme_checks.band), checked: [low, high]."""
    b = _slot(mode, "theme_checks.band")
    if not isinstance(b, list) or len(b) != 2 \
            or not all(isinstance(x, (int, float)) for x in b) \
            or not b[0] < b[1]:
        raise ValueError(f"themes/{mode}.json (or its base): theme_checks."
                         f"band must be [low, high] OKLCH lightness, got "
                         f"{b!r}")
    return b


def _pairs(spec) -> list:
    """(ink, surface) ui token names: every ink on every surface, then the
    named pairs."""
    return ([(i, o) for i in spec["inks"] for o in spec["on"]]
            + [tuple(p) for p in spec.get("pairs", [])])


def _check(cid, subject, check, passed, detail) -> dict:
    return dict(id=cid, subject=subject, check=check, passed=bool(passed),
                detail=detail)


def _contrast_check(cid, subject, check, pairs, colors, floor) -> dict:
    """The worst of (ink name, surface name) pairs against `floor`."""
    worst = min(((contrast_ratio(colors[a], colors[b]), a, b)
                 for a, b in pairs))
    r, a, b = worst
    return _check(cid, subject, check, r >= floor,
                  f"worst {a.replace('_', ' ')} on {b.replace('_', ' ')} "
                  f"{r:.2f}:1")


def palette_checks(colors, mode: str, subject: str) -> list:
    """The validator's categorical checks of a series palette on `mode`'s
    surface: lightness inside the mode's band, chroma, color-blind
    (protan, deutan) and normal-vision separation of neighbors and of all
    pairs, and contrast on the surface."""
    surface = tokens(mode)["colors"]["surface"]
    lo, hi = _band(mode)
    n = len(colors)
    out = []
    off = [(c, oklch(c)[0]) for c in colors if not lo <= oklch(c)[0] <= hi]
    out.append(_check(
        "series_band", subject, f"lightness inside OKLCH L {lo:g} to {hi:g}",
        not off, (f"{len(off)} of {n} outside: "
                  + ", ".join(f"{c} L {v:.2f}" for c, v in off)) if off
        else f"all {n} inside"))
    gray = [(c, oklch(c)[1]) for c in colors if oklch(c)[1] < CHROMA_FLOOR]
    out.append(_check(
        "series_chroma", subject, f"chroma {CHROMA_FLOOR:g} or more",
        not gray, ", ".join(f"{c} C {v:.3f}" for c, v in gray) if gray
        else f"all {n} at {CHROMA_FLOOR:g} or more"))
    for scope, pairs in (("neighbors", [(i, i + 1) for i in range(n - 1)]),
                         ("all pairs",
                          list(itertools.combinations(range(n), 2)))):
        d, k, i, j = min((cvd_delta_e(colors[i], colors[j], k), k, i, j)
                         for i, j in pairs for k in CVD_KINDS)
        out.append(_check(
            f"series_cvd_{scope.split()[0]}", subject,
            f"color-blind separation of {scope}, ΔE {CVD_TARGET:g}",
            d >= CVD_TARGET,
            f"worst {colors[i]} and {colors[j]} ΔE {d:.1f}, {k}"))
        d, i, j = min((delta_e(colors[i], colors[j]), i, j)
                      for i, j in pairs)
        out.append(_check(
            f"series_normal_{scope.split()[0]}", subject,
            f"normal-vision separation of {scope}, ΔE {NORMAL_FLOOR:g}",
            d >= NORMAL_FLOOR,
            f"worst {colors[i]} and {colors[j]} ΔE {d:.1f}"))
    low = [(c, contrast_ratio(c, surface)) for c in colors
           if contrast_ratio(c, surface) < MARK_CONTRAST]
    out.append(_check(
        "series_contrast", subject,
        f"{MARK_CONTRAST:g}:1 on the plot surface", not low,
        ", ".join(f"{c} {r:.2f}:1" for c, r in low) if low
        else f"all {n} at {MARK_CONTRAST:g}:1 or more"))
    return out


def ramp_checks(stops, mode: str, subject: str) -> list:
    """The validator's ordinal checks of a magnitude ramp (low to high) on
    `mode`'s surface: lightness monotone, every neighbor step at least
    ORDINAL_MIN_DL apart, and its ends as the Field menu's note checks
    them at full opacity (the end nearest the surface at RECEDE_CONTRAST
    and RECEDE_DELTA_E, the far end at STRONG_CONTRAST)."""
    surface = tokens(mode)["colors"]["surface"]
    ls = [oklch(s)[0] for s in stops]
    steps = [b - a for a, b in zip(ls, ls[1:])]
    mono = all(d > 0 for d in steps) or all(d < 0 for d in steps)
    thin = [(stops[k], stops[k + 1], abs(d)) for k, d in enumerate(steps)
            if abs(d) < ORDINAL_MIN_DL]
    near, strong = _scale_ends("magnitude", stops, surface)
    nr, nde = contrast_ratio(near, surface), delta_e(near, surface)
    fr = min(contrast_ratio(s, surface) for s in strong)
    return [
        _check("magnitude_monotone", subject, "lightness monotone", mono,
               "L " + ", ".join(f"{v:.2f}" for v in ls)),
        _check("magnitude_steps", subject,
               f"neighbor steps ΔL {ORDINAL_MIN_DL:g} or more", not thin,
               ("; ".join(f"{a} to {b} ΔL {d:.3f}" for a, b, d in thin))
               if thin else f"all {len(steps)} steps"),
        _check("magnitude_low_end", subject,
               f"end nearest the surface {RECEDE_CONTRAST:g}:1 and "
               f"ΔE {RECEDE_DELTA_E:g}",
               nr >= RECEDE_CONTRAST and nde >= RECEDE_DELTA_E,
               f"{near} {nr:.2f}:1, ΔE {nde:.1f}"),
        _check("magnitude_far_end", subject,
               f"far end {STRONG_CONTRAST:g}:1", fr >= STRONG_CONTRAST,
               f"{fr:.2f}:1"),
    ]


def pe_sheet_checks(mode: str) -> list:
    """The PE surface's topo look checked in a mode whose look it is
    (pe_sheet.modes): its ramp as ramp_checks reads a magnitude ramp (ids
    pe_sheet_*), and its mesh and contour inks at MARK_CONTRAST against
    every stop, unlit. A mode whose look is the Magnitude scale adds none:
    that scale is checked as the Magnitude scale."""
    p = pe_sheet()
    if p["modes"][mode] != "topo":
        return []
    topo = p["topo"]
    subject = f"PE surface ({topo['label']})"
    out = [dict(x, id=x["id"].replace("magnitude_", "pe_sheet_"))
           for x in ramp_checks(topo["stops"], mode, subject)]
    worst = min((contrast_ratio(topo[ink], s), ink, s)
                for ink in ("mesh", "contour") for s in topo["stops"])
    r, ink, s = worst
    out.append(_check("pe_sheet_lines", subject,
                      f"mesh and contour {MARK_CONTRAST:g}:1 on every stop",
                      r >= MARK_CONTRAST,
                      f"worst {ink} {topo[ink]} on {s} {r:.2f}:1"))
    return out


def theme_checks(mode: str) -> list:
    """Every check a theme's note states, run on `mode`'s own tokens:
    [{id, subject, check, passed, detail}] in the order a note lists them.
    Text inks on the interface surfaces and the plot's text and axis on
    its surface at TEXT_CONTRAST; the focus ring, the accent and the field
    boundary at MARK_CONTRAST; the series palette (palette_checks); the
    default magnitude scale (ramp_checks) and the default signed scale's
    neutral and poles at full opacity (scale_checks, as the Field menu's
    note rounds them); the PE surface's topo look where it is the mode's
    (pe_sheet_checks); the electrode fills (electrode_fill_checks) and the
    electrode schemes the mode offers (electrode_scheme_checks)."""
    t = tokens(mode)
    c = t["colors"]
    spec = _check_spec()
    ui = c["ui"]
    out = [
        _contrast_check("text", "Text", f"{TEXT_CONTRAST:g}:1 on every "
                        f"interface surface", _pairs(spec["text"]), ui,
                        TEXT_CONTRAST),
        _contrast_check("plot_text", "Plot text",
                        f"{TEXT_CONTRAST:g}:1 on the plot surface",
                        [("text", "surface"), ("axis", "surface")], c,
                        TEXT_CONTRAST),
        _contrast_check("marks", "Focus ring, accent and field boundary",
                        f"{MARK_CONTRAST:g}:1 on every interface surface",
                        _pairs(spec["marks"]), ui, MARK_CONTRAST),
    ]
    out += palette_checks(c["categorical"], mode, "Series palette")
    ch = _scale_choices()
    mag = default_scale("magnitude")
    out += ramp_checks(scale_stops("magnitude", mag, mode), mode,
                       f"{ch['magnitude']['label']} scale "
                       f"({ch['magnitude']['choices'][mag]['label']})")
    sig = default_scale("signed")
    s = scale_checks("signed", sig, mode, 1.0)
    subject = (f"{ch['signed']['label']} scale "
               f"({ch['signed']['choices'][sig]['label']})")
    out += [
        _check("signed_neutral", subject,
               f"neutral {RECEDE_CONTRAST:g}:1 and ΔE {RECEDE_DELTA_E:g}",
               s["near"] >= RECEDE_CONTRAST
               and s["near_delta_e"] >= RECEDE_DELTA_E,
               f"{s['near']:.2f}:1, ΔE {s['near_delta_e']:.1f}"),
        _check("signed_poles", subject, f"poles {STRONG_CONTRAST:g}:1",
               s["far"] >= STRONG_CONTRAST, f"weaker {s['far']:.2f}:1"),
    ]
    out += pe_sheet_checks(mode)
    out += electrode_fill_checks(mode)
    out += electrode_scheme_checks(mode)
    return out


def _hue(hexv: str) -> float:
    """The OKLCH hue of a '#rrggbb' color, in degrees from 0 to 360."""
    import math
    _l, a, b = _oklab_of_linear(tuple(_linear(x) for x in _rgb(hexv)))
    return math.degrees(math.atan2(b, a)) % 360.0


def fill_check_spec() -> dict:
    """theme_checks.electrode_fills (the thresholds a fill and a picked
    color are checked against), a copy."""
    return copy.deepcopy(_fill_spec())


@lru_cache(maxsize=1)
def _fill_spec() -> dict:
    """theme_checks.electrode_fills in the tokens, checked, with
    stated_misses {mode: words} gathered from the themes that state one (a
    theme file's theme_checks.electrode_fills.stated_misses, or its
    base's; null states none). Cached and read only: fill_check_spec hands
    out a copy."""
    s = copy.deepcopy(_check_spec().get("electrode_fills"))
    keys = ("slot1_delta_e", "blue_hues", "hue_chroma_min", "contrast",
            "dark_face", "look_alike_delta_e")
    if not isinstance(s, dict) or not all(k in s for k in keys) \
            or len(s["blue_hues"]) != 2:
        raise ValueError(f"{TOKENS_PATH.name}: theme_checks.electrode_fills "
                         f"needs {list(keys)} and blue_hues as [from, to] "
                         f"degrees")
    s["stated_misses"] = {}
    for m in MODES:
        v = _slot(m, "theme_checks.electrode_fills.stated_misses")
        if v is not None and not isinstance(v, str):
            raise ValueError(f"themes/{m}.json (or its base): theme_checks."
                             f"electrode_fills.stated_misses must be words "
                             f"or null, got {v!r}")
        if v is not None:
            s["stated_misses"][m] = v
    return s


def electrode_fills(mode: str) -> list:
    """Every color an electrode can be filled with in `mode` from the
    palette, once each, in order: the drive colors (also Each electrode's),
    then for every neutral the mode offers (its fixed one where it offers
    no choice) the DC voltage scale's stops through it and the neutral."""
    cols = list(tokens(mode)["colors"]["groups"])
    for cid in (neutral_choice_ids(mode) or [None]):
        cols += dc_voltage_stops(mode, cid) + [neutral_hex(mode, cid)]
    out = []
    for c in cols:
        if c.lower() not in (x.lower() for x in out):
            out.append(c)
    return out


def electrode_fill_checks(mode: str) -> list:
    """The electrode fills' checks in `mode` (theme_checks.electrode_fills),
    for normal vision and contrast, with no color-blind check: every fill
    (electrode_fills) ΔE slot1_delta_e or more from series slot 1, the
    nearest other series color stated in the detail and not checked (the
    path casing keeps a path apart from a fill near its own color); none
    in the blue hues, for a fill with chroma hue_chroma_min or more;
    contrast or more on the surface, or a miss the mode states, named and
    passed. Ids electrode_fills_slot1, electrode_fills_hue,
    electrode_fills_contrast."""
    s = _fill_spec()
    c = tokens(mode)["colors"]
    series, surface = c["categorical"], c["surface"]
    fills = electrode_fills(mode)
    subject = "Electrode fills"
    d, f = min((delta_e(f, series[0]), f) for f in fills)
    near, nf, nk = min((delta_e(f, series[k]), f, k)
                       for f in fills for k in range(1, len(series)))
    same = [f for f in c["groups"] if f.lower() in
            (x.lower() for x in series)]
    floor = float(s["slot1_delta_e"])
    detail = (f"worst {f} ΔE {d:.1f} from slot 1 {series[0]}"
              + (", the same color" if f.lower() == series[0].lower() else "")
              + f"; nearest other series color: {nf} ΔE {near:.1f} from slot "
                f"{nk + 1} {series[nk]}"
              + (f"; {len(same)} of the {len(c['groups'])} drive fills are "
                 f"series colors themselves" if same else ""))
    out = [_check("electrode_fills_slot1", subject,
                  f"ΔE {floor:g} or more from series slot 1", d >= floor,
                  detail)]
    lo, hi = s["blue_hues"]
    blue = [(f, _hue(f)) for f in fills
            if oklch(f)[1] >= s["hue_chroma_min"] and lo <= _hue(f) <= hi]
    out.append(_check(
        "electrode_fills_hue", subject,
        f"none in the blue hues (OKLCH {lo:g}° to {hi:g}°)", not blue,
        (", ".join(f"{f} at {h:.0f}°" for f, h in blue) if blue else
         f"all {len(fills)} outside")))
    floor = float(s["contrast"])
    low = [(f, contrast_ratio(f, surface)) for f in fills
           if contrast_ratio(f, surface) < floor]
    stated = s["stated_misses"].get(mode)
    under = ", ".join(f"{f} {r:.2f}:1" for f, r in low)
    out.append(_check(
        "electrode_fills_contrast", subject,
        f"{floor:g}:1 on the surface, or a stated miss",
        not low or stated is not None,
        (f"all {len(fills)} at {floor:g}:1 or more" if not low else
         f"stated miss: {under}; {stated} "
         f"({contrast_ratio(c['axis'], surface):.2f}:1)" if stated else
         f"under {floor:g}:1: {under}")))
    out += _neutral_apart_checks(mode, s, c["groups"])
    return out


def _neutral_apart_checks(mode, spec, groups) -> list:
    """In a mode that offers a choice of electrode neutral, each offered
    neutral ΔE slot1_delta_e or more from each of the eight fills (the DC
    poles among them), id electrode_neutrals_apart; none in a mode that
    offers no choice."""
    ids = neutral_choice_ids(mode)
    if not ids:
        return []
    floor = float(spec["slot1_delta_e"])
    d, cid, k = min((delta_e(neutral_hex(mode, cid), g), cid, k)
                    for cid in ids for k, g in enumerate(groups))
    return [_check(
        "electrode_neutrals_apart", "Electrode neutrals",
        f"each offered neutral ΔE {floor:g} or more from the eight fills "
        f"(the DC poles among them)", d >= floor,
        f"worst {neutral_label(mode, cid)} {neutral_hex(mode, cid)} ΔE "
        f"{d:.1f} from fill {k + 1} {groups[k]}; {len(ids)} offered")]


def electrode_neutral_note(mode: str, choice: str) -> str:
    """The note under Preferences › Appearance › Electrode neutral for an
    offered neutral: its contrast on the mode's surface, its ΔE from the DC
    scale's poles and from the ions' first color, and what it is used for."""
    s = _fill_spec()
    c = tokens(mode)["colors"]
    n = neutral_hex(mode, choice)
    lo, hi = dc_voltage_poles(mode)
    flat = contrast_ratio(n, c["surface"])
    fixed = [mode_label(m) for m in MODES if not neutral_choice_ids(m)]
    keeps = (f" {and_words(fixed)} "
             f"{'keeps its' if len(fixed) == 1 else 'keep their'} own (this "
             f"row is disabled there, with the reason)."
             if fixed else "")
    return (f"{neutral_label(mode, choice)}: {flat:.2f}:1 on the "
            f"{mode_label(mode).lower()} surface"
            + (f" (under {float(s['contrast']):g}:1: the electrodes keep their "
               f"axis-ink edge)" if flat < float(s["contrast"]) else "")
            + f"; ΔE {delta_e(n, lo):.1f} and {delta_e(n, hi):.1f} from the DC "
              f"scale’s poles, {delta_e(n, c['categorical'][0]):.1f} from the "
              f"ions’ first color. Used for 0 V under DC voltage and for an "
              f"electrode in no group; the DC scale’s middle follows it. "
              f"{mode_label(mode)} keeps its own choice.{keeps}")


def electrode_neutral_menu() -> dict:
    """Preferences › Appearance › Electrode neutral: the row's label and
    help (electrode_neutrals), and per mode whether it offers a choice (the
    reason when not, with its fixed neutral), the default and each choice
    {id, label, hex, the DC scale's stops through it, the note}."""
    w = _neutrals_block()
    modes = {}
    for m in MODES:
        ids = neutral_choice_ids(m)
        spec = _neutral_spec(m)
        modes[m] = dict(
            enabled=bool(ids), reason=None if ids else neutral_fixed_reason(m),
            default=None if spec is None else spec["default"],
            neutral=neutral_hex(m),
            choices=[dict(id=cid, label=neutral_label(m, cid),
                          hex=neutral_hex(m, cid),
                          stops=dc_voltage_stops(m, cid),
                          note=electrode_neutral_note(m, cid))
                     for cid in ids])
    return dict(label=w["label"], help=w["help"], modes=modes)


def _in_blue_hues(h: str) -> bool:
    """Whether a color is in the ions' blue: its OKLCH hue inside
    theme_checks.electrode_fills.blue_hues, at hue_chroma_min or more."""
    s = _fill_spec()
    lo, hi = s["blue_hues"]
    return oklch(h)[1] >= s["hue_chroma_min"] and lo <= _hue(h) <= hi


def _left_out_kinds(colors) -> str:
    """What a fill set's left-out colors are, in words: 'blue', 'gray' (OKLCH
    chroma under CHROMA_FLOOR) and 'muddy' (the rest: a dull mustard, khaki
    or olive), those present ('blue and gray', 'blue, gray and muddy')."""
    kinds = []
    for h in colors:
        k = ("blue" if _in_blue_hues(h) else
             "gray" if oklch(h)[1] < CHROMA_FLOOR else "muddy")
        if k not in kinds:
            kinds.append(k)
    order = ("blue", "gray", "muddy")
    return and_words([k for k in order if k in kinds])


def _scheme_measure(kind, sid, mode, neutral=None) -> dict:
    """The numbers a scheme's note and checks state in `mode` with the
    electrode neutral `neutral` (an offered choice; the default when None):
    its colors (a DC scale's stops through the neutral, a fill set's fills),
    the least ΔE from series slot 1 and the 1-based place it is at, the
    colors in the blue hues (and which DC poles are), the least contrast on
    the surface and how many fall under theme_checks.electrode_fills.
    contrast, the ΔE of each DC pole (of the nearest fill) from the
    neutral, and a fill set's least ΔE between neighbors."""
    s = _fill_spec()
    c = tokens(mode)["colors"]
    first, surface = c["categorical"][0], c["surface"]
    n = neutral_hex(mode, neutral)
    blue = _in_blue_hues
    if kind == "dc":
        cols = dc_voltage_stops(mode, neutral, sid)
        apart = [delta_e(cols[0], n), delta_e(cols[-1], n)]
        poles = [w for w, p in (("minus", cols[0]), ("plus", cols[-1]))
                 if blue(p)]
        nb = None
    elif kind == "fills":
        cols = scheme_fills(mode, sid)[:scheme_fill_count(sid)]
        apart = [min(delta_e(f, n) for f in cols)]
        poles = []
        nb = min((delta_e(a, b) for a, b in zip(cols, cols[1:])),
                 default=None)
    else:
        raise ValueError(f"scheme kind {kind!r}: one of {list(SCHEME_KINDS)}")
    d1 = [delta_e(x, first) for x in cols]
    cr = [contrast_ratio(x, surface) for x in cols]
    return dict(colors=cols, neutral=n, slot1=min(d1),
                slot1_at=d1.index(min(d1)) + 1,
                blue=[x for x in cols if blue(x)], blue_poles=poles,
                contrast=min(cr),
                under=sum(r < float(s["contrast"]) for r in cr),
                apart=apart, neighbors=nb)


def _scheme_misses(kind, sid, mode) -> dict:
    """The gates a scheme misses in `mode` over every neutral the mode
    offers, {gate: the measured words}: slot1 (a color under
    theme_checks.electrode_fills.slot1_delta_e from series slot 1), hue (a
    color in the blue hues), contrast (a color under its contrast on the
    surface), neutral (a DC pole, or a fill, under slot1_delta_e from an
    offered neutral) and, for a fill set, neighbors (under slot1_delta_e)."""
    s = _fill_spec()
    floor = float(s["slot1_delta_e"])
    worst = {}
    for nid in (neutral_choice_ids(mode) or [None]):
        x = _scheme_measure(kind, sid, mode, nid)
        name = neutral_label(mode, nid)
        # each gate: (missed, how bad (larger is worse), the words)
        found = {
            "slot1": (x["slot1"] < floor, -x["slot1"],
                      f"ΔE {x['slot1']:.1f} from series slot 1"),
            "hue": (bool(x["blue"]), len(x["blue"]),
                    f"{len(x['blue'])} in the blue hues"),
            "contrast": (x["under"] > 0, -x["contrast"],
                         f"{x['under']} under {float(s['contrast']):g}:1 "
                         f"(down to {x['contrast']:.2f}:1, with {name})"),
            "neutral": (min(x["apart"]) < floor, -min(x["apart"]),
                        f"ΔE {min(x['apart']):.1f} from {name}"),
        }
        if kind == "fills" and x["neighbors"] is not None:
            found["neighbors"] = (x["neighbors"] < floor, -x["neighbors"],
                                  f"neighbors ΔE {x['neighbors']:.1f}")
        for gate, (missed, bad, words) in found.items():
            if missed and (gate not in worst or bad > worst[gate][0]):
                worst[gate] = (bad, words)
    return {g: worst[g][1] for g in SCHEME_GATES[kind] if g in worst}


def electrode_scheme_checks(mode: str) -> list:
    """Every offered scheme but the default (which electrode_fill_checks
    covers) checked in `mode` against the electrode fill gates
    (SCHEME_GATES, over every neutral the mode offers), id
    electrode_scheme_<kind>_<id>: passed when each gate it misses is one its
    color-map file states (stated_misses), the
    detail naming every miss, stated or not. None in a mode that offers no
    choice of scheme."""
    if mode not in scheme_modes():
        return []
    b = _schemes_block()
    # an imported theme draws each scheme in its base's version, so it
    # takes the misses its base states (the nearest on its chain)
    chain = (theme_registry.chain(mode)
             if mode in theme_registry.imported_ids() else (mode,))
    out = []
    for kind in SCHEME_KINDS:
        k = _scheme_kind(kind)
        for sid in k["order"]:
            if sid == k["default"]:
                continue
            missed = _scheme_misses(kind, sid, mode)
            sm = k["choices"][sid].get("stated_misses", {})
            stated = next((sm[t] for t in chain if t in sm), {})
            bare = [g for g in missed if g not in stated]
            detail = ("; ".join(
                f"{b['gates'][g]}: {w}"
                + (f" (stated: {stated[g]})" if g in stated else
                   " (not stated)") for g, w in missed.items())
                if missed else "every gate met")
            out.append(_check(
                f"electrode_scheme_{kind}_{sid}",
                f"{k['label']} {scheme_name(kind, sid)}",
                "the electrode fill gates over every offered neutral, or "
                "misses the scheme states", not bare, detail))
    return out


def electrode_scheme_note(mode: str, kind: str, sid=None,
                          neutral=None) -> dict:
    """The note under Preferences › Appearance › Electrode colors for a
    scheme in `mode` with the electrode neutral `neutral` (the default when
    None), measured on the tokens (_scheme_measure), and whether it warns:
    a DC scale with a pole in the blue hues; a fill set under
    theme_checks.electrode_fills.slot1_delta_e from series slot 1, from the
    neutral, or between neighbors. {text, warn}."""
    sid, c = _scheme_choice(kind, sid)
    floor = float(_fill_spec()["slot1_delta_e"])
    x = _scheme_measure(kind, sid, mode, neutral)
    head = f"{mode_label(mode)} · {scheme_name(kind, sid)}"
    if kind == "dc":
        under = (f" {x['under']} stop{'s' if x['under'] > 1 else ''} under "
                 f"{float(_fill_spec()['contrast']):g}:1 on the surface (down "
                 f"to {x['contrast']:.2f}:1): every electrode keeps its "
                 f"axis-ink edge." if x["under"] else
                 f" Every stop {x['contrast']:.2f}:1 or more on the surface.")
        warn = bool(x["blue_poles"])
        blue = (f" ⚠ Its {' and '.join(x['blue_poles'])} pole "
                f"{'is' if len(x['blue_poles']) == 1 else 'are'} in the "
                f"ions’ blue: ΔE {x['slot1']:.1f} from the first path color "
                f"(Paths › Halo keeps a path apart from it)." if warn else
                f" Every stop ΔE {x['slot1']:.1f} or more from the first path "
                f"color.")
        cut = None if _own(c) else c["versions"][mode]["cut"]
        # the default's words are its own; a scale of ion_gym's own (its
        # library 'own') says how it is made; a library map, its sampling
        made = (f" {c['about']}." if _own(c) else
                f" {c['about']} ({neutral_label(mode, neutral)})."
                if c["source"]["library"] == "own" else
                f" Sampled from {cut:.2f} to {1 - cut:.2f}, re-centered on "
                f"your neutral "
                f"({neutral_label(mode, neutral)}).")
        text = (f"{head}, {c['direction']}. Poles ΔE {x['apart'][0]:.1f} and "
                f"{x['apart'][1]:.1f} from the neutral." + under + blue + made)
        return dict(text=text, warn=warn)
    n = len(x["colors"])
    left = c.get("left_out", [])
    past = (f"; past the {_ordinal(n)}, the neutral"
            if n < drive_slot_count() else "")
    left_words = (f" (its {len(left)} {_left_out_kinds(left)} colors left "
                  f"out{past})"
                  if left else (f" (past the {_ordinal(n)}, the neutral)"
                                if past else ""))
    nb = x["neighbors"]
    parts = [
        (nb is not None and nb < floor,
         f"⚠ neighbors ΔE {nb or 0:.1f} (under {floor:g}).",
         f"Neighbors ΔE {nb or 0:.1f} or more."),
        (x["slot1"] < floor,
         f"⚠ slot {x['slot1_at']} is ΔE {x['slot1']:.1f} from the first "
         f"path color (under {floor:g}).",
         f"Every fill ΔE {x['slot1']:.1f} or more from the first path "
         f"color."),
        (x["apart"][0] < floor,
         f"⚠ ΔE {x['apart'][0]:.1f} from the neutral (under {floor:g}).",
         f"ΔE {x['apart'][0]:.1f} or more from the neutral."),
    ]
    text = f"{head}: {n} colors{left_words}. " + " ".join(
        bad if missed else good for missed, bad, good in parts)
    if x["under"]:
        text += (f" {x['under']} under {float(_fill_spec()['contrast']):g}:1 "
                 f"on the surface (down to {x['contrast']:.2f}:1): the "
                 f"axis-ink edge stays.")
    return dict(text=text, warn=any(m for m, _b, _g in parts))


def _ordinal(n: int) -> str:
    """'1st', '2nd', '3rd', '4th', ... '11th', '12th', '13th', '21st'."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def electrode_scheme_menu() -> dict:
    """Preferences › Appearance › Electrode colors: the heading's words
    (label, scope), each row (dc, fills: its label, help, default and
    choices {id, label, library, name}), and per mode whether it offers the
    choice (the reason when not) and, for each scheme and each neutral the
    mode offers (keyed by its id), what the chip draws (strip: a DC scale's
    stops, a fill set's fills then the neutral up to drive.max_slots) and
    the note under the row (electrode_scheme_note: text, warn)."""
    b = _schemes_block()
    rows = {}
    for kind in SCHEME_KINDS:
        k = _scheme_kind(kind)
        rows[kind] = dict(
            label=k["label"], help=k["help"], default=k["default"],
            choices=[dict(id=sid, label=k["choices"][sid]["label"],
                          library=colormap_registry.library(
                              k["choices"][sid]["source"]["library"]),
                          name=scheme_name(kind, sid),
                          imported=k["choices"][sid].get("imported"))
                     for sid in k["order"]])
    modes = {}
    for m in MODES:
        if m not in scheme_modes():
            modes[m] = dict(enabled=False, reason=scheme_fixed_reason(m))
            continue
        spec = _neutral_spec(m)
        nids = neutral_choice_ids(m) or [None]
        per = {}
        for kind in SCHEME_KINDS:
            per[kind] = {}
            for sid in scheme_choice_ids(kind):
                per[kind][sid] = {}
                for nid in nids:
                    note = electrode_scheme_note(m, kind, sid, nid)
                    if kind == "dc":
                        strip = dc_voltage_stops(m, nid, sid)
                    else:
                        cols = scheme_fills(m, sid)[:scheme_fill_count(sid)]
                        strip = cols + [neutral_hex(m, nid)] * (
                            drive_slot_count() - len(cols))
                    key = nid if nid is not None else (
                        spec["default"] if spec else "fixed")
                    per[kind][sid][key] = dict(strip=strip, **note)
        modes[m] = dict(enabled=True, reason=None, **per)
    return dict(label=b["label"], scope=b["scope"], rows=rows, modes=modes)


def scheme_words(scheme=None) -> dict:
    """What a legend, the Colors menu's foot and a capture say of the
    viewer's schemes (check_scheme): dc and fills each {id, label, library,
    name}, the fill set's count, and the foot ({text, link, title}: the
    schemes in force and the words of the link to Preferences)."""
    sch = check_scheme(scheme)
    b = _schemes_block()
    out = {}
    for kind in SCHEME_KINDS:
        k = _scheme_kind(kind)
        c = k["choices"][sch[kind]]
        out[kind] = dict(id=sch[kind], label=c["label"],
                         library=colormap_registry.library(
                             c["source"]["library"]),
                         name=scheme_name(kind, sch[kind]),
                         default=sch[kind] == k["default"])
    out["fills"]["count"] = scheme_fill_count(sch["fills"])
    f = b["foot"]
    out["foot"] = dict(
        text=(f"{f['lead']}: {_scheme_kind('dc')['label']} "
              f"{out['dc']['name']} · {_scheme_kind('fills')['label']} "
              f"{out['fills']['name']}"),
        link=f["link"], title=f["title"])
    return out


def shade(hexv: str, k: float) -> str:
    """A color's channels times k (a lit face's light factor), clipped and
    rounded half up: '#rrggbb'."""
    return "#" + "".join(f"{min(255, max(0, int(v * float(k) + 0.5))):02x}"
                         for v in _rgb(hexv))


def picked_color_checks(hexv: str, first: dict) -> dict:
    """A color a viewer picks for an electrode (drawn as given in every
    theme) checked as theme_checks.electrode_fills warns: per mode its
    contrast on the surface (flat) and its darkest 3-D face's (the color
    times the mode's metal ambient, lighting_3d.metal), its ΔE from `first`
    (the viewer's path palette's first color, per mode); whether it is in
    the blue hues; and the warnings, in words (an empty list when none)."""
    if not _hex_ok(hexv):
        raise ValueError(f"color {hexv!r} is not #rrggbb")
    s = _fill_spec()
    lt = lighting_3d()["metal"]
    lo, hi = s["blue_hues"]
    blue = oklch(hexv)[1] >= s["hue_chroma_min"] and lo <= _hue(hexv) <= hi
    modes = {}
    for m in MODES:
        surface = tokens(m)["colors"]["surface"]
        modes[m] = dict(
            flat=round(contrast_ratio(hexv, surface), 2),
            dark_face=round(contrast_ratio(shade(hexv, lt[m]["ambient"]),
                                           surface), 2),
            slot1_delta_e=round(delta_e(hexv, first[m]), 1))
    floor, face, near = (float(s["contrast"]), float(s["dark_face"]),
                         float(s["slot1_delta_e"]))
    # warned in the themes held to the checks: a noted theme (Electric
    # Bugaloo) fails them on purpose and states it
    held = [m for m in MODES if m not in noted_modes()]
    warn = []
    for m in held:
        if modes[m]["flat"] < floor:
            warn.append(f"under {floor:g}:1 on the "
                        f"{mode_label(m).lower()} surface: its axis-ink "
                        f"edge keeps it apart")
    for m in held:
        if modes[m]["dark_face"] < face:
            warn.append(f"a darkest 3-D face under {face:g}:1 on the "
                        f"{mode_label(m).lower()} surface")
    low = min(modes[m]["slot1_delta_e"] for m in held)
    if low < near or blue:
        warn.append((f"ΔE {low:.1f} from the ions’ first color" if low < near
                     else "") + (", in the blue hues" if blue and low < near
                                 else "in the blue hues" if blue else "")
                    + ": paths of the first mass will be hard to see over it")
    return dict(modes=modes, blue=blue, warnings=warn)


def theme_note(mode: str) -> dict:
    """A noted mode's note in Preferences: {mode, label, checks (the
    count), failed ([{id, subject, check, detail}]), text}, the text
    naming every failed check in theme_checks' words. A mode that is not
    noted is refused by name."""
    if mode not in noted_modes():
        raise ValueError(f"theme mode {mode!r} carries no note; the noted "
                         f"modes are {noted_modes()}")
    checks = theme_checks(mode)
    failed = [{k: x[k] for k in ("id", "subject", "check", "detail")}
              for x in checks if not x["passed"]]
    text = (f"{mode_label(mode)} fails {len(failed)} of {len(checks)} "
            f"checks: "
            + "; ".join(f"{x['subject']}, {x['check']} ({x['detail']})"
                        for x in failed) + "."
            if failed else
            f"{mode_label(mode)} passes all {len(checks)} checks.")
    info = theme_registry.info(mode)
    imp = info["imported"]
    if imp is not None:
        # an imported theme says where it comes from and that it is not
        # reviewed, before its misses
        s = info["source"]
        text = (f"Imported from {imp['project']}, not reviewed: "
                f"{s['name']}, by {s['author']} ({s['license']}). " + text)
    return dict(mode=mode, label=mode_label(mode), checks=len(checks),
                failed=failed, text=text,
                imported=None if imp is None else dict(imp))


def theme_notes_json() -> str:
    """The noted modes' notes (theme_note), as the text of the web
    client's generated file (themeNotes.json, written by the token
    writer)."""
    return json.dumps(dict(
        about=("Generated from ion_gym/viz/theme_tokens.json by "
               "ion_gym.viz.theme.theme_notes_json; do not edit."),
        notes={m: theme_note(m) for m in noted_modes()}),
        indent=1, ensure_ascii=False) + "\n"


def themes_json() -> str:
    """Every theme, resolved on its base, as the text of the web client's
    generated file (themes.json, written by the token writer): the ids in
    their order, the default, the themes the system's light and dark
    preferences pick, and per theme its own fields (label, about, base,
    system, source) and its resolved slots (themes/<id>.json; the
    registry's docstring lists them). The client takes the theme list and
    each theme's colors from it, never from a literal."""
    themes = {}
    for m in MODES:
        info = theme_registry.info(m)
        themes[m] = dict(label=info["label"], about=info["about"],
                         base=info["base"], system=info["system"],
                         source=info["source"], imported=info["imported"],
                         color_scheme=_color_scheme(m),
                         **theme_registry.slots(m))
    return json.dumps(dict(
        about=("Generated from ion_gym/viz/themes/ by "
               "ion_gym.viz.theme.themes_json; do not edit."),
        order=list(MODES), default=DEFAULT_MODE,
        system={k: _system_mode(k) for k in theme_registry.SYSTEM_KINDS},
        themes=themes), indent=1, ensure_ascii=False) + "\n"
