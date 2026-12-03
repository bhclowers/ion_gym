"""How view.paths colors a stored run's ion paths when they are colored
neither by mass nor by fate:

  * by a recorded channel: the channels a path can be colored by (the
    time and every optional channel the run recorded, each with its label,
    the phrase a legend reads and its unit), and the scale a channel's
    values take: 'signed' when they run from below zero to above it (the
    neutral at 0, the range -lim to +lim), else 'magnitude' (low to high),
    with the range stated. A front end draws the scale of that kind its
    user chose; the stops of each kind's default scale are stated too.
  * in one color: a slot of a palette (its light value in the light theme,
    its dark value in the dark), or a custom color drawn as given in both
    themes; either way with its contrast against each theme's surface and
    a warning under CONTRAST_WARN.

Plain data only: the command (engine.commands.view) refuses in its own
words what these functions refuse with ValueError.
"""
from __future__ import annotations

import re

import numpy as np

# the least contrast a path color keeps against the plot surface before
# the menu warns (WCAG 2.1 non-text contrast: graphics and UI components)
CONTRAST_WARN = 3.0
# a channel's scale kinds (theme.SCALE_KINDS: the colormaps/ menus
# magnitude and signed)
SCALE_KINDS = ("magnitude", "signed")
_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
# the base record columns a path is colored by, with their names (the
# positions and velocity components are left out: they carry deck-frame
# names, which an r-z deck's views show under other names)
_BASE_COLOR_CHANNELS = {"t": "time"}


def _label_of(name: str) -> str:
    """A channel's name as a menu label: its first letter capitalized
    when it is a lower-case letter ('kinetic energy' -> 'Kinetic energy';
    '|E| total' and 'KE x' unchanged)."""
    return name[:1].upper() + name[1:] if name[:1].islower() else name


def color_channels(cols) -> list:
    """The channels of a run's columns a path can be colored by, in the
    run's column order with the time last: each {id, label, phrase, unit}
    (phrase: the name a legend reads after 'by')."""
    from ion_gym.io.sim_spec import OPTIONAL_CHANNELS, channel_unit
    out = [dict(id=c, label=_label_of(OPTIONAL_CHANNELS[c][0]),
                phrase=OPTIONAL_CHANNELS[c][0], unit=channel_unit(c))
           for c in cols if c in OPTIONAL_CHANNELS]
    out += [dict(id=c, label=_label_of(n), phrase=n, unit=channel_unit(c))
            for c, n in _BASE_COLOR_CHANNELS.items() if c in cols]
    return out


def channel_scale(values, phrase: str, unit: str | None) -> dict:
    """The scale a channel's values take, and its range: kind 'signed'
    (lo = -lim, hi = +lim, lim the largest |value|) when the finite values
    run from below zero to above it, else 'magnitude' (lo, hi the least
    and largest); n_values and n_missing (records with no finite value);
    text, the range as the status line reads it. Refuses a channel with no
    finite value."""
    v = np.asarray(values, float)
    fin = v[np.isfinite(v)]
    if fin.size == 0:
        raise ValueError(f"no recorded {phrase} value of the paths drawn is "
                         f"finite, so there is no range to color by")
    lo, hi = float(fin.min()), float(fin.max())
    u = f" {unit}" if unit else ""
    if lo < 0.0 < hi:
        lim = max(-lo, hi)
        kind, lo, hi = "signed", -lim, lim
        text = (f"Paths by {phrase}: {lo:.3g} to {hi:.3g}{u} (the signed "
                f"scale, neutral at 0)")
    else:
        kind = "magnitude"
        text = (f"Paths by {phrase}: {lo:.3g} to {hi:.3g}{u} (the magnitude "
                f"scale, low to high)")
    missing = int(v.size - fin.size)
    if missing:
        text += f"; {missing:,} records with no value in the unknown gray"
    return dict(kind=kind, lo=lo, hi=hi, signed=kind == "signed",
                n_values=int(fin.size), n_missing=missing, text=text)


def scale_stops(kind: str) -> dict:
    """The stops of a scale kind's default scale in each theme mode (the
    theme's default choice of that kind, theme.default_scale; a front end
    draws its user's own choice of the kind)."""
    from ion_gym.viz import theme
    if kind not in SCALE_KINDS:
        raise ValueError(f"scale kind {kind!r}: one of {list(SCALE_KINDS)}")
    choice = theme.default_scale(kind)
    out = dict(choice=choice)
    for mode in theme.MODES:
        out[mode] = theme.scale_stops(kind, choice, mode)
    return out


def _luminance(hexv: str) -> float:
    def ch(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hexv[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def contrast_ratio(a: str, b: str) -> float:
    """The WCAG 2.1 contrast ratio of two '#rrggbb' colors, 1 to 21."""
    for c in (a, b):
        if not _HEX.match(c):
            raise ValueError(f"color {c!r} is not #rrggbb")
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def one_color(scheme: str, color: str | None = None,
              slot: int | None = None) -> tuple:
    """(series info, statement) for paths drawn in one color: `slot` of
    the palette `scheme` (1-based; its value in each mode), or `color`,
    a custom '#rrggbb' drawn as given in every theme. The statement gives
    the source, the color in each mode, its contrast against each mode's
    surface, the warning under CONTRAST_WARN (None above it) and the note
    the menu shows. Refuses neither or both, a color that is not #rrggbb
    and a slot outside the palette."""
    from ion_gym.viz import theme
    if (color is None) == (slot is None):
        raise ValueError("color_by 'one' takes color (#rrggbb, drawn as "
                         "given in every theme) or slot (a palette slot), "
                         "one of them")
    if color is not None:
        if not isinstance(color, str) or not _HEX.match(color):
            raise ValueError(f"color {color!r} is not #rrggbb")
        hexv = color.lower()
        both = {m: hexv for m in theme.MODES}
        token, source = "custom", "custom"
        lead = "Custom, drawn as given in every theme."
    else:
        cols = {m: theme.scheme_colors(scheme, m) for m in theme.MODES}
        n = min(len(c) for c in cols.values())
        if isinstance(slot, bool) or not 1 <= int(slot) <= n:
            raise ValueError(f"slot {slot!r} is outside 1 to {n}, the slots "
                             f"of the {scheme} palette")
        slot = int(slot)
        both = {m: cols[m][slot - 1].lower() for m in theme.MODES}
        token, source = f"{scheme}.{slot - 1}", "slot"
        name = next((p["label"] for p in theme.palettes()
                     if p["id"] == scheme), scheme)
        lead = f"{name} slot {slot} (its dark value in the dark theme)."
    surface = {m: theme.tokens(m)["colors"]["surface"] for m in theme.MODES}
    exact = {m: contrast_ratio(both[m], surface[m]) for m in theme.MODES}
    contrast = {m: round(exact[m], 2) for m in theme.MODES}
    # the light and dark surfaces by their plain names, a further theme by
    # its own (theme.mode_label: Electric Bugaloo)
    named = {m: (m if m in ("light", "dark") else theme.mode_label(m))
             for m in theme.MODES}
    low = [named[m] for m in theme.MODES if exact[m] < CONTRAST_WARN]
    warning = (None if not low else
               f"under {CONTRAST_WARN:g}:1 on the {theme.and_words(low)} "
               f"surface{'s' if len(low) > 1 else ''}: thin paths will be "
               f"hard to see")
    note = (f"{lead} On the light surface {contrast['light']:.2f}:1, on the "
            f"dark {contrast['dark']:.2f}:1"
            + "".join(f", on the {named[m]} {contrast[m]:.2f}:1"
                      for m in theme.MODES if m not in ("light", "dark"))
            + (f": {warning}." if warning else "."))
    info = dict(key="all", label="All ions", color=dict(token=token, **both))
    statement = dict(source=source, slot=slot, color=dict(both),
                     surface=surface, contrast=contrast,
                     warn_below=CONTRAST_WARN, warning=warning, note=note)
    return info, statement
