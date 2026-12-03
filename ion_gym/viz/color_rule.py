"""The color rule an imported color map or electrode scheme is held to.

The rule as OKLCH numbers, fitted to the colors judged on review (BatlowS's
pink end, bam's and vanimo's muddy greens, berlin's pink end):

  pink       magenta to rose: hue 320 to 20 degrees at chroma 0.035 or
             more and lightness 0.40 or more; or a pale dusty rose or
             salmon: hue 20 to 35 degrees at chroma 0.035 to 0.10 and
             lightness 0.55 or more. A saturated red and a purple are not
             pink.
  baby food  a muddy pastel: hue 65 to 150 degrees (mustard, khaki, olive,
             pea) at chroma 0.03 to 0.14 and lightness 0.45 to 0.88.

What it binds:
  a field scale (magnitude, signed) and an electrode DC scale: no pink at
  either end of any theme's version (pink inside is fine), no baby food at
  any stop; an electrode fill set: no baby food. A plot palette and a
  theme's own colors are not bound.

The importers refuse a map that breaks it, and the tests hold every
imported map to it.
"""
from __future__ import annotations

from ion_gym.viz import theme

PINK_ROSE = (320.0, 20.0)       # hue, degrees, through 0
PINK_PALE = (20.0, 35.0)
FOOD_HUE = (65.0, 150.0)
BOUND_MENUS = ("magnitude", "signed", "dc", "fills")


def _lch(h: str) -> tuple:
    L, C = theme.oklch(h)[:2]
    return L, C, theme._hue(h)


def is_pink(h: str) -> bool:
    """Whether a '#rrggbb' color is pink by the rule's numbers."""
    L, C, H = _lch(h)
    lo, hi = PINK_ROSE
    plo, phi = PINK_PALE
    return (C >= 0.035 and L >= 0.40 and (H >= lo or H <= hi)) \
        or (0.035 <= C <= 0.10 and L >= 0.55 and plo < H <= phi)


def is_baby_food(h: str) -> bool:
    """Whether a '#rrggbb' color is a muddy pastel by the rule's numbers."""
    L, C, H = _lch(h)
    lo, hi = FOOD_HUE
    return 0.03 <= C <= 0.14 and 0.45 <= L <= 0.88 and lo <= H <= hi


def misses(menu: str, versions: dict) -> list:
    """What a map offered in `menu` breaks, in words ('pink end #faccfa in
    dark'), over its versions {theme id: a version in the menu's form: the
    stops (or a cmap sampled, theme._sampled) of a scale or DC version, a
    fill set's fills}. [] for a menu the rule does not bind."""
    if menu not in BOUND_MENUS:
        return []
    out = []
    for t, v in versions.items():
        if menu == "fills":
            cols = [c.lower() for c in v["fills"]]
            ends = []
        else:
            cols = [c.lower() for c in theme._sampled(v)]
            ends = [cols[0], cols[-1]]
        out += [f"pink end {h} in {t}" for h in ends if is_pink(h)]
        out += [f"baby food {h} in {t}" for h in cols if is_baby_food(h)]
    return list(dict.fromkeys(out))
