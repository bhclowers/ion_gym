"""Display forms: how a front end shows a quantity the engine sends in its
base unit.

Values on the wire stay in the engine's base units (Hz, a fraction 0 to
1, ...); a display form only says how to show one, so every front end
shows the same number the same way and none decides it. The form is plain
data, applied verbatim:

    {"base": <base unit>,
     "steps": [{"at_least": a, "unit": u, "scale": s}, ...]}

Take the first step whose at_least is <= |value| (the steps are in
falling order and the last has at_least 0, so one always matches), show
value x scale followed by unit, and read a typed number back as
number / scale. A fixed display unit is one step.

The rules, each stated once here:

  FRACTION_AS_PERCENT  a fraction 0..1 shown x 100 with "%".
  MICROSECONDS_AS_NS   a time-of-flight width in us shown x 1000 in ns,
                       as the station table's FWHM is, so the widths of
                       the two tables read in one unit.
  FREQUENCY            Hz shown with the largest of Hz, kHz, MHz that
                       keeps the number at 1 or more (engineering
                       prefixes). Chosen over one fixed unit because the
                       decks' drives span six decades (a 1 Hz placeholder,
                       6.25 to 40 kHz traveling waves, 0.5 to 3 MHz RF): a
                       fixed kHz would show RF as 3000, a fixed MHz a
                       traveling wave as 0.00625; with the step the unit is
                       shown beside every number, so a table of mixed
                       drives still reads at a glance.

DISPLAY_BY_UNIT gives a command argument its form from its unit (every
argument in Hz is a drive frequency); RESULT_DISPLAY names the result
fields that have one. coords_label names a deck's solve coordinates the
way a front end shows them. Imports only the standard library: the
registry imports this module, and registering commands stays cheap.
"""
from __future__ import annotations

FRACTION_AS_PERCENT = {
    "base": "fraction (0 to 1)",
    "steps": [{"at_least": 0.0, "unit": "%", "scale": 100.0}],
}

MICROSECONDS_AS_NS = {
    "base": "us",
    "steps": [{"at_least": 0.0, "unit": "ns", "scale": 1000.0}],
}

FREQUENCY = {
    "base": "Hz",
    "steps": [{"at_least": 1e6, "unit": "MHz", "scale": 1e-6},
              {"at_least": 1e3, "unit": "kHz", "scale": 1e-3},
              {"at_least": 0.0, "unit": "Hz", "scale": 1.0}],
}

# an argument's display form, from its unit
DISPLAY_BY_UNIT = {"Hz": FREQUENCY}

# result fields with a display form: analysis.stats sends these in
# `display`, beside `units`
RESULT_DISPLAY = {"transmission": FRACTION_AS_PERCENT,
                  "tof_sigma": MICROSECONDS_AS_NS,
                  "tof_fwhm": MICROSECONDS_AS_NS}


def display_for(metadata: dict):
    """A command argument's display form: its own metadata "display" when
    it names one, else the form of its unit, else None (shown as sent)."""
    own = metadata.get("display")
    if own is not None:
        return own
    return DISPLAY_BY_UNIT.get(metadata.get("unit"))


def coords_label(coords: str, depth_mm) -> str:
    """How a deck's solve coordinates are shown: 'r-z' for coords 'rz';
    for coords 'xyz', '3-D' when the deck has depth (depth_mm > 0, a
    volume solve) and 'x-y' when it has none (a planar cross-section).
    Refuses coordinates other than 'rz' and 'xyz', naming them."""
    if coords == "rz":
        return "r-z"
    if coords == "xyz":
        return "3-D" if float(depth_mm or 0.0) > 0.0 else "x-y"
    raise ValueError(f"coordinates {coords!r} have no display label; known: "
                     f"'rz', 'xyz'")


def shown(value: float, form: dict):
    """(number, unit) as a front end shows `value` under `form`: the rule
    above, here so the engine's tests pin it and a script can use it."""
    for step in form["steps"]:
        if abs(value) >= step["at_least"]:
            return value * step["scale"], step["unit"]
    raise ValueError(f"display form {form!r} has no step for {value!r}: "
                     f"its last step must have at_least 0")
