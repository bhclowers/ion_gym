"""Section commands: one command per section of the deck, every field a
named, typed argument with its unit.

A call names only the fields it changes (empty: unchanged), so a session
history reads one edit at a time, e.g.
    {"cmd": "source.set", "args": {"ke_lo": 50.0}}
A call that names no field refuses. A field an object cannot take refuses
by name.

edit_commands(live, edited) compares two decks and returns the calls that
turn the live deck into the edited one, so a front end that edits a COPY
of the deck records each change as a command.

Sections:
  source.set           the ion source (spec.source); the seed has its own
                       command, source.set_seed, because null means random
  integration.set      spec.integration
  gas.set              spec.collisions (pressure through set_pressure_torr)
  bounds.set           spec.bounds
  deck.set_info        name and notes
  geometry.set_field_method   field method and channel dtype
  drive.set_group      one RF drive group, by name
  drive.set_dc_group   one DC ladder, by name
  electrode.assign     one electrode's drive-group and DC-ladder membership
(an electrode's own DC is drive.set_dc; the symmetry is
geometry.set_symmetry, set in its parts.)
"""
from __future__ import annotations

import dataclasses
import math

from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.io.sim_spec import AXES as SYMMETRY_AXES
from ion_gym.io.sim_spec import (CHANNEL_DTYPES, COLLISION_MODELS,
                                 DC_GROUP_MODES, FIELD_METHODS,
                                 RF_TABLE_INTERPS, RF_WAVEFORMS,
                                 SOURCE_DISTRIBUTIONS, STATION_AXES,
                                 STATION_KINDS, STATION_ON_HIT)
from ion_gym.io.sim_spec import COORDS as SYMMETRY_COORDS
from ion_gym.io.sim_spec import KINDS as SYMMETRY_KINDS
from ion_gym.physics.ccs import SIGMA_MODELS
from ion_gym.physics.collision3d import GASES

F, I, S, B, L = float, int, str, bool, list

# section -> (where it lives, keyed-by, invalidates, doc, [(field, type, unit)])
SECTIONS = {
    "source.set": ("source", None, Stage.FLY, "Set ion-source fields.", [
        ("n_ions", I, None), ("distribution", S, None),
        ("x0_mm", F, "mm"), ("y0_mm", F, "mm"), ("z0_mm", F, "mm"),
        ("r_mm", F, "mm"), ("axis", S, None), ("box_mm", L, "mm"),
        ("fwhm_mm", L, "mm"),
        ("trunc_mm", L, "mm"), ("ke_lo", F, "eV"), ("ke_hi", F, "eV"),
        ("temperature_k", F, "K"), ("direction", L, None),
        ("mz_list", L, "Da"), ("charge", I, "e")]),
    "integration.set": ("integration", None, Stage.FLY,
                        "Set integration fields.", [
        ("dt_ns", F, "ns"), ("t_max_us", F, "us"), ("rec_every", I, None),
        ("max_records", I, None), ("record_channels", L, None)]),
    "gas.set": ("collisions", None, Stage.FLY, "Set the background gas.", [
        ("enabled", B, None), ("gas", S, None), ("T_k", F, "K"),
        ("P_torr", F, "Torr"), ("sigma_m2", F, "m^2"),
        ("sigma_model", S, None), ("model", S, None),
        ("gas_diam_nm", F, "nm")]),
    "bounds.set": ("bounds", None, Stage.FLY, "Set the bounding planes.", [
        (f"{a}_{s}{suffix}", t, unit)
        for a in "xyz" for s in ("min", "max")
        for suffix, t, unit in (("_on", B, None), ("", F, "mm"))]),
    "deck.set_info": ("", None, Stage.FLY, "Set the deck's name and notes.", [
        ("name", S, None), ("notes", S, None)]),
    "geometry.set_field_method": ("geometry", None, Stage.RASTER,
                                  "Set how the field is derived.", [
        ("field_method", S, None), ("channel_dtype", S, None)]),
    "drive.set_group": ("geometry.rf_groups", "name", Stage.WEIGHTS,
                        "Set one RF drive group's fields.", [
        ("amplitude_v", F, "V"), ("frequency_hz", F, "Hz"),
        ("phase_deg", F, "deg"), ("offset_v", F, "V"), ("waveform", S, None),
        ("duty", F, None), ("table_t_us", L, "us"), ("table_v", L, "V"),
        ("interp", S, None)]),
    "drive.set_dc_group": ("geometry.dc_groups", "name", Stage.WEIGHTS,
                           "Set one DC ladder's end voltages and mode.", [
        ("v_in", F, "V"), ("v_out", F, "V"), ("mode", S, None)]),
    "electrode.assign": ("geometry.electrodes", "name", Stage.WEIGHTS,
                         "Set one electrode's drive-group and DC-ladder "
                         "membership.", [
        ("rf_groups", L, None), ("dc_group", S, None), ("dc_index", I, None)]),
}

# electrode.assign: these fields may be set back to "none"; an explicit
# flag says so, because an empty argument means "unchanged"
_CLEARABLE = {"electrode.assign": ("dc_group", "dc_index")}

# Fixed value sets and value sources, by command and field. Each fixed
# set is the constant the deck's own check refuses against (SimSpec
# .validate, physics.ccs, the collision3d gas table), so a value the
# command accepts is a value the deck accepts.
_META = {
    # the source axis: the deck states no constant for it, so the set is
    # the axes generate_births maps (sim_build: x, y, z to 0, 1, 2); any
    # other value fails there on a key, so it is refused here by name
    "source.set": {"distribution": {"choices": SOURCE_DISTRIBUTIONS},
                   "axis": {"choices": ("x", "y", "z")}},
    "integration.set": {
        "record_channels": {"choices_from": "recordable_channels"}},
    "gas.set": {"gas": {"choices": tuple(GASES)},
                "sigma_model": {"choices": SIGMA_MODELS},
                "model": {"choices": COLLISION_MODELS}},
    "geometry.set_field_method": {
        "field_method": {"choices": FIELD_METHODS},
        "channel_dtype": {"choices": CHANNEL_DTYPES}},
    "drive.set_group": {"name": {"choices_from": "drive_groups"},
                        "waveform": {"choices": RF_WAVEFORMS},
                        "interp": {"choices": RF_TABLE_INTERPS}},
    "drive.set_dc_group": {"name": {"choices_from": "dc_groups"},
                           "mode": {"choices": DC_GROUP_MODES}},
    "electrode.assign": {"name": {"choices_from": "electrodes"},
                         "rf_groups": {"choices_from": "drive_groups"},
                         "dc_group": {"choices_from": "dc_groups"}},
}

# The plain lists: the type of their items and, for a fixed count, what each
# value is (registry metadata "items" and "parts"), the count the deck's
# own check refuses against (SourceSpec: 3-vectors per lab axis).
_XYZ = ("x", "y", "z")
_LISTS = {
    "source.set": {
        "box_mm": {"items": float, "parts": ("dx", "dy", "dz")},
        "fwhm_mm": {"items": float, "parts": _XYZ},
        "trunc_mm": {"items": float, "parts": _XYZ},
        "direction": {"items": float, "parts": _XYZ},
        "mz_list": {"items": float}},
    "drive.set_group": {
        "table_t_us": {"items": float}, "table_v": {"items": float}},
}
for _cmd, _fields in _LISTS.items():
    for _f, _m in _fields.items():
        _META.setdefault(_cmd, {}).setdefault(_f, {}).update(_m)

# The valid range of a number field (registry metadata "minimum",
# "exclusive_minimum"): the bound the deck's own check refuses (SimSpec
# .validate: SourceSpec.value_errors and the integration checks), so the
# setter refuses the value by name instead of a flight refusing it later.
# The gas temperature is kelvin, so > 0; the deck checks it only while gas
# is on (CollisionSpec.validate), and here it is checked whenever it is set.
_RANGES = {
    "source.set": {"n_ions": {"minimum": 1},
                   "r_mm": {"minimum": 0.0},
                   "ke_lo": {"minimum": 0.0}, "ke_hi": {"minimum": 0.0},
                   "temperature_k": {"minimum": 0.0}},
    "integration.set": {"dt_ns": {"exclusive_minimum": 0.0},
                        "t_max_us": {"exclusive_minimum": 0.0},
                        "rec_every": {"minimum": 1}},
    "gas.set": {"T_k": {"exclusive_minimum": 0.0}},
}
for _cmd, _fields in _RANGES.items():
    for _f, _m in _fields.items():
        _META.setdefault(_cmd, {}).setdefault(_f, {}).update(_m)

# The source's short form (the web client's Simple view of Ions › Source): the
# fields it shows and how (registry metadata "simple"); every other field
# is set in the full form. One Energy sets ke_lo = ke_hi; a range stays in
# the full form. A field with an applies rule is shown only where it
# applies (a front end leaves it out of Simple elsewhere).
_START = "Start position"
_SIMPLE = {
    "source.set": {
        "mz_list": {"label": "Mass", "group": "Species"},
        "charge": {"note": "applies to every mass"},
        "n_ions": {},
        "ke_lo": {"label": "Energy", "sets_also": ("ke_hi",)},
        "x0_mm": {"label": "x", "group": _START},
        "y0_mm": {"label": "y", "group": _START},
        "z0_mm": {"label": "z", "group": _START},
        # the beam's size, each shown where it applies (_APPLIES): the
        # disc's or grid's radius, the gaussian's width, the box's sides;
        # the gaussian's truncation stays in the full form
        "r_mm": {"label": "Radius"},
        "fwhm_mm": {"label": "Width (FWHM)"},
        "box_mm": {}},
}
# When a source field is read (registry metadata "applies"): the
# distributions that read it (SourceSpec, the DOCS above); elsewhere a
# front end dims it, with the note. The birth center (x0, y0, z0) is read
# on every deck (generate_births), so none of it is conditional: on an
# r-z deck z0 sets the birth radius with y0.
_APPLIES = {
    "source.set": {
        "r_mm": {"when": {"distribution": ("disc", "grid")},
                 "note": "disc or grid only"},
        # generate_births reads the axis for these three only
        "axis": {"when": {"distribution": ("disc", "grid", "line")},
                 "note": "disc, grid or line only"},
        "box_mm": {"when": {"distribution": ("box",)}, "note": "box only"},
        "fwhm_mm": {"when": {"distribution": ("gaussian",)},
                    "note": "gaussian only"},
        "trunc_mm": {"when": {"distribution": ("gaussian",)},
                     "note": "gaussian only"}},
}
for _key, _table in (("simple", _SIMPLE), ("applies", _APPLIES)):
    for _cmd, _fields in _table.items():
        for _f, _m in _fields.items():
            _META.setdefault(_cmd, {}).setdefault(_f, {})[_key] = _m


def _bound_docs():
    out = {}
    for a in "xyz":
        for side in ("min", "max"):
            nm = f"{a}_{side}"
            out[f"{nm}_on"] = (
                f"Enable the bounding plane at {a} = {nm}: an ion crossing "
                f"it ends with fate 'bounding plane' (code 3). Off: no "
                f"plane there.")
            out[nm] = (
                f"Position of the {side} bounding plane on {a} (used when "
                f"{nm}_on is on). On an r-z deck x is the axis and y the "
                f"radius.")
    return out


# Help text for every section field, carried as the field's "doc" (the
# JSON Schema description every front end shows).
DOCS = {
    "source.set": {
        "n_ions": "Ions flown per listed mass: a flight has n_ions x the "
                  "number of masses in mz_list (50 with four masses flies "
                  "200, 50 of each).",
        "distribution": "Spatial pattern of the births: point (all at the "
                        "center), disc (uniform over a disc of radius r_mm "
                        "normal to the source axis), line (evenly along the "
                        "source axis over the deck's len_mm), grid (a "
                        "square lattice of half-width r_mm), box (uniform "
                        "at random inside box_mm), gaussian (truncated "
                        "Gaussian: fwhm_mm and trunc_mm) or file (the rows "
                        "of the deck's births_file).",
        "x0_mm": "Center of the birth cloud, x. On an r-z deck x is the "
                 "axis.",
        "y0_mm": "Center of the birth cloud, y. On an r-z deck y is the "
                 "radius.",
        "z0_mm": "Center of the birth cloud, z. Read on every deck; on an "
                 "r-z deck the birth radius is sqrt(y^2 + z^2), so y = 0, "
                 "z = 2 mm is born 2 mm off the axis.",
        "r_mm": "Radius of a disc source, or half-width of a grid source; "
                "not read by the other distributions.",
        "axis": "The source axis: a disc or a grid lies in the plane "
                "normal to it ('x': the y-z plane), and a line runs along "
                "it from the center for the deck's len_mm. Not read by the "
                "other distributions. On an r-z deck x is the symmetry "
                "axis: 'x' puts a disc or grid across it, centered on (x0, "
                "y0, z0); 'y' or 'z' puts it in a plane through the axis, "
                "and each ion is flown at its distance from the axis, "
                "sqrt(y^2 + z^2).",
        "box_mm": "Box source: full extents [dx, dy, dz], centered on (x0, "
                  "y0, z0); each ion is placed uniformly at random inside. "
                  "0 on an axis collapses it.",
        "fwhm_mm": "Gaussian source: FWHM [x, y, z] of the birth cloud. 0 "
                   "on an axis means no spread there; all three 0 is "
                   "refused (that is a point source).",
        "trunc_mm": "Gaussian source: truncation half-widths [x, y, z], "
                    "required with fwhm_mm. An axis with a spread needs at "
                    "least 1 sigma; a truncation on an axis with no spread "
                    "is refused.",
        "ke_lo": "Lower bound of the directed beam's birth kinetic energy, "
                 "the energy of its mean motion: each ion draws uniformly "
                 "in [ke_lo, ke_hi], directed along direction, and any "
                 "thermal spread (temperature_k) is added to it. Equal "
                 "bounds give one energy; both 0 give no beam (a purely "
                 "thermal source). A deck that states a temperature and "
                 "leaves the energies out gets 0 for each: thermal births.",
        "ke_hi": "Upper bound of the directed beam's birth kinetic energy; "
                 "not below ke_lo. With gas, the hard-sphere step advisory "
                 "times the beam at this energy.",
        "temperature_k": "Thermal spread of the birth velocities: each lab "
                         "axis gets an independent Gaussian kick with "
                         "sigma = sqrt(kT/m), ADDED to the directed beam "
                         "(a beam at a temperature); for a purely thermal "
                         "source set ke_lo = ke_hi = 0 (a deck that states "
                         "a temperature and no energies is read so). 0: no "
                         "thermal "
                         "spread, a perfectly cold beam; in a TOF that "
                         "removes the turn-around term, so its resolution "
                         "is optimistic. For an anisotropic beam the deck's "
                         "per-axis dv_fwhm_ms sets each axis separately.",
        "direction": "Launch direction [x, y, z] the beam energy is "
                     "directed along; normalized, so only the direction "
                     "matters ([0, 0, 1] fires along z). A zero vector "
                     "drops the beam, with an advisory: the energy is still "
                     "drawn but not added, and any thermal spread stays.",
        "mz_list": "Ion masses in Da (not m/z; the name is historical), "
                   "flown as a mix, n_ions of each. m/z = mass / |charge| "
                   "is derived for display.",
        "charge": "Signed whole-number charge state of every ion (e.g. 1, "
                  "-2; 0 is a neutral).",
    },
    "integration.set": {
        "dt_ns": "Integration time step. Smaller is more accurate and "
                 "slower; it must resolve the fastest drive. A deck that "
                 "states null derives it from the drives (the fastest "
                 "active drive period / 250; 1 ns with no drive); this "
                 "command sets a number (empty means unchanged). With gas, "
                 "the hard-sphere advisory asks for dt <= 1/20 of the mean "
                 "collision time of an ion at its birth speed (every "
                 "birth term added: the beam at ke_hi, the drift, the "
                 "source temperature and the per-axis velocity spread), "
                 "never slower than the gas's thermal speed.",
        "t_max_us": "Longest an ion is flown; an ion still flying then ends "
                    "with fate 'time out'. > 0.",
        "rec_every": "Record one trajectory point every N integration "
                     "steps (N >= 1). Storage only: it changes how densely "
                     "the path is saved, not the physics.",
        "max_records": "Most trajectory points recorded per ion. A flight "
                       "that needs more STOPS RECORDING (it does not thin) "
                       "while the ion keeps flying; the flight warns before "
                       "and names where recording stopped. Raise it, or "
                       "rec_every, to record a whole long flight.",
        "record_channels": "Extra per-point channels recorded along each "
                           "trajectory besides t, x, y, z, vx, vy, vz (e.g. "
                           "ke_ev, e_field, n_col). The radial channels "
                           "(radius, e_axial, e_radial) need the deck's "
                           "instrument axis, built in on r-z.",
    },
    "gas.set": {
        "enabled": "Background gas on or off; off flies in vacuum (no "
                   "collisions).",
        "gas": "Buffer gas, a preset of the gas table (it sets the neutral "
               "mass).",
        "T_k": "Buffer-gas temperature; sets the thermal velocity ions "
               "relax toward. Finite and > 0 (an absolute temperature).",
        "P_torr": "Buffer-gas pressure. Finite, > 0 when gas is on.",
        "sigma_m2": "Hard-sphere ion-neutral cross section, flown for every "
                    "ion under sigma_model 'fixed' (and the fallback for a "
                    "gas the CCS fit does not cover). Larger means more "
                    "frequent collisions; typical for N2 about 2.3e-18 "
                    "m^2.",
        "sigma_model": "Where the hard-sphere cross section comes from: "
                       "'fixed' (sigma_m2 for every ion) or 'ccs_fit' (the "
                       "N2 drift-tube CCS fit at each ion's mass; another "
                       "gas falls back to sigma_m2 with a warning).",
        "model": "Collision physics: 'hs' (discrete elastic hard-sphere "
                 "collisions) or 'sds' (statistical diffusion: mobility-"
                 "limited drift plus diffusion, for pressures where "
                 "collisions are too frequent to sample). Whether any "
                 "collisions run is set by enabled.",
        "gas_diam_nm": "Neutral gas molecule diameter, read only by the SDS "
                       "model: it converts mobilities between gases and "
                       "enters the mass-based mobility estimate. Air: about "
                       "0.366 nm.",
    },
    "bounds.set": _bound_docs(),
    "deck.set_info": {
        "name": "The deck's name; a flight's stored run is named after it.",
        "notes": "Free-text notes kept with the deck.",
    },
    "geometry.set_field_method": {
        "field_method": "How E is differenced from the potential, on the "
                        "3-D routes: 'electrode_aware' corrects the field "
                        "at metal surfaces (needed when ions pass close to "
                        "electrodes); 'plain_gradient' skips that pass "
                        "(faster; correct when ions stay off the "
                        "surfaces). A planar deck always takes the plain "
                        "gradient and an r-z deck the electrode-aware one, "
                        "whatever is set here.",
        "channel_dtype": "Stored precision of the 3-D routes' drive-channel "
                         "field stacks: float32 halves their memory; the "
                         "gradient is always computed in float64, only "
                         "storage changes. Planar and r-z decks do not "
                         "read it.",
    },
    "drive.set_group": {
        "name": "The RF drive group to change.",
        "amplitude_v": "Drive amplitude, zero to peak: the group's "
                       "electrodes get amplitude_v x w(t) on top of their "
                       "DC (100 V is 200 V peak to peak). A table "
                       "waveform's values multiply it.",
        "frequency_hz": "Drive frequency; for a stepped traveling wave, "
                        "each phase group's rate. A sin or square drive at "
                        "0 Hz is a constant. A table waveform takes its "
                        "timing from its table instead.",
        "phase_deg": "Phase offset of the waveform, w = sin(2 pi f t + "
                     "phase). A traveling wave is groups stepped in phase; "
                     "two confinement rails run 180 deg apart.",
        "offset_v": "Static offset added to the waveform: V(t) = "
                    "amplitude_v x w(t) + offset_v. Folds into the static "
                    "field; amplitude 0 with an offset is a pure DC drive.",
        "waveform": "'sin' (analytic), 'square' (stepped: the traveling-"
                    "wave and digital-trap drive; duty sets its high "
                    "fraction) or 'table' (piecewise in time from "
                    "table_t_us and table_v).",
        "duty": "Square waves: the fraction of each period the drive is "
                "high (0.5 = half up, half down; with 8 stepped phase "
                "groups 0.25 holds two electrodes up). Strictly between 0 "
                "and 1.",
        "table_t_us": "Table waveform: breakpoint times, strictly "
                      "increasing, on the lab clock (time of birth plus "
                      "flight time). Outside the table the waveform holds "
                      "its end values.",
        "table_v": "Table waveform: the dimensionless multiplier of "
                   "amplitude_v at each breakpoint, one per time in "
                   "table_t_us. A step [0, 1] at [0, tau] is a delayed "
                   "extraction pulse.",
        "interp": "Table waveform: 'hold' (each value holds until the next "
                  "breakpoint: stepped switching) or 'linear' (ramps "
                  "between breakpoints).",
    },
    "drive.set_dc_group": {
        "name": "The DC ladder to change.",
        "v_in": "The voltage on the first electrode of the ladder, the "
                "member with the lowest ladder number (on every member of a "
                "uniform ladder). A re-weight, never a re-solve.",
        "v_out": "The voltage on the last electrode, the member with the "
                 "highest ladder number; those between are stepped evenly "
                 "by their number (or placed by their dc_weight). A uniform "
                 "ladder copies the first.",
        "mode": "'set': the ladder owns its members' DC (derived from the "
                "first and last voltages; drive.set_dc refuses them). "
                "'add': a float rail: each member keeps its own DC and the "
                "ladder's value is added on top.",
    },
    "electrode.assign": {
        "name": "The electrode to change.",
        "rf_groups": "Every RF drive group this electrode belongs to (it "
                     "may carry several drives at once, plus its DC). "
                     "Replaces the whole list; [] leaves it in none.",
        "dc_group": "The DC ladder this electrode belongs to, independent "
                    "of its RF groups (clear_dc_group takes it out).",
        "dc_index": "Its number in the ladder: the first electrode voltage "
                    "lands on the lowest, the last on the highest, taps "
                    "equally spaced by number. Stored as a number: a name "
                    "is read only when asked (drive.build_dc_ladder's order "
                    "by number, drive.autonumber_dc by name), comparing its "
                    "digits as whole numbers, so E9 comes before E10.",
        "clear_dc_group": "Take the electrode out of its DC ladder (an "
                          "empty dc_group means unchanged).",
        "clear_dc_index": "Remove the electrode's ladder number (an empty "
                          "dc_index means unchanged).",
    },
}


# A drive amplitude's label (drive.set_group, drive.build_tw,
# drive.retune_tw): each is zero to peak, as its help states, and the
# label says so where it is read, not only in the help.
AMPLITUDE_LABEL = "Amplitude (0-to-peak)"

# A DC ladder's end voltages (drive.set_dc_group, drive.build_dc_ladder):
# named by the electrodes they land on, as the ladder's card and its builder
# read them
V_IN_LABEL = "First electrode voltage"
V_OUT_LABEL = "Last electrode voltage"


def _bound_labels():
    out = {}
    for a in "xyz":
        for side in ("min", "max"):
            out[f"{a}_{side}_on"] = f"Plane at {a} {side}"
            out[f"{a}_{side}"] = f"{a} {side}"
    return out


# The short label a front end shows for every section field (the
# registry refuses an argument without one): sentence case, no unit (the
# unit travels separately), worded as the web client's forms show the
# field.
LABELS = {
    "source.set": {
        "n_ions": "Num Ions", "distribution": "Distribution",
        "x0_mm": "Center x", "y0_mm": "Center y", "z0_mm": "Center z",
        "r_mm": "Radius", "axis": "Axis", "box_mm": "Box size",
        "fwhm_mm": "FWHM",
        "trunc_mm": "Truncate at", "ke_lo": "Lowest energy",
        "ke_hi": "Highest energy", "temperature_k": "Temperature",
        "direction": "Direction", "mz_list": "Masses", "charge": "Charge"},
    "integration.set": {
        "dt_ns": "Time step", "t_max_us": "Longest flight",
        "rec_every": "Record every", "max_records": "Points per ion",
        "record_channels": "Extra channels"},
    "gas.set": {
        "enabled": "Gas on", "gas": "Gas", "T_k": "Temperature",
        "P_torr": "Pressure", "sigma_m2": "Cross section",
        "sigma_model": "Cross-section model", "model": "Collision model",
        "gas_diam_nm": "Gas molecule diameter"},
    "bounds.set": _bound_labels(),
    "deck.set_info": {"name": "Deck name", "notes": "Notes"},
    "geometry.set_field_method": {
        "field_method": "Field method", "channel_dtype": "Field precision"},
    "drive.set_group": {
        "name": "Group", "amplitude_v": AMPLITUDE_LABEL,
        "frequency_hz": "Frequency", "phase_deg": "Phase",
        "offset_v": "Offset", "waveform": "Waveform", "duty": "Duty",
        "table_t_us": "Table times", "table_v": "Table volts",
        "interp": "Interpolation"},
    "drive.set_dc_group": {
        "name": "DC ladder", "v_in": V_IN_LABEL, "v_out": V_OUT_LABEL,
        "mode": "Mode"},
    "electrode.assign": {
        "name": "Electrode", "rf_groups": "RF groups",
        "dc_group": "DC ladder", "dc_index": "Ladder number",
        "clear_dc_group": "Leave the DC ladder",
        "clear_dc_index": "Clear the ladder number"},
}


def _resolve(spec, path):
    obj = spec
    for part in [p for p in path.split(".") if p]:
        obj = getattr(obj, part)
    return obj


def _target(name, spec, path, key, key_value):
    obj = _resolve(spec, path)
    if key is None:
        return obj
    for item in obj:
        if getattr(item, key) == key_value:
            return item
    raise CommandRefused(name, f"no {path.split('.')[-1][:-1]} "
                               f"{key_value!r}; the deck has "
                               f"{[getattr(i, key) for i in obj]}")


def _finite(name, field_name, v):
    vals = v if isinstance(v, list) else [v]
    for x in vals:
        if isinstance(x, float) and not math.isfinite(x):
            raise CommandRefused(name, f"{field_name} must be finite, got "
                                       f"{v!r}")


def _make(name, path, key, invalidates, doc, fields):
    clearable = _CLEARABLE.get(name, ())

    def run(self, session):
        if session.spec is None:
            raise CommandRefused(name, "no deck is loaded")
        given = {f: getattr(self, f) for f, _t, _u in fields
                 if getattr(self, f) is not None}
        cleared = [f for f in clearable if getattr(self, f"clear_{f}")]
        if not given and not cleared:
            raise CommandRefused(name, "names no field to change")
        obj = _target(name, session.spec, path, key,
                      getattr(self, key) if key else None)
        for f, v in given.items():
            _finite(name, f, v)
            if f == "P_torr":
                obj.set_pressure_torr(v)       # both fields, atomically
            else:
                setattr(obj, f, list(v) if isinstance(v, list) else v)
        for f in cleared:
            setattr(obj, f, None)
        now_set = []
        if name == "source.set" and not obj.is_set:
            # any source.set sets the source (SourceSpec.is_set): the
            # person has chosen it
            obj.is_set = True
            now_set = ["is_set (the source is now set)"]
        if path.startswith("geometry.") and name in (
                "drive.set_dc_group", "electrode.assign"):
            # a ladder member's DC is derived from the ladder
            session.spec.resolve_dc_groups()
        return dict(changed=sorted(given) + [f"{f} (cleared)"
                                             for f in cleared] + now_set)

    docs, meta = DOCS[name], _META.get(name, {})
    labels = LABELS.get(name, {})

    def md(f, unit=None):
        # a missing label reaches the registry, which refuses it by name
        out = {"label": labels.get(f), "doc": docs[f], **meta.get(f, {})}
        if unit:
            out["unit"] = unit
        return out

    spec_fields = []
    if key:
        spec_fields.append((key, str, dataclasses.field(metadata=md(key))))
    for f, t, unit in fields:
        spec_fields.append((f, t | None,
                            dataclasses.field(default=None,
                                              metadata=md(f, unit))))
    for f in clearable:
        spec_fields.append((f"clear_{f}", bool,
                            dataclasses.field(default=False,
                                              metadata=md(f"clear_{f}"))))
    cls = dataclasses.make_dataclass(
        "".join(p.title() for p in name.replace(".", "_").split("_")),
        spec_fields, namespace={"run": run, "__doc__": doc})
    command(name, invalidates=invalidates, edits_deck=True)(cls)
    return cls


for _n, (_path, _key, _inv, _doc, _fields) in SECTIONS.items():
    _make(_n, _path, _key, _inv, _doc, _fields)


@command("source.set_seed", invalidates=Stage.FLY, edits_deck=True)
@dataclasses.dataclass
class SetSeed:
    """Set the run seed: a number fixes every run (bit-identical reruns);
    null draws a fresh seed for every run (random mode)."""
    seed: int | None = dataclasses.field(default=None, metadata={
        "label": "Seed",
        "doc": "Run seed: a number fixes births, birth times and collision "
               "draws, so reruns are bit-identical and two tunes compare "
               "on common random numbers. Empty (null): random mode, a "
               "fresh seed per run, printed and recorded with the run."})

    def run(self, session):
        if session.spec is None:
            raise CommandRefused("source.set_seed", "no deck is loaded")
        session.spec.source.seed = self.seed
        return dict(seed=self.seed)


# ------------------------------------------------------- structural edits
# Objects added or removed whole: drive groups, DC ladders, stations; and the
# symmetry, set in its parts. A drive group or a DC ladder is given in its
# deck form (the dict a deck file carries), read through the spec class's
# own from_dict, so the deck's schema is the command's schema.
def _need_deck(name, session):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    return session.spec


def _from_deck_form(name, cls, d):
    """The spec object a command's deck-form argument describes. A key the
    class does not know refuses by name: a command is not a deck file, and
    a misspelled argument ('phse_deg') would otherwise be kept unread while
    the object took its default (loading a deck file keeps such a key, with
    a warning, so foreign metadata survives a round trip)."""
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(str(k) for k in d if k not in known)
    if unknown:
        raise CommandRefused(name, f"unknown key(s) {unknown} for a "
                                   f"{cls.__name__}; its keys are "
                                   f"{sorted(known)}")
    try:
        return cls.from_dict(dict(d))
    except (TypeError, ValueError, KeyError) as e:
        raise CommandRefused(name, f"not a valid {cls.__name__}: "
                                   f"{type(e).__name__}: {e}") from e


def _add(name, spec_list, obj, what):
    if any(x.name == obj.name for x in spec_list):
        raise CommandRefused(name, f"{what} {obj.name!r} already exists")
    spec_list.append(obj)


def _remove(name, spec_list, key, what):
    for i, x in enumerate(spec_list):
        if x.name == key:
            del spec_list[i]
            return
    raise CommandRefused(name, f"no {what} {key!r}; the deck has "
                               f"{[x.name for x in spec_list]}")


@command("drive.add_group", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclasses.dataclass
class AddGroup:
    """Add an RF drive group, given in its deck form."""
    group: dict = dataclasses.field(metadata={
        "label": "RF group",
        "doc": "The RF drive group as a deck writes it: {name, waveform, "
               "amplitude_v, frequency_hz, phase_deg, offset_v, duty, "
               "table_t_us, table_v, interp}; its name must be new. A key "
               "an RF group does not have is refused by name."})

    def run(self, session):
        from ion_gym.io.sim_spec import RFGroupSpec
        spec = _need_deck("drive.add_group", session)
        g = _from_deck_form("drive.add_group", RFGroupSpec, self.group)
        _add("drive.add_group", spec.geometry.rf_groups, g, "drive group")
        return dict(added=g.name)


@command("drive.remove_group", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclasses.dataclass
class RemoveGroup:
    """Remove an RF drive group no electrode belongs to."""
    name: str = dataclasses.field(metadata={
        "label": "RF group",
        "doc": "The RF drive group to remove; refused while an electrode "
               "belongs to it.", "choices_from": "drive_groups"})

    def run(self, session):
        spec = _need_deck("drive.remove_group", session)
        users = [e.name for e in spec.geometry.electrodes
                 if self.name in (e.rf_groups or [])]
        if users:
            raise CommandRefused("drive.remove_group",
                                 f"electrodes {users} still belong to "
                                 f"{self.name!r}; reassign them first")
        _remove("drive.remove_group", spec.geometry.rf_groups, self.name,
                "drive group")
        return dict(removed=self.name)


@command("drive.add_dc_group", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclasses.dataclass
class AddDCGroup:
    """Add a DC ladder, given in its deck form."""
    group: dict = dataclasses.field(metadata={
        "label": "DC ladder",
        "doc": "The DC ladder as a deck writes it: {name, v_in, v_out, "
               "interp ('linear' or 'weights'), mode ('set' or 'add'), "
               "uniform}; its name must be new. A key a DC ladder does not "
               "have is refused by name."})

    def run(self, session):
        from ion_gym.io.sim_spec import DCGroupSpec
        spec = _need_deck("drive.add_dc_group", session)
        g = _from_deck_form("drive.add_dc_group", DCGroupSpec, self.group)
        _add("drive.add_dc_group", spec.geometry.dc_groups, g, "DC ladder")
        spec.resolve_dc_groups()
        return dict(added=g.name)


@command("drive.remove_dc_group", invalidates=Stage.WEIGHTS,
         edits_deck=True)
@dataclasses.dataclass
class RemoveDCGroup:
    """Remove a DC ladder no electrode belongs to."""
    name: str = dataclasses.field(metadata={
        "label": "DC ladder",
        "doc": "The DC ladder to remove; refused while an electrode "
               "belongs to it.", "choices_from": "dc_groups"})

    def run(self, session):
        spec = _need_deck("drive.remove_dc_group", session)
        users = [e.name for e in spec.geometry.electrodes
                 if e.dc_group == self.name]
        if users:
            raise CommandRefused("drive.remove_dc_group",
                                 f"electrodes {users} still belong to "
                                 f"{self.name!r}; reassign them first")
        _remove("drive.remove_dc_group", spec.geometry.dc_groups, self.name,
                "DC ladder")
        return dict(removed=self.name)


def _window(C, window):
    """A station window as the deck stores it, {axis: [lo, hi]} in mm,
    or a refusal naming the entry that is not a pair of numbers. Which
    axes it may name, and lo < hi, are StationSpec.validate's rules."""
    out = {}
    for ax, w in (window or {}).items():
        if (not isinstance(w, (list, tuple)) or len(w) != 2
                or not all(isinstance(v, (int, float))
                           and not isinstance(v, bool) for v in w)):
            raise CommandRefused(C, f"window[{ax!r}] must be [lo, hi] in "
                                    f"mm, two numbers; got {w!r}")
        out[str(ax)] = [float(w[0]), float(w[1])]
    return out


def station_args(st) -> dict:
    """station.set's arguments for a StationSpec: what deck.values reads
    and edit_commands records, so the setter given them rebuilds it."""
    return dict(kind=st.kind, on_hit=st.on_hit, axis=st.axis,
                pos_mm=float(st.pos_mm),
                window={a: list(w) for a, w in (st.window or {}).items()})


@command("station.set", invalidates=Stage.FLY, edits_deck=True, texts={
    # Fly › Stations sets this command's arguments from a table: what its
    # rows are, and the note under it about an empty window range
    "section": "planes that record, detect or stop ions",
    "window": "An empty window range means the whole plane on that axis."})
@dataclasses.dataclass
class SetStation:
    """Add a station, or replace the one with the same name: a plane at
    axis = pos_mm, with an optional window over the other two axes. Every
    field is given (deck.values reads a station's current ones), and the
    station is checked by the deck's own rules (StationSpec.validate)
    before it is written. Returns the station as stored and whether it
    replaced one."""
    name: str = dataclasses.field(metadata={
        "label": "Name",
        "doc": "The station's name: a new name adds a station, an existing "
               "one (deck.choices 'stations') replaces it."})
    kind: str = dataclasses.field(metadata={
        "label": "Kind",
        "choices": STATION_KINDS,
        "choice_labels": {"detect": "detect",
                          "impact_plane": "impact plane",
                          "aperture_plate": "aperture plate"},
        "doc": "'detect': a measuring plane, its behavior set by on_hit. "
               "'impact_plane': a plane that stops ions; an ion crossing "
               "it inside the window ends there (fate 'station impact "
               "plane'); an empty window is the whole plane. "
               "'aperture_plate': a physical plate whose window is its "
               "opening; an ion crossing it outside the opening ends there "
               "(fate 'station aperture plate'); an empty window is a "
               "wall."})
    axis: str = dataclasses.field(metadata={
        "label": "Axis",
        "choices": STATION_AXES,
        "doc": "The axis the plane is normal to. On an r-z deck x is the "
               "axis and y the radius."})
    pos_mm: float = dataclasses.field(metadata={
        "label": "Position",
        "unit": "mm", "doc": "Position of the plane on its axis."})
    on_hit: str | None = dataclasses.field(default=None, metadata={
        "label": "On hit",
        "choices": STATION_ON_HIT,
        # read for a detect station only; a plate has no choice (kind's
        # help says which crossings each kind stops)
        "applies": {"when": {"kind": ["detect"]},
                    "note": "detect only; the kind sets what a plate "
                            "stops"},
        # the empty value is refused for a detect station, so its selector
        # asks for a choice while it is empty
        "empty": "choose…",
        "doc": "detect only, and required there: 'pass' logs the crossing "
               "and the ion continues; 'splat' ends an ion crossing inside "
               "the window (fate 'station detect'). Must be empty for an "
               "impact_plane or an aperture_plate."})
    window: dict | None = dataclasses.field(default=None, metadata={
        "label": "Window",
        # an aperture plate's window is its opening
        "label_when": {"kind": {"aperture_plate": "Opening"}},
        "unit": "mm",
        # an axis's empty range: no bound on that axis (each end's field
        # shows it while empty)
        "empty": "any",
        "doc": "The window: {axis: [lo, hi]} on one or both of the other "
               "two axes, lo < hi; for an aperture_plate, its opening. "
               "Empty: no window (a detect station or an impact_plane "
               "covers the whole plane; an aperture_plate is a wall)."})

    def run(self, session):
        from ion_gym.io.sim_spec import StationSpec
        C = "station.set"
        spec = _need_deck(C, session)
        st = StationSpec(name=self.name, kind=self.kind, on_hit=self.on_hit,
                         axis=self.axis, pos_mm=float(self.pos_mm),
                         window=_window(C, self.window))
        errs = st.validate()
        if errs:
            raise CommandRefused(C, "; ".join(errs))
        sts = list(spec.stations or [])
        replaced = False
        for i, x in enumerate(sts):
            if x.name == st.name:
                sts[i], replaced = st, True
                break
        else:
            sts.append(st)          # a new name: the station is added
        spec.stations = sts
        return dict(station=dict(name=st.name, **station_args(st)),
                    replaced=replaced)


@command("station.remove", invalidates=Stage.FLY, edits_deck=True)
@dataclasses.dataclass
class RemoveStation:
    """Remove a station by name."""
    name: str = dataclasses.field(metadata={
        "label": "Station",
        "doc": "The station to remove.", "choices_from": "stations"})

    def run(self, session):
        spec = _need_deck("station.remove", session)
        sts = list(spec.stations or [])
        _remove("station.remove", sts, self.name, "station")
        spec.stations = sts
        return dict(removed=self.name)


# The 3-D builders read a scene deck's mirror planes from scene.grid.mirror
# only; geometry.symmetry would be shown but never solved, so the symmetry
# is neither read nor set on such a deck.
_SCENE_SYMMETRY = ("this deck is built from a scene, whose mirror planes are "
                   "set by scene.grid.mirror; edit that in the deck JSON")

_PLANE_KINDS = {"choices": SYMMETRY_KINDS,
                "choice_labels": {"none": "None", "mirror": "Mirror",
                                  "translational": "Translational"}}
_PLANE_DOC = ("The symmetry declared along {a}: 'none'; 'mirror', a plane "
              "the field is mirrored across, so the stored grid is half the "
              "domain (the electrodes are checked against it before the "
              "solve); or 'translational', the field does not change along "
              "{a}. Changing it re-solves the field.")
_AT_DOC = ("Where the {a} mirror plane lies, as its {a} coordinate; empty: "
           "the domain's midline. Read only for a mirror on {a}; setting {a} "
           "to anything else drops it.")
_NOT_RZ_Y = ("not in r-z: y is the radius, and the r-z solver handles its "
             "axis at y = 0")
_NOT_RZ_Z = "not read in r-z: the deck is two-dimensional"


def _plane_at(a):
    return dataclasses.field(default=None, metadata={
        "label": f"Mirror plane at {a}", "unit": "mm",
        "empty": "the domain's midline", "doc": _AT_DOC.format(a=a),
        "applies": {"when": {a: ["mirror"]}, "note": "a mirror only"}})


@command("geometry.set_symmetry", invalidates=Stage.RASTER, edits_deck=True)
@dataclasses.dataclass
class SetSymmetry:
    """Set the declared symmetry: the coordinates and each axis's plane.
    Each axis is none, a mirror plane or translational. Only the parts
    given change; an axis set to anything but a mirror drops its plane
    position. The result is checked
    by the deck's own rules (SymmetrySpec.validate) before it is written.
    Refused on a deck built from a scene, whose mirror planes are
    scene.grid.mirror. Returns the symmetry as stored, the parts changed
    and the plane positions dropped."""
    coords: str | None = dataclasses.field(default=None, metadata={
        "label": "Coordinates", "choices": SYMMETRY_COORDS,
        "choice_labels": {"rz": "r-z", "xyz": "x, y, z"},
        "doc": "How the deck is solved: 'rz', axisymmetric in two "
               "dimensions (x the axis, y the radius), or 'xyz', Cartesian "
               "(two-dimensional when the depth is 0). Changing it re-solves "
               "the field."})
    x: str | None = dataclasses.field(default=None, metadata={
        "label": "x", **_PLANE_KINDS, "doc": _PLANE_DOC.format(a="x")})
    x_plane_mm: float | None = _plane_at("x")
    y: str | None = dataclasses.field(default=None, metadata={
        "label": "y", **_PLANE_KINDS,
        "applies": {"when": {"coords": ["xyz"]}, "note": _NOT_RZ_Y},
        "doc": _PLANE_DOC.format(a="y") + " Not declared on an r-z deck: "
                                          "there y is the radius."})
    y_plane_mm: float | None = _plane_at("y")
    z: str | None = dataclasses.field(default=None, metadata={
        "label": "z", **_PLANE_KINDS,
        "applies": {"when": {"coords": ["xyz"]}, "note": _NOT_RZ_Z},
        "doc": _PLANE_DOC.format(a="z") + " Not read on an r-z deck, which "
                                          "is two-dimensional."})
    z_plane_mm: float | None = _plane_at("z")

    def run(self, session):
        from ion_gym.io.sim_spec import SymmetrySpec
        C = "geometry.set_symmetry"
        spec = _need_deck(C, session)
        if getattr(spec, "scene", None):
            raise CommandRefused(C, _SCENE_SYMMETRY)
        given = [f.name for f in dataclasses.fields(self)
                 if getattr(self, f.name) is not None]
        if not given:
            raise CommandRefused(C, "names no part of the symmetry to change")
        old = spec.geometry.symmetry
        # a part given as it stands changes nothing (an axis the deck
        # leaves out reads 'none' and stays left out), so deck.values'
        # answer set back leaves the deck as it was
        now = symmetry_args(old)
        changed = [n for n in given if _differs(now[n], getattr(self, n))]
        planes, at = dict(old.planes), dict(old.plane_mm)
        dropped = []
        for a in SYMMETRY_AXES:
            kind = getattr(self, a)
            if kind is None or a not in changed:
                continue
            planes[a] = kind
            if kind != "mirror" and a in at:
                # the position belongs to the mirror it located
                dropped.append(f"{a}_plane_mm ({at.pop(a):g} mm)")
        for a in SYMMETRY_AXES:
            v = getattr(self, f"{a}_plane_mm")
            if v is None or f"{a}_plane_mm" not in changed:
                continue
            if planes.get(a, "none") != "mirror":
                raise CommandRefused(C, f"{a}_plane_mm (Mirror plane at {a}): "
                                        f"{a} is {planes.get(a, 'none')!r}, "
                                        f"not a mirror; a plane position is "
                                        f"read only for a mirror",
                                     arg=f"{a}_plane_mm")
            at[a] = float(v)
        new = SymmetrySpec(coords=self.coords or old.coords, planes=planes,
                           plane_mm=at)
        problems = new.problems()
        if problems:
            raise CommandRefused(C, "; ".join(t for _p, t in problems),
                                 arg=_symmetry_arg(problems, changed))
        spec.geometry.symmetry = new
        return dict(symmetry=new.to_dict(), changed=changed, dropped=dropped)


def _symmetry_arg(problems, changed):
    """The one geometry.set_symmetry argument a refusal concerns: the
    argument of the deck's one problem (SymmetrySpec.problems) when this
    call changed it; None (the call as a whole) for several problems, or
    one this call did not change (y left a mirror while coords turns r-z:
    the cause is the pair, not y alone)."""
    if len(problems) != 1:
        return None
    part = problems[0][0]
    arg = (f"{part[1]}_plane_mm" if isinstance(part, tuple)
           else part)
    return arg if arg in changed else None


def symmetry_args(sym) -> dict:
    """geometry.set_symmetry's arguments for a SymmetrySpec: what deck.values
    reads, so the setter given them changes nothing."""
    out = {"coords": sym.coords}
    for a in SYMMETRY_AXES:
        out[a] = sym.kind(a)
        v = sym.plane_mm.get(a)
        out[f"{a}_plane_mm"] = None if v is None else float(v)
    return out


def _symmetry_edit(a, b) -> dict:
    """The geometry.set_symmetry parts that turn symmetry `a` into `b`. A
    plane position that `b` drops while keeping its mirror has no part (an
    empty part means unchanged); deck.changes reports it as not
    reproduced."""
    old, new = symmetry_args(a), symmetry_args(b)
    return {k: v for k, v in new.items()
            if v is not None and _differs(old[k], v)}


# ------------------------------------------------------- group membership
# A group's whole membership in one call, so one edit is one undo step.
def _member_list(name, spec, electrodes):
    """The named electrodes, checked: each exists, none twice."""
    have = {e.name: e for e in spec.geometry.electrodes}
    unknown = [n for n in electrodes if n not in have]
    if unknown:
        raise CommandRefused(name, f"no electrode(s) {unknown}; the deck has "
                                   f"{list(have)}")
    dup = sorted({n for n in electrodes if electrodes.count(n) > 1})
    if dup:
        raise CommandRefused(name, f"electrode(s) {dup} named more than "
                                   f"once")
    return [have[n] for n in electrodes]


def rf_members(spec, group):
    """The electrodes in an RF drive group, in deck order."""
    return [e.name for e in spec.geometry.electrodes
            if group in (e.rf_groups or [])]


def dc_members(spec, group):
    """The electrodes in a DC ladder, in ladder order: by dc_index (an
    unnumbered member last), the deck's order breaking ties."""
    mem = [(i, e) for i, e in enumerate(spec.geometry.electrodes)
           if e.dc_group == group]
    mem.sort(key=lambda p: (p[1].dc_index is None, p[1].dc_index or 0, p[0]))
    return [e.name for _i, e in mem]


@command("drive.set_group_members", invalidates=Stage.WEIGHTS,
         edits_deck=True)
@dataclasses.dataclass
class SetGroupMembers:
    """Set an RF drive group's whole membership in one step: afterwards
    exactly these electrodes belong to it. Each electrode's other RF
    groups are untouched (an electrode may carry several drives). Returns
    the group, its members, and the electrodes added and removed."""
    name: str = dataclasses.field(metadata={
        "label": "RF group",
        "doc": "The RF drive group.", "choices_from": "drive_groups"})
    electrodes: list = dataclasses.field(metadata={
        "label": "Members",
        "doc": "Every electrode that belongs to the group afterwards; [] "
               "leaves it with none (a drive group may have no member).",
        "choices_from": "electrodes"})

    def run(self, session):
        C = "drive.set_group_members"
        spec = _need_deck(C, session)
        _target(C, spec, "geometry.rf_groups", "name", self.name)
        want = _member_list(C, spec, list(self.electrodes))
        before = rf_members(spec, self.name)
        keep = {e.name for e in want}
        for e in spec.geometry.electrodes:
            groups = list(e.rf_groups or [])
            if e.name in keep and self.name not in groups:
                e.rf_groups = groups + [self.name]
            elif e.name not in keep and self.name in groups:
                e.rf_groups = [g for g in groups if g != self.name]
        after = rf_members(spec, self.name)
        return dict(group=self.name, members=after,
                    added=[n for n in after if n not in before],
                    removed=[n for n in before if n not in after])


@command("drive.set_dc_members", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclasses.dataclass
class SetDCMembers:
    """Set a DC ladder's whole membership and order in one step:
    afterwards exactly these electrodes belong to it, numbered in the
    order given (dc_index consecutive from the ladder's current lowest
    number, 0 for a ladder with none), so v_in lands on the first and
    v_out on the last. The same members in the same order change nothing
    (their numbers are kept). Electrodes that leave lose their ladder
    and number. An electrode in another ladder is refused (it leaves that
    ladder first). Returns the ladder, its members in order, and the
    electrodes added and removed."""
    name: str = dataclasses.field(metadata={
        "label": "DC ladder",
        "doc": "The DC ladder.", "choices_from": "dc_groups"})
    electrodes: list = dataclasses.field(metadata={
        "label": "Members, in order",
        "doc": "Every electrode in the ladder afterwards, in ladder order "
               "(v_in on the first, v_out on the last). A ladder that is "
               "not uniform needs at least 2; a uniform one may have "
               "none.", "choices_from": "electrodes"})

    def run(self, session):
        C = "drive.set_dc_members"
        spec = _need_deck(C, session)
        grp = _target(C, spec, "geometry.dc_groups", "name", self.name)
        want = _member_list(C, spec, list(self.electrodes))
        elsewhere = [f"{e.name} (in {e.dc_group!r})" for e in want
                     if e.dc_group is not None and e.dc_group != self.name]
        if elsewhere:
            raise CommandRefused(C, f"electrode(s) {elsewhere} belong to "
                                    f"another DC ladder; take them out of "
                                    f"it first")
        if not grp.uniform and len(want) < 2:
            # the deck's own rule (SimSpec.validate): a ladder spreads
            # v_in..v_out over its members, which takes two
            raise CommandRefused(C, f"DC ladder {self.name!r} is not uniform: "
                                    f"it needs at least 2 members to spread "
                                    f"v_in..v_out, got {len(want)} (a "
                                    f"uniform group may have fewer)")
        before = dc_members(spec, self.name)
        order = [e.name for e in want]
        if order != before:
            nums = [e.dc_index for e in spec.geometry.electrodes
                    if e.dc_group == self.name and e.dc_index is not None]
            base = min(nums) if nums else 0
            keep = set(order)
            for e in spec.geometry.electrodes:
                if e.dc_group == self.name and e.name not in keep:
                    e.dc_group, e.dc_index = None, None
            for i, e in enumerate(want):
                e.dc_group, e.dc_index = self.name, base + i
        try:
            spec.resolve_dc_groups()
        except ValueError as e:
            # a weighted ladder with a member that has no dc_weight: the
            # deck's own refusal, by name
            raise CommandRefused(C, str(e)) from e
        after = dc_members(spec, self.name)
        return dict(group=self.name, members=after,
                    added=[n for n in after if n not in before],
                    removed=[n for n in before if n not in after])


# ---------------------------------------------------------- current values
# The setters whose current values deck.values reads, each from the place
# it writes. SECTIONS commands read their table entry; the others name
# their own reader here.
def _values_set_dc(spec, name):
    els = spec.geometry.electrodes
    e = next((x for x in els if x.name == name), None)
    if e is None:
        raise CommandRefused("deck.values", f"no electrode {name!r}; the "
                                            f"deck has {[x.name for x in els]}")
    return {"volts": float(e.dc)}


def _values_retune_tw(spec, prefix):
    # a parameter the phase groups do not share is None (unchanged when
    # passed back); drive.list_tw says why. The phase step is None: a
    # retune's step rewrites every phase as start + k x step, which for a
    # ladder written another way (phases past 360, rounding) moves phases
    # that were the same wave; drive.list_tw reports the step. The start
    # is the first group's phase, which passed back alone shifts every
    # phase by exactly 0
    from ion_gym.engine.commands.drive import _ladder
    t = _ladder("deck.values", spec, prefix)
    out = {k: t[k] for k in ("amplitude_v", "frequency_hz", "waveform",
                             "offset_v", "electrodes_up")}
    out["phase_step_deg"] = None
    out["start_phase_deg"] = t["start_phase_deg"]
    return out


def _values_station(spec, name):
    sts = list(spec.stations or [])
    st = next((x for x in sts if x.name == name), None)
    if st is None:
        raise CommandRefused("deck.values", f"no station {name!r}; the deck "
                                            f"has {[x.name for x in sts]}")
    return station_args(st)


def _values_symmetry(spec, _name):
    if getattr(spec, "scene", None):
        raise CommandRefused("deck.values", _SCENE_SYMMETRY)
    return symmetry_args(spec.geometry.symmetry)


def _values_members(path, members):
    def read(spec, name):
        _target("deck.values", spec, path, "name", name)
        return {"electrodes": members(spec, name)}
    return read


# command -> (reader(spec, name), keyed: needs a name)
_OTHER_SETTERS = {
    "drive.set_dc": (_values_set_dc, True),
    "source.set_seed": (lambda spec, _n: {"seed": spec.source.seed}, False),
    "drive.set_group_members": (
        _values_members("geometry.rf_groups", rf_members), True),
    "drive.set_dc_members": (
        _values_members("geometry.dc_groups", dc_members), True),
    "drive.retune_tw": (_values_retune_tw, True),
    "station.set": (_values_station, True),
    "geometry.set_symmetry": (_values_symmetry, False),
}
SETTERS = tuple(SECTIONS) + tuple(_OTHER_SETTERS)


@command("deck.values", query=True)
@dataclasses.dataclass
class Values:
    """The loaded deck's current value of every argument a setter command
    takes, read from the place that command writes, in the argument's own
    unit: what a form for that command starts from. Running the setter
    with these values changes nothing. clear_* flags are not values and
    are left out. Returns {command, name, values: {argument: value}};
    source.set adds derived, read only: each mass's m/z, with its
    label, and total_ions, the number of ions a flight births (n_ions per
    mass times the masses, SourceSpec.total_ions: the solver's own
    count) with its note, the count and the numbers the ions take in
    words."""
    command: str = dataclasses.field(metadata={
        "label": "Setter",
        "doc": "The setter whose values to read.", "choices": SETTERS})
    name: str | None = dataclasses.field(default=None, metadata={
        "label": "Object name",
        "doc": "For a setter of one named object, the object: the "
               "electrode (drive.set_dc, electrode.assign), the RF drive "
               "group (drive.set_group, drive.set_group_members), the DC "
               "ladder (drive.set_dc_group, drive.set_dc_members), the "
               "traveling wave's prefix (drive.retune_tw) or the station "
               "(station.set). Empty for the others."})

    def run(self, session):
        C = "deck.values"
        spec = _need_deck(C, session)
        if self.command in SECTIONS:
            path, key, _inv, _doc, fields = SECTIONS[self.command]
            keyed = key is not None
        else:
            reader, keyed = _OTHER_SETTERS[self.command]
        if keyed and self.name is None:
            raise CommandRefused(C, f"{self.command} sets one named object; "
                                    f"give its name")
        if not keyed and self.name is not None:
            raise CommandRefused(C, f"{self.command} sets no named object; "
                                    f"leave name empty, got {self.name!r}")
        if self.command in SECTIONS:
            obj = _target(C, spec, path, key, self.name)
            values = {f: (list(getattr(obj, f))
                          if isinstance(getattr(obj, f), (list, tuple))
                          else getattr(obj, f)) for f, _t, _u in fields}
        else:
            values = reader(spec, self.name)
        out = dict(command=self.command, name=self.name, values=values)
        derive = _DERIVED.get(self.command)
        if derive is not None:
            out["derived"] = derive(spec)
        return out


def _source_derived(spec):
    """What a source form shows beside its values, derived by the core:
    each listed mass's m/z (ion_envelope.mz_value; None, with the reason,
    for a charge it refuses), and the total number of ions a flight births
    (SourceSpec.total_ions, the rule generate_births uses): its value, the
    product as text, the field it is shown after and the fields it is
    derived from (a form changing one of them shows it after Apply)."""
    from ion_gym.physics.ion_envelope import mz_value
    s = spec.source
    mz, why = [], None
    for m in s.mz_list:
        try:
            mz.append(mz_value(m, s.charge))
        except (TypeError, ValueError) as e:
            mz.append(None)
            why = str(e)
    total, blocks = s.total_ions()
    return {"mz": {"label": "m/z", "values": mz, "why": why},
            "total_ions": {
                "label": "Total ions", "value": total,
                "text": (f"{s.n_ions} × {blocks} "
                         f"{'mass' if blocks == 1 else 'masses'}"),
                "after": "n_ions", "from": ["n_ions", "mz_list"],
                # what a field naming ions by number shows beside it
                # (fly.run's Ions to fly, note_from)
                "note": _births_note(total)}}


def _births_note(total):
    """The deck's ion count with the numbers its ions take, in words."""
    if total == 1:
        return "This deck births 1 ion, numbered 0."
    return f"This deck births {total:,} ions, numbered 0 to {total - 1:,}."


# setter -> what deck.values derives beside the values (read only)
_DERIVED = {"source.set": _source_derived}


# ------------------------------------------------------------ diffing
def _differs(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return not (a == b or (math.isnan(a) and math.isnan(b)))
    return a != b


def _by_name(items):
    return {x.name: x for x in (items or [])}


def edit_commands(live, edited) -> list:
    """[(command, args)] that turn `live` into `edited`, one call per
    changed object, naming only the changed fields. Covers every section
    above, the seed, each electrode's own DC (drive.set_dc for an
    electrode whose DC is authored), drive groups and DC ladders added or
    removed, stations set or removed, and the symmetry. Order: additions
    first (so assignments can name them), then field edits, then removals
    (once nothing names them). What is not covered (electrodes and shapes
    themselves, list order) is left to the caller, which can check the
    result reproduces `edited`."""
    out = []
    lg, eg = live.geometry, edited.geometry
    # additions
    for kind, a_list, b_list in (("drive.add_group", lg.rf_groups,
                                  eg.rf_groups),
                                 ("drive.add_dc_group", lg.dc_groups,
                                  eg.dc_groups)):
        have = _by_name(a_list)
        for g in b_list or []:
            if g.name not in have:
                out.append((kind, {"group": g.to_dict()}))
    sym = _symmetry_edit(lg.symmetry, eg.symmetry)
    if sym:
        out.append(("geometry.set_symmetry", sym))
    out += _field_edits(live, edited)
    # stations, then removals
    ls, es = _by_name(live.stations), _by_name(edited.stations)
    for nm, st in es.items():
        if nm not in ls or _differs(ls[nm].to_dict(), st.to_dict()):
            out.append(("station.set", dict(name=nm, **station_args(st))))
    out += [("station.remove", {"name": nm}) for nm in ls if nm not in es]
    for kind, a_list, b_list in (("drive.remove_group", lg.rf_groups,
                                  eg.rf_groups),
                                 ("drive.remove_dc_group", lg.dc_groups,
                                  eg.dc_groups)):
        keep = _by_name(b_list)
        out += [(kind, {"name": g.name}) for g in a_list or []
                if g.name not in keep]
    return out


def _field_edits(live, edited) -> list:
    """The field edits of edit_commands: every section, the seed and each
    authored electrode DC."""
    out = []
    for name, (path, key, _inv, _doc, fields) in SECTIONS.items():
        a_obj, b_obj = _resolve(live, path), _resolve(edited, path)
        pairs = ([(a_obj, b_obj)] if key is None else
                 [(x, next((y for y in b_obj
                            if getattr(y, key) == getattr(x, key)), None))
                  for x in a_obj])
        for a, b in pairs:
            if b is None:
                continue                 # removed objects: not this diff
            args = {}
            for f, _t, _u in fields:
                va, vb = getattr(a, f), getattr(b, f)
                if not _differs(va, vb):
                    continue
                if vb is None:
                    if f in _CLEARABLE.get(name, ()):
                        args[f"clear_{f}"] = True
                    continue             # an unset field is not authored
                args[f] = list(vb) if isinstance(vb, list) else vb
            if args:
                if key:
                    args[key] = getattr(a, key)
                out.append((name, args))
    if (not live.source.is_set and edited.source.is_set
            and not any(c == "source.set" for c, _a in out)):
        # the source set as it stood (a source form's Apply as shown): one
        # source.set with every value, which sets it and changes none
        _p, _k, _i, _d, fields = SECTIONS["source.set"]
        out.append(("source.set", {
            f: (list(v) if isinstance(v, list) else v) for f, _t, _u in fields
            if (v := getattr(edited.source, f)) is not None}))
    if _differs(live.source.seed, edited.source.seed):
        out.append(("source.set_seed", {"seed": edited.source.seed}))
    for ea in live.geometry.electrodes:
        eb = next((e for e in edited.geometry.electrodes
                   if e.name == ea.name), None)
        if eb is None or not _differs(float(ea.dc), float(eb.dc)):
            continue
        if eb.dc_group is not None:
            grp = next((g for g in edited.geometry.dc_groups
                        if g.name == eb.dc_group), None)
            if grp is None or getattr(grp, "mode", "set") == "set":
                continue                 # derived from the ladder
        out.append(("drive.set_dc", {"electrode": ea.name,
                                     "volts": float(eb.dc)}))
    return out
