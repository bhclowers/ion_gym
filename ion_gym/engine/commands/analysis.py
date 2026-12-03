"""analysis.*: statistics and figures of a stored run.

These are queries: a front end runs them with Session.call (not
recorded), since they change nothing a script needs to rebuild. Each
returns plain data; a figure is a Plotly figure as a dict, which any
front end can draw. Every figure carries the ion_gym template (light)
explicitly (_figure_dict), so one command gives one figure in every
process; a front end recolors the frame (backgrounds, text, axes, grid)
for its light or dark theme, and the data colors stay the engine's,
chosen through `scheme` where a command takes one: in the dark theme a
front end shows each of the theme's light data colors (a palette's
series, the text color of reference curves and outlines) as the same
token's dark value (theme.palettes, the modes' text), nothing else.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from ion_gym.engine.pipeline import FRESH, Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.engine.runs import get_run

# The enumerated arguments' values. Literal here, so registering the
# commands imports no plotting code; tests/test_engine_schema.py checks
# each against the core constant it mirrors.
MODES = ("traj", "end", "hist", "hist_traj")        # viz_core.ANALYSIS_MODES
GROUPS = ("ion", "all together", "fate", "mass")   # viz_core.ANALYSIS_GROUPS
SCHEMES = ("ion_gym", "okabe_ito", "deep", "Plotly", "D3", "G10", "T10",
           "Dark24", "Set1", "Set2", "Bold", "Safe", "Vivid")  # theme.SCHEMES
LINE_MODES = ("lines", "markers", "lines+markers")
LABEL_MODES = ("mass", "m/z")                         # ion_envelope.ION_LABEL_MODES
DEFAULT_LABEL_MODE = "mass"                           # ion_envelope.DEFAULT_ION_LABEL
# each mode's name as a front end shows it (ion_envelope.ion_mode_noun)
LABEL_MODE_LABELS = {"mass": "mass (Da)", "m/z": "m/z"}
PLANES = ("yz", "xy", "xz")
HIST_AXES = ("t", "y", "z", "x")
# the hot-spot map's planes: the viewport's 2-D views (view_scene.AXIS_TABLE
# ids), named in its words; a deck offers those its table draws
# (_hotspot_planes). tests/test_engine_schema.py checks them against the
# table.
HOTSPOT_PLANES = ("zr", "zx", "zy", "xy")
HOTSPOT_PLANE_LABELS = {"zr": "z–r section", "zx": "z–x", "zy": "z–y",
                        "xy": "x–y"}
# a view table's deck kind (view_scene.deck_kind) in words
_KIND_WORDS = {"rz": "r-z", "planar": "planar", "volume": "3-D"}

# help text shared by several commands' arguments
_RUN_DOC = {"label": "Run", "doc": "The stored run; empty: the active run.",
            "choices_from": "runs"}
_MASSES_DOC = ("Mass keys of the ions to {what} (as deck.choices lists them, "
               "each with its ion count); empty: {empty}.")
_LABEL_DOC = ("Name each species by its mass in Da ('mass') or by m/z = "
              "mass / |charge| ('m/z'). Display only; empty: mass.")
# the impact figure's single-species colors: these slots of the scheme
# (the points the first series color, the histogram the third)
IMPACT_SCATTER_SLOT = 0
IMPACT_HIST_SLOT = 2


def _scheme_field(doc):
    """The `scheme` argument of an analysis: one of SCHEMES (the web
    client sends its plot-colors preference), default ion_gym."""
    return field(default="ion_gym", metadata={
        "label": "Color scheme", "choices": SCHEMES, "doc": doc})


def _label_mode_field():
    """The `label_mode` argument of every command that names a species:
    one of LABEL_MODES, each with its name (ion_mode_noun), default the
    engine's (DEFAULT_ION_LABEL); the web client sends its "Name species
    by" preference when it differs from the default."""
    return field(default=DEFAULT_LABEL_MODE, metadata={
        "label": "Name species by", "choices": LABEL_MODES,
        "choice_labels": LABEL_MODE_LABELS, "doc": _LABEL_DOC})


_RZ_ONLY = {"when": {"coords": ["rz"]}, "note": "r-z decks only"}


def _radial_field():
    """The radial argument every command that places a path or a record on
    an r-z deck's z–r section takes (view_scene.RZ_RADIAL, the Paths
    menu's Radial row): one choice, so the views, the paths, their hover,
    the density, the hot-spot map and a capture agree."""
    from ion_gym.viz import view_scene as VS
    return field(default=VS.DEFAULT_RADIAL, metadata={
        "label": VS.RADIAL_LABEL, "choices": tuple(VS.RZ_RADIAL),
        "choice_labels": {k: c.label for k, c in VS.RZ_RADIAL.items()},
        "applies": _RZ_ONLY,
        "doc": "r-z decks: where the axial section draws the paths across "
               "the axis, and its title (z–x section under 'signed', z–r "
               "section under 'r'). " + " ".join(
                   f"'{k}': {c.help}" for k, c in VS.RZ_RADIAL.items())})


def _radial(name, kind, radial):
    """The radial choice in force (view_scene.check_radial), refused in
    the engine's words."""
    from ion_gym.viz import view_scene as VS
    try:
        return VS.check_radial(kind, radial)
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e


def _scheme_colors(name, scheme):
    """The scheme's light series colors (a front end shows each as its
    dark value in the dark theme); an unknown scheme refuses by name."""
    from ion_gym.viz import theme
    try:
        return theme.scheme_colors(scheme)
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e


def _flown_charge(session, run):
    """(charge, note): the charge the run's ions flew, from the deck its
    provenance captured at the flight, never the live deck (which may have
    been edited since, or belong to another run). A run without a captured
    deck (loaded from a file saved before provenance was written) is
    labeled with the live deck's charge, and the note says so; note is
    None otherwise."""
    flown = (run.provenance or {}).get("spec")
    if flown is not None:
        return int(flown["source"]["charge"]), None
    live = int(session.spec.source.charge)
    return live, (f"run {run.name!r} does not record the deck it flew, so "
                  f"its ions are labeled with the loaded deck's charge "
                  f"({live:+d}); the charge they flew is not known")


def _flown_deck(session, run, name, reads):
    """(deck, note): the deck the run flew, as its provenance captured it
    at the flight (run_provenance "spec"), for what an analysis of a stored
    run reads of a deck (`reads`, in words: the gas, the drives, the
    declared masses, the recorded channels); never the live deck, which may
    have been edited since, or belong to another run. A run without a
    captured deck (loaded from a file saved before provenance was written)
    is read against the loaded deck, and the note says so; note is None
    otherwise. A captured deck that cannot be read refuses by name."""
    import copy

    from ion_gym.io.run_provenance import with_location
    from ion_gym.io.sim_spec import SimSpec
    prov = run.provenance or {}
    if prov.get("spec") is None:
        if session.spec is None:
            raise CommandRefused(name, f"run {run.name!r} does not record "
                                       f"the deck it flew and no deck is "
                                       f"loaded, so {reads} cannot be read")
        return session.spec, (f"run {run.name!r} does not record the deck "
                              f"it flew, so {reads} were read from the "
                              f"loaded deck ({session.spec.name!r}); what "
                              f"the run flew is not known")
    try:
        deck = SimSpec.from_dict(copy.deepcopy(prov["spec"]))
    except (ValueError, KeyError, TypeError) as e:
        raise CommandRefused(name, f"the deck run {run.name!r} flew cannot "
                                   f"be read from its provenance "
                                   f"({type(e).__name__}: {e})") from e
    return with_location(deck, prov.get("spec_loaded_from")), None


def _species(masses, charge, mode):
    """The species a selection names, for a result and a title: each mass
    key as an ion label, or "all species" for an empty selection."""
    from ion_gym.physics.ion_envelope import ion_label
    if not masses:
        return "all species"
    return "; ".join(ion_label(float(m), charge, mode)
                     for m in sorted(masses, key=float))


def _figure_dict(fig):
    """A figure as the commands return it: the ion_gym template pinned on
    it (theme.pin_template, never the process's Plotly default), as a
    dict."""
    from ion_gym.viz.theme import pin_template
    return pin_template(fig).to_dict()


# What a result's note is about, each with its label (a front end's tag for
# the note) and its tone (ok, info, warn, err or plain, as the engine's
# other chips and notes carry): the deck a stored run flew, when the loaded
# deck was read in its place, what was drawn, or a part of the drawing left
# out (the hot-spot map's metal when the run flew another geometry).
NOTE_ABOUT = {
    "provenance": dict(label="Not the flown deck", tone="warn"),
    "drawn": dict(label="Drawn", tone="info"),
    "not_drawn": dict(label="Not drawn", tone="warn"),
}


def result_note(text, about):
    """One note of a result's `notes` list: {text, tone, about, label}."""
    if about not in NOTE_ABOUT:
        raise ValueError(f"a result note is about one of {list(NOTE_ABOUT)}, "
                         f"got {about!r}")
    a = NOTE_ABOUT[about]
    return dict(text=text, tone=a["tone"], about=about, label=a["label"])


def result_notes(provenance=(), drawn=(), not_drawn=()):
    """A result's `notes` list (every front end shows each note with the
    result): the provenance notes first, then what was drawn, then what was
    left out, each text given once; empty texts (None) are left out."""
    seen, out = set(), []
    for about, texts in (("provenance", provenance), ("drawn", drawn),
                         ("not_drawn", not_drawn)):
        for t in texts:
            if t and t not in seen:
                seen.add(t)
                out.append(result_note(t, about))
    return out


def result_table(table_id, title, caption, columns, data):
    """One table of a result's `tables` list: the values behind a chart,
    one column per entry of `columns` ((key, label, unit) with unit None
    for a column without one), each column's values in `data[key]` (an
    array or a list; None where a value does not exist), every column the
    same length. A front end shows the table and writes it as CSV with the
    labels and units as given."""
    lengths = {k: len(data[k]) for k, _label, _unit in columns}
    if len(set(lengths.values())) > 1:
        raise ValueError(f"table {table_id!r}: its columns differ in length "
                         f"{lengths}")
    return dict(id=table_id, title=title, caption=caption,
                columns=[dict(key=k, label=label, unit=unit)
                         for k, label, unit in columns],
                n_rows=next(iter(lengths.values()), 0),
                data={k: data[k] for k, _label, _unit in columns})


def _yes_no(flags):
    """A column of flags in words."""
    return ["yes" if f else "no" for f in flags]


@command("analysis.stats", query=True)
@dataclass
class Stats:
    """Ensemble statistics of the last flight (physics.stats.ensemble_stats):
    the pooled statistics and one set per mass (empty when the deck
    declares one mass or none). transmitted_fate names the fate that
    counts as transmitted; empty: the deck's rule. Returns with them the
    unit of each quantity (units), how a front end shows the quantities
    that have a display form (display, engine.display: transmission, a
    fraction, as a percent; the time-of-flight σ and FWHM in ns; the
    values stay in their units) and the name of each fate code
    (fate_names). Each per_mz row names its species (label: ion_label with
    the deck's charge, in label_mode) and, when it gives no FWHM or R (one
    arrival, or every arrival at one instant), why (tof_note);
    species_heading names the column (ion_mode_noun), as stats_markdown writes them; mass_columns names the
    by-mass table's columns (its FWHM is 2.355 σ). Also the declared stations' table
    (stations: viz_core.station_stats rows; with two or more masses each
    station's all-ions row, its time, width and R left out with the
    reason, then a row per mass with its species label), or why there is
    none (station_note); the table's columns, their help and footnote; the
    delivered spread (physics.stats.delivered_spread_parts: the line, the
    cells per axis, the pitch and the advisory or None); and the words of
    the choice between the two tables (statistics_for)."""
    transmitted_fate: int | None = field(default=None, metadata={
        "label": "Transmitted fate",
        "doc": "The fate code counted as transmitted; empty: the deck's "
               "rule."})
    label_mode: str | None = _label_mode_field()

    def run(self, session):
        from ion_gym.engine.display import RESULT_DISPLAY
        from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                                  FATE_NAME, fate_name,
                                                  ion_label, ion_mode_noun)
        from ion_gym.physics.stats import (MASS_COLUMNS, STAT_UNITS,
                                           ensemble_stats)
        if (self.transmitted_fate is not None
                and self.transmitted_fate not in FATE_NAME):
            # the core's own table of fate codes (ion_envelope.FATE_NAME)
            raise CommandRefused(
                "analysis.stats",
                f"argument 'transmitted_fate' (Transmitted fate) must be a "
                f"fate code, got {self.transmitted_fate}; the codes are "
                + ", ".join(f"{k} ({v})" for k, v in sorted(FATE_NAME.items()))
                + "; empty: the deck's rule")
        if getattr(session, "results", None) is None:
            raise CommandRefused("analysis.stats", "nothing has been flown; "
                                                   "run fly.run first")
        fly = session.pipeline.state[Stage.FLY]
        if fly.status != FRESH:
            raise CommandRefused(
                "analysis.stats", f"the flight is {fly.status} "
                                  f"({fly.reason}); run fly.run first")
        everything, by_mass = ensemble_stats(session.spec, session.results,
                                             self.transmitted_fate)
        session.pipeline.mark_done([Stage.ANALYZE], session.spec)
        codes = set(everything.fate_counts) | {everything.transmitted_fate}
        mode = self.label_mode or DEFAULT_ION_LABEL
        charge = int(session.spec.source.charge)

        def named(s):
            d = dataclasses.asdict(s)
            for row in d["per_mz"]:
                row["label"] = ("no recorded mass" if row["mz"] is None
                                else ion_label(row["mz"], charge, mode))
            return d

        out = dict(all=named(everything),
                   by_mass={m: named(s) for m, s in by_mass.items()},
                   species_heading=ion_mode_noun(mode),
                   mass_columns=[list(c) for c in MASS_COLUMNS],
                   units=dict(STAT_UNITS),
                   display={k: v for k, v in RESULT_DISPLAY.items()
                            if k in STAT_UNITS},
                   fate_names={c: fate_name(c) for c in sorted(
                       (c for c in codes if c is not None))})
        if not by_mass:
            out["by_mass_note"] = ("empty: the deck declares one mass or "
                                   "none (with one mass, `all` is that "
                                   "mass's statistics)")
        out.update(_station_table(session, self.label_mode))
        return out


STATION_NOTE_NONE = "the deck declares no station; add one in Fly › Stations"
STATION_NOTE_NO_PATHS = ("the run kept no trajectories (fly.run keep_traj "
                         "off); station crossings are found on the paths")
STATISTICS_FOR = {"label": "Statistics for", "planes": "Planes",
                  "stations": "Stations"}


def _station_table(session, label_mode=None):
    """analysis.stats' station part, for the last flight (session.results,
    flown on session.build): the station rows of viz_core.station_stats
    on the flight's trajectories and recorded columns, each ion's mass by
    physics.stats.result_masses, a per-mass row named by its species
    (ion_label in label_mode, empty: the default); or no rows and the
    reason (the deck declares no station, or the flight kept no
    trajectories). With them the columns, the delivered spread and the
    words of the choice between the two tables."""
    from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL, ion_label
    from ion_gym.physics.stats import (
        STATION_COLUMN_HELP, STATION_COLUMNS, STATION_FOOTNOTE,
        delivered_spread_cells, delivered_spread_parts, result_masses)
    from ion_gym.viz.viz_core import station_stats
    spec = session.spec
    spread, h = delivered_spread_cells(spec)
    line, advisory = delivered_spread_parts(spread, h)
    out = dict(stations=[], station_note=None,
               station_columns=[list(c) for c in STATION_COLUMNS],
               station_column_help=dict(STATION_COLUMN_HELP),
               station_footnote=STATION_FOOTNOTE,
               delivered_spread=dict(text=line, cells=spread, mm_per_gu=h,
                                     advisory=advisory),
               statistics_for=dict(STATISTICS_FOR))
    if not spec.stations:
        out["station_note"] = STATION_NOTE_NONE
        return out
    kept = [r for r in session.results
            if r.traj is not None and len(r.traj)]
    if not kept:
        out["station_note"] = STATION_NOTE_NO_PATHS
        return out
    masses = result_masses(spec, kept)
    rows = station_stats(spec, [r.traj for r in kept],
                         list(session.build.cols),
                         mz=(None if all(m is None for m in masses)
                             else masses))
    charge = int(spec.source.charge)
    for row in rows:
        if "mz" in row:
            row["species"] = ion_label(row["mz"], charge,
                                       label_mode or DEFAULT_ION_LABEL)
    out["stations"] = rows
    return out


def _hotspot_planes(kind, radial):
    """The planes a hot-spot map of a deck kind takes: the 2-D views of
    the viewport's table the kind draws, as view_scene.view_rows names
    them under the radial choice `radial` (on r-z the section's vertical
    axis and title are the choice's: signed x, 'z–x section', or r, 'z–r
    section'), in the table's order. An r-z deck takes its section only:
    its end-on view draws the section's rings projected along the axis,
    not a section of cells to outline."""
    from ion_gym.viz import view_scene as VS
    return [row for row in VS.view_rows(kind, radial)
            if row.h is not None and row.never is None
            and not (kind == "rz" and row.kind == "end-on")]


def _axis_samples(rec, channel):
    """One screen axis's samples of a trajectory record: the recorded
    channel as recorded (signed), or, for the channel 'r' of
    view_scene.AxisRow, the radius r = sqrt(y^2 + z^2) as view.paths
    derives it. Each record is taken once, where it is: nothing is
    mirrored or copied."""
    import numpy as np
    if channel == "r":
        return np.hypot(rec["y"], rec["z"])
    return rec[channel]


def _projected_along(kind, row):
    """What the map's maximum runs over: the axis the plane leaves out, in
    the viewport's names (on r-z: the azimuth under 'r'; under 'signed'
    the section plane's normal, each record projected onto the plane)."""
    from ion_gym.viz import view_scene as VS
    if kind == "rz" and row.v.channel == "r":
        return "the azimuth (the map is at r = sqrt(y² + z²))"
    left = ({"x", "y", "z"} - {row.h.deck_axis, row.v.deck_axis}).pop()
    name = VS.axis_table(kind)["names3d"][left]
    if kind == "rz":
        return (f"{name} (each record at its signed {row.v.name}, projected "
                f"onto the section plane)")
    return name


def _hotspot_metal(session, run, plane, label, radial):
    """The metal state of a hot-spot map: the view it lies on (view.scene's
    id, drawn by the View's own section of it, under the View's Metal ›
    Draw and at the View's cut, which a front end asks view.scene for), the
    radial choice to ask it with, whether metal is drawn, the reason it is
    not (the run flew in another geometry than the deck as it stands, or
    the deck's field key cannot be computed), and the note's words."""
    from ion_gym.engine.commands.view import flown_geometry
    from ion_gym.physics.sim_build import solved_field_key
    out = dict(view=plane, radial=radial, drawn=False, reason=None)
    try:
        deck_key = solved_field_key(session.spec)
    except (ValueError, OSError) as e:
        out["reason"] = (f"the deck's field key cannot be computed "
                         f"({type(e).__name__}: {e})")
    else:
        _flown, run_key, why = flown_geometry(run)
        if why is None and run_key != deck_key:
            why = (f"run {run.name!r} flew in another geometry (its "
                   f"solved-field key {run_key} differs from the deck's "
                   f"{deck_key})")
        out["reason"] = why
    out["drawn"] = out["reason"] is None
    out["text"] = (f"Metal: the View's own section of the {label} view, as its "
                   f"Metal › Draw draws it, at its cut (named over the map)."
                   if out["drawn"] else f"No metal drawn: {out['reason']}.")
    return out


def _hotspot_capture_metal(session, plane, radial, draw, cut_mm):
    """(viz_core.HotspotMetal or None, words): the metal a hot-spot capture
    draws, as the map's tile draws it: the View's section of the map's view
    (view_scene.section_cells at the cuts cut_mm, as view.scene takes them;
    the solved labels after a solve, else the route's preview raster) under
    `draw`: the declared shapes filled (viz.declared) or the solver's cells,
    with every electrode's outline. None, and the words say why, when the
    view is not drawn on the deck."""
    import numpy as np

    from ion_gym.engine.commands.view import _label_grid
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.declared import declared_sections
    from ion_gym.viz.viz_core import HotspotMetal
    name = "analysis.hotspots"
    spec = session.spec
    try:
        grid, _grid_note = _label_grid(session, spec, solved_field_key(spec),
                                       None)
        cuts = VS.resolve_cuts(spec, grid, cut_mm)
        views = {v["id"]: v for v in VS.view_list(spec, grid, cuts,
                                                  radial=radial)}
    except (ValueError, OSError) as e:
        raise CommandRefused(name, f"the capture's metal cannot be drawn: "
                                   f"{type(e).__name__}: {e}") from e
    view = views.get(plane)
    if view is None or not view["enabled"]:
        why = ("the deck has no such view" if view is None
               else view["reason"])
        return None, f"no metal drawn: {why}"
    sec = VS.section_cells(spec, grid, view)
    cut = view.get("cut")
    # the View's own slice, where it was put: one that crosses no metal
    # says so, naming the place (a slice is never moved to find metal)
    at = "" if cut is None else f" at {cut['text']}" + (
        "" if cut.get("crosses_metal", True) else
        f" ({VS.CUT_PLACES.get(cut['why'], cut['why'])}): {VS.CUT_NO_METAL}")

    def loops_of(runs, offs):
        pts = np.asarray(runs, float)
        offs = np.asarray(offs)
        return tuple(pts[offs[i]:offs[i + 1]] for i in range(len(offs) - 1))
    if draw == "as_designed":
        d = declared_sections(spec, grid, [view], {plane: sec},
                              radial)["views"].get(plane)
        if d is None or "runs" not in d:
            return None, "no metal drawn: the view has no declared shapes"
        return (HotspotMetal(loops=loops_of(d["runs"], d["run_offsets"]),
                             positions=np.asarray(d["positions"], float),
                             index=np.asarray(d["index"], int)),
                f"metal: As designed (the declared shapes){at}")
    if draw == "as_solved":
        return (HotspotMetal(loops=loops_of(sec["runs"], sec["run_offsets"]),
                             mask=np.asarray(sec["labels"]) > 0,
                             extent=tuple(sec["extent_mm"])),
                f"metal: As solved ({grid.stamp}){at}")
    raise CommandRefused(name, f"capture draw {draw!r}: one of "
                               f"['as_designed', 'as_solved']")


@command("analysis.hotspots", query=True)
@dataclass
class Hotspots:
    """Hot-spot map of a stored run (the active run when name is empty):
    each spatial cell is the MAXIMUM recorded kinetic energy it hosted (a
    lone hot sample cannot hide under cold ones); a cell at or above the
    floor (threshold_ev; empty: the default of the deck the run flew,
    traj_stats.default_hot_threshold, which refuses a vacuum deck) is hot.
    Takes the first n_ions ions of the species `masses` keeps (empty:
    every ion); needs a recorded ke_ev channel. The map lies on one of the
    deck's 2-D views (plane: the viewport's axial section on an r-z deck;
    x–y, z–x or z–y on a planar or 3-D deck), each cell the maximum over
    the axis the plane leaves out (a projection, not a slice). On an r-z
    deck each record lies where the views draw it under `radial`: at its
    own signed x across the section plane (the recorded y) under
    'signed'; at r = sqrt(y² + z²) on the half plane r >= 0 under 'r'. No
    record is mirrored or copied. The cells are binned at about cell_mm
    over the samples' extent (viz_core.hotspot_cells); a binning over
    viz_core.HOTSPOT_MAX_CELLS cells is refused with the count and the
    smallest cell that fits.
    Returns the map (map: the cells' edges h_edges and v_edges, every
    cell's maximum as values (v rows by h columns, row 0 the lowest, NaN
    where no point was recorded), the floor, the hottest value, the hot
    cells' box hot_extent (None when no cell reached the floor, no_hot then
    saying so), the frame the map opens on (open_frame: the hot cells' box
    padded by half its size, else the map's extent), the cell asked and
    drawn, the scale (theme scales.hotspot:
    its stops per theme mode, title, label and unit), the legend's words,
    the hover's words, the metal (the view the map lies on and the radial
    choice to ask view.scene with, or the reason none is drawn) and the
    mapped ions' paths on the plane (path_decimation's rule, stated)), the
    summary line, the hot-cell count, the threshold's basis, the species
    mapped (species, masses), the number of ions mapped (n_ions), the plane
    with its label, its axes (name, unit, channel) and the deck's planes,
    why the plane was chosen (plane_choice), what the map's maximum runs
    over (projected_along), the radial choice in force (radial; None off
    r-z), and a note saying what was and was not drawn; deck_note when the
    run does not record the deck it flew and the loaded deck was read in
    its place; every note again as one list (notes, result_notes: the
    provenance notes first, a metal left out last); and the map's table
    (tables, result_table: one row per cell holding a sample, its center,
    maximum kinetic energy and whether it is hot); picture_args, the
    arguments that ask for the map as a picture at its opening frame in the
    light theme. With capture, instead:
    the map as a PNG drawn by the static renderer
    (viz_core.hotspot_map_png), as bytes with the file name."""
    plane: str | None = field(default=None, metadata={
        "label": "Plane", "choices": HOTSPOT_PLANES,
        "choice_labels": HOTSPOT_PLANE_LABELS,
        "empty": "the deck's first view",
        "doc": "The view the map lies on, as the viewport names it: 'zr' "
               "(the z–r section) on an r-z deck; 'xy', 'zx' or 'zy' on a "
               "planar or 3-D deck, z horizontal. Each cell is the maximum "
               "along the axis the plane leaves out. Empty: the deck's "
               "first view (the viewport's primary: z–r on r-z, x–y on a "
               "planar deck, z–x on a 3-D deck)."})
    n_ions: int = field(default=40, metadata={
        "label": "Ions", "minimum": 1,
        "doc": "How many ions to map, from the first of the selected "
               "species; >= 1."})
    masses: list | None = field(default=None, metadata={
        "label": "Mass",
        "doc": _MASSES_DOC.format(what="map", empty="every ion (all "
                                                    "masses)"),
        "empty": "all masses",
        "choices_from": "masses"})
    label_mode: str | None = _label_mode_field()
    cell_mm: float = field(default=0.12, metadata={
        "label": "Cell size", "exclusive_minimum": 0.0,
        "unit": "mm", "doc": "Edge of one spatial cell of the map; > 0."})
    threshold_ev: float | None = field(default=None, metadata={
        "label": "Hot above",
        "unit": "eV", "minimum": 0.0,
        "doc": "Floor of the map: a cell whose hottest sample is at or "
               "above it counts as hot, and only those are drawn; ≥ 0 (a "
               "kinetic energy is never negative). Empty: the deck's "
               "default, a multiple of kT at the gas temperature (refused "
               "for a vacuum deck).",
        "empty": "a multiple of kT"})
    name: str | None = field(default=None, metadata=_RUN_DOC)
    radial: str = _radial_field()
    capture: dict | None = field(default=None, metadata={
        "label": "Capture",
        "doc": "A picture of the map instead of the map's data: {frame: "
               "[h0, h1, v0, v1] (mm, the region drawn), theme (a theme "
               "mode; light when left out), text_scale (the plot text "
               "scale; 1 when left out), draw ('as_designed' or "
               "'as_solved': the metal as the View's Metal › Draw), cut_mm "
               "(the View's cuts, as view.scene takes them), paths (true: "
               "the mapped ions' paths)}. Returns the PNG as bytes with "
               "its file name. Empty: the map's data."})

    def run(self, session):
        import numpy as np

        from ion_gym.engine.commands.view import flown_geometry
        from ion_gym.io.records import TrajRecord
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
        from ion_gym.physics.sim_build import build_route
        from ion_gym.physics.traj_stats import default_hot_threshold
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.viz_core import hotspot_cells, mass_selection
        name = "analysis.hotspots"
        capture = _capture_args(self.capture)
        r = get_run(session, self.name, name)
        # the recorded channels (when the run does not carry them) and the
        # default floor's gas temperature are the flown deck's
        deck, deck_note = None, None
        if r.cols is None or self.threshold_ev is None:
            deck, deck_note = _flown_deck(
                session, r, name, "its gas temperature (the default "
                                  "threshold) and recorded channels")
        cols = list(r.cols) if r.cols is not None else list(
            deck.column_names())
        if "ke_ev" not in cols:
            raise CommandRefused("analysis.hotspots",
                                 "this run recorded no ke_ev channel; add it "
                                 "to the recorded channels and re-fly")
        # the planes are the views of the deck the run flew (its
        # provenance), else of the loaded deck
        flown, _key, _why = flown_geometry(r)
        try:
            route = build_route(flown if flown is not None
                                else session.spec)
            kind = VS.deck_kind(route.coords, route.field_dims)
        except ValueError as e:
            raise CommandRefused(name, f"the deck's views cannot be "
                                       f"listed: {e}") from e
        radial = _radial(name, kind, self.radial)
        rows = {row.id: row for row in _hotspot_planes(kind, radial)}
        if self.plane is None:
            plane, plane_choice = VS.PRIMARY_VIEW[kind], "the deck's first view"
        else:
            plane, plane_choice = self.plane, "selected"
        if plane not in rows:
            raise CommandRefused(name, (
                f"plane {plane!r}: this {_KIND_WORDS[kind]} deck's hot-spot "
                f"planes are "
                + ", ".join(f"{k!r} ({row.label})" for k, row in rows.items())))
        row = rows[plane]
        need = sorted({c for ch in (row.h.channel, row.v.channel)
                       for c in (("y", "z") if ch == "r" else (ch,))}
                      - set(cols))
        if need:
            raise CommandRefused(name, f"run {r.name!r} records no {need} "
                                       f"channel(s), which the {row.label} "
                                       f"plane reads; its columns are {cols}")
        if self.threshold_ev is not None:
            thr, basis = float(self.threshold_ev), "user-set"
        else:
            try:
                d = default_hot_threshold(deck.collisions)
            except ValueError as e:
                raise CommandRefused("analysis.hotspots", str(e)) from e
            thr = d["threshold_ev"]
            basis = f"{d['kt_multiple']:g} kT at the gas {d['T_k']:g} K"
        masses = list(self.masses or [])
        kept = mass_selection(r.results, masses)
        if not kept:
            raise CommandRefused(
                "analysis.hotspots", f"the mass filter matched no ions in "
                                     f"run {r.name!r}: {masses} were not "
                                     f"flown there; clear it (empty = all) "
                                     f"or pick from the run's masses")
        charge, charge_note = _flown_charge(session, r)
        species = _species(masses, charge,
                           self.label_mode or DEFAULT_ION_LABEL)
        mapped = kept[:self.n_ions]
        X, Y, K = [], [], []
        for res in mapped:
            if res.traj is None or not len(res.traj):
                continue
            rec = TrajRecord(res.traj, cols)
            X.append(np.asarray(_axis_samples(rec, row.h.channel), float))
            Y.append(np.asarray(_axis_samples(rec, row.v.channel), float))
            K.append(rec["ke_ev"])
        if not X:
            raise CommandRefused("analysis.hotspots",
                                 "the run holds no samples")
        tracks = list(zip(X, Y))
        X, Y, K = (np.concatenate(a) for a in (X, Y, K))
        try:
            cells = hotspot_cells(X, Y, K, cell_mm=float(self.cell_mm))
        except ValueError as e:
            raise CommandRefused("analysis.hotspots", str(e)) from e
        along = _projected_along(kind, row)
        r_axis = radial if kind == "rz" else None
        metal = _hotspot_metal(session, r, plane, row.label, r_axis)
        note = (f"Each cell: the highest kinetic energy any recorded point "
                f"reached in it, {_over_words(kind, row)}. "
                + (metal["text"] if metal["drawn"] else ""))
        hmap = _hotspot_map(cells, thr, basis, row, tracks, metal,
                            float(self.cell_mm), len(mapped))
        summary = _hotspot_summary(hmap, basis, len(mapped), species, r.name)
        if capture is not None:
            return _hotspot_capture(session, capture, cells, hmap, row,
                                    summary, r.name, plane)
        out = dict(map=hmap, summary=summary, run=r.name,
                   # the arguments that ask this command for the map as a
                   # picture at its opening frame, in the default theme (a
                   # caller that keeps figures as files, MCP, asks them)
                   picture_args=dict(capture=dict(
                       frame=hmap["open_frame"], theme="light")),
                   n_hot=hmap["n_hot"], threshold_ev=thr, basis=basis,
                   species=species, masses=masses, n_ions=len(mapped),
                   plane=plane, plane_label=row.label,
                   plane_choice=plane_choice,
                   planes={k: v.label for k, v in rows.items()},
                   axes=dict(h=row.h.as_dict(), v=row.v.as_dict()),
                   projected_along=along, radial=r_axis, note=note.strip(),
                   tables=[_hotspot_table(cells, thr, row)],
                   notes=result_notes(
                       (deck_note, charge_note), (note.strip(),),
                       (None if metal["drawn"] else metal["text"],)))
        if charge_note:
            out["charge_note"] = charge_note
        if deck_note:
            out["deck_note"] = deck_note
        return out


def _over_words(kind, row):
    """What a hot-spot cell's maximum runs over, in words: every point of
    the axis the plane leaves out, a projection onto the plane, not a
    slice (on r-z under 'r': over the azimuth)."""
    from ion_gym.viz import view_scene as VS
    if kind == "rz" and row.v.channel == "r":
        return (f"over the azimuth (each record at r = sqrt(y² + z²): a "
                f"projection onto the {row.label} half plane, not a slice)")
    left = ({"x", "y", "z"} - {row.h.deck_axis, row.v.deck_axis}).pop()
    name = VS.axis_table(kind)["names3d"][left]
    if kind == "rz":
        return (f"over every {name} (each record at its signed "
                f"{row.v.name}: a projection onto the {row.label} plane, not "
                f"a slice)")
    return (f"over every {name} (a projection onto the {row.label} plane, "
            f"not a slice)")


# The margin a hot-spot map opens with around its hot cells' box, as a
# fraction of the box's size on each side (map.open_frame).
HOTSPOT_OPEN_PAD = 0.5
# The keys a hot-spot capture takes (analysis.hotspots capture).
_CAPTURE_KEYS = ("frame", "theme", "text_scale", "draw", "cut_mm", "paths")


def _capture_args(capture):
    """A hot-spot capture's arguments, its defaults filled in (theme light,
    text scale 1, the View's default Draw, no cuts, paths off), or None for
    no capture; CommandRefused names a key, a frame or a value that does
    not line up."""
    import math

    from ion_gym.viz.theme import MODES, metal_words
    name = "analysis.hotspots"
    if capture is None:
        return None
    if not isinstance(capture, dict):
        raise CommandRefused(name, f"capture is {{key: value}} with keys "
                                   f"{list(_CAPTURE_KEYS)}, got {capture!r}")
    bad = sorted(set(capture) - set(_CAPTURE_KEYS))
    if bad:
        raise CommandRefused(name, f"capture names {bad}; its keys are "
                                   f"{list(_CAPTURE_KEYS)}")
    draw = metal_words()["draw"]
    out = {**dict(theme="light", text_scale=1.0, draw=draw["default"],
                  cut_mm=None, paths=False), **capture}
    f = out.get("frame")
    if (not isinstance(f, (list, tuple)) or len(f) != 4
            or not all(isinstance(v, (int, float)) and math.isfinite(v)
                       for v in f) or f[1] <= f[0] or f[3] <= f[2]):
        raise CommandRefused(name, f"capture frame must be [h0, h1, v0, v1] "
                                   f"in mm with h1 > h0 and v1 > v0, got "
                                   f"{f!r}")
    if out["theme"] not in MODES:
        raise CommandRefused(name, f"capture theme {out['theme']!r}: one of "
                                   f"{list(MODES)}")
    ids = [c["id"] for c in draw["choices"]]
    if out["draw"] not in ids:
        raise CommandRefused(name, f"capture draw {out['draw']!r}: one of "
                                   f"{ids}")
    if not isinstance(out["paths"], bool):
        raise CommandRefused(name, f"capture paths must be true or false, "
                                   f"got {out['paths']!r}")
    return out


def _hotspot_map(cells, floor, basis, row, tracks, metal, cell_mm, n_ions):
    """The map block of a hot-spot result (see Hotspots): the cells as the
    views draw a field's cells (values v rows by h columns, float32, NaN
    where no point was recorded), the floor, the hottest value, the hot
    cells' box, the cell asked and drawn, the scale, the legend's and the
    hover's words, the metal and the mapped ions' paths on the plane."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.theme import hotspot_scale, metal_words
    he = np.asarray(cells["x_edges"], float)
    ve = np.asarray(cells["y_edges"], float)
    ke = np.asarray(cells["ke_max"], float)
    seen = np.isfinite(ke)
    hot = seen & (ke >= floor)
    n_hot = int(hot.sum())
    hottest = float(np.nanmax(ke)) if seen.any() else None
    hot_extent = None
    extent = [float(he[0]), float(he[-1]), float(ve[0]), float(ve[-1])]
    # the frame a map opens on: the hot cells' box padded by half its size
    # on every side (HOTSPOT_OPEN_PAD), else the map's own extent
    open_frame = extent
    if n_hot:
        i, j = np.nonzero(hot)
        hot_extent = [float(he[i.min()]), float(he[i.max() + 1]),
                      float(ve[j.min()]), float(ve[j.max() + 1])]
        ph = HOTSPOT_OPEN_PAD * (hot_extent[1] - hot_extent[0])
        pv = HOTSPOT_OPEN_PAD * (hot_extent[3] - hot_extent[2])
        open_frame = [hot_extent[0] - ph, hot_extent[1] + ph,
                      hot_extent[2] - pv, hot_extent[3] + pv]
    drawn = [float((he[-1] - he[0]) / (len(he) - 1)),
             float((ve[-1] - ve[0]) / (len(ve) - 1))]
    unit = VS.VIEW_UNIT
    scale = hotspot_scale()
    title = f"{scale['label']} (eV)"
    no_hot = (None if n_hot else
              f"no cell reached the floor ({floor:.3g} eV); the hottest is "
              f"{hottest:.3g} eV")
    lengths = [len(x) for x, _y in tracks]
    dec = VS.path_decimation(lengths)
    keep = [np.column_stack([tracks[p][0][idx], tracks[p][1][idx]])
            for p, idx in zip(dec["paths"], dec["records"])]
    offsets = np.concatenate([[0], np.cumsum([len(k) for k in keep])])
    draws = {c["id"]: c["label"] for c in metal_words()["draw"]["choices"]}
    floor_words = (f"floor {floor:.3g} eV: {basis}; cells under the floor "
                   f"are not drawn")
    return dict(
        h_edges=he, v_edges=ve, values=np.ascontiguousarray(
            ke.T, dtype=np.float32),
        extent=extent,
        floor_ev=float(floor), hottest_ev=hottest, n_hot=n_hot,
        n_sampled=int(seen.sum()), n_cells=int(ke.size),
        hot_extent=hot_extent, open_frame=open_frame, no_hot=no_hot,
        cell_mm=cell_mm, cell_drawn_mm=drawn,
        scale=dict(label=scale["label"], unit="eV", title=title,
                   stops=scale["stops"], about=scale["about"]),
        legend=dict(title=title, floor=floor_words,
                    metal={k: f"metal ({v})" for k, v in draws.items()},
                    paths=f"the {n_ions} ions mapped"),
        hover=dict(h=dict(name=row.h.name, unit=unit),
                   v=dict(name=row.v.name, unit=unit),
                   value=dict(label=scale["label"], unit="eV"),
                   cell="cell", to="to",
                   hot=f"hot (floor {floor:.3g} eV)",
                   under=f"under the floor ({floor:.3g} eV), not drawn",
                   empty="no recorded point"),
        metal=metal,
        paths=dict(points=(np.concatenate(keep).astype(np.float32) if keep
                           else np.zeros((0, 2), np.float32)),
                   offsets=offsets.astype(np.int32), note=dec["note"]))


def _hotspot_summary(hmap, basis, n_ions, species, run):
    """The hot-spot result's summary line, in place of its raw keys."""
    floor = hmap["floor_ev"]
    dh, dv = hmap["cell_drawn_mm"]
    head = (f"{hmap['n_hot']:,} hot cells of {hmap['n_sampled']:,} holding a "
            f"sample" if hmap["n_hot"] else
            f"no cell of {hmap['n_sampled']:,} holding a sample reached the "
            f"floor")
    hottest = ("" if hmap["hottest_ev"] is None
               else f" · hottest {hmap['hottest_ev']:.3g} eV")
    return (f"{head} · floor {floor:.3g} eV ({basis}){hottest} · {n_ions} "
            f"ions, {species} · run {run} · cell {hmap['cell_mm']:g} mm "
            f"asked, {dh:.4f} × {dv:.4f} mm drawn")


def _hotspot_capture(session, capture, cells, hmap, row, summary, run,
                     plane):
    """analysis.hotspots' capture answer: the map drawn by the static
    renderer (viz_core.hotspot_map_png) over the frame asked, in the theme
    asked, the metal as the View draws it (when the run flew in the deck's
    geometry) and the paths when asked; as bytes with the file name, the
    words of what was drawn, and a status line."""
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.field_layer import _file_part
    from ion_gym.viz.theme import tokens, view_colors
    from ion_gym.viz.viz_core import TextSizes, hotspot_map_png
    name = "analysis.hotspots"
    try:
        text = TextSizes.from_theme(float(capture["text_scale"]))
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    mode = capture["theme"]
    c = tokens(mode)["colors"]
    vc = view_colors()
    # the views' metal gray and axis ink (the tile's metal and its edge)
    colors = dict(surface=c["surface"], text=c["text"],
                  axis=vc["axis"][mode], metal=vc["metal"][mode])
    metal, metal_words_ = None, f"no metal drawn: {hmap['metal']['reason']}"
    if hmap["metal"]["drawn"]:
        metal, metal_words_ = _hotspot_capture_metal(
            session, plane, hmap["metal"]["radial"], capture["draw"],
            capture["cut_mm"])
    lg = hmap["legend"]
    caption = [lg["floor"]]
    if metal is not None:
        caption.append(lg["metal"][capture["draw"]])
    if capture["paths"]:
        caption.append(lg["paths"])
    caption.append(summary)
    paths = _capture_tracks(hmap) if capture["paths"] else []
    try:
        data = hotspot_map_png(
            cells, floor_ev=hmap["floor_ev"], stops=hmap["scale"]["stops"][mode],
            frame=capture["frame"],
            axis_titles=tuple(f"{a.name} ({VS.VIEW_UNIT})"
                              for a in (row.h, row.v)),
            colors=colors, scale_title=hmap["scale"]["title"], text=text,
            metal=metal, paths=paths, caption=caption,
            dpi=VS.CAPTURE_DPI)
    except ValueError as e:
        raise CommandRefused(name, f"the capture cannot be drawn: {e}") from e
    f = capture["frame"]
    filename = _file_part(f"{run}_hotspots_{plane}") + ".png"
    drawn = [f"the map over {row.h.name} {f[0]:.4g} to {f[1]:.4g} mm, "
             f"{row.v.name} {f[2]:.4g} to {f[3]:.4g} mm, at true scale",
             metal_words_,
             hmap["paths"]["note"] if capture["paths"] else "paths: off",
             f"in the {mode} theme"]
    return dict(data=data, filename=filename, n_bytes=len(data),
                renderer="matplotlib", drawn=drawn,
                status=f"{name}: the map as {filename} "
                       f"({len(data):,} bytes)")


def _capture_tracks(hmap):
    """The map block's paths as (N, 2) runs."""
    p = hmap["paths"]["points"]
    o = hmap["paths"]["offsets"]
    return [p[o[k]:o[k + 1]] for k in range(len(o) - 1) if o[k + 1] > o[k]]


def _hotspot_table(cells, threshold_ev, row):
    """The hot-spot map's table: one row per cell holding a sample (its
    center on the plane's axes, its maximum kinetic energy and whether it
    is hot: at or above the floor, as n_hot counts), so the CSV redraws
    the map."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    xe, ye, ke = cells["x_edges"], cells["y_edges"], cells["ke_max"]
    i, j = np.nonzero(np.isfinite(ke))
    ke_max = ke[i, j]
    return result_table(
        "cells", "Map cells",
        f"one row per cell holding a sample: {i.size:,} of {ke.size:,} cells",
        [("h", row.h.name, VS.VIEW_UNIT), ("v", row.v.name, VS.VIEW_UNIT),
         ("ke_max_ev", "Max KE", "eV"), ("hot", "Hot", None)],
        dict(h=0.5 * (xe[i] + xe[i + 1]), v=0.5 * (ye[j] + ye[j + 1]),
             ke_max_ev=ke_max, hot=_yes_no(ke_max >= threshold_ev)))


@command("analysis.thermal", query=True)
@dataclass
class Thermal:
    """Two-estimator temperature assessment of a stored run (the active
    run when name is empty), traj_stats.thermal_assessment. The
    estimators take ONE ion mass: it assesses the ions `masses` keeps,
    each at its own recorded mass, and refuses, naming the species,
    unless exactly one remains. Empty `masses` on a run holding more than
    one recorded mass assesses the mass with the most ions (a tie: the
    lowest mass, viz_core.most_ions_mass); on a run holding one, every
    ion. Ions with no recorded mass are left out and counted. tail_pctl:
    the percentile the tail fit starts from. Returns the assessment data,
    the figure (a Plotly figure dict, or figure_error), the counts, which
    mass was assessed (mass_key, mass_label) and why (mass_choice:
    'selected', "the run's only mass" or 'most ions'), and the run's ion
    count per mass (mass_counts). The gas bath, the RF periods and the
    title's drive summary are the deck the run flew (its provenance);
    deck_note says when the run does not record it and the loaded deck
    was read in its place; notes lists every note (result_notes). With the
    figure, its tables (result_table): the estimators per axis, then the
    histograms the figure draws, bin by bin."""
    masses: list | None = field(default=None, metadata={
        "label": "Mass",
        "doc": _MASSES_DOC.format(
            what="assess", empty="the run's mass with the most ions (a "
                                 "tie: the lowest mass); the estimators "
                                 "take one mass, so a selection must leave "
                                 "exactly one species"),
        "empty": "the mass with the most ions",
        "choices_from": "masses"})
    tail_pctl: float = field(default=20.0, metadata={
        "label": "Tail-fit from", "minimum": 0.0, "maximum": 100.0,
        "doc": "Percentile of the kinetic-energy distribution the tail fit "
               "starts from (0 to 100)."})
    bins: int = field(default=80, metadata={
        "label": "Bins", "minimum": 1,
        "doc": "Histogram bins for the velocity and energy "
               "distributions."})
    label_mode: str | None = _label_mode_field()
    scheme: str = _scheme_field(
        "Color palette of the x, y and z histograms (its first three "
        "colors) and the T_slope curve (its fourth); the Gaussian and the "
        "T_var curve keep the text color.")
    name: str | None = field(default=None, metadata=_RUN_DOC)

    def run(self, session):
        from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                                  ion_label, summary_value)
        from ion_gym.physics.traj_stats import (ThermalInputError,
                                                thermal_assessment)
        from ion_gym.viz.viz_core import (mass_selection, most_ions_mass,
                                          mz_key, run_mass_counts,
                                          temperature_estimator_figure)
        r = get_run(session, self.name, "analysis.thermal")
        # the gas bath, the RF periods and the title's drive summary are
        # the flown deck's
        spec, deck_note = _flown_deck(
            session, r, "analysis.thermal", "its gas, drives and recorded "
                                            "channels")
        colors = _scheme_colors("analysis.thermal", self.scheme)
        cols = list(r.cols) if r.cols is not None else list(
            spec.column_names())
        charge, charge_note = _flown_charge(session, r)
        mode = self.label_mode or DEFAULT_ION_LABEL
        counts = run_mass_counts(r.results)
        sel = list(self.masses or [])
        if sel:
            choice = "selected"
        elif len(counts) > 1:
            # the estimators take one mass: the most populous one stands
            # for the run, said in the result and the title
            sel, choice = [most_ions_mass(counts)], "most ions"
        else:
            choice = "the run's only mass"
        kept = mass_selection(r.results, sel)
        species = _species(sel, charge, mode)
        flown = [x for x in kept if x.traj is not None and len(x.traj)]
        no_mass = sum(1 for x in flown
                      if summary_value(x.summary, "mz") is None)
        flown = [x for x in flown if summary_value(x.summary, "mz") is not None]
        left = (f"; {no_mass} ion(s) carry no recorded mass and are never "
                f"assessed" if no_mass else "")
        if not flown:
            raise CommandRefused(
                "analysis.thermal", f"no assessable ions ({species}): none "
                                    f"carries a trajectory with a recorded "
                                    f"mass{left}")
        try:
            a = thermal_assessment(spec, flown, cols,
                                   fit_from_pctl=float(self.tail_pctl),
                                   n_bins=int(self.bins))
        except ThermalInputError as e:
            if len(e.species) > 1:
                names = "; ".join(ion_label(float(m), charge, mode)
                                  for m in e.species)
                raise CommandRefused(
                    "analysis.thermal", f"{len(e.species)} species in the "
                                        f"assessed ions ({names}): the "
                                        f"temperature estimators take ONE "
                                        f"ion mass; select one{left}") from e
            raise CommandRefused("analysis.thermal", f"{e}{left}") from e
        label = ion_label(a["mass_da"], charge, mode)
        why = (f" (most ions: {counts[sel[0]]} of {sum(counts.values())}, "
               f"{len(counts)} masses)" if choice == "most ions" else "")
        out = dict(run=r.name, species=species, n_assessed=len(flown),
                   no_mass=no_mass, mass_label=label,
                   mass_key=mz_key(a["mass_da"]), mass_choice=choice,
                   mass_counts=counts,
                   **{k: v for k, v in a.items() if k != "inputs"},
                   notes=result_notes((deck_note, charge_note)))
        if charge_note:
            out["charge_note"] = charge_note
        if deck_note:
            out["deck_note"] = deck_note
        if a["no_motion"] is None:
            ins = a["inputs"]
            try:
                fig = temperature_estimator_figure(
                    ins["V"], ins["KE"], a["m_kg"],
                    fit_from_pctl=float(self.tail_pctl),
                    n_bins=int(self.bins),
                    title="two temperature estimators — {3}{4} — {0} — {2} "
                          "(tail fit {1:g}th pctl)".format(
                              r.name, self.tail_pctl,
                              spec.drive_summary(), label, why),
                    series_colors=colors[:4])
                out["figure"] = _figure_dict(fig)
                out["tables"] = [_thermal_estimators(a["report"]),
                                 _thermal_bins(a["report"], ins,
                                               int(self.bins))]
            except (ValueError, TypeError, IndexError, FloatingPointError) as e:
                out["figure_error"] = f"{type(e).__name__}: {e}"
        return out


# the Thermal table's estimator columns: traj_stats.two_estimator_report's
# keys, in kelvin but the sample count and the drift flag
THERMAL_ESTIMATOR_COLUMNS = (
    ("T_var", "T_var", "K"), ("T_mean", "T_mean", "K"),
    ("T_drift", "T_drift", "K"), ("T_slope", "T_slope", "K"),
    ("T_sec", "T_sec", "K"), ("T_mic", "T_mic", "K"),
    ("excess_K", "Above the bath", "K"), ("n", "Samples", None))
THERMAL_AXES = ("x", "y", "z")


def _thermal_estimators(report):
    """Thermal's first table: the estimators per axis (the numbers the
    figure's titles carry), an axis with no motion left empty, and an
    estimator that gives no number (NaN) None, as result_table states a
    value that does not exist."""
    import math
    import numbers
    rows = [report.get(ax) or {} for ax in THERMAL_AXES]
    data = {k: [None if isinstance(v := row.get(k), numbers.Real)
                and not math.isfinite(v) else v for row in rows]
            for k, _label, _unit in THERMAL_ESTIMATOR_COLUMNS}
    data["axis"] = list(THERMAL_AXES)
    data["drift"] = [None if "drift" not in row else _yes_no([row["drift"]])[0]
                     for row in rows]
    return result_table(
        "estimators", "Estimators", "one row per axis",
        [("axis", "Axis", None), *THERMAL_ESTIMATOR_COLUMNS,
         ("drift", "Drift", None)], data)


def _thermal_bins(report, inputs, n_bins):
    """Thermal's second table: the histograms the figure draws
    (viz_core.thermal_histograms), per axis with motion, the velocity bins
    then the energy bins: each bin's center and count."""
    import numpy as np

    from ion_gym.viz.viz_core import thermal_histograms
    cols = {k: [] for k in ("axis", "panel", "center", "unit", "count")}
    for ax in THERMAL_AXES:
        if report.get(ax) is None:
            continue
        h = thermal_histograms(inputs["V"][ax], inputs["KE"][ax],
                               n_bins=n_bins)
        for panel, unit, edges, counts in (
                ("velocity", "mm/us", h["v_edges"], h["v_counts"]),
                ("energy", "eV", h["ke_edges"], h["ke_counts"])):
            n = len(counts)
            cols["axis"] += [ax] * n
            cols["panel"] += [panel] * n
            cols["unit"] += [unit] * n
            cols["center"].append(0.5 * (edges[:-1] + edges[1:]))
            cols["count"].append(np.asarray(counts, np.int64))
    cols["center"] = (np.concatenate(cols["center"]) if cols["center"]
                      else np.zeros(0))
    cols["count"] = (np.concatenate(cols["count"]) if cols["count"]
                     else np.zeros(0, np.int64))
    return result_table(
        "bins", "Plotted values",
        f"the histograms the figure draws: per axis, velocity and energy, "
        f"{n_bins} bins each",
        [("axis", "Axis", None), ("panel", "Panel", None),
         ("center", "Bin center", None), ("unit", "Unit", None),
         ("count", "Count", None)], cols)


@command("analysis.impact", query=True)
@dataclass
class Impact:
    """Arrivals of a stored run (the active run when name is empty) at the
    deck's stations and enabled boundary faces (physics.stations
    .impact_hits: one crossing convention with the statistics). Returns
    every hit, the surfaces that have hits and, when `figure`, the impact
    figure for `station` (empty: the first surface with hits): where the
    ions land on `plane`, and the histogram along `hist_axis`. Colors
    follow the declared masses of the deck the run flew (its provenance;
    declared_masses) when more than one species arrives; deck_note says
    when the run does not record that deck and the loaded deck was read
    in its place; notes lists every note (result_notes). With the figure,
    its table (result_table): every arrival on the surface drawn, under
    physics.stations.HIT_COLUMNS, each mass named as its species."""
    station: str | None = field(default=None, metadata={
        "label": "Surface",
        "doc": "The impact surface to draw: a station, or an enabled "
               "boundary face labeled like 'x=+100'. Empty: the first "
               "surface with arrivals.",
        "choices_from": "impact_surfaces"})
    plane: str = field(default="yz", metadata={
        "label": "Plane",
        "choices": PLANES,
        "doc": "The plane the landing positions are drawn in."})
    hist_axis: str = field(default="t", metadata={
        "label": "Histogram of",
        "choices": HIST_AXES,
        "doc": "What the histogram counts: arrival time t (us) or a "
               "landing coordinate (mm)."})
    scatter_color: str | None = field(default=None, metadata={
        "label": "Point color",
        "doc": "Color of the landing points (a CSS color); empty: the "
               "color scheme's first color. Ignored when several species "
               "arrive (each mass gets its own color)."})
    hist_color: str | None = field(default=None, metadata={
        "label": "Bar color",
        "doc": "Color of the histogram bars (a CSS color); empty: the "
               "color scheme's third color. Ignored when several species "
               "arrive."})
    label_mode: str | None = _label_mode_field()
    scheme: str = _scheme_field(
        "Color palette of the impacts: one color per declared mass when "
        "several species arrive, else the points and the histogram (unless "
        "their colors are given).")
    figure: bool = field(default=True, metadata={
        "label": "Draw the figure",
        "doc": "Also return the impact figure; false returns the hits "
               "only."})
    name: str | None = field(default=None, metadata=_RUN_DOC)

    def run(self, session):
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
        from ion_gym.physics.stations import impact_hits
        from ion_gym.viz import run_figures
        from ion_gym.viz.viz_core import mz_color_map
        spec = session.spec
        r = get_run(session, self.name, "analysis.impact")
        # the declared masses (and so the colors) and the recorded channels
        # are the flown deck's; the surfaces are the loaded deck's stations
        flown, deck_note = _flown_deck(
            session, r, "analysis.impact", "its declared masses and "
                                           "recorded channels")
        cols = list(r.cols) if r.cols is not None else list(
            flown.column_names())
        try:
            hits = impact_hits(spec, cols, r.results)
        except (KeyError, ValueError) as e:
            raise CommandRefused("analysis.impact",
                                 f"{type(e).__name__}: {e}") from e
        surfaces = sorted({h["station"] for h in hits})
        charge, charge_note = _flown_charge(session, r)
        out = dict(run=r.name, hits=hits, surfaces=surfaces,
                   declared_masses=list(flown.source.mz_list or []),
                   notes=result_notes((deck_note, charge_note)))
        if charge_note:
            out["charge_note"] = charge_note
        if deck_note:
            out["deck_note"] = deck_note
        if not self.figure:
            return out
        if not hits:
            raise CommandRefused(
                "analysis.impact", "no arrivals: no ion crossed a declared "
                                   "station or an enabled boundary face")
        station = self.station or surfaces[0]
        mine = [h for h in hits if h.get("station") == station]
        if not mine:
            raise CommandRefused(
                "analysis.impact", f"no arrivals on {station!r} in this run; "
                                   f"surfaces with arrivals: {surfaces}")
        mzs = sorted({h.get("mz") for h in mine if h.get("mz") is not None})
        colors = _scheme_colors("analysis.impact", self.scheme)
        fig = run_figures.impact_figure(
            mine, surface=station, plane=self.plane,
            hist_axis=self.hist_axis,
            scatter_color=(self.scatter_color
                           or colors[IMPACT_SCATTER_SLOT % len(colors)]),
            hist_color=(self.hist_color
                        or colors[IMPACT_HIST_SLOT % len(colors)]),
            mz_colors=(mz_color_map(out["declared_masses"],
                                    scheme=self.scheme)
                       if len(mzs) > 1 else None),
            charge=charge,
            label_mode=self.label_mode or DEFAULT_ION_LABEL)
        out.update(station=station, n_hits=len(mine), n_species=len(mzs),
                   figure=_figure_dict(fig),
                   tables=[_impact_table(mine, station, charge,
                                         self.label_mode)])
        return out


def _impact_table(hits, station, charge, label_mode):
    """Impact's table: every arrival on the surface drawn, under
    physics.stations.HIT_COLUMNS, each hit's mass named as its species
    (ion_label in label_mode) under the mode's name (ion_mode_noun, as
    analysis.stats names its species column)."""
    from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL, ion_label,
                                              ion_mode_noun)
    from ion_gym.physics.stations import HIT_COLUMNS
    mode = label_mode or DEFAULT_ION_LABEL
    data = {k: [h.get(k) for h in hits] for k, _label, _unit in HIT_COLUMNS}
    data["mz"] = ["no recorded mass" if m is None else
                  ion_label(float(m), charge, mode) for m in data["mz"]]
    columns = [(k, ion_mode_noun(mode), u) if k == "mz" else (k, label, u)
               for k, label, u in HIT_COLUMNS]
    return result_table("hits", "Hits", f"every arrival on {station}",
                        columns, data)


def _axial_channel(deck):
    """(channel, why): the recorded channel of a deck's axial coordinate,
    the axis its views draw horizontal (view_scene.axial_row), and why, in
    words."""
    from ion_gym.physics.sim_build import build_route
    from ion_gym.viz import view_scene as VS
    try:
        route = build_route(deck)
        kind = VS.deck_kind(route.coords, route.field_dims)
        row = VS.axial_row(kind)
    except ValueError as e:
        raise CommandRefused("analysis.plot", f"the default y cannot be "
                                              f"chosen: {e}") from e
    stored = ("" if row.channel == row.name else
              f", recorded as channel {row.channel}")
    return row.channel, (f"the axial coordinate of this {_KIND_WORDS[kind]} "
                         f"deck: {row.name}, horizontal in its views"
                         f"{stored}")


def _channel_label(name):
    from ion_gym.io.sim_spec import channel_unit
    unit = channel_unit(name)
    return f"{name} ({unit})" if unit else name


@command("analysis.plot", query=True)
@dataclass
class Plot:
    """Plot channel y against x, or a histogram of x, for a stored run (the
    active run when name is empty). mode: 'traj' (every recorded point),
    'end' (one end point per ion), 'hist' (x over the end points) or
    'hist_traj' (x over every sample). group: 'ion', 'all together',
    'fate' or 'mass'. masses: mass keys to keep (empty: every ion).
    x defaults to t (the time), a channel every run records; empty y: the
    axial coordinate of the deck the run flew, the axis its views draw
    horizontal (view_scene.axial_row: recorded as x on an r-z deck, z on a
    planar or 3-D deck); empty group: 'mass' when the run holds more than
    one recorded mass, else 'ion'. An explicit value is always obeyed.
    Returns the figure (a Plotly figure dict), the plotted series (what a
    CSV export of the plot writes), what was left out and why, the x, y and
    group used, and in `defaults` each argument that took a default with
    the reason. The derived channels and the default y read the deck the
    run flew (its provenance); deck_note says when the run does not record
    it and the loaded deck was read in its place; notes lists every note
    (result_notes); series_columns names the series' fields as a table's
    columns, with their units."""
    x: str = field(default="t", metadata={
        "label": "x",
        "doc": "Channel on the horizontal axis: recorded in the run, or "
               "derived (speed, ke_ev, radius, e_field, e_axial). Default: "
               "t, the time.",
        "choices_from": "channels"})
    y: str | None = field(default=None, metadata={
        "label": "y",
        "doc": "Channel on the vertical axis; not used by the histogram "
               "modes. Empty: the axial coordinate of the deck the run "
               "flew, the axis its views draw horizontal (recorded as x on "
               "an r-z deck, z on a planar or 3-D deck).",
        "empty": "the axial coordinate",
        "choices_from": "channels"})
    mode: str = field(default="traj", metadata={
        "label": "Data",
        "choices": MODES,
        "doc": "'traj': every recorded point; 'end': one point per ion at "
               "its final state; 'hist': histogram of x over the end "
               "points; 'hist_traj': histogram of x over every sample."})
    group: str | None = field(default=None, metadata={
        "label": "Color by",
        "choices": GROUPS,
        "doc": "Coloring: 'ion' a color per ion; 'all together' one "
               "series; 'fate' by outcome; 'mass' one color per species, "
               "each ion by its own recorded mass. Empty: 'mass' when the "
               "run holds more than one recorded mass, else 'ion'.",
        "empty": "mass, or ion for one mass"})
    bins: int = field(default=20, metadata={
        "label": "Bins", "minimum": 1,
        "doc": "Histogram bins (histogram modes only); about the square "
               "root of the number of ions is a good start."})
    masses: list | None = field(default=None, metadata={
        "label": "Mass",
        "doc": _MASSES_DOC.format(what="plot", empty="every ion"),
        "choices_from": "masses"})
    scheme: str = field(default="ion_gym", metadata={
        "label": "Color scheme",
        "choices": SCHEMES,
        "doc": "Color palette for per-ion, per-mass and single-series "
               "colors; fate colors stay fixed."})
    alpha: float = field(default=0.7, metadata={
        "label": "Opacity",
        "doc": "Opacity of lines and markers, 0 to 1."})
    line_mode: str = field(default="lines", metadata={
        "label": "Draw as",
        "choices": LINE_MODES,
        "doc": "Draw each path as lines, markers at the recorded points, "
               "or both."})
    label_mode: str | None = _label_mode_field()
    name: str | None = field(default=None, metadata=_RUN_DOC)

    def run(self, session):
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
        from ion_gym.viz import theme
        from ion_gym.viz.viz_core import (analysis_extract, analysis_figure,
                                          run_mass_counts)
        r = get_run(session, self.name, "analysis.plot")
        if session.spec is None:
            raise CommandRefused("analysis.plot", "no deck is loaded")
        # the recorded channels (when the run does not carry them), the
        # derived channels' axes and the default y are the flown deck's
        deck, deck_note = _flown_deck(
            session, r, "analysis.plot", "its kind and axes (the default y "
                                         "and the derived channels) and "
                                         "recorded channels")
        cols = (list(r.cols) if r.cols is not None
                else list(deck.column_names()))
        x, y, group, defaults = self.x, self.y, self.group, {}
        if y is None:
            y, defaults["y"] = _axial_channel(deck)
        n_masses = len(run_mass_counts(r.results))
        if group is None:
            group = "mass" if n_masses > 1 else "ion"
            defaults["group"] = (f"the run holds {n_masses} recorded "
                                 f"mass{'es' if n_masses != 1 else ''}")
        try:
            ex = analysis_extract(deck, r.results, cols, x, y,
                                  self.mode, self.masses)
            palette = theme.scheme_colors(self.scheme)
        except ValueError as e:
            raise CommandRefused("analysis.plot", str(e)) from e
        if group == "mass" and not n_masses:
            raise CommandRefused(
                "analysis.plot", "this run carries no per-ion mass (flown or "
                                 "saved before per-ion mass was recorded); "
                                 "re-fly for mass coloring")
        charge, charge_note = _flown_charge(session, r)
        mode = self.label_mode or DEFAULT_ION_LABEL
        species = _species(self.masses, charge, mode)
        if ex.kind == "hist":
            n = sum(len(s.x) for s in ex.series)
            what = "samples" if self.mode == "hist_traj" else "ions"
            title = (f"{x} distribution ({n} {what}, {self.bins} bins, "
                     f"{species}) — {r.name}")
        else:
            title = f"{y} vs {x} ({species}) — {r.name}"
        try:
            fig, info = analysis_figure(
                ex.series, kind=ex.kind, group=group, palette=palette,
                charge=charge, label_mode=mode, alpha=float(self.alpha),
                line_mode=self.line_mode, bins=int(self.bins),
                x_label=_channel_label(x), y_label=_channel_label(y),
                title=title)
        except ValueError as e:
            raise CommandRefused("analysis.plot", str(e)) from e
        extra = dict(charge_note=charge_note) if charge_note else {}
        if deck_note:
            extra["deck_note"] = deck_note
        return dict(
            **extra,
            figure=_figure_dict(fig), run=r.name, kind=ex.kind,
            species=species, x=x, y=y, group=group, defaults=defaults,
            series=ex.series, n_ions=ex.n_ions, no_mass=ex.no_mass,
            no_channel=ex.no_channel, empty_channels=ex.empty_channels,
            sds_no_collision_count=ex.sds_no_collision_count,
            stored_trajectories=ex.stored_trajectories,
            ion_traces_capped=bool(info["ion_traces_capped"]),
            x_label=_channel_label(x), y_label=_channel_label(y),
            series_columns=_series_columns(x, None if ex.kind == "hist"
                                           else y),
            notes=result_notes((deck_note, charge_note)))


def _series_columns(x, y):
    """The plotted series' fields as a table's columns ({key, label,
    unit}): each ion's number, mass and fate code, then its x and y values
    (a histogram has no y)."""
    from ion_gym.io.sim_spec import channel_unit
    cols = [("ion", "Ion", None), ("mz", "Mass", "Da"), ("fate", "Fate", None),
            ("x", x, channel_unit(x) or None)]
    if y is not None:
        cols.append(("y", y, channel_unit(y) or None))
    return [dict(key=k, label=label, unit=unit) for k, label, unit in cols]
