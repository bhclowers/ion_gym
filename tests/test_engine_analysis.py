"""analysis.plot, .hotspots, .thermal and .impact, and the core code
they call.

Pinned here:
  * hotspots refuses a run without ke_ev, a vacuum deck with no typed
    threshold, a cell size <= 0 and a threshold that is negative or not a
    number; analysis.stats refuses a transmitted fate that is not a fate
    code, and thermal a tail percentile outside 0 to 100, each by name;
    thermal refuses a mixed-mass
    selection and, for one species, returns exactly the core's
    traj_stats.thermal_assessment report; impact's hits are exactly
    physics.stations.impact_hits;
  * analysis.stats' station table: with two masses each station's
    all-ions row keeps its hits and leaves t, FWHM and R out with the
    reason, and each mass's row is station_stats on that mass alone; a
    station with one hit keeps its time and gives no FWHM or R, with the
    reason; no
    station, or no trajectories kept, gives no rows and the reason; the
    delivered spread's parts compose delivered_spread_text;
  * the plotted series are the run's recorded columns, read by name
    (traj mode), and end-point mode takes each ion's end point from its
    summary;
  * the mass filter keeps exactly the selected species and refuses a
    selection that matches no ion; an unplottable channel, an unknown mode
    and an unknown colour scheme refuse by name;
  * axis labels carry the channel's unit from the core table
    (sim_spec.channel_unit), base and optional channels alike;
  * the analysis queries (plot, impact) are not recorded;
  * a stored run is analysed against the deck it flew (its provenance),
    not the loaded deck edited since, and a run that does not record that
    deck says so (deck_note); the plot's default y is the view table's
    axial channel.
Flights use the toy r-z lens (tests/support/toy_decks.py), which carries a
detector station.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def flown():
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=3, seed=4, mz_list=[100.0, 322.0])
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 2, "name": "r"})
    return s


def test_stats_carry_units_and_fate_names(flown):
    import dataclasses

    from ion_gym.physics.ion_envelope import fate_name
    from ion_gym.physics.stats import STAT_UNITS, MzStats, PlaneStats, Stats
    # every numeric quantity of the three result types has a unit
    labels = {"fate", "transmitted_fate", "normal", "in_plane",
              "plane_label", "tof_note", "per_mz", "landing"}
    for cls in (Stats, MzStats, PlaneStats):
        for f in dataclasses.fields(cls):
            assert f.name in STAT_UNITS or f.name in labels, \
                f"{cls.__name__}.{f.name} has no unit in STAT_UNITS"
    out = flown.call("analysis.stats", {})
    assert out["units"] == STAT_UNITS and out["units"]["tof_mean"] == "us"
    # the widths read in ns, and each table's FWHM names its estimator
    from ion_gym.engine.display import MICROSECONDS_AS_NS, shown
    from ion_gym.physics.stats import MASS_COLUMNS, STATION_COLUMNS
    assert out["display"]["tof_fwhm"] == MICROSECONDS_AS_NS
    assert out["display"]["tof_sigma"] == MICROSECONDS_AS_NS
    value, unit = shown(0.00587, MICROSECONDS_AS_NS)
    assert value == pytest.approx(5.87) and unit == "ns"
    assert out["mass_columns"] == [list(c) for c in MASS_COLUMNS]
    assert dict(MASS_COLUMNS)["tof_fwhm"] == "FWHM, 2.355 σ"
    assert dict(STATION_COLUMNS)["fwhm_ns"] == "FWHM, 11.7–88.3 % width"
    codes = set(out["all"]["fate_counts"]) | {out["all"]["transmitted_fate"]}
    assert out["fate_names"] == {c: fate_name(c) for c in sorted(codes)}
    assert out["by_mass"] and "by_mass_note" not in out      # two masses
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=2, seed=4)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    fly = s.execute("fly.run", {"workers": 2})
    assert fly["fate_names"] == {k: fate_name(k)
                                 for k in sorted(fly["fate_counts"])}
    assert "by_mass_note" in s.call("analysis.stats", {})    # one mass


def test_stats_station_table(flown, flown_bare):
    import dataclasses
    import types

    from ion_gym.engine.commands.analysis import (
        STATION_NOTE_NO_PATHS, STATION_NOTE_NONE, _station_table)
    from ion_gym.physics.stats import (
        STATION_COLUMNS, STAT_UNITS, delivered_spread_text)
    from ion_gym.viz.viz_core import STATION_MIXED_MASSES, station_stats
    with pytest.raises(CommandRefused, match="nothing has been flown"):
        Session().call("analysis.stats", {})
    out = flown.call("analysis.stats", {})
    spec, cols = flown.spec, list(flown.build.cols)
    assert out["station_columns"] == [list(c) for c in STATION_COLUMNS]
    assert out["statistics_for"]["planes"] == "Planes"
    assert out["units"]["fwhm_ns"] == STAT_UNITS["fwhm_ns"] == "ns"
    ds = out["delivered_spread"]
    assert delivered_spread_text(spec) == (
        ds["text"] if ds["advisory"] is None
        else f"{ds['text']} [ADVISORY: {ds['advisory']}]")
    # two masses: the station's all-ions row (hits kept; t, FWHM and R
    # left out with the reason), then each mass's own row, which is
    # station_stats on that mass's trajectories alone
    rows = out["stations"]
    assert out["station_note"] is None and len(rows) == 3
    head, subs = rows[0], rows[1:]
    assert head["name"] == "detector" and "mz" not in head
    assert head["plane"] == "x=19 mm"
    assert head["window_text"] == "y=[-3, 3], z=[-3, 3]"
    assert head["n_hit"] and head["reason"] == STATION_MIXED_MASSES
    assert not {"t_us", "fwhm_ns", "R"} & set(head)
    by_mz = {}      # the fixture's ions fly in blocks of 3 per mass
    for r in flown.results:
        by_mz.setdefault(322.0 if r.index >= 3 else 100.0, []).append(r.traj)
    assert [r["mz"] for r in subs] == [100.0, 322.0]
    assert [r["species"] for r in subs] == ["100 Da, 1+", "322 Da, 1+"]
    for r in subs:
        alone = station_stats(spec, by_mz[r["mz"]], cols)[0]
        assert {k: v for k, v in r.items()
                if k not in ("mz", "species")} == alone
    assert head["n_hit"] == sum(r["n_hit"] for r in subs)
    # one hit: its time, no width and no R, and why (as the core's
    # stations_markdown table writes it too); two or more hits carry all
    # three
    from ion_gym.physics.stats import stations_markdown
    from ion_gym.viz.viz_core import STATION_FEW_HITS
    (lone,) = station_stats(spec, by_mz[100.0][:1], cols)
    assert lone["n_hit"] == 1 and lone["reason"] == STATION_FEW_HITS
    assert "t_us" in lone and not {"fwhm_ns", "R"} & set(lone)
    assert (f"| 1/1 | {lone['t_us']:.3f} | - | - | _{STATION_FEW_HITS}_ |"
            in stations_markdown([lone]))
    (pair,) = station_stats(spec, by_mz[100.0][:2], cols)
    assert pair["n_hit"] == 2 and {"t_us", "fwhm_ns", "R"} <= set(pair)
    assert "reason" not in pair
    # one mass: the plain rows
    one = flown_bare.call("analysis.stats", {})["stations"]
    assert len(one) == 1 and "t_us" in one[0] and "mz" not in one[0]
    # no station declared, or no trajectories kept: no rows, the reason
    bare = types.SimpleNamespace(spec=spec, results=flown.results,
                                 build=flown.build)
    bare.spec = dataclasses.replace(spec, stations=[])
    assert _station_table(bare)["station_note"] == STATION_NOTE_NONE
    bare.spec = spec
    bare.results = [dataclasses.replace(r, traj=None) for r in flown.results]
    got = _station_table(bare)
    assert got["stations"] == []
    assert got["station_note"] == STATION_NOTE_NO_PATHS


def test_delivered_spread_names_a_flat_axis_and_never_advises_on_it():
    """An axis the source has no extent on (a disc's own axis, a flat box's
    thin side) is named in words and never advised on, as the static source
    check skips a zero extent; an axis with some extent under the advisory
    still is."""
    from ion_gym.physics.stats import delivered_spread_parts
    # the Einzel case: a disc across x, wide in r
    line, adv = delivered_spread_parts({"x": 0.0, "r": 17.92}, 0.1)
    assert line == ("delivered spread: x none (every ion born at one x) · "
                    "r 17.92 cells @ 0.1 mm/gu")
    assert adv is None
    # a narrow disc: r really under the advisory still fires, x never does
    _line, adv = delivered_spread_parts({"x": 0.0, "r": 0.27}, 0.1)
    assert adv is not None and adv.startswith("axis r below")
    # a flat 3-D box: its thin side named, the two narrow sides advised
    line, adv = delivered_spread_parts({"x": 0.52, "y": 0.91, "z": 0.0}, 0.5)
    assert "z none (every ion born at one z)" in line
    assert adv is not None and adv.startswith("axis x, y below")


def test_station_hits_at_one_instant_give_no_width(flown):
    """Two hits at one instant (one ion's path counted twice): the time
    kept, no FWHM or R, the engine's reason; two distinct times keep all
    three (as before)."""
    from ion_gym.physics.stats import stations_markdown
    from ion_gym.viz.viz_core import STATION_ONE_INSTANT, station_stats
    spec, cols = flown.spec, list(flown.build.cols)
    trajs = [r.traj for r in flown.results if r.index < 3]   # the 100 Da
    (twin,) = station_stats(spec, [trajs[0], trajs[0]], cols)
    (lone,) = station_stats(spec, trajs[:1], cols)
    assert twin["n_hit"] == 2 and twin["reason"] == STATION_ONE_INSTANT
    assert twin["t_us"] == lone["t_us"] and not {"fwhm_ns", "R"} & set(twin)
    assert (f"| 2/2 | {twin['t_us']:.3f} | - | - | _{STATION_ONE_INSTANT}_ |"
            in stations_markdown([twin]))
    (pair,) = station_stats(spec, trajs[:2], cols)
    assert pair["fwhm_ns"] > 0 and np.isfinite(pair["R"])
    assert "reason" not in pair


def test_channel_units_from_the_core_table():
    from ion_gym.io.sim_spec import channel_unit
    assert channel_unit("t") == "us" and channel_unit("vx") == "mm/us"
    assert channel_unit("ke_ev") == "eV" and channel_unit("e_axial") == "V/mm"
    assert channel_unit("nope") is None


def test_traj_series_are_the_recorded_columns(flown):
    out = flown.call("analysis.plot", {"x": "t", "y": "x"})
    run = flown.runs["r"]
    cols = list(run.cols)
    by_ion = {r.index: r for r in run.results}
    assert len(out["series"]) == len(run.results)
    for s in out["series"]:
        tr = np.asarray(by_ion[s.ion].traj)
        assert np.array_equal(s.x, tr[:, cols.index("t")])
        assert np.array_equal(s.y, tr[:, cols.index("x")])
    assert out["x_label"] == "t (us)" and out["y_label"] == "x (mm)"
    assert out["figure"]["data"]


def test_end_mode_reads_the_summary_end_point(flown):
    from ion_gym.physics.ion_envelope import summary_value
    out = flown.call("analysis.plot", {"x": "x", "y": "y", "mode": "end"})
    by_ion = {r.index: r for r in flown.runs["r"].results}
    for s in out["series"]:
        want = summary_value(by_ion[s.ion].summary, "x_end")
        if want is not None:
            assert s.x[0] == want


def test_mass_filter_and_refusals(flown):
    from ion_gym.viz.viz_core import mz_key
    out = flown.call("analysis.plot", {"x": "t", "y": "x",
                                       "masses": [mz_key(322.0)]})
    assert out["series"] and {s.mz for s in out["series"]} == {322.0}
    with pytest.raises(CommandRefused, match="matched no ions"):
        flown.call("analysis.plot", {"x": "t", "y": "x",
                                     "masses": [mz_key(55.0)]})
    with pytest.raises(CommandRefused, match="not plottable"):
        flown.call("analysis.plot", {"x": "t", "y": "nope"})
    with pytest.raises(CommandRefused, match="'mode' must be one of"):
        flown.call("analysis.plot", {"x": "t", "y": "x", "mode": "pie"})
    with pytest.raises(CommandRefused, match="'scheme' must be one of"):
        flown.call("analysis.plot", {"x": "t", "y": "x", "scheme": "nope"})


@pytest.fixture(scope="module")
def flown_bare():
    """The toy lens flown recording only the base channels."""
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=2, seed=4)
    d["integration"]["record_channels"] = []
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 2, "name": "b"})
    return s


def test_hotspots(flown, flown_bare):
    with pytest.raises(CommandRefused, match="no ke_ev"):
        flown_bare.call("analysis.hotspots", {"threshold_ev": 1.0})
    # vacuum deck: no bath, so no default threshold
    with pytest.raises(CommandRefused):
        flown.call("analysis.hotspots", {})
    out = flown.call("analysis.hotspots", {"threshold_ev": 1.0})
    assert out["basis"] == "user-set" and out["threshold_ev"] == 1.0
    assert out["n_hot"] >= 0 and out["map"]["values"].size
    with pytest.raises(CommandRefused, match="cell_mm"):
        flown.call("analysis.hotspots", {"threshold_ev": 1.0,
                                         "cell_mm": 0.0})
    # a floor that is not a kinetic energy refuses by name, with the range
    with pytest.raises(CommandRefused, match="'threshold_ev' .Hot above. "
                                             "must be finite and at least 0 "
                                             "eV, got nan"):
        flown.call("analysis.hotspots", {"threshold_ev": float("nan")})
    with pytest.raises(CommandRefused, match="must be at least 0 eV, got "
                                             "-1.0"):
        flown.call("analysis.hotspots", {"threshold_ev": -1.0})


def test_invalid_analysis_inputs_refuse_by_name(flown):
    # a transmitted fate that is not a fate code was a 500 (the core's
    # ValueError); a percentile outside 0 to 100 was computed
    with pytest.raises(CommandRefused, match="'transmitted_fate' .* must be "
                                             "a fate code, got -99; the "
                                             "codes are -1 .unknown"):
        flown.call("analysis.stats", {"transmitted_fate": -99})
    for bad in (150.0, -1.0, float("nan")):
        with pytest.raises(CommandRefused, match="'tail_pctl' .Tail-fit "
                                                 "from. must be .*from 0 to "
                                                 "100"):
            flown.call("analysis.thermal", {"tail_pctl": bad})
    # a bin count below 1 was numpy's ValueError (a 500)
    with pytest.raises(CommandRefused, match="'bins' .Bins. must be at "
                                             "least 1, got 0"):
        flown.call("analysis.thermal", {"bins": 0})


def test_thermal_matches_the_core_and_refuses_mixed_species(flown):
    from ion_gym.physics.ion_envelope import summary_value
    from ion_gym.physics.traj_stats import thermal_assessment
    from ion_gym.viz.viz_core import mz_key
    with pytest.raises(CommandRefused, match="2 species"):
        flown.call("analysis.thermal", {"masses": [mz_key(100.0),
                                                   mz_key(322.0)]})
    out = flown.call("analysis.thermal", {"masses": [mz_key(322.0)]})
    assert out["mass_choice"] == "selected"
    run = flown.runs["r"]
    ions = [r for r in run.results
            if summary_value(r.summary, "mz") == 322.0
            and r.traj is not None and len(r.traj)]
    want = thermal_assessment(flown.spec, ions, list(run.cols))
    assert out["n_assessed"] == len(ions) and out["mass_da"] == 322.0
    assert out["bath_K"] is None                   # vacuum deck
    np.testing.assert_equal(out["report"], want["report"])   # NaN == NaN
    assert "figure" in out or "figure_error" in out or out["no_motion"]


def test_thermal_without_masses_takes_the_mass_with_most_ions(flown):
    from ion_gym.viz.viz_core import most_ions_mass, run_mass_counts
    counts = run_mass_counts(flown.runs["r"].results)
    assert len(counts) == 2
    want = most_ions_mass(counts)
    out = flown.call("analysis.thermal", {})
    assert out["mass_choice"] == "most ions"
    assert out["mass_key"] == want and float(want) == out["mass_da"]
    assert out["n_assessed"] <= counts[want]
    assert out["mass_counts"] == counts
    if "figure" in out:
        assert out["mass_label"] in out["figure"]["layout"]["title"]["text"]
        assert "most ions" in out["figure"]["layout"]["title"]["text"]


def test_most_ions_mass_breaks_a_tie_on_the_lowest_mass():
    from ion_gym.viz.viz_core import most_ions_mass
    assert most_ions_mass({"100": 2, "322": 2, "50": 1}) == "100"
    assert most_ions_mass({"322": 3, "100": 2}) == "322"
    with pytest.raises(ValueError, match="no ion"):
        most_ions_mass({})


def test_thermal_with_one_mass_in_the_run(flown_bare):
    out = flown_bare.call("analysis.thermal", {})
    assert out["mass_choice"] == "the run's only mass"


def test_hotspots_mass_selection(flown):
    from ion_gym.viz.viz_core import mz_key, run_mass_counts
    counts = run_mass_counts(flown.runs["r"].results)
    every = flown.call("analysis.hotspots", {"threshold_ev": 1.0})
    assert every["species"] == "all species" and every["masses"] == []
    k = mz_key(322.0)
    one = flown.call("analysis.hotspots", {"threshold_ev": 1.0,
                                           "masses": [k]})
    assert one["masses"] == [k] and one["n_ions"] == counts[k]
    assert one["species"] in one["summary"]
    # the map's empty cells are NaN in a float array, so the map has a
    # wire form (an object array with None in it had none)
    from ion_gym.web import protocol as P
    P.encode(one, P.ArrayStore())
    assert every["n_ions"] == sum(counts.values())
    with pytest.raises(CommandRefused, match="matched no ions"):
        flown.call("analysis.hotspots", {"threshold_ev": 1.0,
                                         "masses": [mz_key(55.0)]})


def test_hotspots_on_r_z_follow_the_radial_choice(flown):
    """On the toy r-z lens each record lies where the views draw it: under
    'signed' (the default) at its own recorded y, the section's metal
    mirrored about the axis; under 'r' at r = sqrt(y² + z²) on the half
    plane r >= 0. The map's cells are the records' own binning, so a cell
    below the axis holds only records whose own y is negative: no record
    is mirrored or copied."""
    from ion_gym.io.records import TrajRecord
    from ion_gym.viz.viz_core import hotspot_cells
    run = flown.runs["r"]
    recs = [TrajRecord(x.traj, list(run.cols)) for x in run.results
            if x.traj is not None and len(x.traj)]
    axial = np.concatenate([r["x"] for r in recs])
    y = np.concatenate([r["y"] for r in recs])
    rad = np.hypot(y, np.concatenate([r["z"] for r in recs]))
    ke = np.concatenate([r["ke_ev"] for r in recs])
    # the check is not vacuous: records on both sides, and not mirror images
    assert (y < 0).any() and (y > 0).any() and y.min() != -y.max()

    def cells(v):
        c = hotspot_cells(axial, v, ke, cell_mm=0.12)
        i, j = np.nonzero(np.isfinite(c["ke_max"]))
        ye = c["y_edges"]
        return np.sort(0.5 * (ye[j] + ye[j + 1])), np.sort(c["ke_max"][i, j])

    for radial, v, name in (("signed", y, "x"), ("r", rad, "r")):
        out = flown.call("analysis.hotspots", {"threshold_ev": 0.0,
                                               "radial": radial})
        assert out["radial"] == radial
        (t,) = out["tables"]
        assert t["columns"][1]["label"] == name
        # every cell is the binning of the records' own coordinate
        want_v, want_ke = cells(v)
        np.testing.assert_allclose(np.sort(t["data"]["v"]), want_v)
        np.testing.assert_array_equal(np.sort(t["data"]["ke_max_ev"]),
                                      want_ke)
        # the map spans the records' own extent: under 'signed' it ends
        # below the axis at the lowest recorded y, not at -max(y)
        ve = out["map"]["v_edges"]
        assert np.isclose(ve[0], v.min()) and np.isclose(ve[-1], v.max())
        # the metal is the View's section, asked with the map's radial
        assert out["map"]["metal"]["radial"] == radial
        if radial == "r":
            assert v.min() >= 0


@pytest.fixture(scope="module")
def quad_flown():
    """The toy 3-D quadrupole, solved and flown (two ions)."""
    d = toy_decks.deck("xyz_rf")
    d["source"].update(n_ions=2, seed=4)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("field.solve")
    s.execute("fly.run", {"workers": 1, "name": "q"})
    return s


def _values(v):
    """A figure dict's 1-D array: a typed array ({dtype, bdata}) decoded,
    or a list with None (a gap) as NaN."""
    import base64
    if isinstance(v, dict):
        return np.frombuffer(base64.b64decode(v["bdata"]), dtype=v["dtype"])
    return np.array([np.nan if a is None else a for a in v], float)


def test_hotspots_map_on_the_chosen_plane(quad_flown):
    """The hot-spot plane: the map's axes are the view's channels, named
    by the engine; the metal is that view's (view.scene's id, drawn by the
    View); the note says the cell is a maximum over every point of the axis
    the plane leaves out, a projection, not a slice; the default is the
    deck's first view; refusals by name."""
    from ion_gym.io.records import TrajRecord
    s = quad_flown
    run = s.runs["q"]
    recs = [TrajRecord(r.traj, list(run.cols)) for r in run.results
            if r.traj is not None and len(r.traj)]
    first = s.call("analysis.hotspots", {"threshold_ev": 0.0})
    xy = s.call("analysis.hotspots", {"threshold_ev": 0.0, "plane": "xy"})
    assert first["plane"] == "zx" and first["plane_choice"] == \
        "the deck's first view"
    assert xy["plane"] == "xy" and xy["plane_label"] == "x–y end-on"
    for out, (h, v, along) in ((first, ("z", "x", "y")),
                               (xy, ("x", "y", "z"))):
        m = out["map"]
        assert (m["hover"]["h"], m["hover"]["v"]) == (
            dict(name=h, unit="mm"), dict(name=v, unit="mm"))
        for key, ch in (("h_edges", h), ("v_edges", v)):
            got = np.concatenate([r[ch] for r in recs])
            assert np.isclose(m[key][0], got.min())
            assert np.isclose(m[key][-1], got.max())
        assert m["metal"] == dict(m["metal"], view=out["plane"], drawn=True,
                                  reason=None, radial=None)
        assert (f"over every {along} (a projection onto the "
                f"{out['plane_label']} plane, not a slice)") in out["note"]
    with pytest.raises(CommandRefused, match="'plane' must be one of"):
        s.call("analysis.hotspots", {"threshold_ev": 0.0, "plane": "ab"})
    with pytest.raises(CommandRefused, match="hot-spot planes are"):
        s.call("analysis.hotspots", {"threshold_ev": 0.0, "plane": "zr"})


def test_hotspot_map_block_words_limit_and_capture(quad_flown):
    """The map block: every cell's maximum as hotspot_cells
    bins it, v rows by h columns, NaN where no point was recorded, on the
    cells' edges; the floor and the hottest; hot_extent the box of the cells
    at or above the floor (None, and no_hot saying so, when none is); the
    scale the tokens' scales.hotspot per mode, titled by the table's column;
    the summary and the note in the engine's words; a binning over
    HOTSPOT_MAX_CELLS refused with the count and the smallest cell that
    fits; Capture a PNG of the frame, its file named."""
    from ion_gym.io.records import TrajRecord
    from ion_gym.viz.theme import MODES, hotspot_scale
    from ion_gym.viz.viz_core import HOTSPOT_MAX_CELLS, hotspot_cells
    s = quad_flown
    run = s.runs["q"]
    recs = [TrajRecord(r.traj, list(run.cols)) for r in run.results
            if r.traj is not None and len(r.traj)]
    z, x, ke = (np.concatenate([r[c] for r in recs])
                for c in ("z", "x", "ke_ev"))
    want = hotspot_cells(z, x, ke, cell_mm=0.12)
    # a floor on a cell's own value: that cell is hot (at or above)
    seen = np.sort(want["ke_max"][np.isfinite(want["ke_max"])])
    floor = float(seen[seen.size // 2])
    out = s.call("analysis.hotspots", {"threshold_ev": floor})
    m = out["map"]
    np.testing.assert_array_equal(m["h_edges"], want["x_edges"])
    np.testing.assert_array_equal(m["v_edges"], want["y_edges"])
    np.testing.assert_array_equal(m["values"],
                                  want["ke_max"].T.astype(np.float32))
    assert np.isnan(m["values"]).any() and m["values"].dtype == np.float32
    assert m["floor_ev"] == floor
    assert m["hottest_ev"] == float(np.nanmax(want["ke_max"]))
    i, j = np.nonzero(want["ke_max"] >= floor)
    assert m["hot_extent"] == [want["x_edges"][i.min()],
                               want["x_edges"][i.max() + 1],
                               want["y_edges"][j.min()],
                               want["y_edges"][j.max() + 1]]
    b = m["hot_extent"]
    pad = [(b[1] - b[0]) / 2, (b[3] - b[2]) / 2]
    assert m["open_frame"] == [b[0] - pad[0], b[1] + pad[0], b[2] - pad[1],
                               b[3] + pad[1]]
    assert m["n_hot"] == out["n_hot"] == i.size and m["no_hot"] is None
    assert m["scale"]["stops"] == hotspot_scale()["stops"]
    assert set(m["scale"]["stops"]) == set(MODES)
    assert m["scale"]["title"] == m["legend"]["title"] == "Max KE (eV)"
    assert out["tables"][0]["columns"][2]["label"] == m["scale"]["label"]
    assert out["summary"].startswith(f"{i.size:,} hot cells of "
                                     f"{int(np.isfinite(m['values']).sum()):,}"
                                     f" holding a sample · floor ")
    assert "cell 0.12 mm asked, " in out["summary"]
    assert out["note"].startswith("Each cell: the highest kinetic energy any "
                                  "recorded point reached in it, over every y")
    assert "figure" not in out
    none = s.call("analysis.hotspots", {"threshold_ev": 1e9})["map"]
    assert none["hot_extent"] is None and none["n_hot"] == 0
    assert none["no_hot"].startswith("no cell reached the floor")
    with pytest.raises(CommandRefused, match=(
            f"more than the map's {HOTSPOT_MAX_CELLS:,}; the smallest cell "
            f"that fits is ")):
        s.call("analysis.hotspots", {"threshold_ev": floor, "cell_mm": 1e-4})
    cap = s.call("analysis.hotspots", {"threshold_ev": floor, "capture": {
        "frame": m["extent"], "theme": "dark", "paths": True}})
    assert cap["data"][:8] == b"\x89PNG\r\n\x1a\n"
    assert cap["filename"] == "q_hotspots_zx.png"
    assert cap["n_bytes"] == len(cap["data"])
    with pytest.raises(CommandRefused, match="capture frame"):
        s.call("analysis.hotspots", {"threshold_ev": floor,
                                     "capture": {"frame": [1, 0, 0, 1]}})


def test_plot_defaults_t_axial_and_grouping_by_run(flown, flown_bare):
    out = flown.call("analysis.plot", {})
    # the toy r-z lens: the axial coordinate (z in its views) is recorded
    # as x
    assert (out["x"], out["y"], out["group"]) == ("t", "x", "mass")
    assert set(out["defaults"]) == {"group", "y"}
    assert "axial coordinate" in out["defaults"]["y"]
    assert out["x_label"] == "t (us)" and out["y_label"] == "x (mm)"
    # an explicit value is always obeyed, and is not reported as a default
    out = flown.call("analysis.plot", {"x": "x", "y": "z", "group": "ion"})
    assert (out["x"], out["y"], out["group"]) == ("x", "z", "ion")
    assert set(out["defaults"]) == set()
    assert flown_bare.call("analysis.plot", {})["group"] == "ion"


@pytest.mark.parametrize("kind,want", [("rz", "x"), ("planar", "z"),
                                       ("volume", "z")])
def test_default_y_is_the_view_tables_axial_channel(kind, want):
    """The plot's default y is the axis every view of the deck kind draws
    horizontal: z on screen, recorded as x on r-z and z otherwise."""
    from ion_gym.viz import view_scene as VS
    row = VS.axial_row(kind)
    assert row.channel == want and row.name == "z" and row.axial
    assert all(v.h == row for v in VS.axis_table(kind)["views"]
               if v.h is not None and v.h.axial)


def test_a_stored_run_is_analysed_against_the_deck_it_flew():
    """The toy r-z lens flown in vacuum, then edited (gas on, the centre
    tube at 7 V, one other mass, a 3-D deck loaded): hotspots' default
    floor, thermal's bath and title, impact's declared masses, and the
    plot's default y and derived radius still read the deck the run flew.
    With the run's provenance removed, each reads the loaded deck and says
    so."""
    from ion_gym.io.sim_spec import SimSpec
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=2, seed=4, mz_list=[100.0, 322.0])
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 1, "name": "r"})
    flown = SimSpec.from_dict(json.loads(json.dumps(d)))
    s.execute("gas.set", {"enabled": True, "P_torr": 1.0})
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 7.0})
    s.execute("source.set", {"mz_list": [55.0]})
    live = s.spec
    assert live.drive_summary() != flown.drive_summary()
    # the flight was in vacuum: no default floor, though the deck has gas now
    with pytest.raises(CommandRefused, match="vacuum"):
        s.call("analysis.hotspots", {})
    th = s.call("analysis.thermal", {})
    assert th["bath_K"] is None and "deck_note" not in th
    title = th["figure"]["layout"]["title"]["text"]
    assert flown.drive_summary() in title
    assert live.drive_summary() not in title
    imp = s.call("analysis.impact", {"figure": False})
    assert imp["declared_masses"] == [100.0, 322.0]
    assert "deck_note" not in imp
    # another kind of deck loaded beside the run: the plot's y stays the
    # flown r-z deck's axial channel, and a derived radius is about the
    # flown deck's axis
    radius = s.call("analysis.plot", {"name": "r", "y": "radius"})["series"]
    s.execute("deck.load_json", {"text": json.dumps(toy_decks.deck(
        "xyz_rf"))})
    assert "r" in s.runs
    assert s.call("analysis.plot", {"name": "r"})["y"] == "x"
    again = s.call("analysis.plot", {"name": "r", "y": "radius"})["series"]
    assert len(again) == len(radius) > 0
    for a, b in zip(again, radius):
        np.testing.assert_array_equal(a.y, b.y)
    # a run that records no deck it flew: the loaded deck, said
    s.runs["r"].provenance = None
    p = s.call("analysis.plot", {"name": "r"})
    assert p["y"] == "z" and "does not record the deck" in p["deck_note"]
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("gas.set", {"enabled": True, "P_torr": 1.0})
    s.runs["r"].provenance = None
    hot = s.call("analysis.hotspots", {"name": "r"})
    assert "300 K" in hot["basis"] and "deck_note" in hot
    assert s.call("analysis.thermal", {"name": "r"})["bath_K"] == 300.0
    assert "deck_note" in s.call("analysis.impact", {"name": "r",
                                                     "figure": False})


def test_run_mass_counts_are_the_recorded_masses():
    from ion_gym.physics.ensemble_driver import IonResult
    from ion_gym.viz.viz_core import run_mass_counts
    res = [IonResult(index=0, traj=None, summary={"mz": 556.0}),
           IonResult(index=1, traj=None, summary={"mz": 100.0}),
           IonResult(index=2, traj=None, summary={"mz": 556.0}),
           IonResult(index=3, traj=None, summary={})]
    assert run_mass_counts(res) == {"100": 1, "556": 2}
    assert list(run_mass_counts(res)) == ["100", "556"]   # ascending mass


def test_impact_hits_are_the_core_hits(flown):
    from ion_gym.physics.stations import impact_hits
    run = flown.runs["r"]
    want = impact_hits(flown.spec, list(run.cols), run.results)
    out = flown.call("analysis.impact", {"figure": False})
    assert out["hits"] == want
    assert out["surfaces"] == sorted({h["station"] for h in want})
    if want:
        fig = flown.call("analysis.impact", {})
        assert fig["station"] == out["surfaces"][0]
        assert fig["n_hits"] == sum(1 for h in want
                                    if h["station"] == fig["station"])
        assert fig["figure"]["data"]
    with pytest.raises(CommandRefused):
        flown.call("analysis.impact", {"station": "no such surface"})


def test_thermal_and_impact_series_follow_the_scheme(flown, flown_bare):
    """thermal: the x, y and z histograms take the scheme's first three
    colors, the T_slope curve its fourth, the reference curves the text
    color. impact: one color per declared mass from the scheme; with one
    species the points take its first color and the histogram its third.
    hotspots draws a continuous map and takes no scheme."""
    from ion_gym.viz.theme import DEFAULT_MODE, scheme_colors, tokens
    from ion_gym.viz.viz_core import mz_key
    text = tokens(DEFAULT_MODE)["colors"]["text"]
    for scheme in ("okabe_ito", "deep"):
        c = scheme_colors(scheme)
        th = flown.call("analysis.thermal", {"masses": [mz_key(322.0)],
                                             "scheme": scheme})["figure"]
        bars = [t["marker"]["color"] for t in th["data"]
                if t["type"] == "bar"]
        assert bars == [c[0], c[0], c[1], c[1], c[2], c[2]], scheme
        curves = {t["name"]: t["line"]["color"] for t in th["data"]
                  if t["type"] == "scatter"}
        assert curves == {"Gaussian @ T_var": text, "M-B @ T_var": text,
                          "M-B @ T_slope": c[3]}, scheme
        mixed = flown.call("analysis.impact", {"scheme": scheme})["figure"]
        by_mass = {t["name"].split(" Da")[0]: t["marker"]["color"]
                   for t in mixed["data"]}
        assert by_mass == {"100": c[0], "322": c[1]}, scheme
        one = flown_bare.call("analysis.impact", {"scheme": scheme})
        assert [t["marker"]["color"] for t in one["figure"]["data"]] == \
            [c[0], c[2]], scheme
    import dataclasses

    from ion_gym.engine.commands.analysis import Hotspots
    assert "scheme" not in {f.name for f in dataclasses.fields(Hotspots)}


def _fig_json(fig):
    from plotly.utils import PlotlyJSONEncoder
    return json.dumps(fig, cls=PlotlyJSONEncoder, sort_keys=True)


def test_figures_carry_the_ion_gym_template_in_any_process(flown,
                                                           monkeypatch):
    """Each command's figure is the same whatever the process's Plotly
    default template is, and carries the ion_gym (light) template."""
    import plotly.io as pio

    from ion_gym.viz.theme import plotly_template
    from ion_gym.viz.viz_core import mz_key
    calls = [("analysis.plot", {"x": "t", "y": "x"}),
             ("analysis.thermal", {"masses": [mz_key(322.0)]})]
    if flown.call("analysis.impact", {"figure": False})["hits"]:
        calls.append(("analysis.impact", {}))
    want_template = _fig_json(plotly_template("light").to_plotly_json())
    seen = {}
    for default in ("plotly", "plotly_dark", "none"):
        monkeypatch.setattr(pio.templates, "default", default)
        for name, args in calls:
            out = flown.call(name, args)
            if "figure" not in out:      # thermal: no motion, or an error
                assert out.get("no_motion") or out.get("figure_error")
                continue
            assert _fig_json(out["figure"]["layout"]["template"]) == \
                want_template, f"{name} under {default!r}"
            seen.setdefault(name, set()).add(_fig_json(out["figure"]))
    assert seen and all(len(v) == 1 for v in seen.values()), \
        {k: len(v) for k, v in seen.items()}


def test_every_result_carries_one_notes_list_provenance_first(flown):
    """plot, hotspots, thermal and impact each
    carry `notes` ({text, tone, about, label}): a run that does not record
    its deck says so first, in the warn tone ('Not the flown deck'), then
    what was drawn ('Drawn'); the old keys stay beside them; a note is
    about one of NOTE_ABOUT, refused otherwise."""
    from ion_gym.engine.commands.analysis import (NOTE_ABOUT, result_note,
                                                  result_notes)
    from ion_gym.viz.viz_core import mz_key
    run = flown.runs["r"]
    kept = run.provenance
    run.provenance = None
    try:
        outs = {"analysis.plot": flown.call("analysis.plot", {"name": "r"}),
                "analysis.hotspots": flown.call(
                    "analysis.hotspots", {"name": "r", "threshold_ev": 1.0}),
                "analysis.thermal": flown.call(
                    "analysis.thermal", {"name": "r",
                                         "masses": [mz_key(322.0)]}),
                "analysis.impact": flown.call("analysis.impact",
                                              {"name": "r"})}
    finally:
        run.provenance = kept
    for name, out in outs.items():
        notes = out["notes"]
        olds = [out[k] for k in ("deck_note", "charge_note") if k in out]
        assert olds and [n["text"] for n in notes[:len(olds)]] == olds, name
        for n in notes[:len(olds)]:
            assert (n["about"], n["tone"], n["label"]) == (
                "provenance", "warn", "Not the flown deck"), name
    hot = outs["analysis.hotspots"]["notes"]
    assert dict(text=outs["analysis.hotspots"]["note"], tone="info",
                about="drawn", label="Drawn") in hot
    # a run that records no deck: no metal is drawn, said last, as a warning
    assert hot[-1]["about"] == "not_drawn" and hot[-1]["tone"] == "warn"
    assert hot[-1]["text"].startswith("No metal drawn: run 'r' records no "
                                      "deck it flew")
    # with the deck recorded, no provenance note
    assert not [n for n in flown.call("analysis.plot", {})["notes"]
                if n["about"] == "provenance"]
    assert result_notes(("a", None, "a"), ("b",)) == [
        result_note("a", "provenance"), result_note("b", "drawn")]
    assert set(NOTE_ABOUT) == {"provenance", "drawn", "not_drawn"}
    with pytest.raises(ValueError, match="about one of"):
        result_note("x", "elsewhere")


def test_tables_are_the_figures_own_numbers(flown):
    """Each table names its columns with their
    units; the hot-spot table is every cell holding a sample of the map's
    own binning (hotspot_cells), hot as n_hot counts; Thermal's estimators
    are the report's, its bins the histograms the figure draws; Impact's
    rows are the hits on the surface drawn, each mass as its species; the
    plot names its series' columns. A table whose columns differ in length
    is refused."""
    from ion_gym.engine.commands.analysis import result_table
    from ion_gym.physics.stations import HIT_COLUMNS
    from ion_gym.viz.viz_core import mz_key
    hot = flown.call("analysis.hotspots", {"threshold_ev": 1.0})
    (t,) = hot["tables"]
    # (the toy r-z lens under the default radial choice: signed x)
    assert [(c["label"], c["unit"]) for c in t["columns"]] == [
        ("z", "mm"), ("x", "mm"), ("Max KE", "eV"), ("Hot", None)]
    # the map's cells as the map sends them (v rows by h columns)
    grid = np.asarray(hot["map"]["values"], float)
    want = np.sort(grid[np.isfinite(grid)]).astype(np.float32)
    np.testing.assert_array_equal(
        np.sort(t["data"]["ke_max_ev"]).astype(np.float32), want)
    assert t["n_rows"] == want.size
    assert f"{want.size:,} of {grid.size:,} cells" in t["caption"]
    # a floor inside the map's range: hot exactly where n_hot counts
    floor = float(want[want.size // 2])
    mid = flown.call("analysis.hotspots", {"threshold_ev": floor})
    (tm,) = mid["tables"]
    flags = np.asarray(tm["data"]["hot"]) == "yes"
    assert 0 < flags.sum() < flags.size
    assert flags.sum() == mid["n_hot"]
    np.testing.assert_array_equal(
        flags, np.asarray(tm["data"]["ke_max_ev"]) >= floor)

    th = flown.call("analysis.thermal", {"masses": [mz_key(322.0)]})
    est, bins = th["tables"]
    assert est["data"]["axis"] == ["x", "y", "z"]
    for i, ax in enumerate("xyz"):
        row = th["report"][ax] or {}
        assert est["data"]["T_var"][i] == row.get("T_var")
        assert est["data"]["n"][i] == row.get("n")
    bars = [tr for tr in th["figure"]["data"] if tr["type"] == "bar"]
    got = np.asarray(bins["data"]["count"])
    np.testing.assert_array_equal(
        got, np.concatenate([_values(b["y"]) for b in bars]))
    np.testing.assert_allclose(
        bins["data"]["center"], np.concatenate([_values(b["x"])
                                                for b in bars]))
    assert set(bins["data"]["unit"]) == {"mm/us", "eV"}

    imp = flown.call("analysis.impact", {})
    (h,) = imp["tables"]
    assert [c["key"] for c in h["columns"]] == [k for k, *_ in HIT_COLUMNS]
    mine = [x for x in imp["hits"] if x["station"] == imp["station"]]
    assert h["n_rows"] == len(mine) == imp["n_hits"]
    assert h["data"]["t_us"] == [x["t_us"] for x in mine]
    assert set(h["data"]["mz"]) <= {"100 Da, 1+", "322 Da, 1+"}
    assert "tables" not in flown.call("analysis.impact", {"figure": False})

    plot = flown.call("analysis.plot", {"x": "t", "y": "x"})
    assert [(c["key"], c["label"], c["unit"])
            for c in plot["series_columns"]] == [
        ("ion", "Ion", None), ("mz", "Mass", "Da"), ("fate", "Fate", None),
        ("x", "t", "us"), ("y", "x", "mm")]
    hist = flown.call("analysis.plot", {"x": "t", "mode": "hist"})
    assert [c["key"] for c in hist["series_columns"]][-1] == "x"
    with pytest.raises(ValueError, match="differ in length"):
        result_table("t", "T", "", [("a", "A", None), ("b", "B", None)],
                     dict(a=[1, 2], b=[1]))


def test_table_values_that_do_not_exist_are_none_not_nan(flown):
    """result_table's contract: None where a value does not exist. An
    estimator that gives no number (NaN, any float type) is None in
    Thermal's estimators; a number stays; the tables of a real thermal
    result hold no NaN."""
    import math

    from ion_gym.engine.commands.analysis import (THERMAL_ESTIMATOR_COLUMNS,
                                                  _thermal_estimators)
    report = {"x": {"T_var": 12.5, "T_slope": float("nan"), "n": 7,
                    "drift": False},
              "y": None,
              "z": {"T_var": np.float32("nan"), "T_slope": np.inf, "n": 7}}
    est = _thermal_estimators(report)["data"]
    assert est["T_var"] == [12.5, None, None]
    assert est["T_slope"] == [None, None, None]
    assert est["n"] == [7, None, 7]
    from ion_gym.viz.viz_core import mz_key
    th = flown.call("analysis.thermal", {"masses": [mz_key(322.0)]})
    for k, _label, _unit in THERMAL_ESTIMATOR_COLUMNS:
        assert not any(isinstance(v, float) and math.isnan(v)
                       for v in th["tables"][0]["data"][k]), k


def test_analysis_queries_are_not_recorded(flown):
    n = len(flown.history)
    flown.call("analysis.plot", {"x": "t", "y": "x"})
    flown.call("analysis.impact", {"figure": False})
    assert len(flown.history) == n
