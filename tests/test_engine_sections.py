"""Section commands and edit_commands.

Pinned here:
  * every field of every section command can be set, and each command's
    declared pipeline stage holds (the session raises if a command changes
    an earlier stage than it declares, so this also pins which stage each
    section really feeds: bounds are flight settings, not field input);
  * edit_commands turns the live deck into an edited copy exactly: the
    commands it returns, applied through the session, leave the two decks
    with identical JSON;
  * a call naming no field, an unknown group or electrode, a non-finite
    number, and a number outside the range the deck itself refuses
    (n_ions, temperature_k, dt_ns, gas T_k) refuse by name.
"""
import copy
import json
from pathlib import Path

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.commands.sections import SECTIONS, edit_commands

ROOT = Path(__file__).resolve().parent.parent
QUAD3D = ROOT / "examples" / "quadrupole_stl_rods_full_3-d.json"
EINZEL = ROOT / "examples" / "einzel_round_r-z.json"


def _session(path):
    s = Session()
    s.execute("deck.load", {"path": str(path)})
    return s


def _sample(field, t, current):
    """A value of the field's type that differs from `current`."""
    if t is bool:
        return not bool(current)
    if t is int:
        return int(current or 0) + 1
    if t is float:
        return float(current or 0.0) + 0.5
    if t is list:
        base = list(current or [0.0, 0.0, 0.0])
        return [float(v) + 0.25 if isinstance(v, (int, float)) else v
                for v in base] if base else [1.0]
    return current                      # strings: chosen per field below


STRINGS = {"distribution": "box", "gas": "He", "sigma_model": "fixed",
           "model": "sds", "name": "renamed", "notes": "edited",
           "field_method": "plain_gradient", "channel_dtype": "float32",
           "waveform": "square", "interp": "linear", "mode": "add",
           "axis": "z"}
SKIP = {
    # types the sample rule cannot build meaningfully: lists of names, and
    # membership that needs a declared ladder
    "record_channels", "rf_groups", "dc_group", "dc_index",
    # a table drive needs t and V of equal length; set together below
    "table_t_us", "table_v",
}


@pytest.mark.parametrize("name", sorted(SECTIONS))
def test_every_field_sets_and_the_declared_stage_holds(name):
    from ion_gym.io.sim_spec import DCGroupSpec
    s = _session(QUAD3D)
    if name == "drive.set_dc_group":
        s.spec.geometry.dc_groups = [DCGroupSpec(name="L", v_in=1.0,
                                                 v_out=2.0)]
    path, key, _inv, _doc, fields = SECTIONS[name]
    obj = s.spec
    for part in [p for p in path.split(".") if p]:
        obj = getattr(obj, part)
    if key:
        obj = obj[0]
    for f, t, _u in fields:
        if f in SKIP:
            continue
        cur = getattr(obj, f)
        val = STRINGS.get(f) if t is str else _sample(f, t, cur)
        args = {f: val}
        if key:
            args[key] = getattr(obj, key)
        s.execute(name, args)             # raises if the stage is earlier
        got = getattr(obj, f)
        assert got == val, (name, f, got, val)


def test_edit_commands_reproduce_an_edited_copy():
    s = _session(QUAD3D)
    edited = copy.deepcopy(s.spec)
    edited.source.ke_lo, edited.source.mz_list = 3.0, [200.0, 400.0]
    edited.source.seed = 77
    edited.integration.dt_ns = 2.5
    edited.bounds.x_max_on, edited.bounds.x_max = True, 9.0
    edited.name = "edited deck"
    g = edited.geometry
    g.rf_groups[0].amplitude_v += 10.0
    g.electrodes[1].dc = 4.5
    cmds = edit_commands(s.spec, edited)
    names = [c for c, _ in cmds]
    assert "source.set" in names and "drive.set_dc" in names
    for c, a in cmds:
        s.execute(c, a)
    assert json.loads(s.spec.to_json()) == json.loads(edited.to_json())
    assert edit_commands(s.spec, edited) == []      # nothing left


def test_structural_edits_round_trip():
    from ion_gym.io.sim_spec import DCGroupSpec, RFGroupSpec, StationSpec
    s = _session(QUAD3D)
    s.spec.geometry.dc_groups = [DCGroupSpec(name="OLD", v_in=1.0,
                                             v_out=1.0)]
    s.spec.stations = [StationSpec(name="gone", axis="z", pos_mm=5.0,
                                   on_hit="pass")]
    edited = copy.deepcopy(s.spec)
    g = edited.geometry
    g.rf_groups.append(RFGroupSpec(name="RFC", frequency_hz=1e6,
                                   amplitude_v=30.0))
    g.electrodes[0].rf_groups = ["RFC"]
    g.dc_groups = []
    edited.stations = [StationSpec(name="DET", axis="z", pos_mm=100.0,
                                   on_hit="splat",
                                   window={"x": [-1.0, 1.0]})]
    cmds = edit_commands(s.spec, edited)
    names = [c for c, _ in cmds]
    assert names.index("drive.add_group") < names.index("electrode.assign")
    assert names[-1] in ("drive.remove_dc_group", "drive.remove_group")
    for c, a in cmds:
        s.execute(c, a)
    assert json.loads(s.spec.to_json()) == json.loads(edited.to_json())


def test_section_refusals():
    s = _session(EINZEL)
    with pytest.raises(CommandRefused, match="names no field"):
        s.execute("source.set", {})
    with pytest.raises(CommandRefused, match="no rf_group 'nope'"):
        s.execute("drive.set_group", {"name": "nope", "amplitude_v": 1.0})
    with pytest.raises(CommandRefused, match="no electrode 'nope'"):
        s.execute("electrode.assign", {"name": "nope", "rf_groups": []})
    with pytest.raises(CommandRefused, match="must be finite"):
        s.execute("source.set", {"ke_lo": float("nan")})
    with pytest.raises(CommandRefused, match="must be a number"):
        s.execute("source.set", {"ke_lo": "fast"})
    # a value the deck refuses at the flight refuses at the setter, by
    # name, with the range (each was accepted, then refused by fly.run)
    for cmd, args, words in (
            ("source.set", {"n_ions": -1}, "'n_ions' .* at least 1, got -1"),
            ("source.set", {"temperature_k": -10.0},
             "'temperature_k' .* at least 0 K, got -10.0"),
            ("integration.set", {"dt_ns": -1.0},
             "'dt_ns' .Time step. must be more than 0 ns, got -1.0"),
            ("gas.set", {"T_k": -5.0}, "'T_k' .* more than 0 K, got -5.0")):
        before = s.spec.to_json()
        with pytest.raises(CommandRefused, match=words):
            s.execute(cmd, args)
        assert s.spec.to_json() == before


# ------------------------------------------------------------- stations
def test_station_set_adds_replaces_and_reads_back():
    from ion_gym.engine import REGISTRY
    s = _session(EINZEL)
    n0 = len(s.spec.stations or [])
    out = s.execute("station.set", {
        "name": "slit", "kind": "aperture_plate", "axis": "x",
        "pos_mm": 120.0, "window": {"y": [-2, 2], "z": [-3.0, 3.0]}})
    assert out == {"station": {"name": "slit", "kind": "aperture_plate",
                               "on_hit": None, "axis": "x", "pos_mm": 120.0,
                               "window": {"y": [-2.0, 2.0],
                                          "z": [-3.0, 3.0]}},
                   "replaced": False}
    st = s.spec.stations[-1]
    assert len(s.spec.stations) == n0 + 1 and st.window["y"] == [-2.0, 2.0]
    out = s.execute("station.set", {"name": "slit", "kind": "detect",
                                    "on_hit": "pass", "axis": "x",
                                    "pos_mm": 130.0})
    assert out["replaced"] and len(s.spec.stations) == n0 + 1
    assert s.spec.stations[-1].window == {} and not s.spec.validate()
    # deck.values reads a row back; the setter given it changes nothing
    v = s.call("deck.values", {"command": "station.set", "name": "slit"})
    assert v["values"] == {"kind": "detect", "on_hit": "pass", "axis": "x",
                           "pos_mm": 130.0, "window": {}}
    before = s.spec.to_json()
    s.execute("station.set", dict(v["values"], name="slit"))
    assert s.spec.to_json() == before
    # the schema carries the enums and units
    p = REGISTRY.json_schema("station.set")["properties"]
    assert p["kind"]["enum"] == ["detect", "impact_plane", "aperture_plate"]
    # an aperture plate's window is its opening, named by the engine
    assert p["window"]["x-label-when"] == {
        "kind": {"aperture_plate": "Opening"}}
    assert p["on_hit"]["enum"] == ["pass", "splat", None]
    assert p["axis"]["enum"] == ["x", "y", "z"]
    assert p["pos_mm"]["x-unit"] == p["window"]["x-unit"] == "mm"
    assert REGISTRY.json_schema("station.set")["required"] == [
        "name", "kind", "axis", "pos_mm"]


@pytest.mark.parametrize("args,match", [
    ({"kind": "detect", "on_hit": None}, "requires on_hit='pass'"),
    ({"kind": "impact_plane", "on_hit": "pass"}, "on_hit is detect-only"),
    ({"kind": "aperture_plate", "on_hit": "pass"}, "on_hit is detect-only"),
    ({"kind": "aperture"}, "'kind' must be one of"),
    ({"on_hit": "absorb"}, "'on_hit' must be one of"),
    ({"axis": "r"}, "'axis' must be one of"),
    ({"window": {"x": [0.0, 1.0]}}, "window axis 'x' invalid for a x-plane"),
    ({"window": {"q": [0.0, 1.0]}}, "window axis 'q' invalid"),
    ({"window": {"y": [1.0, -1.0]}}, r"window\[y\] must be \[lo, hi\] "
                                     r"with lo < hi"),
    ({"window": {"y": [1.0, 1.0]}}, "with lo < hi"),
    ({"window": {"y": [1.0]}}, r"window\['y'\] must be \[lo, hi\] in mm"),
    ({"window": {"y": ["a", "b"]}}, "two numbers"),
    # the deck key is `window`; the old help's `windows` is not an argument
    ({"windows": {"y": [-1.0, 1.0]}}, r"unknown argument\(s\) \['windows'\]"),
    # the old deck-form argument is gone
    ({"station": {"name": "d"}}, r"unknown argument\(s\) \['station'\]"),
])
def test_station_set_refuses_by_name(args, match):
    s = _session(EINZEL)
    before = s.spec.to_json()
    base = {"name": "d", "kind": "detect", "on_hit": "splat", "axis": "x",
            "pos_mm": 100.0}
    with pytest.raises(CommandRefused, match=match):
        s.execute("station.set", dict(base, **args))
    assert s.spec.to_json() == before


@pytest.mark.parametrize("cmd,arg,form,bad", [
    ("drive.add_group", "group",
     {"name": "RFC", "amplitude_v": 5.0, "frequency_hz": 1e6,
      "phse_deg": 90.0}, "phse_deg"),
    ("drive.add_dc_group", "group",
     {"name": "lad2", "v_in": 1.0, "v_out": 0.0, "mdoe": "add"}, "mdoe"),
])
def test_deck_form_commands_refuse_an_unknown_key_by_name(cmd, arg, form,
                                                          bad):
    """drive.add_group and drive.add_dc_group take their object in its
    deck form; a key the object does not have refuses
    by name and changes nothing (toy r-z RF stack), the same form without
    it is accepted, and a deck FILE with that key still loads, with a
    warning."""
    from tests.support import toy_decks
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(toy_decks.deck("rz_rf"))})
    before = s.spec.to_json()
    with pytest.raises(CommandRefused, match=rf"unknown key\(s\) \['{bad}'\]"):
        s.execute(cmd, {arg: form})
    assert s.spec.to_json() == before
    s.execute(cmd, {arg: {k: v for k, v in form.items() if k != bad}})
    d = toy_decks.deck("rz_rf")
    d["geometry"]["rf_groups"][0]["phse_deg"] = 90.0
    with pytest.warns(UserWarning, match="phse_deg"):
        s.execute("deck.load_json", {"text": json.dumps(d)})
