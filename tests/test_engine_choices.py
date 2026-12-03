"""Value sets for command arguments: fixed choices and dynamic sources.

  * the registry refuses a value source it does not know, and a field with
    both fixed choices and a source; schema() and json_schema() carry the
    source ("choices_from", "x-choices-from", on a list property itself);
  * deck.choices lists, for every source, exactly the names the commands
    accept: each listed value is accepted and a value outside is refused
    by the command, by name; an empty source says why;
  * the fixed choices are the deck's own constants: a value outside them
    is refused when the arguments are built, and the deck's own check
    refuses it too;
  * deck.advisories returns the deck's advisories as data.
"""
import dataclasses
import warnings
from pathlib import Path

import pytest

import ion_gym.engine.commands  # noqa: F401  (registers the commands)
from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.choices import SOURCES
from ion_gym.engine.registry import REGISTRY, CommandSpec, Registry
from ion_gym.engine.runs import Run

EX = Path(__file__).resolve().parent.parent / "examples"
EINZEL = EX / "einzel_round_r-z.json"
SLIM = EX / "slim_surround_mini_3-d_native_shapes.json"
FUNNEL = EX / "ion_funnel_rz.json"


def _session(deck=None):
    s = Session()
    if deck is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.execute("deck.load", {"path": str(deck)})
    return s


def _sources(s):
    return s.call("deck.choices")["sources"]


def _registry_with(meta):
    @dataclasses.dataclass
    class A:
        x: str = dataclasses.field(default="a",
                                   metadata={"label": "X", **meta})

        def run(self, session):
            return {}

    r = Registry()
    r.register(CommandSpec(name="t.cmd", args_cls=A, invalidates=None,
                           edits_deck=False, doc="T."))
    return r


# ------------------------------------------------------------- registry
def test_registry_refuses_an_unknown_source_by_name():
    with pytest.raises(ValueError, match="choice source 'colours'.*sources"):
        _registry_with({"choices_from": "colours"})
    with pytest.raises(ValueError, match="both fixed choices and a choice"):
        _registry_with({"choices_from": "runs", "choices": ("a",)})


def test_schema_and_json_schema_carry_the_source():
    r = _registry_with({"choices_from": "runs"})
    assert r.schema("t.cmd")["args"][0]["choices_from"] == "runs"
    assert r.json_schema("t.cmd")["properties"]["x"]["x-choices-from"] \
        == "runs"
    # a list argument: on the property itself, not on its items
    p = REGISTRY.json_schema("electrode.assign")["properties"]["rf_groups"]
    assert p["x-choices-from"] == "drive_groups" and "items" not in p
    assert REGISTRY.schema("drive.set_dc")["args"][0]["choices_from"] \
        == "electrodes"
    assert REGISTRY.schema("drive.set_dc")["args"][1]["choices_from"] is None
    # build_args leaves dynamic values to the command
    assert REGISTRY.build_args("drive.set_dc", {
        "electrode": "anything", "volts": 1.0}).electrode == "anything"


def test_every_source_is_used_and_every_annotation_is_a_source():
    used = {a["choices_from"] for n in REGISTRY.names()
            for a in REGISTRY.schema(n)["args"] if a["choices_from"]}
    assert used == set(SOURCES)


def test_every_argument_has_help_text():
    missing = [(n, a["name"]) for n in REGISTRY.names()
               for a in REGISTRY.schema(n)["args"] if not a["doc"].strip()]
    assert not missing


# ------------------------------------------------------------ deck.choices
def test_empty_sources_say_why():
    src = _sources(_session())
    assert list(src) == list(SOURCES)
    for name, v in src.items():
        if name == "cache_keys":
            continue                  # the disk cache, not the session
        assert v["values"] == [] and v["why"], name
    assert src["electrodes"]["why"] == "no deck is loaded"
    assert src["runs"]["why"] == "no stored run"
    assert src["masses"]["counts"] == []
    src = _sources(_session(EINZEL))
    assert src["dc_groups"] == {"values": [],
                                "why": "the deck declares no DC ladder"}
    assert src["runs"]["why"] == "no stored run"
    assert src["electrodes"]["why"] is None


def _accepted(s, cmd, args):
    """None when the command accepts the value (or refuses it for a reason
    other than the name), the refusal text otherwise."""
    try:
        s.execute(cmd, args) if not REGISTRY.get(cmd).query \
            else s.call(cmd, args)
    except CommandRefused as e:
        return str(e)
    return None


def test_deck_names_are_the_names_the_commands_accept():
    s = _session(FUNNEL)
    src = _sources(s)
    spec = s.spec
    assert src["electrodes"]["values"] == [e.name for e in
                                           spec.geometry.electrodes]
    assert src["drive_groups"]["values"] == ["RFA", "RFB"]
    assert src["dc_groups"]["values"] == ["funnel_ladder"]
    for e in src["electrodes"]["values"]:
        assert "no electrode" not in (_accepted(
            s, "drive.set_dc", {"electrode": e, "volts": 0.0}) or "")
    assert "no electrode 'nope'" in _accepted(
        s, "drive.set_dc", {"electrode": "nope", "volts": 0.0})
    for g in src["drive_groups"]["values"]:
        assert _accepted(s, "drive.set_group",
                         {"name": g, "amplitude_v": 10.0}) is None
    assert "no rf_group 'nope'" in _accepted(
        s, "drive.set_group", {"name": "nope", "amplitude_v": 1.0})
    for g in src["dc_groups"]["values"]:
        assert _accepted(s, "drive.set_dc_group",
                         {"name": g, "v_in": 5.0}) is None
    assert "no dc_group 'nope'" in _accepted(
        s, "drive.set_dc_group", {"name": "nope", "v_in": 1.0})
    for sec in src["deck_sections"]["values"]:
        assert _accepted(s, "deck.show", {"section": sec}) is None
    assert "no section 'nope'" in _accepted(s, "deck.show",
                                            {"section": "nope"})
    assert set(src["deck_sections"]["values"]) == set(spec.to_dict())


def test_stations_and_impact_surfaces():
    s = _session(EINZEL)
    src = _sources(s)
    names = [st.name for st in s.spec.stations]
    assert names and src["stations"]["values"] == names
    from ion_gym.physics.stats import enabled_planes
    faces = [lbl for lbl, _a, _v in enabled_planes(s.spec)]
    assert faces
    assert src["impact_surfaces"]["values"] == names + faces
    assert "no station 'nope'" in _accepted(s, "station.remove",
                                            {"name": "nope"})
    assert _accepted(s, "station.remove", {"name": names[0]}) is None
    assert _sources(s)["stations"]["values"] == names[1:]


def test_recordable_channels_follow_the_deck_check():
    from ion_gym.io.sim_spec import OPTIONAL_CHANNELS, RADIAL_CHANNELS
    rz = _sources(_session(EINZEL))["recordable_channels"]["values"]
    assert rz == list(OPTIONAL_CHANNELS)
    s = _session(SLIM)                     # 3-D, no declared axis
    xyz = _sources(s)["recordable_channels"]["values"]
    assert xyz == [c for c in OPTIONAL_CHANNELS if c not in RADIAL_CHANNELS]
    # every offered channel validates; a radial one does not, nor a bogus
    base = list(s.spec.validate())
    s.execute("integration.set", {"record_channels": xyz})
    assert list(s.spec.validate()) == base
    s.execute("integration.set", {"record_channels": ["radius"]})
    assert any("radius" in e for e in s.spec.validate())
    s.execute("integration.set", {"record_channels": ["bogus"]})
    assert any("bogus" in e for e in s.spec.validate())


def test_runs_channels_and_masses_from_the_stored_runs():
    from ion_gym.physics.ensemble_driver import IonResult
    from ion_gym.viz.viz_core import ANALYSIS_DERIVED
    s = _session(EINZEL)
    cols = ("t", "x", "y", "z", "vx", "vy", "vz", "ke_ev")
    res = [IonResult(index=0, traj=None, summary={"mz": 100.0}),
           IonResult(index=1, traj=None, summary={"mz": 556.0}),
           IonResult(index=2, traj=None, summary={})]
    for nm in ("first", "second"):
        s.runs[nm] = Run(name=nm, results=res, flight={}, cols=cols)
    s.active = "second"
    src = _sources(s)
    assert src["runs"] == {"values": ["first", "second"], "why": None}
    assert src["channels"]["values"] == list(cols) + [
        c for c in ANALYSIS_DERIVED if c not in cols]
    assert src["masses"]["values"] == ["100", "556"]
    # each mass with its ion count, in the same order; the ion without a
    # recorded mass is in no count
    assert src["masses"]["counts"] == [1, 1]
    assert "counts" not in src["runs"] and "counts" not in src["channels"]
    for r in src["runs"]["values"]:
        assert _accepted(s, "run.select", {"name": r}) is None
    assert "no run 'nope'" in _accepted(s, "run.select", {"name": "nope"})
    # a channel outside the list is refused by name by analysis.plot
    msg = _accepted(s, "analysis.plot", {"x": "bogus", "y": "x"})
    assert "not plottable" in msg
    for c in src["channels"]["values"]:
        assert "not plottable" not in (_accepted(
            s, "analysis.plot", {"x": c, "y": "x"}) or "")


def test_cache_keys_are_the_cache_entries():
    from ion_gym.io import fa_cache
    src = _sources(_session())
    assert src["cache_keys"]["values"] == [e["key"]
                                          for e in fa_cache.entries()]


def test_travelling_waves_source():
    assert _sources(_session(SLIM))["travelling_waves"]["values"] == ["TW"]
    assert _sources(_session(EINZEL))["travelling_waves"]["values"] == []


# ------------------------------------------------------------ fixed sets
def test_fixed_choices_are_the_deck_constants():
    from ion_gym.io import sim_spec as S
    from ion_gym.physics.ccs import SIGMA_MODELS
    from ion_gym.physics.collision3d import GASES

    def enum(cmd, arg):
        return REGISTRY.schema(cmd)["args"][[
            a["name"] for a in REGISTRY.schema(cmd)["args"]].index(arg)][
            "choices"]
    assert enum("drive.set_group", "waveform") == list(S.RF_WAVEFORMS)
    assert enum("drive.set_group", "interp") == list(S.RF_TABLE_INTERPS)
    assert enum("drive.set_dc_group", "mode") == list(S.DC_GROUP_MODES)
    assert enum("geometry.set_field_method", "field_method") == list(
        S.FIELD_METHODS)
    assert enum("geometry.set_field_method", "channel_dtype") == list(
        S.CHANNEL_DTYPES)
    assert enum("source.set", "distribution") == list(
        S.SOURCE_DISTRIBUTIONS)
    assert enum("gas.set", "model") == list(S.COLLISION_MODELS)
    assert enum("gas.set", "sigma_model") == list(SIGMA_MODELS)
    assert enum("gas.set", "gas") == list(GASES)


@pytest.mark.parametrize("cmd,args,bad", [
    ("drive.set_group", {"name": "RFA"}, ("waveform", "triangle")),
    ("drive.set_group", {"name": "RFA"}, ("interp", "cubic")),
    ("drive.set_dc_group", {"name": "funnel_ladder"}, ("mode", "float")),
    ("geometry.set_field_method", {}, ("field_method", "fancy")),
    ("geometry.set_field_method", {}, ("channel_dtype", "float16")),
    ("source.set", {}, ("distribution", "ring")),
    ("gas.set", {}, ("model", "none")),
    ("gas.set", {}, ("sigma_model", "guess")),
    ("gas.set", {}, ("gas", "SF6")),
])
def test_a_value_outside_the_fixed_set_is_refused(cmd, args, bad):
    s = _session(FUNNEL)
    before = s.spec.to_json()
    with pytest.raises(CommandRefused, match=f"{bad[0]!r} must be one of"):
        s.execute(cmd, dict(args, **{bad[0]: bad[1]}))
    assert s.spec.to_json() == before


def test_the_deck_check_reads_the_same_constants():
    # the constants are what validate() refuses against: a value outside
    # them, written past the command, is refused by the deck too
    s = _session(FUNNEL)
    s.spec.geometry.field_method = "fancy"
    s.spec.geometry.channel_dtype = "float16"
    s.spec.geometry.dc_groups[0].mode = "float"
    s.spec.collisions.model = "none"
    errs = " ".join(s.spec.validate())
    for word in ("field_method", "channel_dtype", "mode must be",
                 "collisions.model"):
        assert word in errs
    g = s.spec.geometry.rf_groups[0]
    g.waveform = "triangle"
    with pytest.raises(ValueError, match="unknown waveform"):
        g.validate()
    g.waveform, g.table_t_us, g.table_v, g.interp = "table", [0.0], [1.0], \
        "cubic"
    with pytest.raises(ValueError, match="interp must be"):
        g.validate()


# --------------------------------------------------------- deck.advisories
def test_deck_advisories_as_data():
    s = _session()
    with pytest.raises(CommandRefused, match="deck.advisories: no deck"):
        s.call("deck.advisories")
    s = _session(SLIM)
    out = s.call("deck.advisories")["advisories"]
    assert [a["text"] for a in out] == list(s.spec.advisories())
    assert out and all(a["level"] == "advisory" for a in out)
