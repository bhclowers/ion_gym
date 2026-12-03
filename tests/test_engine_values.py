"""deck.values, group membership in one step, travelling waves, and DC
ladder numbering by position.

  * deck.values reads, for every setter, the deck's current value of each
    argument; running the setter with those values changes nothing, on
    every example deck that loads (members of a 'set'-mode ladder are the
    one refusal: their DC belongs to the ladder);
  * drive.set_group_members / drive.set_dc_members set a group's whole
    membership in one undoable step; the DC ladder they make resolves to
    the same voltages as the equivalent electrode.assign calls;
  * drive.build_tw makes exactly the deck the core builder makes;
    drive.retune_tw and drive.reverse_tw change exactly the wave's groups
    and undo in one step; drive.list_tw reads the wave back;
  * drive.autonumber_dc numbers a ladder by the axial position of its
    solve masks;
  * each refuses by name what does not line up.
"""
import warnings
from pathlib import Path

import pytest

import ion_gym.engine.commands  # noqa: F401  (registers the commands)
from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.commands.sections import SETTERS
from ion_gym.io.sim_spec import SimSpec
from tests.support import toy_decks

EX = Path(__file__).resolve().parent.parent / "examples"
DECKS = sorted(EX.rglob("*.json"))
FUNNEL = EX / "ion_funnel_rz.json"
DRIFT = EX / "drift_tube_mason_schamp.json"
SLIM = EX / "slim_surround_mini_3-d_native_shapes.json"
KEY = {"drive.set_dc": "electrode", "drive.retune_tw": "prefix"}


def _session(deck=None):
    s = Session()
    if deck is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            s.execute("deck.load", {"path": str(deck)})
    return s


def _resolved(spec):
    """The deck with its ladder members' derived DC written: what any
    ladder edit leaves (a member's DC is derived, never authored, and a
    deck file may carry it rounded)."""
    ref = SimSpec.from_json(spec.to_json())
    ref.resolve_dc_groups()
    return ref.to_dict()


def _names(s, cmd):
    g = s.spec.geometry
    if cmd in ("drive.set_dc", "electrode.assign"):
        return [e.name for e in g.electrodes]
    if cmd in ("drive.set_group", "drive.set_group_members"):
        return [x.name for x in g.rf_groups]
    if cmd in ("drive.set_dc_group", "drive.set_dc_members"):
        return [x.name for x in g.dc_groups]
    if cmd == "drive.retune_tw":
        return [t["prefix"] for t in s.call("drive.list_tw")[
            "travelling_waves"]]
    if cmd == "station.set":
        return [x.name for x in s.spec.stations or []]
    return [None]


def _loads(p):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            spec = SimSpec.from_json(str(p))
    except (ValueError, OSError):
        return False
    return not spec.validate()


@pytest.mark.parametrize("deck", [p for p in DECKS if _loads(p)],
                         ids=lambda p: p.stem)
def test_values_then_setter_changes_nothing(deck):
    s = _session(deck)
    checked = 0
    for cmd in SETTERS:
        for nm in _names(s, cmd):
            v = s.call("deck.values", {"command": cmd, "name": nm})
            assert v["command"] == cmd and v["name"] == nm
            assert not any(k.startswith("clear_") for k in v["values"])
            args = {k: x for k, x in v["values"].items() if x is not None}
            if not args:
                continue                  # nothing set: the setter refuses
            if nm is not None:
                args[KEY.get(cmd, "name")] = nm
            before = _resolved(s.spec)
            if cmd == "drive.set_dc":
                e = next(x for x in s.spec.geometry.electrodes
                         if x.name == nm)
                grp = next((g for g in s.spec.geometry.dc_groups
                            if g.name == e.dc_group), None)
                if grp is not None and grp.mode == "set":
                    with pytest.raises(CommandRefused, match="mode 'set'"):
                        s.execute(cmd, args)
                    continue
            s.execute(cmd, args)
            assert _resolved(s.spec) == before, (cmd, nm)
            checked += 1
    assert checked


def test_values_refusals():
    with pytest.raises(CommandRefused, match="deck.values: no deck"):
        _session().call("deck.values", {"command": "gas.set"})
    s = _session(FUNNEL)
    with pytest.raises(CommandRefused, match="'command' must be one of"):
        s.call("deck.values", {"command": "deck.load"})
    with pytest.raises(CommandRefused, match="give its name"):
        s.call("deck.values", {"command": "drive.set_group"})
    with pytest.raises(CommandRefused, match="sets no named object"):
        s.call("deck.values", {"command": "gas.set", "name": "x"})
    with pytest.raises(CommandRefused, match="no rf_group 'nope'"):
        s.call("deck.values", {"command": "drive.set_group", "name": "nope"})
    with pytest.raises(CommandRefused, match="no electrode 'nope'"):
        s.call("deck.values", {"command": "drive.set_dc", "name": "nope"})
    with pytest.raises(CommandRefused, match="no traveling wave"):
        s.call("deck.values", {"command": "drive.retune_tw", "name": "TW"})
    with pytest.raises(CommandRefused, match="no station 'nope'"):
        s.call("deck.values", {"command": "station.set", "name": "nope"})
    v = s.call("deck.values", {"command": "gas.set"})["values"]
    assert v["P_torr"] == s.spec.collisions.P_torr          # Torr, as set


# ------------------------------------------------------------ membership
def test_set_group_members_in_one_undoable_step():
    s = _session(FUNNEL)
    els = [e.name for e in s.spec.geometry.electrodes]
    before_all = s.spec.to_json()
    old = s.call("deck.values", {"command": "drive.set_group_members",
                                 "name": "RFA"})["values"]["electrodes"]
    rfb = {e.name: list(e.rf_groups) for e in s.spec.geometry.electrodes}
    want = [n for n in els if n not in old][:2] + old[:1]
    out = s.execute("drive.set_group_members",
                    {"name": "RFA", "electrodes": want})
    members = [n for n in els if n in want]
    assert out == dict(group="RFA", members=members,
                       added=[n for n in members if n not in old],
                       removed=[n for n in old if n not in want])
    for e in s.spec.geometry.electrodes:
        assert ("RFA" in e.rf_groups) == (e.name in want)
        assert [g for g in e.rf_groups if g != "RFA"] == \
            [g for g in rfb[e.name] if g != "RFA"]
    assert s.call("deck.values", {"command": "drive.set_group_members",
                                  "name": "RFA"})["values"]["electrodes"] \
        == members
    s.execute("session.undo")
    assert s.spec.to_json() == before_all
    s.execute("drive.set_group_members", {"name": "RFA", "electrodes": []})
    assert not any("RFA" in e.rf_groups for e in s.spec.geometry.electrodes)


def test_set_dc_members_matches_electrode_assign():
    a, b = _session(DRIFT), _session(DRIFT)
    old = a.call("deck.values", {"command": "drive.set_dc_members",
                                 "name": "ladder"})["values"]["electrodes"]
    base = min(e.dc_index for e in a.spec.geometry.electrodes
               if e.dc_group == "ladder")
    new = list(reversed(old))[:-3]          # reorder, and three leave
    before = a.spec.to_json()
    out = a.execute("drive.set_dc_members", {"name": "ladder",
                                             "electrodes": new})
    assert out["members"] == new and out["added"] == []
    assert out["removed"] == [n for n in old if n not in new]
    for e in [n for n in old if n not in new]:
        b.execute("electrode.assign", {"name": e, "clear_dc_group": True,
                                       "clear_dc_index": True})
    for i, e in enumerate(new):
        b.execute("electrode.assign", {"name": e, "dc_group": "ladder",
                                       "dc_index": base + i})
    # the ladder resolves to the same voltages; an electrode that left
    # keeps a DC no ladder sets any more: here the one it had in the
    # ladder, where one-at-a-time assigns leave whatever their order gave
    left = set(old) - set(new)
    da, db = a.spec.to_dict(), b.spec.to_dict()
    for d in (da, db):
        for e in d["geometry"]["electrodes"]:
            if e["name"] in left:
                e.pop("dc")
    assert da == db
    assert [e.dc for e in a.spec.geometry.electrodes if e.name in new] == \
        [e.dc for e in b.spec.geometry.electrodes if e.name in new]
    assert a.call("deck.values", {"command": "drive.set_dc_members",
                                  "name": "ladder"})["values"]["electrodes"] \
        == new
    a.execute("session.undo")
    assert a.spec.to_json() == before


def test_set_dc_members_refusals():
    s = _session(DRIFT)
    with pytest.raises(CommandRefused, match="no dc_group 'nope'"):
        s.execute("drive.set_dc_members", {"name": "nope",
                                           "electrodes": []})
    with pytest.raises(CommandRefused, match=r"no electrode\(s\) \['x'\]"):
        s.execute("drive.set_dc_members", {"name": "ladder",
                                           "electrodes": ["x", "ring_01"]})
    with pytest.raises(CommandRefused, match="named more than once"):
        s.execute("drive.set_dc_members", {
            "name": "ladder", "electrodes": ["ring_01", "ring_01"]})
    with pytest.raises(CommandRefused, match="needs at least 2 members"):
        s.execute("drive.set_dc_members", {"name": "ladder",
                                           "electrodes": ["ring_01"]})
    s.execute("drive.add_dc_group", {"group": {
        "name": "rail", "v_in": 1.0, "v_out": 1.0, "uniform": True}})
    with pytest.raises(CommandRefused, match="belong to another DC ladder"):
        s.execute("drive.set_dc_members", {"name": "rail",
                                           "electrodes": ["ring_01"]})
    # a uniform group may have no member
    s.execute("drive.set_dc_members", {"name": "rail", "electrodes": []})
    with pytest.raises(CommandRefused, match="no deck is loaded"):
        _session().execute("drive.set_group_members",
                           {"name": "RFA", "electrodes": []})
    with pytest.raises(CommandRefused, match="no rf_group 'nope'"):
        _session(FUNNEL).execute("drive.set_group_members",
                                 {"name": "nope", "electrodes": []})


# ------------------------------------------------------- travelling waves
LADDER = ["tw1", "tw2", "tw3", "tw4", "tw5", "tw6", "tw7", "tw8"]


def test_build_tw_equals_the_core_builder_and_lists_back():
    from ion_gym.io.sim_spec import build_travelling_wave
    s = _session(SLIM)
    ref = SimSpec.from_json(s.spec.to_json())
    out = s.execute("drive.build_tw", {
        "electrodes": LADDER, "n_phases": 4, "waveform": "square",
        "electrodes_up": 1, "frequency_hz": 30e3, "amplitude_v": 5.0,
        "offset_v": 5.0, "prefix": "PH"})
    # the builder's empty step moves the wave from the first electrode
    # toward the last: -360/4 (sim_spec.tw_step_first_to_last)
    build_travelling_wave(ref, LADDER, 4, frequency_hz=30e3, amplitude_v=5.0,
                          waveform="square", duty=0.25, offset_v=5.0,
                          phase_step_deg=-90.0, prefix="PH")
    assert s.spec.to_dict() == ref.to_dict()
    assert out["groups"] == ["PH0", "PH1", "PH2", "PH3"]
    tw = {t["prefix"]: t for t in s.call("drive.list_tw")[
        "travelling_waves"]}
    ph = tw["PH"]
    assert ph["electrodes"] == LADDER and ph["n_phases"] == 4
    assert (ph["waveform"], ph["electrodes_up"], ph["duty"]) == \
        ("square", 1, 0.25)
    assert (ph["frequency_hz"], ph["amplitude_v"], ph["offset_v"]) == \
        (30e3, 5.0, 5.0)
    assert ph["phase_step_deg"] == -90.0 and ph["not_recoverable"] == {}
    assert ph["members"]["PH0"] == ["tw1", "tw5"]
    # the deck's own wave (groups TW1..TW8) reads back too
    assert tw["TW"]["n_phases"] == 8 and tw["TW"]["electrodes"] == LADDER
    # a rebuild from what was listed makes the same deck
    again = SimSpec.from_json(s.spec.to_json())
    s.execute("drive.build_tw", {
        "electrodes": ph["electrodes"], "n_phases": ph["n_phases"],
        "waveform": ph["waveform"], "electrodes_up": ph["electrodes_up"],
        "frequency_hz": ph["frequency_hz"], "amplitude_v": ph["amplitude_v"],
        "offset_v": ph["offset_v"], "phase_step_deg": ph["phase_step_deg"],
        "prefix": "PH"})
    assert s.spec.to_dict() == again.to_dict()


def test_list_tw_says_what_it_cannot_recover():
    s = _session(SLIM)
    s.execute("drive.set_group", {"name": "TW3", "amplitude_v": 9.0})
    s.execute("electrode.assign", {"name": "tw1", "rf_groups": ["TW2"]})
    tw = s.call("drive.list_tw")["travelling_waves"][0]
    assert tw["amplitude_v"] is None
    assert "differ" in tw["not_recoverable"]["amplitude_v"]
    assert tw["electrodes"] is None and "electrodes" in tw["not_recoverable"]


def _wave(s, prefix):
    return {t["prefix"]: t for t in s.call("drive.list_tw")[
        "travelling_waves"]}[prefix]


def test_list_tw_says_which_electrode_the_wave_moves_toward():
    """By the core's rule (sim_spec.tw_heading): a step between 0 and 180
    deg moves the wave toward the first ladder electrode, one between 180
    and 360 toward the last; reverse_tw swaps them."""
    s = _session(SLIM)
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 4,
                                 "prefix": "PH", "phase_step_deg": -90.0})
    ph = _wave(s, "PH")
    assert (ph["toward"], ph["toward_why"]) == (LADDER[-1], None)
    s.execute("drive.reverse_tw", {"prefix": "PH"})
    ph = _wave(s, "PH")
    assert ph["phase_step_deg"] == 90.0
    assert (ph["toward"], ph["toward_why"]) == (LADDER[0], None)
    s.execute("drive.reverse_tw", {"prefix": "PH"})
    assert _wave(s, "PH")["toward"] == LADDER[-1]
    # the builder's empty step moves the wave away from the first
    # electrode, toward the last
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 4,
                                 "prefix": "PH"})
    assert _wave(s, "PH")["toward"] == LADDER[-1]


def test_the_shipped_slim_wave_moves_toward_tw8():
    """The shipped SLIM mini deck's wave is stepped -45 deg, so it moves
    toward the ladder's last electrode, tw8 (+x)."""
    tw = _wave(_session(SLIM), "TW")
    assert tw["phase_step_deg"] == -45.0
    assert (tw["toward"], tw["toward_why"]) == ("tw8", None)


@pytest.mark.parametrize("step", [0.0, 180.0, -180.0, 360.0])
def test_list_tw_gives_no_direction_for_a_standing_pattern(step):
    """A two-group standing pattern is not a wave: it is listed in
    not_waves, with a note, never in travelling_waves."""
    s = _session(SLIM)
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 2,
                                 "prefix": "PH", "phase_step_deg": step})
    listed = s.call("drive.list_tw")
    assert "PH" not in [t["prefix"] for t in listed["travelling_waves"]]
    ph = {t["prefix"]: t for t in listed["not_waves"]}["PH"]
    assert ph["toward"] is None
    assert "standing pattern" in ph["toward_why"]
    assert "not as a traveling wave" in ph["note"]


def test_list_tw_gives_no_direction_without_a_step_or_an_order():
    s = _session(SLIM)
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 4,
                                 "prefix": "PH"})
    s.execute("drive.set_group", {"name": "PH2", "phase_deg": 10.0})
    ph = _wave(s, "PH")
    assert ph["phase_step_deg"] is None and ph["toward"] is None
    assert "no single phase step" in ph["toward_why"]
    s.execute("session.undo")
    s.execute("electrode.assign", {"name": "tw1", "rf_groups": ["PH2"]})
    ph = _wave(s, "PH")
    assert ph["electrodes"] is None and ph["toward"] is None
    assert "ladder order is not known" in ph["toward_why"]


def test_tw_heading_rule():
    from ion_gym.io.sim_spec import tw_heading
    assert tw_heading(45.0) == (-1, None)
    assert tw_heading(-45.0) == (+1, None)
    assert tw_heading(315.0) == (+1, None)
    assert tw_heading(405.0) == (-1, None)
    for still in (0.0, 180.0, 540.0, -360.0, 180.0 + 1e-12):
        heading, why = tw_heading(still)
        assert heading is None and "standing pattern" in why
    assert tw_heading(None)[0] is None
    # square waves take the phase as sin does; a table wave ignores it
    assert tw_heading(-45.0, "square") == (+1, None)
    heading, why = tw_heading(45.0, "table")
    assert heading is None and "does not read the phase" in why
    heading, why = tw_heading(45.0, None)
    assert heading is None and "waveforms differ" in why
    with pytest.raises(ValueError, match="unknown waveform"):
        tw_heading(45.0, "triangle")


def test_list_tw_gives_no_direction_for_groups_that_differ():
    s = _session(SLIM)
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 4,
                                 "prefix": "PH"})
    s.execute("drive.set_group", {"name": "PH1", "frequency_hz": 1e3})
    ph = _wave(s, "PH")
    assert ph["toward"] is None and "frequencies differ" in ph["toward_why"]


@pytest.mark.parametrize("args,match", [
    ({"n_phases": 1}, "n_phases must be >= 2"),
    ({"electrodes": ["tw1"]}, "at least 2 ladder electrodes"),
    ({"electrodes": ["tw1", "nope"]}, "not in the geometry: nope"),
    ({"electrodes": ["tw1", "tw1"]}, "named more than once"),
    ({"electrodes_up": 4}, r"outside 1\.\.3"),
    ({"electrodes_up": 0}, r"outside 1\.\.3"),
    ({"waveform": "sin", "electrodes_up": 1}, "square wave only"),
    ({"waveform": "table"}, "table needs"),
    ({"prefix": ""}, "non-empty"),
    ({"prefix": "PH1"}, "ends in a digit"),
    ({"prefix": "RF"}, r"also matches group\(s\) \['RFA', 'RFB'\]"),
    ({"prefix": "TW", "replace_existing": False}, "already exist"),
])
def test_build_tw_refusals(args, match):
    s = _session(SLIM)
    before = s.spec.to_json()
    base = {"electrodes": LADDER, "n_phases": 4, "prefix": "PH"}
    with pytest.raises(CommandRefused, match=match):
        s.execute("drive.build_tw", dict(base, **args))
    assert s.spec.to_json() == before


def test_retune_and_reverse_change_only_the_wave_and_undo_in_one_step():
    s = _session(SLIM)
    s.execute("drive.build_tw", {"electrodes": LADDER, "n_phases": 4,
                                 "prefix": "PH", "electrodes_up": 2})
    before = s.spec.to_dict()
    s.execute("drive.retune_tw", {"prefix": "PH", "amplitude_v": 7.0,
                                  "electrodes_up": 3})
    for g0, g1 in zip(before["geometry"]["rf_groups"],
                      s.spec.to_dict()["geometry"]["rf_groups"]):
        if g0["name"].startswith("PH"):
            assert g1 == dict(g0, amplitude_v=7.0, duty=0.75)
        else:
            assert g1 == g0
    assert s.spec.to_dict()["geometry"]["electrodes"] == \
        before["geometry"]["electrodes"]
    s.execute("session.undo")
    assert s.spec.to_dict() == before
    s.execute("drive.reverse_tw", {"prefix": "PH"})
    for g0, g1 in zip(before["geometry"]["rf_groups"],
                      s.spec.to_dict()["geometry"]["rf_groups"]):
        want = (dict(g0, phase_deg=-g0["phase_deg"])
                if g0["name"].startswith("PH") else g0)
        assert g1 == want
    s.execute("session.undo")
    assert s.spec.to_dict() == before
    s.execute("drive.reverse_tw", {"prefix": "PH"})
    s.execute("drive.reverse_tw", {"prefix": "PH"})
    assert s.spec.to_dict() == before
    with pytest.raises(CommandRefused, match="names no value"):
        s.execute("drive.retune_tw", {"prefix": "PH"})
    with pytest.raises(CommandRefused, match="no RF group starts with 'QQ'"):
        s.execute("drive.retune_tw", {"prefix": "QQ", "amplitude_v": 1.0})
    with pytest.raises(CommandRefused, match="no groups with prefix 'QQ'"):
        s.execute("drive.reverse_tw", {"prefix": "QQ"})
    with pytest.raises(CommandRefused, match="square wave only"):
        s.execute("drive.retune_tw", {"prefix": "PH", "waveform": "sin",
                                      "electrodes_up": 1})


# ----------------------------------------------------------- autonumber
# These two solve a field, so they run on toy decks (tests/support/
# toy_decks.py): the r-z RF stack's DC ladder 'ladder', and the planar
# quadrupole's rods.
def test_autonumber_dc_by_axial_position(tmp_path):
    s = _session(toy_decks.write("rz_rf", tmp_path))
    with pytest.raises(CommandRefused, match="no field has been built"):
        s.execute("drive.autonumber_dc", {"name": "ladder"})
    s.execute("field.solve", {})
    members = [e.name for e in s.spec.geometry.electrodes
               if e.dc_group == "ladder"]
    # scramble the numbers, then number by position
    for i, n in enumerate(reversed(members)):
        s.execute("electrode.assign", {"name": n, "dc_index": 100 + i})
    before = s.spec.to_json()
    out = s.execute("drive.autonumber_dc", {"name": "ladder"})
    z = [m["axial_mm"] for m in out["members"]]
    assert z == sorted(z) and len(set(z)) == len(z)
    assert [m["dc_index"] for m in out["members"]] == list(
        range(1, len(members) + 1))
    by = {e.name: e.dc_index for e in s.spec.geometry.electrodes}
    assert all(by[m["electrode"]] == m["dc_index"] for m in out["members"])
    # v_in lands on the lowest axial position
    first = next(e for e in s.spec.geometry.electrodes
                 if e.name == out["members"][0]["electrode"])
    assert first.dc == s.spec.geometry.dc_groups[0].v_in
    s.execute("session.undo")
    assert s.spec.to_json() == before
    with pytest.raises(CommandRefused, match="no DC ladder 'nope'"):
        s.execute("drive.autonumber_dc", {"name": "nope"})
    # a deck loaded at another pitch: its raster has not run (pending), so
    # the masks built are not its own
    import json
    d = json.loads(s.spec.to_json())
    d["geometry"]["mm_per_gu"] = 2 * d["geometry"]["mm_per_gu"]
    s.execute("deck.load_json", {"text": json.dumps(d)})
    with pytest.raises(CommandRefused, match="the raster is pending"):
        s.execute("drive.autonumber_dc", {"name": "ladder"})


def test_autonumber_dc_refuses_an_xy_cross_section(tmp_path):
    s = _session(toy_decks.write("planar_rf", tmp_path))
    s.execute("drive.add_dc_group", {"group": {
        "name": "rail", "v_in": 1.0, "v_out": 1.0, "uniform": True}})
    s.execute("drive.set_dc_members", {"name": "rail",
                                       "electrodes": ["rod_px", "rod_mx"]})
    s.execute("field.solve", {})
    before = s.spec.to_json()
    with pytest.raises(CommandRefused, match="2-D x-y cross-section"):
        s.execute("drive.autonumber_dc", {"name": "rail"})
    assert s.spec.to_json() == before
