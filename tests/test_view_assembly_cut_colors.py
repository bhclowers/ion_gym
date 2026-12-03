"""The whole assembly drawn as a deck is: Draw, Colors over every stage and
one cut routine, on the toy mixed assembly (tests/support/toy_decks.
mixed_assembly: an r-z lens turned onto world z, then a 3-D quadrupole on
the same axis; opened, not solved).

Pinned here:
  * Draw: As designed the default on the whole assembly, each stage's
    declared bodies sent beside its solved surface; a stage with no
    declared body draws its solved metal and the stamp says MIXED, naming
    it;
  * one DC voltage scale over every electrode of every stage, symmetric
    about 0 V (the same voltage, the same color, across a seam);
  * Each electrode per stage (each stage's eight restart), drive groups
    keyed by stage, picks keyed {stage, choice, key}, a pick naming a stage
    refused on one deck;
  * one cut routine: an r-z stage revolved the whole turn and then cut by
    the world plane (As solved and As designed), the quarter about the
    assembly's axis cut away from every stage;
  * the two world sections through the shared axis, each stage's own
    section placed by its pose, and none where a stage's axis is off it.
Toy decks only, with a temporary cache.
"""
import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import theme
from ion_gym.viz import view_scene as VS
from ion_gym.viz.viz_core import SCHEMATIC
from tests.support import toy_decks

WHOLE = VS.SUBJECT_ASSEMBLY


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _open(iso, doc=None, name="mixed.json"):
    s = Session()
    p = toy_decks.write_assembly(iso, doc or toy_decks.mixed_assembly(), name)
    s.execute("assembly.load", {"path": str(p)})
    return s


def _whole(s, **args):
    return s.call("view.scene", dict(args, subject=WHOLE))


def test_the_whole_assembly_draws_as_designed_and_says_mixed_for_a_stage_with_no_body(iso, monkeypatch):
    s = _open(iso)
    w = _whole(s, cut3d={"axis": "none"})
    d = w["draw"]
    assert d["enabled"] and d["default"] == "as_designed"
    designed = d["stamp_labels"]["as_designed"]
    assert (designed["stamp"], designed["text"]) == (SCHEMATIC,
                                                     VS.DESIGNED_STAMP_TEXT)
    assert d["stamp_labels"]["as_solved"]["text"] == \
        w["stamp_label"]["text"] == "Metal: before solving, 2 stages"
    # each stage's declared bodies beside its solved surface, the r-z lens
    # revolved the whole turn
    lens, quad = w["stage_declared"]
    assert lens is not None and quad is not None
    assert lens["stamp"] == "SCHEMATIC" and quad["stamp"] == "SCHEMATIC"
    for m in w["stage_meshes"]:
        assert m["stamp"] == VS.STAMP_PREVIEW
    assert [x["designed"]["drawn"] for x in w["assembly"]["stages"]] == [
        True, True]
    # a stage with no declared body: its solved metal, the stamp MIXED,
    # naming it and why
    from ion_gym.engine.commands import view as V
    own = V._stage_declared3d

    def none_for_quad(spec, grid, *a):
        if grid.kind == "volume":
            return None, "no electrode has a declared body to draw"
        return own(spec, grid, *a)
    monkeypatch.setattr(V, "_stage_declared3d", none_for_quad)
    w = _whole(s, cut3d={"axis": "none"})
    assert w["stage_declared"][1] is None
    mixed = w["draw"]["stamp_labels"]["as_designed"]
    assert mixed["stamp"] == VS.STAMP_MIXED
    assert mixed["text"].startswith("Metal: declared shapes · 2 quad ")
    assert "2 quad: no electrode has a declared body to draw" in \
        mixed["title"]


def test_one_dc_scale_over_every_stage(iso):
    """The quad's rod_px at +50 V and the lens's centre at +5 V: one scale,
    ±50 V, over both stages; the lens's 5 V fill is the scale at 5 V of
    50, not the top of a scale of its own."""
    s = _open(iso)
    s.execute("assembly.select", {"stage": "quad"})
    s.execute("drive.set_dc", {"electrode": "rod_px", "volts": 50.0})
    w = _whole(s, cut3d={"axis": "none"})
    leg = w["electrode_colors"]["legends"]["dc_voltage"]
    assert (leg["lo_v"], leg["hi_v"]) == (-50.0, 50.0)
    assert leg["title"].endswith(f"one scale over every stage · "
                                 f"{theme.scheme_name('dc')}")
    assert any("1 lens › centre" in m["names"] for m in leg["marks"])
    scale = theme.dc_voltage_scale()
    by = {e["key"]: e for e in w["electrodes"]}
    for key, volts in (("lens › centre", 5.0), ("quad › rod_px", 50.0),
                       ("lens › entrance", 0.0)):
        want = {m: theme.scale_color(scale[m], 0.5 + 0.5 * volts / 50.0)
                for m in theme.MODES}
        got = by[key]["colors"]["dc_voltage"]
        assert {m: got[m] for m in theme.MODES} == want, key
    # 0 V is the neutral on both sides of the seam
    assert by["lens › exit"]["colors"]["dc_voltage"]["light"] == \
        by["quad › rod_mx"]["colors"]["dc_voltage"]["light"]


def test_each_electrode_groups_and_picks_are_keyed_by_stage(iso):
    s = _open(iso)
    w = _whole(s, cut3d={"axis": "none"})
    els = w["electrodes"]
    assert [e["key"] for e in els] == [
        "lens › entrance", "lens › centre", "lens › exit", "quad › rod_px",
        "quad › rod_mx", "quad › rod_py", "quad › rod_my"]
    assert [e["label"] for e in els] == list(range(1, 8))
    assert [x["label_offset"] for x in w["assembly"]["stages"]] == [0, 3]
    # Each electrode: each stage's eight restart in its own order
    assert els[0]["colors"]["each"]["slot"] == 1
    assert els[3]["colors"]["each"]["slot"] == 1
    assert els[3]["colors"]["each"]["light"] == \
        els[0]["colors"]["each"]["light"]
    stages = w["electrode_colors"]["legends"]["each"]["stages"]
    assert [(x["label"], [i["name"] for i in x["items"]]) for x in stages] \
        == [("1 lens", ["entrance", "centre", "exit"]),
            ("2 quad", ["rod_px", "rod_mx", "rod_py", "rod_my"])]
    assert stages[1]["items"][0]["pick_key"] == "rod_px"
    # the drive groups keyed and labeled by stage, slots in flight order
    (rf,) = w["drives"]["dimensions"]
    assert [(g["key"], g["label"], g["slot"], g["stage"], g["pick_key"])
            for g in rf["groups"]] == [
        ("quad › RFA", "2 quad › RFA", 1, "quad", "RFA"),
        ("quad › RFB", "2 quad › RFB", 2, "quad", "RFB")]
    assert els[3]["drives"]["rf_group"] == ["quad › RFA"]
    assert els[0]["drives"]["rf_group"] == []
    # picks keyed {stage, choice, key}: one on the quad's RFA, one on the
    # lens's centre; one naming no stage is left out with a note
    w = _whole(s, cut3d={"axis": "none"}, picks=[
        {"stage": "quad", "choice": "rf_group", "key": "RFA", "slot": 5},
        {"stage": "lens", "choice": "each", "key": "centre", "slot": 3},
        {"choice": "each", "key": "exit", "slot": 2}])
    (rf,) = w["drives"]["dimensions"]
    five = theme.drive_colors(8)[4]
    assert rf["groups"][0]["color"]["light"] == five["light"]
    assert rf["groups"][0]["own"] and not rf["groups"][1]["own"]
    centre = next(e for e in w["electrodes"] if e["key"] == "lens › centre")
    assert centre["colors"]["each"]["own"]
    picks = w["electrode_colors"]["picks"]
    assert picks["counts"] == {"rf_group": 1, "each": 1}
    assert [d["key"] for d in picks["dropped"]] == ["exit"]
    # Show › the quad draws the same memory's pick, named without a stage
    q = s.call("view.scene", {"subject": "quad", "picks": [
        {"choice": "rf_group", "key": "RFA", "slot": 5}]})
    (qrf,) = q["drives"]["dimensions"]
    assert qrf["groups"][0]["color"]["light"] == five["light"]
    # a pick naming a stage draws on the whole assembly only
    with pytest.raises(CommandRefused, match="names its stage on the whole "
                                             "assembly"):
        s.call("view.scene", {"subject": "quad", "picks": [
            {"stage": "quad", "choice": "rf_group", "key": "RFA",
             "slot": 5}]})


def _centroids(mesh):
    p = np.asarray(mesh["positions"], float)
    return p[np.asarray(mesh["index"])].mean(axis=1)


def test_an_rz_stage_is_revolved_the_whole_turn_and_cut_by_the_world_plane(iso):
    """The default plane, world x ≤ 0 through the axis: the r-z lens (its
    deck z runs against world x) is its solved section revolved the whole
    turn and trimmed, closed with its own section (no cap mesh: the cut
    faces carry their electrode), under As solved and As designed; the
    stamp names it revolved from its solved section. The quarter cuts the
    quarter between world x ≥ 0 and y ≥ 0 from both stages."""
    s = _open(iso)
    w = _whole(s)
    c = w["cut3d"]
    assert (c["axis"], c["keep"], c["at_mm"], c["default"]) == (
        "x", "below", 0.0, True)
    lens_cut = c["stages"][0]
    assert lens_cut["side"] == "cut"
    assert "the plane through its axis" in lens_cut["text"]
    assert lens_cut["cut"]["axis"] == "z" and lens_cut["cut"]["keep"] == \
        "above"
    for mesh in (w["stage_meshes"][0], w["stage_declared"][0]):
        z = np.asarray(mesh["positions"], float)[:, 2]
        assert z.min() >= -1e-5 and z.max() > 1.0
        assert mesh["caps"] is None
    # the whole turn, then cut: the lens's half reaches both world y sides
    # of the axis (its own quarter opening would leave one out)
    y = np.asarray(w["stage_meshes"][0]["positions"], float)[:, 1]
    assert y.min() < -1.0 and y.max() > 1.0
    assert "1 lens revolved from its solved section" in \
        w["draw"]["stamp_labels"]["as_solved"]["text"]
    # the quarter: nothing of either stage strictly inside world x > 0,
    # y > 0
    q = _whole(s, opening="quarter")
    assert q["cut3d"]["opening"] == "quarter"
    assert [x["side"] for x in q["cut3d"]["stages"]] == ["opening", "opening"]
    h = toy_decks.PITCH_MM
    for k, key in ((0, "stage_meshes"), (0, "stage_declared"),
                   (1, "stage_declared")):
        M = np.asarray(q["assembly"]["stages"][k]["matrix"], float)
        cw = VS.apply_matrix(M, _centroids(q[key][k]))
        assert not np.any((cw[:, 0] > 1e-5) & (cw[:, 1] > 1e-5)), (k, key)
    M = np.asarray(q["assembly"]["stages"][1]["matrix"], float)
    cw = VS.apply_matrix(M, _centroids(q["stage_meshes"][1]))
    # the quad's solved cells past both planes are taken out at its own
    # nodes: its faces end half a cell past them
    assert not np.any((cw[:, 0] > 0.5 * h + 1e-5) & (cw[:, 1] > 0.5 * h
                                                      + 1e-5))
    # one or the other: the quarter with a plane is refused
    with pytest.raises(CommandRefused, match="not both"):
        _whole(s, opening="quarter", cut3d={"axis": "x", "keep": "below"})


def test_the_world_sections_draw_each_stages_own_section_through_the_axis(iso):
    s = _open(iso)
    w = _whole(s, cut3d={"axis": "none"})
    views = {v["id"]: v for v in w["views"]}
    assert views["zx"]["enabled"] and views["zy"]["enabled"]
    lens_own = s.call("view.scene", {"subject": "lens"})["sections"]["zr"]
    quad_own = s.call("view.scene", {"subject": "quad",
                                     "cut_mm": {"y": 0.0}})["sections"]["zx"]
    lens, quad = w["stage_sections"]["zx"]
    assert np.array_equal(lens["labels"], lens_own["labels"])
    assert lens["extent_mm"] == lens_own["extent_mm"]
    assert np.array_equal(quad["labels"], quad_own["labels"])
    e = quad_own["extent_mm"]
    seam = toy_decks.SEAM_MM
    assert quad["extent_mm"] == [e[0] + seam, e[1] + seam, e[2], e[3]]
    assert np.allclose(quad["runs"], np.asarray(quad_own["runs"]) + [seam, 0])
    # the declared fill placed the same way
    dl, dq = w["stage_declared_sections"]["zx"]
    assert dl["extent_mm"] == lens["extent_mm"]
    assert dq["extent_mm"] == quad["extent_mm"]
    (det,) = w["marks"]["stations"]
    assert (det["axis"], det["pos_mm"]) == ("z", seam
                                            + toy_decks.MIXED_DETECTOR_MM)
    # the quad off the axis: no world section, the reason named
    doc = toy_decks.mixed_assembly()
    doc["stages"][1]["pose"]["offset_mm"][0] += 1.0
    off = _whole(_open(iso, doc, "off.json"), cut3d={"axis": "none"})
    views = {v["id"]: v for v in off["views"]}
    assert not views["zx"]["enabled"]
    assert "does not lie on the assembly's axis" in views["zx"]["reason"]
