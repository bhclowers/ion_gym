"""The View's Show on a staged assembly: the view
commands with a subject, on the two-stage toy assembly
(tests/support/toy_decks.two_stage_assembly: stage 1 'stack' at the
origin, a seam at x = 18 mm, stage 2 'lens2' posed at offset_mm
[18, 0, 0], a translation).

Pinned here, one test per query (its result and its refusals):
  * view.scene with subject 'assembly' draws each stage's own section
    placed by its declared pose (the labels untouched, the extent and the
    outlines moved by the offset), each stage with its own stamp, the seam
    at the declared exit in world coordinates, the axial section and the
    3-D view (each stage's own surface with its matrix); the stages'
    stamps said once in words (stamp_label);
    a stage's name draws that stage in its own frame; the section's
    placement refuses stages of different kinds, a rotation and an
    off-axis offset; field, density and probe refuse the whole assembly in
    the engine's words;
  * view.paths and view.ion with subject 'assembly' draw the last assembly
    flight's paths in world coordinates, continuous across the seam, each
    record with its stage; view.capture draws the same subject; a stage's
    name, once the assembly has flown, draws its part of the flight in its
    own frame (R12 Q3); an edit keeps the paths, stated stale (R12 Q4);
  * the toy mixed assembly (toy_decks.mixed_assembly: the r-z lens turned
    onto world z, then a 3-D quadrupole in a signed frame) is drawn whole
    in 3-D (R12 option B) and in the two world sections through its shared
    axis, its metal and its flight's paths in one frame; one cut routine
    cuts every stage, the r-z lens too.
Toy decks only, with a temporary cache.
"""
import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import view_scene as VS
from tests.support import toy_decks


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _open(iso, **kw):
    s = Session()
    p = toy_decks.write_assembly(iso, toy_decks.two_stage_assembly(**kw),
                                 "two.json")
    s.execute("assembly.load", {"path": str(p)})
    return s


def test_scene_places_each_stage_at_its_pose(iso):
    s = _open(iso)
    whole = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
    own = {n: s.call("view.scene", {"subject": n})["sections"]["zr"]
           for n in ("stack", "lens2")}
    assert s.call("view.scene", {"subject": "stack"})["geometry_id"] == \
        s.call("view.scene", {})["geometry_id"]     # the stage being edited
    placed = whole["stage_sections"]["zr"]
    for sec, name, dx in zip(placed, ("stack", "lens2"),
                             (0.0, toy_decks.SEAM_MM)):
        mine = own[name]
        assert np.array_equal(sec["labels"], mine["labels"])
        assert sec["extent_mm"] == [mine["extent_mm"][0] + dx,
                                    mine["extent_mm"][1] + dx,
                                    *mine["extent_mm"][2:]]
        assert np.allclose(sec["runs"], mine["runs"] + [dx, 0.0])
    stages = whole["assembly"]["stages"]
    assert [(x["label"], x["offset_mm"], x["stamp"]) for x in stages] == [
        ("1 stack", [0.0, 0.0, 0.0], VS.STAMP_PREVIEW),
        ("2 lens2", [toy_decks.SEAM_MM, 0.0, 0.0], VS.STAMP_PREVIEW)]
    (seam,) = whole["marks"]["seams"]
    assert (seam["axis"], seam["at_mm"], seam["label"]) == (
        "x", toy_decks.SEAM_MM, "seam 1 → 2")
    (det,) = whole["marks"]["stations"]
    assert det["pos_mm"] == toy_decks.SEAM_MM + toy_decks.RZ_DETECTOR_MM
    drawn = [v["id"] for v in whole["views"] if v["enabled"]]
    # the whole axial section as before, and the 3-D view (every assembly
    # has one, R12): each stage's own surface, its matrix the translation
    assert drawn == ["zr", "3d"] and whole["views"][0]["label"] == "z–x section"
    assert whole["views"][2]["reason"] == VS.ASSEMBLY_NOT_DRAWN["views"]
    assert whole["views"][0]["extent_mm"][:2] == [
        placed[0]["extent_mm"][0], placed[1]["extent_mm"][1]]
    v3 = whole["views"][3]
    assert not v3["primary"] and v3["extent_mm"][:2] == [
        placed[0]["extent_mm"][0], placed[1]["extent_mm"][1]]
    for x, dx in zip(stages, (0.0, toy_decks.SEAM_MM)):
        assert np.array_equal(x["matrix"], [[1, 0, 0, dx], [0, 1, 0, 0],
                                            [0, 0, 1, 0], [0, 0, 0, 1]])
    # with no cut every stage is whole: an r-z stage's whole revolve, as its
    # own 3-D view draws it with no opening
    whole_uncut = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                                        "cut3d": {"axis": "none"}})
    assert [len(m["index"]) for m in whole_uncut["stage_meshes"]] == [
        len(s.call("view.scene", {"subject": n,
                                  "opening": "none"})["mesh3d"]["index"])
        for n in ("stack", "lens2")]
    # the refusals: no assembly, no such stage, the tools it does not draw,
    # and what the placement cannot draw exactly
    with pytest.raises(CommandRefused, match="needs an open assembly"):
        Session().call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
    with pytest.raises(CommandRefused, match="no stage 'lens3'"):
        s.call("view.scene", {"subject": "lens3"})
    for cmd, what, args in (("view.field", "field", {}),
                            ("view.density", "density", {}),
                            ("view.probe", "probe",
                             {"view": "zr", "h_mm": 1.0, "v_mm": 0.0})):
        with pytest.raises(CommandRefused) as e:
            s.call(cmd, dict(args, subject=VS.SUBJECT_ASSEMBLY))
        assert str(e.value) == f"{cmd}: {VS.ASSEMBLY_NOT_DRAWN[what]}"
    pose = {"offset_mm": [18.0, 0.0, 0.0]}
    with pytest.raises(ValueError, match="different kinds"):
        VS.assembly_placement([("a", "rz", None), ("b", "volume", pose)])
    with pytest.raises(ValueError, match="posed with a rotation"):
        VS.assembly_placement([("a", "rz", None),
                               ("b", "rz", dict(pose, rot_deg=[0, 0, 90]))])
    with pytest.raises(ValueError, match="off the shared axis"):
        VS.assembly_placement([("a", "rz", None),
                               ("b", "rz", {"offset_mm": [18.0, 1.0, 0.0]})])
    assert VS.assembly_placement([("a", "rz", None),
                                  ("b", "rz", dict(pose, rot_deg=[0, 0, 0]))]
                                 )["offsets"]["b"] == [18.0, 0.0, 0.0]


def test_whole_assembly_says_its_stages_stamps_once_in_words(iso):
    """view.scene's stamp_label on the whole assembly:
    before a solve both stages "before solving"; with the first stage
    solved, the stage not solved by name; every stage solved, "solved
    grid"; each stage's own stamp and pitch on hover. The views keep the
    stamps."""
    s = _open(iso)
    whole = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
    label = whole["stamp_label"]
    assert label["text"] == "Metal: before solving, 2 stages"
    assert label["stamp"] == VS.STAMP_PREVIEW == whole["stamp"]
    assert label["title"].startswith(
        "Each stage draws its own metal: 1 stack: before solving · h 0.5 mm "
        "(PREVIEW); 2 lens2: before solving · h 0.5 mm (PREVIEW). ")
    assert label["title"].endswith(
        "Solve all stages (I/O › Assembly) to draw the solved metal.")
    s.execute("field.solve", {})                # the stage being edited
    whole = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
    assert [x["stamp"] for x in whole["assembly"]["stages"]] == [
        "SOLVER-DERIVED", "PREVIEW"]
    assert whole["stamp"] == "MIXED (each stage its own)"
    assert whole["stamp_label"]["text"] == \
        "Metal: 2 lens2 before solving, 1 of 2 stages solved"
    assert whole["stamp_label"]["stamp"] == VS.STAMP_PREVIEW
    assert "1 stack: solved grid · h 0.5 mm (SOLVER-DERIVED); 2 lens2: " \
           "before solving" in whole["stamp_label"]["title"]
    every = [dict(x, stamp="SOLVER-DERIVED")
             for x in whole["assembly"]["stages"]]
    done = VS.assembly_stamp_label(every)
    assert (done["stamp"], done["text"]) == ("SOLVER-DERIVED",
                                             "Metal: solved grid, 2 stages")
    assert "Solve all stages" not in done["title"]
    assert VS.assembly_stamp_label(every[:1])["text"] == \
        "Metal: solved grid, 1 stage"
    with pytest.raises(ValueError, match="no stages"):
        VS.assembly_stamp_label([])


def _open_mixed(iso):
    s = Session()
    p = toy_decks.write_assembly(iso, toy_decks.mixed_assembly(),
                                 "mixed.json")
    s.execute("assembly.load", {"path": str(p)})
    return s


def _flight_frame(spec, pose):
    """What the staged flight does to a deck point, written out: region =
    deck - (origin x, origin y, 0) on a 3-D deck (0 on r-z), world = R @
    region + offset (staged_flight.Pose)."""
    from ion_gym.physics.staged_flight import Pose
    R = Pose(rot_deg=pose.get("rot_deg")).R()
    org = (spec["geometry"].get("origin_mm") or [0.0, 0.0]) + [0.0]
    shift = np.asarray(org if spec["geometry"]["symmetry"]["coords"] == "xyz"
                       else [0.0, 0.0, 0.0], float)
    return R, np.asarray(pose["offset_mm"], float) - R @ shift


def test_mixed_assembly_is_drawn_whole_in_3d(iso, tmp_path):
    """R12 option B on the toy mixed assembly (no solve), with the world
    sections through the shared axis: the 3-D view drawn, each stage's own
    surface with the matrix the flight places it by, the seam at the
    declared exit and the detector in world coordinates; both stages' own
    axes lie on world z, so the z–x and z–y sections are drawn (each
    stage's own section there), the end-on view not drawn with the
    engine's reason; the capture refused, the viewport drawing it."""
    from ion_gym.physics.staged_flight import check_assembly
    doc = toy_decks.mixed_assembly()
    check_assembly(doc)
    s = _open_mixed(iso)
    whole = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                                  "cut3d": {"axis": "none"}})
    views = {v["id"]: v for v in whole["views"]}
    assert list(views) == ["zx", "zy", "xy", "3d"]
    assert views["3d"]["enabled"] and views["3d"]["primary"]
    assert views["zx"]["enabled"] and views["zy"]["enabled"]
    assert not views["xy"]["enabled"]
    assert views["xy"]["reason"] == VS.ASSEMBLY_NOT_DRAWN["views"]
    assert whole["assembly"]["sections_reason"] is None
    assert [len(p) for p in whole["stage_sections"].values()] == [2, 2]
    stages = whole["assembly"]["stages"]
    assert [x["name"] for x in stages] == ["lens", "quad"]
    for x, st in zip(stages, doc["stages"]):
        R, t = _flight_frame(st["spec"], st["pose"])
        M = np.asarray(x["matrix"])
        assert np.allclose(M[:3, :3], R, atol=1e-12)
        assert np.allclose(M[:3, 3], t, atol=1e-12)
        own = s.call("view.scene", dict(
            {"subject": x["name"]},
            **({"opening": "none"} if x["kind"] == "rz" else {})))
        mesh = whole["stage_meshes"][stages.index(x)]
        assert np.array_equal(mesh["positions"], own["mesh3d"]["positions"])
    # the quad's own axis (deck x = y = 0) lands on world x = y = 0
    assert np.allclose(stages[1]["matrix"][0][3], 0.0)
    assert np.allclose(stages[1]["matrix"][2][3], toy_decks.SEAM_MM)
    (seam,) = whole["marks"]["seams"]
    assert (seam["axis"], seam["at_mm"]) == ("z", toy_decks.SEAM_MM)
    assert all(p[2] == toy_decks.SEAM_MM for p in seam["outline_mm"])
    (det,) = whole["assembly"]["stations3d"]
    assert det["name"] == "quad › DETECTOR"
    assert np.allclose([p[2] for p in det["outline_mm"]],
                       toy_decks.SEAM_MM + toy_decks.MIXED_DETECTOR_MM)
    box = views["3d"]["extent_mm"]
    assert box == VS.union_box([x["box_mm"] for x in stages])
    assert whole["path_radial"] is None and whole["axes3d"][2]["name"] == "z"
    with pytest.raises(CommandRefused, match="draws the whole assembly's "
                                             "axial section"):
        s.execute("view.capture", {"subject": VS.SUBJECT_ASSEMBLY,
                                   "path": str(tmp_path / "w.png")})


def test_mixed_assembly_paths_share_the_metal_frame(iso):
    """R12 on the toy mixed assembly, solved and flown (a toy solve of both
    stages, one toy flight): the flight's world paths in the frame the
    metal is placed in (the seam crossing on the exit plane, each stage's
    records inside its placed box, the quadrupole's paths about its placed
    rods' axis), and each stage's part (Q3) its world records moved back
    into the stage's own frame, exactly, inside its own domain."""
    s = _open_mixed(iso)
    for cmd in ("assembly.solve", "assembly.fly"):
        j = s.submit(cmd, {})
        j.join(600)
        assert j.status == "done", j.error
    whole = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                                  "cut3d": {"axis": "none"}})
    stages = whole["assembly"]["stages"]
    p = s.call("view.paths", {"subject": VS.SUBJECT_ASSEMBLY})
    # the 3-D view and the two world sections through the shared axis
    assert p["drawable"] and list(p["views"]) == ["zx", "zy", "3d"]
    assert p["views"]["zx"] == {"h": "z", "v": "x"}
    pos, off, stage = p["positions"], p["offsets"], p["stage"]
    crossed = 0
    for a, b in zip(off[:-1], off[1:]):
        st = stage[a:b]
        if st[-1] == 1:
            k = a + int(np.argmax(st == 1))
            crossed += 1
            assert pos[k - 1][2] == pytest.approx(toy_decks.SEAM_MM, abs=0.05)
            assert np.allclose(pos[k - 1], pos[k], atol=1e-4)
    assert crossed > 0
    for k, x in enumerate(stages):
        lo, hi = np.asarray(x["box_mm"][0::2]), np.asarray(x["box_mm"][1::2])
        mine = pos[stage == k]
        assert np.all(mine >= lo - 1e-4) and np.all(mine <= hi + 1e-4)
    # the quadrupole's rods, placed by its matrix, sit about the axis the
    # ions fly along there
    M = np.asarray(stages[1]["matrix"])
    rods = VS.apply_matrix(M, whole["stage_meshes"][1]["positions"])
    assert np.allclose(pos[stage == 1][:, :2].mean(axis=0),
                       rods[:, :2].mean(axis=0), atol=1.0)
    for k, x in enumerate(stages):
        part = s.call("view.paths", {"subject": x["name"]})
        mine = pos[stage == k]
        assert np.allclose(VS.apply_matrix(x["matrix"], part["positions"]),
                           mine, atol=1e-4)
        dom = s.call("view.scene", {"subject": x["name"]})["views"]
        ext = next(v for v in dom if v["kind"] == "3d")["extent_mm"]
        q = part["positions"]
        assert np.all(q >= np.asarray(ext[0::2]) - 1e-4)
        assert np.all(q <= np.asarray(ext[1::2]) + 1e-4)


def test_assembly_overview_places_a_signed_origin_stage_as_the_flight_does():
    """viz_core.assembly_overview (the notebooks' and the Panel's figure)
    places a 3-D stage's rods by the staged flight's own rule
    (staged_flight.stage_frame_shift_mm, through stage_deck_to_world): the
    toy quadrupole in its signed frame (origin -5, -5), posed at (-5, -5,
    18), has each rod's x-y outline centered where the matrix puts the
    rod's center. No solve."""
    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.physics.staged_flight import stage_deck_to_world
    from ion_gym.viz.viz_core import assembly_overview
    spec = SimSpec.from_dict(toy_decks.quad_on_axis())
    pose = toy_decks.MIXED_POSE_QUAD
    fig = assembly_overview([("quad", spec, list(pose["offset_mm"]), None)],
                            plane="xy")
    M = stage_deck_to_world(spec, pose)
    want = sorted(
        tuple(np.round((M @ np.array([sh.params["cx_mm"], sh.params["cy_mm"],
                                      0.0, 1.0]))[:2], 3))
        for el in spec.geometry.electrodes for sh in el.shapes
        if sh.type == "ellipse")
    got = sorted(
        (round(float(np.mean(t.x[:-1])), 3), round(float(np.mean(t.y[:-1])), 3))
        for t in fig.data
        if t.x is not None and len(t.x) > 8 and t.x[0] == t.x[-1])
    assert len(want) == 4 and got == want


def test_paths_are_world_and_continuous_across_the_seam(iso, tmp_path):
    s = _open(iso, n=4, stack_gas="vacuum")
    before = s.call("view.paths", {"subject": VS.SUBJECT_ASSEMBLY})
    assert not before["drawable"] and before["reason"].startswith(
        "no assembly flight yet")
    j = s.submit("assembly.fly", {})
    j.join(300)
    assert j.status == "done", j.error
    p = s.call("view.paths", {"subject": VS.SUBJECT_ASSEMBLY})
    assert p["drawable"] and p["run"] == s.state()["assembly"]["flight"]
    assert p["decimation"]["paths_sent"] == 4      # the one rule, stated
    assert p["decimation"]["note"].endswith("(every record); every path")
    pos, off, stage = p["positions"], p["offsets"], p["stage"]
    assert [x["label"] for x in p["stages"]] == ["1 stack", "2 lens2"]
    crossed = 0
    for a, b in zip(off[:-1], off[1:]):
        st = stage[a:b]
        assert np.all(np.diff(st) >= 0)            # flight order
        x = pos[a:b, 0]
        if st[-1] == 1:                             # handed across the seam
            k = int(np.argmax(st == 1))
            crossed += 1
            # the seam is the declared exit, in world coordinates: the last
            # record of stack and the first of lens2 lie on it, together
            assert x[k - 1] == pytest.approx(toy_decks.SEAM_MM, abs=0.05)
            assert np.allclose(pos[a + k - 1], pos[a + k], atol=1e-4)
            assert x[k:].min() >= toy_decks.SEAM_MM - 0.05
    assert crossed > 0
    ion = s.call("view.ion", {"subject": VS.SUBJECT_ASSEMBLY,
                              "ion": int(p["ion"][0])})
    assert ion["rows"][3] == {"label": "Stages",
                              "text": "1 stack → 2 lens2"
                              if stage[off[1] - 1] == 1 else "1 stack"}
    # Show › a stage once the assembly has flown (R12 Q3), the stage being
    # edited included: its part of the flight in its own frame, the world
    # records of that stage moved back by its pose (here x - 18), inside
    # the stage's own domain; the ion's card is the flight's
    for k, (n, dx) in enumerate((("stack", 0.0),
                                 ("lens2", toy_decks.SEAM_MM))):
        part = s.call("view.paths", {"subject": n})
        assert part["part"]["stage"] == n and part["subject"] == n
        assert np.allclose(part["positions"] + [dx, 0.0, 0.0],
                           pos[stage == k], atol=1e-5)
        dom = s.call("view.scene", {"subject": n})["domain"]
        q = part["positions"]
        assert q[:, 0].min() >= dom["lo"][0] and q[:, 0].max() <= dom["hi"][0]
        assert np.hypot(q[:, 1], q[:, 2]).max() <= dom["hi"][1]
        assert "zr" in part["views"] and "3d" in part["views"]
        card = s.call("view.ion", {"subject": n, "ion": int(p["ion"][0])})
        assert card["rows"][3] == ion["rows"][3]
    cap = s.execute("view.capture", {"subject": VS.SUBJECT_ASSEMBLY,
                                     "path": str(tmp_path / "whole.png")})
    assert cap["views"] == ["zr"] and (tmp_path / "whole.png").stat().st_size
    assert cap["run"] == p["run"] and cap["subject"] == VS.SUBJECT_ASSEMBLY
    # Capture on a stage draws its part of the flight, as view.paths does
    # (the stage being edited and the other): every ion that entered it
    for n in ("stack", "lens2"):
        part = s.call("view.paths", {"subject": n})
        cap = s.execute("view.capture", {"subject": n,
                                         "path": str(tmp_path / f"{n}.png")})
        assert (tmp_path / f"{n}.png").stat().st_size
        assert cap["run"] == p["run"]
        assert cap["paths"].startswith(f"{part['n_paths']} path(s): the "
                                       f"assembly flight {p['run']!r}, {n} "
                                       f"part")
    with pytest.raises(CommandRefused, match="draws no field"):
        s.execute("view.capture", {"subject": VS.SUBJECT_ASSEMBLY,
                                   "field_layer": {"contours": True}})
    # colored by a recorded channel: the time is each record's time
    t = s.call("view.paths", {"subject": VS.SUBJECT_ASSEMBLY,
                              "color_by": "channel", "channel": "t"})
    assert np.array_equal(t["values"], t["times"])
    assert t["legend_title"] == "Paths by time"
    # a drive edit keeps the paths, stated stale
    s.execute("assembly.select", {"stage": "lens2"})
    s.execute("drive.set_dc", {"electrode": "centre", "volts": 6.0})
    p = s.call("view.paths", {"subject": VS.SUBJECT_ASSEMBLY})
    assert p["drawable"] and p["stale"].startswith("lens2 changed")
    # and a geometry edit too (R12 Q4: drawn, stated stale, never hidden),
    # in the whole assembly and in the stage's part
    s.execute("geometry.set_pitch", {"pitch_mm": 0.25})
    for subject in (VS.SUBJECT_ASSEMBLY, "lens2"):
        p = s.call("view.paths", {"subject": subject})
        assert p["drawable"] and p["n_paths"] > 0
        assert p["stale"].startswith("lens2 changed since this flight "
                                     "(a re-solve)")


_MESH_KEYS = ("positions", "index", "tri_label", "edges", "edge_label")


def _same_mesh(a, b):
    """The same surface and the same caps, array for array."""
    for k in _MESH_KEYS:
        assert np.array_equal(a[k], b[k]), k
    assert (a["caps"] is None) == (b["caps"] is None)
    if a["caps"] is not None:
        for k in _MESH_KEYS:
            assert np.array_equal(a["caps"][k], b["caps"][k]), f"caps {k}"
    assert a["cut"] == b["cut"]


def _whole_cut(s, axis, keep, at=None):
    args = {"subject": VS.SUBJECT_ASSEMBLY,
            "cut3d": {"axis": axis, "keep": keep}}
    if at is not None:
        args["cut_mm"] = {axis: at}
    return s.call("view.scene", args)


def _own_cut(s, name, axis, keep, at):
    return s.call("view.scene", {"subject": name, "cut_mm": {axis: at},
                                 "cut3d": {"axis": axis,
                                           "keep": keep}})["mesh3d"]


def _open_posed_quad(iso, rot_deg, name):
    doc = toy_decks.mixed_assembly()
    doc["stages"][1]["pose"]["rot_deg"] = list(rot_deg)
    s = Session()
    s.execute("assembly.load", {"path": str(toy_decks.write_assembly(
        iso, doc, name))})
    return s


def test_whole_assembly_cut_is_each_stages_own_cut(iso):
    """The whole assembly's 3-D cut on the toy mixed assembly (no solve):
    one world plane, each 3-D stage it crosses cut by that stage's own 3-D
    cut at the plane mapped into its frame (the same cells, faces and caps
    as the stage's own view.scene cut); the r-z lens cut too (its own
    tests are in test_view_assembly_cut_colors); a stage wholly on one
    side drawn whole or not at all; a stage turned by 90 degrees cut on
    its own turned axis, its kept side flipped; one turned by 30 degrees
    refuses a plane oblique in it, naming it, and its default plane is
    none, stated; the all-r-z toy is cut by the plane too."""
    s = _open_mixed(iso)
    plain = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                                  "cut3d": {"axis": "none"}})
    quad_own = s.call("view.scene", {"subject": "quad"})["mesh3d"]
    menu = plain["cut_menu"]
    assert [p["id"] for p in menu["planes"]] == ["none", "x", "y", "z"]
    assert [o["id"] for o in menu["openings"]] == ["none", "quarter"]
    assert menu["opening_default"] == "none" and menu["exclusive"]
    assert menu["plane_default"] == "x" and menu["note"] == \
        VS.ASSEMBLY_CUT_NOTE
    assert "cut" not in plain["assembly"]["unavailable"]
    assert plain["cut3d"]["axis"] is None
    seam = toy_decks.SEAM_MM
    # a z plane inside the quad (its own z = 2 mm): the quad is its own z
    # cut there, capped; the lens (r-z, its box reaching past the seam) is
    # cut too, at its own node
    w = _whole_cut(s, "z", "below", seam + 2.0)
    c = w["cut3d"]
    assert (c["axis"], c["keep"], c["at_mm"]) == ("z", "below", seam + 2.0)
    assert c["text"] == VS.world_cut_text("z", "below", seam + 2.0)
    assert c["step_mm"] == toy_decks.PITCH_MM
    assert c["first_mm"] + c["node"] * c["step_mm"] == c["at_mm"]
    assert [x["side"] for x in c["stages"]] == ["cut", "cut"]
    _same_mesh(w["stage_meshes"][1],
               _own_cut(s, "quad", "z", "below", 2.0))
    assert w["stage_meshes"][1]["caps"]["index"].size > 0
    assert w["geometry_id"] != plain["geometry_id"]
    assert c["stages"][1]["text"] in w["assembly"]["status"]
    # a z plane inside the lens only: the quad wholly above it, so not
    # drawn when the side below is kept, drawn whole when above is
    w = _whole_cut(s, "z", "below", 10.0)
    assert [x["side"] for x in w["cut3d"]["stages"]] == ["cut", "removed"]
    assert w["stage_meshes"][1] is None
    w = _whole_cut(s, "z", "above", 10.0)
    assert [x["side"] for x in w["cut3d"]["stages"]] == ["cut", "whole"]
    _same_mesh(w["stage_meshes"][1], quad_own)
    # an x plane through both, at the source position (world x = 0)
    w = _whole_cut(s, "x", "above")
    assert w["cut3d"]["at_mm"] == 0.0
    assert w["cut3d"]["why"] == "through the source position"
    assert w["cut3d"]["crosses_metal"] and w["cut3d"]["advisory"] is None
    assert w["advisories"] == []
    assert [x["side"] for x in w["cut3d"]["stages"]] == ["cut", "cut"]
    _same_mesh(w["stage_meshes"][1], _own_cut(s, "quad", "x", "above", 0.0))
    # a z plane at the source position (world z = 1) crosses no metal: it
    # stays there, and one view advisory, led by the 3-D view, says where
    # it looked and what it found
    w = _whole_cut(s, "z", "below")
    c = w["cut3d"]
    assert (c["why"], c["crosses_metal"], c["moved"]) == (
        "through the source position", False, None)
    want = (f"3-D · {c['text']} (through lens's ion source): this slice "
            f"crosses no metal")
    assert c["advisory"] == want
    assert w["advisories"] == [dict(VS.VIEW_ADVISORY, text=want, view="3d")]
    # the refusals: a position outside the world box, an axis, a cut_mm
    # with no plane, an opening it does not offer, the quarter with a plane
    box = next(v for v in plain["views"] if v["kind"] == "3d")["extent_mm"]
    with pytest.raises(CommandRefused, match="outside the whole assembly"):
        _whole_cut(s, "z", "below", box[5] + 1.0)
    with pytest.raises(CommandRefused, match="cut on world"):
        _whole_cut(s, "w", "below")
    with pytest.raises(CommandRefused, match="none is asked"):
        s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                              "cut3d": {"axis": "none"},
                              "cut_mm": {"z": 2.0}})
    with pytest.raises(CommandRefused) as e:
        s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                              "opening": "half"})
    assert VS.ASSEMBLY_NOT_DRAWN["cut"] in str(e.value)
    with pytest.raises(CommandRefused, match="not both"):
        s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY,
                              "opening": "quarter",
                              "cut3d": {"axis": "z", "keep": "below"}})
    # the quad turned 90 degrees about z: world x is its own y, against it
    # (row 0 of its matrix), so a world x plane keeping below keeps its
    # own y above
    s = _open_posed_quad(iso, [0.0, 0.0, 90.0], "turned.json")
    M = np.asarray(s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
                   ["assembly"]["stages"][1]["matrix"])
    assert np.allclose(M[0, :3], [0.0, -1.0, 0.0])
    at = M[0, 3]                        # its own y = 0
    w = _whole_cut(s, "x", "below", at)
    assert [x["side"] for x in w["cut3d"]["stages"]] == ["removed", "cut"]
    assert w["stage_meshes"][0] is None
    _same_mesh(w["stage_meshes"][1], _own_cut(s, "quad", "y", "above", 0.0))
    # turned 30 degrees about z: a world x plane through it is oblique in
    # its frame and refused, naming it; a z plane is still its own z cut
    s = _open_posed_quad(iso, [0.0, 0.0, 30.0], "oblique.json")
    w = s.call("view.scene", {"subject": VS.SUBJECT_ASSEMBLY})
    st = w["assembly"]["stages"][1]
    # the default plane (world x through the axis) is oblique in it: drawn
    # with no cut, and the note says why
    assert w["cut3d"]["axis"] is None
    assert "stage 'quad'" in w["cut3d"]["advisory"]
    assert "oblique" in w["cut3d"]["advisory"]
    assert [a["text"] for a in w["advisories"]] == [w["cut3d"]["advisory"]]
    mid = 0.5 * (st["box_mm"][0] + st["box_mm"][1])
    with pytest.raises(CommandRefused, match="stage 'quad'.*oblique"):
        _whole_cut(s, "x", "below", mid)
    w = _whole_cut(s, "z", "above", seam + 3.0)
    _same_mesh(w["stage_meshes"][1], _own_cut(s, "quad", "z", "above", 3.0))
    # every stage r-z: the plane is offered and cuts each, revolved first
    s = _open(iso)
    two = _whole_cut(s, "y", "below")
    assert two["cut_menu"]["plane_default"] == "y"
    assert "cut" not in two["assembly"]["unavailable"]
    assert [x["side"] for x in two["cut3d"]["stages"]] == ["cut", "cut"]
    assert all(m["caps"] is None for m in two["stage_meshes"])
