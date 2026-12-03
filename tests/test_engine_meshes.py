"""A deck from bare meshes: the staged-mesh commands, on the toy
quadrupole's four STL box meshes
(tests/support/toy_decks._stl_meshes), staged in a temporary uploads
folder; nothing is solved or flown.

Pinned here, one test per command (its result and its refusals):
  * deck.mesh_sizing: one row per mesh in sorted-name order, the units
    line (the meshes' own span, read as millimeters; the 0, 0, 0 fact
    when every mesh starts there), the default deck name (one generic
    name, never read from the files); no pitch: no cost and the engine's words that it
    proposes none; a pitch: the deck's own cost, 2-D sized as 2-D; the
    units warning read on the meshes' union (inches); refused by name:
    no meshes, a mesh not staged, a staged file that is not an STL, a
    name used twice;
  * view.mesh_preview: the meshes as their files give them (SCHEMATIC:
    their 48 triangles, three sections through their middle, one color
    per mesh by sorted name), or the route's raster at the pitch
    (PREVIEW); both cut by the deck's default-cut rule with the source
    not set (the same rods at the corners of a square: the x and y
    sections go to the nearest plane that cuts metal, and say so);
    refused: the raster without a pitch, and overlapping metal in
    deck.from_meshes' words; the 2-D raster, and the 2-D overlap check,
    held to the 3-D preview's voxel budget (coarser, and said so);
  * deck.from_meshes: the deck loaded (electrodes in sorted-name order at
    0 V, no RF groups, meshes installed by content with a stl_manifest,
    so the JSON alone reloads through the upload door's manifest rule),
    undoable; refused by name: no meshes, overlapping metal (the meshes by
    name, the node, how many more, the 0, 0, 0 fact), and the deck is
    unchanged; deck.save writes the meshes beside the file (kept when the
    same bytes are there, refused by name when another file is), a
    download keeps today's note; a save writes meshes only where it may
    (a name with a folder part, and a destination outside the allowed
    folders, refused by name; a failed write leaves nothing); its ion
    source is not set (fly.run
    refuses, in the engine's words) until source.set or a source edit
    through the Deck JSON sets it.
"""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.deckfile import SentFile
from ion_gym.io.stl_upload import (PORTABLE_NOTE, install_stl_payload,
                                   stage_meshes, staged_path)
from ion_gym.viz import view_scene as VS
from tests.support import toy_decks

trimesh = pytest.importorskip("trimesh")


def _rods():
    """{file: bytes}: the toy quadrupole's four box meshes."""
    return {f: t.encode() for f, t in sorted(toy_decks._stl_meshes().items())}


NO_METAL = (" (through the middle of the meshes, as the deck they make has "
            "no ion source set): this slice crosses no metal")


def _corners():
    """{file: bytes}: the same box rods at the corners of a square, the
    centre empty (no middle plane of x or y cuts a rod)."""
    a = toy_decks.QUAD_BOX_HALF_MM
    return {f"rod_{n}.stl": toy_decks._box_stl(
        f"rod_{n}", (x - a, y - a, 0.0),
        (x + a, y + a, toy_decks.XYZ_DEPTH_MM)).encode()
        for n, (x, y) in zip("abcd", ((2.0, 2.0), (8.0, 2.0), (2.0, 8.0),
                                      (8.0, 8.0)))}


def _moved(meshes, scale=1.0, to_origin=False):
    """The meshes scaled, or each moved to start at its own 0, 0, 0."""
    out = {}
    for f, data in meshes.items():
        m = trimesh.load(io.BytesIO(data), file_type="stl")
        if to_origin:
            m.apply_translation(-m.bounds[0])
        m.apply_scale(scale)
        out[f] = trimesh.exchange.export.export_stl(m)
    return out


@pytest.fixture
def session(tmp_path):
    s = Session()
    s.uploads = tmp_path / "uploads"
    s.execute("deck.load", {"path": str(toy_decks.write("rz",
                                                        tmp_path / "rz"))})
    return s


def _stage(session, meshes):
    rows = stage_meshes(sorted(meshes.items()), session.uploads)
    assert all(r["staged"] for r in rows), rows
    return {r["file"]: r["sha256"] for r in rows}


def test_the_fold_hint_is_information_not_a_warning(session):
    """A deck that declares no symmetry fold gets the cost advice that
    declaring one halves the cost per plane as information (notes, tone
    info), never among the warnings: in deck.mesh_sizing (the toy rods)
    and in geometry.sizing (the loaded toy r-z lens)."""
    man = _stage(session, _rods())
    at = session.call("deck.mesh_sizing", {"meshes": man, "pitch_mm": 0.5})
    assert not any("symmetry fold" in w for w in at["warnings"]), at
    (note,) = [n for n in at["notes"]
               if n["text"].startswith("no symmetry fold declared")]
    assert note["tone"] == "info"
    # no pitch, no cost: no cost advice either
    assert session.call("deck.mesh_sizing", {"meshes": man})["notes"] == []
    now = session.call("geometry.sizing", {})["now"]
    assert not any("symmetry fold" in w for w in now["warnings"]), now
    assert [n["tone"] for n in now["notes"]
            if n["text"].startswith("no symmetry fold declared")] == ["info"]


def test_mesh_sizing(session):
    man = _stage(session, _rods())
    out = session.call("deck.mesh_sizing", {"meshes": man})
    assert [r["name"] for r in out["meshes"]] == ["rod_mx", "rod_my",
                                                  "rod_px", "rod_py"]
    assert [r["label"] for r in out["meshes"]] == [1, 2, 3, 4]
    assert out["meshes"][0]["faces"] == 12
    assert out["meshes"][0]["extent_text"] == "1.8 × 1.8 × 6.0"
    assert out["units_line"] == ("Together the meshes span 7.8 × 7.8 × 6.0 "
                                 "mm, read as millimeters.")
    assert out["deck_name"] == "user_mesh_deck"
    # no pitch: no cost, and the engine says it proposes none
    assert out["cost"] is None and out["pitch_mm"] is None
    assert out["rows"] == [dict(key="cost", label="Cost",
                                text="shown once a pitch is set: the engine "
                                     "proposes none")]
    # a pitch: the deck's own cost, labeled lines
    at = session.call("deck.mesh_sizing", {"meshes": man, "pitch_mm": 0.5})
    assert [r["label"] for r in at["rows"]] == ["Domain", "Grid", "Memory",
                                                "Est. solve"]
    assert at["rows"][1]["text"] == "25 × 25 × 21 = 13,125 nodes"
    assert at["cost"]["n_nodes"] == 13_125
    flat = session.call("deck.mesh_sizing", {"meshes": man, "pitch_mm": 0.5,
                                             "solve_as": "2d"})
    assert flat["cost"]["dims"] == [25, 25, 1]          # 2-D sized as 2-D
    # every mesh at its own 0, 0, 0: the fact, stated
    origin = _stage(session, _moved(_rods(), to_origin=True))
    line = session.call("deck.mesh_sizing", {"meshes": origin})["units_line"]
    assert line.endswith("every mesh's extent starts at 0, 0, 0.")
    # exported in inches: the units check reads the meshes' own union
    inch = _stage(session, _moved(_rods(), scale=1 / 25.4))
    warn = session.call("deck.mesh_sizing", {"meshes": inch, "pitch_mm": 0.01})
    assert any("meters/inches" in w for w in warn["warnings"]), warn
    # refusals, by name
    with pytest.raises(CommandRefused, match="no meshes"):
        session.call("deck.mesh_sizing", {"meshes": {}})
    # a mesh missing: where it is expected, and how to fix it
    missing = staged_path(session.uploads, "rod_zz.stl", man["rod_mx.stl"])
    with pytest.raises(CommandRefused) as e:
        session.call("deck.mesh_sizing", {"meshes": {
            **man, "rod_zz.stl": man["rod_mx.stl"]}})
    assert (f"rod_zz.stl is missing: it is expected at {missing}" in str(e.value)
            and "To fix it, upload rod_zz.stl again" in str(e.value))
    junk = b"solid x\nendsolid x\n"
    sha = hashlib.sha256(junk).hexdigest()
    p = staged_path(session.uploads, "junk.stl", sha)
    p.parent.mkdir(parents=True)
    p.write_bytes(junk)                 # a staged file that is not an STL
    with pytest.raises(CommandRefused, match="junk.stl is not an STL"):
        session.call("deck.mesh_sizing", {"meshes": {"junk.stl": sha}})
    with pytest.raises(CommandRefused, match="'rod_my' is used twice"):
        session.call("deck.mesh_sizing", {"meshes": man, "names": {
            "rod_mx.stl": "rod_my"}})


def test_mesh_preview(session):
    man = _stage(session, _rods())
    pv = session.call("view.mesh_preview", {"meshes": man})
    assert pv["stamp"] == "SCHEMATIC" and pv["sections"] == {}
    assert pv["mesh3d"]["stamp"] == "SCHEMATIC"
    assert len(pv["mesh3d"]["index"]) == 48             # 4 x 12 triangles
    assert sorted(set(pv["mesh3d"]["tri_label"].tolist())) == [1, 2, 3, 4]
    cuts = {v["id"]: v["cut"] for v in pv["views"] if v["cut"]}
    # through the meshes' middle, in the deck's frame (offset 0.9, 0.9, 2)
    assert cuts["xy"]["at_mm"] == pytest.approx(5.0)
    assert cuts["zx"]["at_mm"] == pytest.approx(5.9)
    assert {c["why"] for c in cuts.values()} == {VS.EXPORTED_MIDDLE}
    assert all(c["crosses_metal"] for c in cuts.values())
    assert pv["advisories"] == []
    for vid in ("zx", "zy", "xy"):
        assert len(pv["authored"]["views"][vid]["run_label"]) > 0
    # an empty centre: the middle planes of x and y cut no mesh; those
    # sections stay there, and each says where it looked and what it found
    # (one view advisory each, led by its view and slice); the raster's
    # stay at the made deck's domain middle and say the same
    corners = _stage(session, _corners())
    cpv = session.call("view.mesh_preview", {"meshes": corners})
    ccuts = {v["id"]: v["cut"] for v in cpv["views"] if v["cut"]}
    ext = {v["id"]: v["extent_mm"] for v in cpv["views"]}
    assert ccuts["zx"]["at_mm"] == pytest.approx(0.5 * sum(ext["zy"][2:]))
    assert not ccuts["zx"]["crosses_metal"] and ccuts["xy"]["crosses_metal"]
    labels = {v["id"]: v["label"] for v in cpv["views"]}
    said = [f"{labels[vid]} · {ccuts[vid]['text']}{NO_METAL}"
            for vid in ("zx", "zy")]
    assert [ccuts[v]["advisory"] for v in ("zx", "zy", "xy")] == [*said, None]
    assert cpv["advisories"] == [
        dict(text=t, level="advisory", scope="view", label="View", view=vid)
        for vid, t in zip(("zx", "zy"), said)]
    # a slice through vacuum outlines nothing; the end-on one cuts each rod
    assert {vid: len(cpv["authored"]["views"][vid]["run_label"]) > 0
            for vid in ("zx", "zy", "xy")} == {"zx": False, "zy": False,
                                               "xy": True}
    ras = session.call("view.mesh_preview", {"meshes": corners,
                                             "pitch_mm": 0.5,
                                             "show": "raster"})
    assert {v["cut"]["why"] for v in ras["views"] if v["cut"]} == {
        VS.CUT_DOMAIN_MIDDLE}
    drawn = {v["id"]: bool((ras["sections"][v["id"]]["labels"] > 0).any())
             for v in ras["views"] if v["cut"]}
    assert drawn == {"zx": False, "zy": False, "xy": True}
    assert [a["view"] for a in ras["advisories"]] == ["zx", "zy"]
    assert all(a["text"].endswith(
        "(through the middle of the domain, as the ion source is not set): "
        "this slice crosses no metal") for a in ras["advisories"])
    dim = pv["drives"]["dimensions"][0]
    assert dim["id"] == "mesh" and [g["key"] for g in dim["groups"]] == [
        "rod_mx", "rod_my", "rod_px", "rod_py"]
    assert [g["slot"] for g in dim["groups"]] == [1, 2, 3, 4]
    assert "nothing is loaded" in pv["pending"]["banner"]
    assert "'toy r-z lens'" in pv["pending"]["banner"]
    raster = session.call("view.mesh_preview", {"meshes": man,
                                                "pitch_mm": 0.5,
                                                "show": "raster"})
    assert raster["stamp"] == "PREVIEW" and raster["route"] == "stl3d"
    assert raster["electrodes"][1]["drives"] == {"mesh": ["rod_my"]}
    assert session.spec.name == "toy r-z lens"          # nothing loaded
    with pytest.raises(CommandRefused, match="needs a pitch"):
        session.call("view.mesh_preview", {"meshes": man, "show": "raster"})
    origin = _stage(session, _moved(_rods(), to_origin=True))
    with pytest.raises(CommandRefused, match="rod_my overlaps rod_mx"):
        session.call("view.mesh_preview", {"meshes": origin,
                                           "pitch_mm": 0.5, "show": "raster"})


def test_2d_raster_preview_keeps_the_voxel_budget(session, monkeypatch):
    """The 2-D raster (view.mesh_preview show 'raster', solve_as 2d) and
    deck.from_meshes' 2-D overlap check are held to the 3-D preview's
    voxel budget, counted in the slab's nodes: over it, drawn and checked
    at a coarser preview pitch, in the 3-D preview's words. The budget is
    lowered here so the toy's 25 x 25 slab at 0.5 mm is over it."""
    from ion_gym.physics import sim_build
    man = _stage(session, _rods())
    args = {"meshes": man, "pitch_mm": 0.5, "solve_as": "2d"}
    at = session.call("view.mesh_preview", {**args, "show": "raster"})
    assert at["pitch_mm"] == 0.5 and at["banner"] is None   # within it
    monkeypatch.setattr(sim_build, "PREVIEW_VOXEL_BUDGET", 200)
    over = session.call("view.mesh_preview", {**args, "show": "raster"})
    hp = over["pitch_mm"]
    assert hp > 0.5 and over["solve_pitch_mm"] == 0.5
    assert over["banner"] == (
        f"electrode preview drawn at {hp:g} mm/gu; the solve uses 0.5 mm/gu. "
        f"At the solve pitch the preview would be 3.1x the voxel budget "
        f"(0.0M of 0M).")
    assert over["sections"]["xy"]["labels"].size <= 200
    made = session.execute("deck.from_meshes", args)
    assert made["overlap_checked_pitch_mm"] == hp
    assert made["notes"][-1].startswith(f"overlap checked at the preview "
                                        f"pitch, {hp:g} mm")


def test_from_meshes(session, tmp_path):
    man = _stage(session, _rods())
    made = session.execute("deck.from_meshes", {"meshes": man,
                                                "pitch_mm": 0.5})
    assert made["summary"].startswith("Made the deck 'user_mesh_deck' from "
                                      "4 meshes: "
                                      "4 electrodes (rod_mx, rod_my, rod_px, "
                                      "rod_py) at 0 V, full 3-D, pitch 0.5 mm")
    g = session.spec.geometry
    assert [e.name for e in g.electrodes] == ["rod_mx", "rod_my", "rod_px",
                                              "rod_py"]
    assert all(e.dc == 0.0 and not e.rf_groups for e in g.electrodes)
    assert g.rf_groups == [] and g.depth_mm > 0
    assert g.stl_manifest == man
    # the JSON alone reloads on this machine: the upload door's manifest
    # rule finds the installed meshes
    doc = json.loads(session.spec.to_json())
    doc["geometry"]["stl_dir"] = "."
    where, notes = install_stl_payload(doc, {}, session.uploads)
    assert where is not None and "previous install" in notes[0]
    # deck.save to a folder writes the meshes beside the file
    out = tmp_path / "saved"
    out.mkdir()
    plan = session.call("deck.changes", {})["save_default"]["plan"]
    assert plan.startswith("Writes the deck and, beside it, the 4 meshes")
    saved = session.execute("deck.save", {"path": str(out / "rod.json")})
    assert sorted(p.name for p in out.iterdir()) == [
        "rod.json", "rod_mx.stl", "rod_my.stl", "rod_px.stl", "rod_py.stl"]
    assert "its 4 meshes beside it" in saved["notes"][0]
    # the size counts every file the save wrote, the deck first, on disk
    sizes = {p.name: p.stat().st_size for p in out.iterdir()}
    assert [Path(w["path"]).name for w in saved["written"]][0] == "rod.json"
    assert {Path(w["path"]).name: w["n_bytes"]
            for w in saved["written"]} == sizes
    assert saved["n_bytes"] == sum(sizes.values())
    again = session.execute("deck.save", {"path": str(out / "rod2.json")})
    assert "4 were already there with the same bytes" in again["notes"][0]
    # meshes kept, not written: the size is the deck's alone
    assert again["n_bytes"] == (out / "rod2.json").stat().st_size
    assert len(again["written"]) == 1
    (out / "rod_px.stl").write_bytes(b"other bytes")
    with pytest.raises(CommandRefused, match="rod_px.stl"):
        session.execute("deck.save", {"path": str(out / "rod3.json")})
    assert not (out / "rod3.json").exists()
    # sent to this computer with no path: one zip, the deck and its meshes
    # side by side as Save lays them out, under the File name row's name
    session.sends = tmp_path / "sends"
    sent = session.execute("deck.save", {"filename": "quad"})
    assert sent["filename"] == "quad.zip"
    assert isinstance(sent["data"], SentFile)
    with zipfile.ZipFile(sent["data"].path) as z:
        assert sorted(z.namelist()) == [
            "quad.json", "rod_mx.stl", "rod_my.stl", "rod_px.stl",
            "rod_py.stl"]
        assert json.loads(z.read("quad.json"))["geometry"]["stl_dir"] == "."
        assert z.read("rod_mx.stl") == (out / "rod_mx.stl").read_bytes()
    assert sent["n_bytes"] == Path(sent["data"].path).stat().st_size
    assert PORTABLE_NOTE not in sent["notes"]
    assert sent["notes"][0].startswith("sent quad.zip: quad.json and its 4 "
                                       "meshes beside it")
    # files.save_name says so before the click
    local = session.call("files.save_name", {"for_command": "deck.save",
                                             "name": "quad"})["local"]
    assert local["sends"] == "quad.zip" and local["ending"] == ".zip"
    assert local["several"].startswith("Sends one zip, quad.zip: the deck "
                                       "JSON and its 4 meshes")
    # a replayed script runs it (not an effect: the install is a cache
    # write by content), and makes the same deck on this machine
    from ion_gym.engine.script import export_script, replay
    script = export_script(session)
    assert any(step["cmd"] == "deck.from_meshes" for step in script)
    fresh = Session()
    fresh.uploads = session.uploads
    replayed, _out = replay(script, fresh)
    assert replayed.spec.geometry.stl_manifest == man
    # where the meshes were never staged, it refuses with the path each one
    # is expected at and how to fix it
    elsewhere = Session()
    elsewhere.uploads = tmp_path / "other_uploads"
    with pytest.raises(CommandRefused) as e:
        replay(script, elsewhere)
    expected = staged_path(elsewhere.uploads, "rod_mx.stl", man["rod_mx.stl"])
    assert f"rod_mx.stl is missing: it is expected at {expected}" in str(e.value)
    # undoable: one step back to the deck before
    session.execute("session.undo")
    assert session.spec.name == "toy r-z lens"
    # refusals, by name, and the deck stays
    with pytest.raises(CommandRefused, match="no meshes"):
        session.execute("deck.from_meshes", {"meshes": {}, "pitch_mm": 0.5})
    origin = _stage(session, _moved(_rods(), to_origin=True))
    with pytest.raises(CommandRefused) as e:
        session.execute("deck.from_meshes", {"meshes": origin,
                                             "pitch_mm": 0.5})
    msg = str(e.value)
    assert "rod_my overlaps rod_mx at node (" in msg and "more nodes" in msg
    assert "every mesh's extent starts at 0, 0, 0" in msg.lower()
    assert "if each was exported in its own part frame" in msg
    assert session.spec.name == "toy r-z lens"


def test_save_beside_writes_only_where_it_may(session, tmp_path):
    """deck.save of a deck whose meshes are in the uploads folder writes
    them beside the file only where it may, every destination checked
    before anything is written: a mesh name with a folder part ('..') is
    refused by name; in a confined session a destination that a link
    leads outside the allowed folders is refused by name; a write that
    fails partway leaves nothing the save wrote. Nothing written in any."""
    from ion_gym.engine.confine import Confinement
    from ion_gym.io.stl_upload import install_dir
    man = _stage(session, _rods())
    names = sorted(man)
    # the deck reads its first mesh in that mesh's staged folder and the
    # others through '..' (each in its own staged folder)
    doc = toy_decks.STL_BUILDERS["xyz_stl_rf"](toy_decks._stl_meshes())
    g = doc["geometry"]
    home = install_dir(session.uploads, {names[0]: man[names[0]]})
    g["stl_dir"] = str(home)
    g["stl_manifest"] = {}
    for el, f in zip(g["electrodes"], names):
        d = install_dir(session.uploads, {f: man[f]})
        el["stl"] = f if d == home else f"../{d.name}/{f}"
        g["stl_manifest"][el["stl"]] = man[f]
    session.execute("deck.load_json", {"text": json.dumps(doc)})
    root = tmp_path / "allowed"
    root.mkdir()
    for el in g["electrodes"]:
        # the folders a '..' name reaches exist, as in the review's escape
        (root / el["stl"]).parent.mkdir(parents=True, exist_ok=True)
    for args in ({"path": str(root / "a.json")},
                 {"path": str(root / "b.json"), "text": json.dumps(doc)}):
        with pytest.raises(CommandRefused, match=r"not bare file names: "
                                                 r"'\.\./.* \(a folder part"):
            session.execute("deck.save", args)
    written = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*.stl")
                     if not p.is_relative_to(session.uploads))
    assert written == []
    # bare names (deck.from_meshes), confined: a link named as a mesh that
    # leads outside the allowed folders refuses the save, by name
    session.execute("deck.from_meshes", {"meshes": man, "pitch_mm": 0.5})
    session.allowed = Confinement(allowed=[root, session.uploads])
    out = tmp_path / "outside"
    out.mkdir()
    (root / names[1]).symlink_to(out / names[1])
    with pytest.raises(CommandRefused) as e:
        session.execute("deck.save", {"path": str(root / "c.json")})
    assert (f"{root / names[1]} -> {(out / names[1]).resolve()}" in
            str(e.value) and "outside the allowed folders" in str(e.value))
    assert list(out.iterdir()) == [] and not (root / "c.json").exists()
    (root / names[1]).unlink()
    # a write that fails partway (the second mesh's .part is a folder):
    # the first mesh written is removed, and the save refuses by name
    (root / f"{names[1]}.part").mkdir()
    with pytest.raises(CommandRefused, match=f"could not write "
                                             f"{root / names[1]}"):
        session.execute("deck.save", {"path": str(root / "d.json")})
    assert sorted(p.name for p in root.iterdir()) == [f"{names[1]}.part"]
    (root / f"{names[1]}.part").rmdir()
    session.execute("deck.save", {"path": str(root / "e.json")})
    assert sorted(p.name for p in root.iterdir()) == ["e.json", *names]


def test_a_deck_from_meshes_starts_with_its_source_not_set(session):
    """deck.from_meshes places no source of its own: the deck's source
    is not set (source.is_set false, written to its JSON and read back; a
    deck that states its source writes no is_set). While it is not set the
    summary, the source form's note and Fly's disabled reason say so in the
    engine's words, fly.run refuses before anything is built, and the
    views cut through the middle of the domain; source.set, or a source edit
    through the Deck JSON, sets it. Nothing is solved."""
    from ion_gym.io.sim_spec import SimSpec
    assert "is_set" not in session.spec.to_dict()["source"]
    lens_text = session.spec.to_json()
    man = _stage(session, _rods())
    made = session.execute("deck.from_meshes", {"meshes": man,
                                                "pitch_mm": 0.5})
    where = "set it in Ions › Source, or with source.set, before flying"
    assert f"nothing solved; the ion source is not set: {where}" in \
        made["summary"]
    assert session.spec.source.is_set is False
    text = session.spec.to_json()
    assert json.loads(text)["source"]["is_set"] is False
    assert SimSpec.from_json(text).source.is_set is False     # round trip
    caps = session.state()["capabilities"]
    assert caps["source_set"] is False
    assert caps["fly_why"] == (
        "the ion source is not set (source.is_set is false): this deck "
        "states no ion source of its own, and nothing places one "
        "automatically. Set it in Ions › Source, or with source.set, before "
        "flying.")
    assert caps["source_note"].startswith("The ion source is not set")
    with pytest.raises(CommandRefused, match="the ion source is not set"):
        session.execute("fly.run", {})
    assert session.build is None                 # refused before the build
    whys = {v["cut"]["why"] for v in session.call("view.scene", {})["views"]
            if v.get("cut")}
    assert whys == {VS.CUT_DOMAIN_MIDDLE}
    # a source edit through the Deck JSON sets it, and deck.check says so
    edited = json.loads(text)
    edited["source"]["x0_mm"] = 5.0
    check = session.call("deck.check", {"text": json.dumps(edited)})
    assert {"path": "source.is_set", "before": False, "after": True} in [
        {k: c[k] for k in ("path", "before", "after")}
        for c in check["changes"]]
    out = session.execute("deck.load_json", {"text": json.dumps(edited)})
    assert session.spec.source.is_set is True and out["notes"]
    assert session.state()["capabilities"]["fly_why"] is None
    # the same text loaded over a deck that states its source stays not set
    session.execute("deck.load_json", {"text": lens_text})
    session.execute("deck.load_json", {"text": text})
    assert session.spec.source.is_set is False
    # any source.set sets it; Undo brings the state back
    got = session.execute("source.set", {"n_ions": 3})
    assert session.spec.source.is_set is True and "is_set" in got[
        "changed"][-1]
    session.execute("session.undo")
    assert session.spec.source.is_set is False
    # a source form's Apply with nothing changed: source.set with every value
    # shown (deck.values) sets the source and changes no value
    assert session.state()["capabilities"]["source_apply"].startswith(
        "sets the ion source as shown")
    before = session.spec.source.to_dict()
    shown = session.call("deck.values", {"command": "source.set"})["values"]
    session.execute("source.set", {k: v for k, v in shown.items()
                                   if v is not None})
    assert session.spec.source.is_set is True
    assert session.spec.source.to_dict() == {
        k: v for k, v in before.items() if k != "is_set"}
    assert session.state()["capabilities"]["source_apply"] is None
    # deck.changes records it as that one source.set, which rebuilds the deck
    changes = session.call("deck.changes", {})
    assert changes["reproduces"] is True
    assert [c["command"] for c in changes["commands"]] == ["source.set"]
