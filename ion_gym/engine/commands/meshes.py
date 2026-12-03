"""A deck from bare meshes: the staged-mesh commands.

Meshes that arrive with no deck (the web server's mesh upload,
io.stl_upload.stage_meshes) are staged one by one by their content in the
uploads folder (deckfile.uploads_folder); a front end names them here by
{file name: sha256}, and every command reads them again from there and
checks their bytes. Nothing here assumes what the meshes are: what is
shown comes from the files (names, faces, extents) or is measured from
them, the pitch has no default, and the assumption a 2-D solve makes is
stated where it is chosen (solve_as).

    deck.mesh_sizing   query: the mesh table, the units line, the default
                       deck name and, with a pitch, what the deck's solve
                       costs (sim_build.sizing_for of the deck it makes)
    view.mesh_preview  query: what the View draws of the meshes before
                       anything is loaded: the meshes as their files give
                       them (SCHEMATIC), or the route's raster at the
                       pitch (PREVIEW), in view.scene's shapes
    deck.from_meshes   a new deck, undoable, replayed like deck.load: the
                       deck made from the meshes, their files installed by
                       content (a cache write) with a stl_manifest, checked
                       as deck.load_json checks a deck, and loaded, its ion
                       source not set (SourceSpec.is_set)
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

from ion_gym.engine.capabilities import SET_SOURCE_WHERE
from ion_gym.engine.commands.view import drive_group
from ion_gym.engine.deckfile import set_base, sizing_notes, uploads_folder
from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.io.stl_upload import (AXIAL_CONVENTION, DEFAULT_MARGIN_MM,
                                   DEFAULT_MESH_DECK_NAME,
                                   PLANE_2D_ASSUMPTION, bare_name_problem,
                                   has_folder_part)

# solve_as: each choice's label on screen and the phrase a summary uses
SOLVE_AS = {"3d": ("Full 3-D", "full 3-D"),
            "2d": ("2-D (x–y plane)", "2-D in the x–y plane")}
SHOW = {"meshes": "Meshes", "raster": "Raster at the pitch"}
NO_PITCH = "shown once a pitch is set: the engine proposes none"
# the sizing lines a mesh set's cost shows (SizingProposal.lines; the
# pitch is the argument itself)
COST_LINES = ("domain", "grid", "fold", "mirror", "memory", "est")
_SHA256 = re.compile(r"[0-9a-f]{64}")


def _meshes_field():
    return field(metadata={
        "label": "Meshes",
        "doc": "The staged meshes as {file name: sha256}, as the mesh "
               "upload answers (its manifest): each is read again from the "
               "uploads folder and its bytes checked against the sha256."})


def _names_field():
    return field(default=None, metadata={
        "label": "Electrode names", "empty": "each file's name",
        "doc": "{file name: electrode name} for the meshes whose electrode "
               "is named otherwise than its file. Empty: every electrode "
               "takes its file's name without the extension. Electrodes "
               "are numbered in the order of the sorted names."})


def _pitch_field(required):
    meta = {"label": "Pitch", "unit": "mm", "exclusive_minimum": 0.0,
            "doc": "The solve's node spacing, mm per node. It has no "
                   "default: the engine proposes no pitch."}
    if required:
        return field(metadata=meta)
    return field(default=None, metadata=dict(
        meta, empty="no pitch: no cost",
        doc=meta["doc"] + " Empty: no cost and no raster."))


def _margin_field():
    return field(default=DEFAULT_MARGIN_MM, metadata={
        "label": "Margin", "unit": "mm", "minimum": 0.0,
        "doc": "Vacuum around the meshes on every side, mm."})


def _solve_as_field():
    return field(default="3d", metadata={
        "label": "Solve as", "choices": tuple(SOLVE_AS),
        "choice_labels": {k: v[0] for k, v in SOLVE_AS.items()},
        "doc": f"{PLANE_2D_ASSUMPTION} {AXIAL_CONVENTION}"})


# ------------------------------------------------------------ the meshes
def _staged(session, C, meshes, names):
    """([MeshInfo] in sorted-name order, {mesh name: its staged file
    under the uploads folder}): the staged meshes read again and checked.
    Refuses by name, every problem at once: no meshes, a file name with a
    folder part, a sha256 that is not one, a mesh not staged, bytes
    changed since they were staged, bytes that are not an STL, a name
    for a file that is not among the meshes, an empty name, and a name
    used twice."""
    from ion_gym.io.stl_upload import load_mesh_bytes, staged_path
    if not meshes:
        raise CommandRefused(C, "no meshes: stage .stl files first (the mesh "
                                "upload), then name them here by file name "
                                "and sha256")
    names = dict(names or {})
    root = uploads_folder(session)
    problems, infos, files = [], [], {}
    unknown = sorted(set(names) - set(meshes))
    if unknown:
        problems.append(f"names given for files that are not among the "
                        f"meshes: {unknown}")
    for f, sha in sorted(meshes.items()):
        if has_folder_part(f):
            problems.append(f"{f!r} is not a bare file name "
                            f"({bare_name_problem(f)})")
            continue
        if not isinstance(sha, str) or not _SHA256.fullmatch(sha):
            problems.append(f"{f}: {sha!r} is not a sha256 (64 lowercase "
                            f"hex digits)")
            continue
        p = staged_path(root, f, sha)
        if not p.is_file():
            problems.append(f"{f} is missing: it is expected at {p} (staged "
                            f"there by its content, sha256 {sha[:12]}…). To "
                            f"fix it, upload {f} again (the same bytes stage "
                            f"at that path) or put the file with those bytes "
                            f"there, then run this again")
            continue
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            problems.append(f"{f}: the file at {p} no longer has the bytes "
                            f"it was staged with (sha256 {sha[:12]}…). To fix "
                            f"it, upload {f} again or put the original file "
                            f"there, then run this again")
            continue
        try:
            info = load_mesh_bytes(f, data)
        except ValueError as e:
            problems.append(f"{f} is not an STL: {e}")
            continue
        if f in names:
            given = names[f]
            if not isinstance(given, str) or not given.strip():
                problems.append(f"{f}: the electrode name {given!r} is empty")
                continue
            info.name = given.strip()
        infos.append(info)
        files[info.name] = f"{p.parent.name}/{f}"
    by_name = {}
    for info in infos:
        by_name.setdefault(info.name, []).append(info.filename)
    twice = {n: fs for n, fs in by_name.items() if len(fs) > 1}
    for n, fs in sorted(twice.items()):
        problems.append(f"the name {n!r} is used twice (files {fs}); each "
                        f"electrode needs its own")
    if problems:
        raise CommandRefused(C, "; ".join(problems))
    return sorted(infos, key=lambda m: m.name), files


def _frame_offset(infos, margin_mm):
    """The deck frame of a deck made from these meshes, as
    geometry.frame_offset_mm declares it: as exported + this offset, which
    puts the box's low corner, less the margin, at 0 (spec_from_meshes'
    -domain_min: the lattice snap moves only the far walls, so it needs
    no pitch)."""
    from ion_gym.io.stl_upload import meshes_box
    lo, _hi = meshes_box(infos)
    return float(margin_mm) - lo


def _pending(session, C, infos, files, pitch_mm, margin_mm, solve_as, name):
    """(sizing, spec): the deck the meshes would make at this pitch, read
    in place from the staged files (nothing is written or loaded);
    spec_from_meshes' deck with each electrode's file under the uploads
    folder, its source not set as deck.from_meshes leaves it. Refuses an
    invalid deck, in deck.load_json's words."""
    from ion_gym.io.stl_upload import propose_sizing, spec_from_meshes
    try:
        sizing = propose_sizing(infos, pitch=pitch_mm, margin_mm=margin_mm)
        spec = spec_from_meshes(infos, sizing, uploads_folder(session),
                                files=files, solve_3d=solve_as == "3d",
                                name=name)
    except ValueError as e:
        raise CommandRefused(C, str(e)) from e
    # as deck.from_meshes makes it: meshes say nothing about where ions are
    # born, so its source is not set (and its views cut through the metal)
    spec.source.is_set = False
    errs = spec.validate()
    if errs:
        raise CommandRefused(C, f"deck {spec.name!r} is refused: {errs}")
    return sizing, spec


def _mesh_rows(infos, offset):
    """The mesh table: each mesh's electrode label (in sorted-name order,
    the deck's), name, file, faces and extent (mm), with its box in the
    deck's frame."""
    from ion_gym.io.stl_upload import extent_text
    return [dict(label=i, name=m.name, file=m.filename, faces=int(m.n_faces),
                 extent_mm=[float(v) for v in m.extent],
                 extent_text=extent_text(m.extent),
                 lo_mm=[float(v) for v in m.aabb_min + offset],
                 hi_mm=[float(v) for v in m.aabb_max + offset])
            for i, m in enumerate(infos, start=1)]


def _mesh_drives(infos):
    """One color per mesh, in the order of the sorted names (the deck's
    electrode order), from the validated drive slots: a drive dimension
    of its own ('mesh', one group per mesh), in view.scene's drives
    shape, with each electrode's membership."""
    from ion_gym.viz import theme
    n_slots = theme.drive_slot_count()
    colors = theme.drive_colors(len(infos))
    groups = [drive_group(colors[i], m.name, m.name, 1, n_slots,
                          theme.scheme_name("fills"))
              for i, m in enumerate(infos)]
    over = [g["label"] for g in groups if g["slot"] is None]
    dim = dict(
        id="mesh", label="Mesh",
        help=("Each mesh in its own color, in the order of the sorted names "
              "(the deck's electrode order); the color says nothing about "
              "what a mesh is"),
        legend_title="Meshes", none_label="in no mesh", groups=groups,
        n_none=0, multi_label="", n_multi=0,
        note=(None if not over else
              f"{len(over)} mesh(es) past the {n_slots} drive colors are "
              f"outlined in the gray: {', '.join(over)}"))
    drives = dict(dimensions=[dim], default="mesh", reason=None,
                  none=theme.drive_none(), split_px=theme.drive_split_px(),
                  waves=[])
    return drives, {m.name: {"mesh": [m.name]} for m in infos}


def _pending_banner(session):
    if session.spec is None:
        rest = "no deck is loaded until then"
    else:
        rest = (f"the loaded deck, {session.spec.name!r}, is unchanged until "
                f"then")
    return (f"Preview of the meshes: nothing is loaded. Making the deck "
            f"(deck.from_meshes) loads them; {rest}.")


def _frame_note(offset, margin_mm):
    off = ", ".join(f"{v:g}" for v in offset)
    return (f"drawn in the deck's frame: the meshes as exported, moved by "
            f"({off}) mm so the box with its {margin_mm:g} mm margin starts "
            f"at 0, 0, 0 (geometry.frame_offset_mm of the deck they make)")


def _overlap_refusal(spec, infos, overlap, pitch_mm, note):
    """deck.from_meshes' words for voxelize.ElectrodeOverlap: the meshes
    by name, the node, how many more nodes; the pitch voxelized at; when
    every mesh starts at 0, 0, 0, that fact; the part-frame cause only as
    a possibility."""
    from ion_gym.io.stl_upload import all_start_at_origin
    names = [el.name for el in spec.geometry.electrodes]
    a, b = names[overlap.a - 1], names[overlap.b - 1]
    node = ",".join(str(int(v)) for v in overlap.node)
    more = int(overlap.n_nodes) - 1
    where = f"at node ({node})" + (
        "" if more < 1 else
        f" and {more:,} more node{'s' if more != 1 else ''}")
    at = (f"voxelized at {pitch_mm:g} mm" if note is None else
          f"voxelized at the preview pitch, {pitch_mm:g} mm: {note}")
    text = (f"{a} overlaps {b} {where} ({at}); overlapping metal cannot be "
            f"built.")
    if all_start_at_origin(infos):
        text += (" Every mesh's extent starts at 0, 0, 0 (the preview shows "
                 "them in one place): if each was exported in its own part "
                 "frame rather than the assembly's, export them from the "
                 "assembly and upload them again.")
    else:
        text += (" If the meshes were exported in different frames (a part "
                 "in its own rather than the assembly's), export them from "
                 "the assembly and upload them again.")
    return text


# ---------------------------------------------------------------- sizing
@command("deck.mesh_sizing", query=True)
@dataclass
class MeshSizing:
    """What the staged meshes are and what a deck made from them costs,
    before anything is made: one row per mesh (electrode label in the
    order of the sorted names, name, file, faces, extent in mm, its box
    in the deck's frame), what they span together (units_line: read as
    millimeters, and that every mesh starts at 0, 0, 0 when it does), the
    default deck name (deck_name: io.stl_upload.DEFAULT_MESH_DECK_NAME,
    one generic name, never read from the files) and the deck's frame
    offset. With a pitch: the cost of the
    deck's solve as its route runs it (sim_build.sizing_for of the deck
    deck.from_meshes would make, 2-D sized as 2-D) as labeled lines
    (rows: Domain, Grid, Memory, Est. solve) and fields (cost). Without
    one: no cost, and the engine's words that it proposes none. warnings:
    the units check on the meshes' own union (physics.sizing.
    units_warnings, before the margin), then the cost's other warnings.
    notes: the cost's information, each {text, tone 'info'} (cost advice,
    such as a symmetry fold not declared; none without a pitch).
    Refuses, every problem by name, what deck.from_meshes refuses about
    the meshes and names."""
    meshes: dict = _meshes_field()
    names: dict | None = _names_field()
    pitch_mm: float | None = _pitch_field(required=False)
    margin_mm: float = _margin_field()
    solve_as: str = _solve_as_field()

    def run(self, session):
        from ion_gym.io.stl_upload import extent_text, meshes_box, units_line
        from ion_gym.physics.sim_build import sizing_for
        from ion_gym.physics.sizing import aabb_span_mm, units_warnings
        C = "deck.mesh_sizing"
        infos, files = _staged(session, C, self.meshes, self.names)
        lo, hi = meshes_box(infos)
        offset = _frame_offset(infos, self.margin_mm)
        name = DEFAULT_MESH_DECK_NAME
        warnings = units_warnings(aabb_span_mm([m.aabb_min for m in infos],
                                               [m.aabb_max for m in infos]))
        n = len(infos)
        out = dict(meshes=_mesh_rows(infos, offset), n_meshes=n,
                   span_mm=[float(v) for v in hi - lo],
                   span_text=extent_text(hi - lo),
                   units_line=units_line(infos),
                   deck_name=name, pitch_mm=self.pitch_mm,
                   margin_mm=self.margin_mm, solve_as=self.solve_as,
                   solve_as_label=SOLVE_AS[self.solve_as][0],
                   frame_offset_mm=[float(v) for v in offset],
                   cost=None, cost_why=None, rows=None, warnings=warnings,
                   notes=[])
        if self.pitch_mm is None:
            out.update(cost_why=NO_PITCH,
                       rows=[dict(key="cost", label="Cost", text=NO_PITCH)],
                       text=f"{n} mesh{'es' if n != 1 else ''} read; set a "
                            f"pitch to see the cost")
            return out
        _sizing, spec = _pending(session, C, infos, files, self.pitch_mm,
                                 self.margin_mm, self.solve_as, name)
        p = sizing_for(spec)
        deck_units = units_warnings(aabb_span_mm(p.domain_min, p.domain_max))
        lines = [ln for ln in p.lines() if ln["key"] in COST_LINES]
        est = next(ln["text"] for ln in lines if ln["key"] == "est")
        out.update(
            rows=lines, warnings=warnings + [w for w in p.warnings
                                             if w not in deck_units],
            notes=sizing_notes(p),
            cost=dict(domain_mm=[float(v) for v in
                                 p.domain_max - p.domain_min],
                      dims=[int(d) for d in p.dims],
                      n_nodes=int(p.n_voxels),
                      n_nodes_solved=int(p.n_voxels_solved),
                      solver=p.solver, n_electrodes=int(p.n_electrodes),
                      mem_bases_bytes=int(p.mem_bases_bytes),
                      mem_solver_bytes=int(p.mem_solver_bytes),
                      est_solve_s=float(p.est_solve_s),
                      est_range_s=(None if p.est_range_s is None else
                                   [float(v) for v in p.est_range_s]),
                      rate_note=p.rate_note),
            text=(f"{n} mesh{'es' if n != 1 else ''}, {int(p.n_voxels):,} "
                  f"nodes, est. {est.split(' (')[0]} to solve"))
        return out


# --------------------------------------------------------------- preview
@command("view.mesh_preview", query=True)
@dataclass
class MeshPreview:
    """What the View draws of the staged meshes before anything is
    loaded, in view.scene's shapes, so the viewport draws it as a deck.
    show 'meshes': the meshes as their files give them, stamped
    SCHEMATIC (no pitch needed): the 3-D view their own triangles and
    feature edges (mesh3d; over face_budget triangles, not drawn, with
    the reason), and the three principal sections as the faces each plane
    cuts (authored), with no label cells (sections empty: there is no
    lattice before a pitch). show 'raster': the deck deck.from_meshes
    would make, as view.scene draws a deck not yet solved: the route's
    pre-solve raster at the preview pitch (stamped PREVIEW; banner: both
    pitches when the preview pitch is coarser). Both cut their sections
    by the deck's default-cut rule for a deck whose source is not set, as
    the deck made starts: through the middle (the raster: of its domain,
    view.scene's rule; the meshes: of their box, which the deck's domain
    surrounds with an even margin), never moved to find metal; a section
    whose plane crosses no metal (the meshes: no face) says so in the
    advisories (view.scene's view advisories). Both are drawn in
    the deck's frame (pending.frame_note) and color the electrodes one
    per mesh, in the order of the sorted names, from the validated drive
    slots (drives: the 'mesh' dimension); pending carries the banner
    that nothing is loaded and the note for the preview. Refuses the
    raster without a pitch, a raster the route cannot draw (overlapping
    metal in deck.from_meshes' words), and what deck.mesh_sizing
    refuses."""
    meshes: dict = _meshes_field()
    names: dict | None = _names_field()
    pitch_mm: float | None = _pitch_field(required=False)
    margin_mm: float = _margin_field()
    solve_as: str = _solve_as_field()
    show: str = field(default="meshes", metadata={
        "label": "Show", "choices": tuple(SHOW), "choice_labels": dict(SHOW),
        "doc": "'meshes': the meshes as their files give them (SCHEMATIC). "
               "'raster': the route's raster at the pitch, as the solver "
               "will see it (PREVIEW); it needs a pitch."})
    face_budget: int | None = field(default=None, metadata={
        "label": "Surface triangles", "minimum": 1,
        "doc": "Triangle budget of the 3-D view; past it the meshes' 3-D "
               "view is not drawn and says why (the raster's surface is "
               "pooled, as view.scene's). Empty: 400,000."})

    def run(self, session):
        C = "view.mesh_preview"
        infos, files = _staged(session, C, self.meshes, self.names)
        offset = _frame_offset(infos, self.margin_mm)
        drives, members = _mesh_drives(infos)
        pending = dict(banner=_pending_banner(session),
                       frame_offset_mm=[float(v) for v in offset],
                       frame_note=_frame_note(offset, self.margin_mm))
        if self.show == "raster":
            return self._raster(session, C, infos, files, drives, members,
                                pending)
        return self._meshes(infos, offset, drives, members, pending)

    def _meshes(self, infos, offset, drives, members, pending):
        """The meshes as their files give them, in the deck's frame."""
        import numpy as np

        from ion_gym.engine.commands.view import _UNITS
        from ion_gym.io.stl_resolve import parse_stl_bytes
        from ion_gym.io.stl_upload import meshes_box
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.authored import exported_overlay, exported_surface
        from ion_gym.viz.theme import authored_line, view_colors
        from ion_gym.viz.viz_core import SCHEMATIC
        lo, hi = meshes_box(infos)
        m = float(self.margin_mm)
        box_lo, box_hi = lo + offset - m, hi + offset + m
        meshes = {}
        for i, info in enumerate(infos, start=1):
            mesh = parse_stl_bytes(info.data, name=info.filename)
            mesh.apply_translation(offset)
            meshes[i] = mesh
        # each section through the middle of the meshes, as the deck they
        # make (its source not set) cuts its raster through the middle of
        # its domain; a section that crosses no face stays, and says so
        mid = 0.5 * (lo + hi) + offset
        cuts = {}
        for i, a in enumerate("xyz"):
            at = float(mid[i])
            cuts[a] = (at, VS.EXPORTED_MIDDLE, VS.faces_cross(np.concatenate(
                [np.asarray(mesh.vertices)[np.asarray(mesh.faces)][:, :, i]
                 for mesh in meshes.values()]), at))
        views = VS.exported_views(box_lo, box_hi, cuts)
        budget = (VS.DEFAULT_FACE_BUDGET if self.face_budget is None
                  else self.face_budget)
        mesh3d, why3d = exported_surface(meshes, budget)
        if mesh3d is None:
            for v in views:
                if v["kind"] == "3d":
                    v.update(enabled=False, reason=why3d)
        authored = exported_overlay(meshes, views)
        authored.update(authored_line())
        electrodes = [dict(label=i, name=info.name, file=info.filename,
                           is_grid=False, dc_v=0.0, groups=[], dc_group=None,
                           drives=members[info.name], in_labels=False,
                           hover_text=[f"mesh {info.filename} · "
                                       f"{info.n_faces:,} faces · "
                                       f"{_extent(info)} mm"],
                           note="no label array before a pitch is set")
                      for i, info in enumerate(infos, start=1)]
        gid = hashlib.sha256(json.dumps(
            ["meshes", sorted(self.meshes.items()),
             sorted((self.names or {}).items()), m, budget]).encode()
        ).hexdigest()[:16]
        pending["note"] = (
            "The meshes as their files give them, one color per mesh in the "
            "order of the sorted names, from the validated drive slots "
            "(slots 5 to 8 dashed; a ninth and later gray). Nothing is "
            f"loaded. {AXIAL_CONVENTION}")
        return dict(
            geometry_id=gid, arrays_omitted=False, field_key=None,
            source="meshes", stamp=SCHEMATIC,
            stamp_label=dict(
                stamp=SCHEMATIC, text="Meshes: as their files give them",
                title=("Not loaded and not rasterized: the views draw the "
                       f"meshes' own faces (stamp {SCHEMATIC}). With a pitch, "
                       f"the raster shows them as the solver will see them "
                       f"(stamp {VS.STAMP_PREVIEW}).")),
            pitch_mm=None, solve_pitch_mm=self.pitch_mm, banner=None,
            route=None, coords="xyz", field_dims=3, deck_kind="volume",
            default_layout="four",
            domain=dict(lo=[float(v) for v in box_lo],
                        hi=[float(v) for v in box_hi], axes=list("xyz")),
            axes3d=VS.axes3d("volume"), views=views, electrodes=electrodes,
            drives=drives, colors=view_colors(), sections={},
            mesh3d=mesh3d, pooled=None, authored=authored,
            marks=dict(bounds=[], stations=[]),
            notes=[f"meshes: {pending['frame_note']}"],
            advisories=VS.cut_advisories(views),
            cut_frames=VS.cut_frames_of("xyz", views), cut_menu=None,
            cut3d=None, path_radial=None, pending=pending,
            units=dict(_UNITS))

    def _raster(self, session, C, infos, files, drives, members, pending):
        """The deck deck.from_meshes would make, drawn by view.scene before
        a solve (the route's preview raster), its electrodes colored one
        per mesh."""
        from ion_gym.engine.session import Session
        from ion_gym.io.stl_upload import preview_pitch
        from ion_gym.physics.voxelize import ElectrodeOverlap
        if self.pitch_mm is None:
            raise CommandRefused(C, "the raster needs a pitch, and the engine "
                                    "proposes none: give pitch_mm")
        _sizing, spec = _pending(session, C, infos, files, self.pitch_mm,
                                 self.margin_mm, self.solve_as,
                                 DEFAULT_MESH_DECK_NAME)
        # no cut is named: view.scene cuts the pending deck by its default
        # rule (its source not set: through the middle of its domain), as
        # it will cut the deck once made; a slice that crosses no metal
        # says so in the scene's advisories
        args = {"source": "preview"}
        if self.face_budget is not None:
            args["face_budget"] = self.face_budget
        scratch = Session(spec=spec, registry=session.registry)
        try:
            scene = scratch.call("view.scene", args)
        except CommandRefused as e:
            if isinstance(e.__cause__, ElectrodeOverlap):
                hp, note = preview_pitch(spec)
                raise CommandRefused(C, _overlap_refusal(
                    spec, infos, e.__cause__, hp, note)) from e
            raise CommandRefused(C, f"the raster cannot be drawn: "
                                    f"{str(e).split(': ', 1)[1]}") from e
        for row, info in zip(scene["electrodes"], infos):
            row.update(drives=members[info.name], file=info.filename)
        pending["note"] = (
            "The route's raster of these meshes at the pitch, as the solver "
            "will see them (at the preview pitch when the solve pitch is too "
            f"fine to draw). Nothing is loaded. {AXIAL_CONVENTION}")
        scene.update(drives=drives, pending=pending, notes=scene["notes"] + [
            f"meshes: {pending['frame_note']}"])
        return scene


def _extent(info):
    from ion_gym.io.stl_upload import extent_text
    return extent_text(info.extent)


# ------------------------------------------------------------------- make
# Not an effect: its one write is the meshes installed by their content in
# the uploads folder, a cache write that never replaces a person's file (as
# field.solve's field cache), so a replayed script runs it like deck.load;
# on a machine where the meshes were never staged it refuses by name, with
# the path each one is expected at.
@command("deck.from_meshes", invalidates=Stage.GEOMETRY, edits_deck=True,
         new_deck=True)
@dataclass
class FromMeshes:
    """Make a deck from the staged meshes and load it, as one undoable
    command; nothing is solved. One electrode per mesh, in the order of
    the sorted names, each at 0 V, no RF groups (drives are set as on any
    deck); the ion source not set (source.is_set false: nothing places
    one, and fly.run refuses until source.set sets it); the domain is the
    meshes' box with the margin on every side,
    at the pitch, solved in full 3-D or in 2-D as solve_as states
    (io.stl_upload.spec_from_upload). The meshes are installed by their
    content in the uploads folder, side by side under their file names
    (io.stl_upload.install_dir, as an uploaded deck's are), and the deck
    reads them there with a stl_manifest, so its JSON alone reloads on
    this machine. Before anything is installed the meshes are voxelized
    as the route builds them, at the preview pitch (io.stl_upload.
    mesh_overlap). Refuses by name: no meshes, a file that is not
    an STL or not staged, a name used twice, overlapping metal (the
    meshes by name, the node, how many more), a mesh the pitch leaves no
    node of, and anything deck.load_json refuses. Returns the summary
    with the deck's name, its electrodes, the pitch, the margin, how it
    is solved, where its meshes are installed and notes."""
    meshes: dict = _meshes_field()
    pitch_mm: float = _pitch_field(required=True)
    name: str | None = field(default=None, metadata={
        "label": "Deck name", "empty": DEFAULT_MESH_DECK_NAME,
        "doc": f"The new deck's name. Empty: {DEFAULT_MESH_DECK_NAME}, one "
               f"generic name for every mesh set (never read from the "
               f"files' names)."})
    names: dict | None = _names_field()
    margin_mm: float = _margin_field()
    solve_as: str = _solve_as_field()

    def run(self, session):
        from ion_gym.engine.commands.deck import _loadable_text
        from ion_gym.io.stl_upload import (install_dir, mesh_overlap,
                                           spec_from_upload)
        C = "deck.from_meshes"
        infos, files = _staged(session, C, self.meshes, self.names)
        name = (self.name.strip() if self.name and self.name.strip()
                else DEFAULT_MESH_DECK_NAME)
        sizing, pending = _pending(session, C, infos, files, self.pitch_mm,
                                   self.margin_mm, self.solve_as, name)
        try:
            overlap, h_checked, note = mesh_overlap(pending)
        except ValueError as e:
            # the voxelizer's other refusals (a mesh the pitch leaves no
            # node of), in its words
            raise CommandRefused(C, str(e)) from e
        if overlap is not None:
            raise CommandRefused(C, _overlap_refusal(
                pending, infos, overlap, h_checked, note))
        before = None if session.spec is None else session.spec.name
        folder = install_dir(uploads_folder(session),
                             {m.filename: hashlib.sha256(m.data).hexdigest()
                              for m in infos})
        made = spec_from_upload(infos, {}, sizing, folder,
                                solve_3d=self.solve_as == "3d", name=name)
        # meshes say nothing about where ions are born, and nothing places
        # a source for them: the deck starts with its source not set, and
        # a flight refuses until a person sets it
        made.source.is_set = False
        # the deck as deck.load_json would load its text: every refusal
        # of a deck entering the session, in this command's name
        spec, _doc = _loadable_text(session, C, made.to_json(), None)
        session.spec = spec
        set_base(session, None, "loaded")
        n = len(infos)
        els = [el.name for el in spec.geometry.electrodes]
        # the folder is named, not its path (it is in stl_dir): the note is
        # shown, and a screenshot of it must not carry a home folder
        notes = [f"{n} mesh file(s) installed by their content in the "
                 f"uploads folder, with a stl_manifest: the deck's JSON "
                 f"alone reloads on this machine"]
        if note is not None:
            notes.append(f"overlap checked at the preview pitch, "
                         f"{h_checked:g} mm: {note}")
        summary = (f"Made the deck {name!r} from {n} mesh"
                   f"{'es' if n != 1 else ''}: {n} electrode"
                   f"{'s' if n != 1 else ''} ({', '.join(els)}) at 0 V, "
                   f"{SOLVE_AS[self.solve_as][1]}, pitch {self.pitch_mm:g} "
                   f"mm, nothing solved; the ion source is not set: set it "
                   f"in {SET_SOURCE_WHERE}, before flying. Set their drives "
                   f"as on any deck; until a solve the views draw what the "
                   f"solver will see (the route's pre-solve raster).")
        if before is not None:
            summary += f" Undo brings back {before!r}."
        return dict(name=name, summary=summary, n_meshes=n, electrodes=els,
                    pitch_mm=float(self.pitch_mm),
                    margin_mm=float(self.margin_mm), solve_as=self.solve_as,
                    solve_as_label=SOLVE_AS[self.solve_as][0],
                    stl_dir=str(folder),
                    stl_manifest=dict(spec.geometry.stl_manifest),
                    frame_offset_mm=list(spec.geometry.frame_offset_mm),
                    overlap_checked_pitch_mm=h_checked, notes=notes)
