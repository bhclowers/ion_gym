"""view.*: what the viewport draws, as plain data (ion_gym.viz.view_scene).

view.scene is a query: the loaded deck's views (ids, labels, axis names
and units, extents, which draw and why not), the electrode label array
each 2-D view draws (the build's own labels after a solve, the route's
pre-solve raster before one, stamped), the 3-D view's surface, every
electrode's drive membership with its color, the bounds and stations,
and the colors, each in light and dark.

view.paths is a query: a stored run's ion paths in the deck frame, with
the channel each view draws them at (an r-z section's by the radial
choice: signed x or r), each path's mass, fate and color, and
the decimation the engine applied, stated; a run flown on another
geometry is not drawn, and the result says why. With live it reads the
running flight's finished ions instead, batch by batch.

view.density is a query: where a stored run's ions spent their time,
binned into each 2-D view's cells (viz.path_density), with the end of
every ion for the end marks.

view.capture is an effect: the same views drawn by the core's static
renderer (viz_core.render_mpl) and written as a PNG, for reports and MCP;
the result names the file and the renderer.

view.field_export is an effect: view.field's cuts as the CSV file its
csv option returns as bytes, written to disk, for a caller that takes no
download (MCP).

Arrays travel as the protocol's binary frames; nothing here converts a
unit or invents a label.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from ion_gym.engine.commands.analysis import (_RZ_ONLY, SCHEMES,
                                              _flown_charge,
                                              _label_mode_field, _radial,
                                              _radial_field)
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.viz import field_layer as FL
from ion_gym.viz.theme import (DEFAULT_MODE, MODES, mode_label, path_palettes,
                               path_scheme, text_scale_range)

# the deck-frame lengths a result carries, by key (the protocol reads an
# array's unit from this map)
_UNITS = dict(extent_mm="mm", cell_mm="mm", edges="mm", runs="mm",
              ghost_runs="mm",
              positions="mm", dash_px="px", split_px="px",
              pitch_mm="mm", solve_pitch_mm="mm", pooled_pitch_mm="mm",
              at_mm="mm", pos_mm="mm", lo="mm", hi="mm", dc_v="V",
              points="mm", step_mm="mm", first_mm="mm", last_mm="mm")

_CUT_DOC = ("Where the sections cut a 3-D deck (and a planar deck's axial "
            "views), as {axis: position}; on an r-z deck, x (the axis) "
            "places the end-on view's axial node when rz_end_on is 'cut'. "
            "An axis left out cuts through the source position (the nearest "
            "node to it), or, when the source is not set, through the "
            "domain's middle node. No slice is moved to find metal: one "
            "whose plane crosses no metal of the labels drawn stays where "
            "it is, and the result's advisories say where it looked and "
            "what it found. "
            "A position given here is never moved but to the domain: one "
            "outside it is cut at the domain's nearest edge node, and the "
            "advisories say so.")
_PATH_UNITS = dict(positions="mm", r="mm", mass="Da")


def _subject_field():
    """The subject every view command takes on an open assembly (the
    View's Show): what the views draw, separate from
    the stage being edited."""
    return field(default=None, metadata={
        "label": "Show",
        "doc": "On an open assembly: 'assembly', the whole assembly in the "
               "world frame (each stage's own section placed by its "
               "declared pose, the seams dashed, the assembly flight's "
               "paths), or a stage's name, that stage in its own frame as "
               "any deck. Empty: the loaded deck (on an assembly, the stage "
               "being edited)."})


def _subject(session, name, subject):
    """What a view command draws: the session itself (no subject, or the
    stage being edited), a parked stage's view of it (engine.assembly.
    StageView: that stage's spec and build), or view_scene.SUBJECT_ASSEMBLY
    (the whole assembly, returned as that string). Refuses a subject
    without an open assembly and a name that is not one of its stages."""
    from ion_gym.engine.assembly import StageView
    from ion_gym.viz import view_scene as VS
    if subject is None:
        return session
    a = session.assembly
    if a is None:
        raise CommandRefused(name, f"subject {subject!r} needs an open "
                                   f"assembly (assembly.load); the loaded "
                                   f"deck is a single deck")
    if subject == VS.SUBJECT_ASSEMBLY:
        return VS.SUBJECT_ASSEMBLY
    if subject not in a.names:
        raise CommandRefused(name, f"no stage {subject!r} in the assembly; "
                                   f"Show takes {VS.SUBJECT_ASSEMBLY!r} or a "
                                   f"stage: {a.names}")
    return session if subject == a.editing else StageView(session, subject)


def _not_on_assembly(name, what):
    """The refusal of a view command the whole assembly does not draw, in
    view_scene.ASSEMBLY_NOT_DRAWN's words."""
    from ion_gym.viz import view_scene as VS
    return CommandRefused(name, VS.ASSEMBLY_NOT_DRAWN[what])

# how a path's end is marked, by fate: a cross where the ion struck metal,
# a dot where it left through a bound, a detector or the domain, timed
# out, or ended without a recorded fate
_CROSS_FATES = (0,)


def _need_deck(session, name):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    return session.spec


def _label_grid(session, spec, field_key, source):
    """(LabelGrid, note): the solved labels when the session's build was
    made for this field key, else the preview raster; `source` forces
    one ('solved' refuses without a matching build)."""
    from ion_gym.viz import view_scene as VS
    b = session.build
    current = b is not None and b.field_key == field_key
    if source == "preview":
        return VS.preview_label_grid(spec), "the preview raster, as asked"
    if not current:
        if source == "solved":
            why = ("no field has been solved in this session"
                   if b is None else
                   "the solved field is for another geometry (its field "
                   "key differs from the deck's)")
            raise CommandRefused("view.scene", f"no solved labels to draw: "
                                               f"{why}; run field.solve, or "
                                               f"ask for source 'preview'")
        # worded for either Draw: under As designed the raster is not
        # drawn, but hover and pick read it as the solver's grid
        return VS.preview_label_grid(spec), (
            "not solved for the deck as it stands: the route's pre-solve "
            "raster stands in for the solver's grid")
    try:
        return VS.solved_label_grid(spec, b.model), "the solved labels"
    except ValueError as e:
        if source == "solved":
            raise CommandRefused("view.scene", f"the build's labels cannot "
                                               f"be drawn: {e}") from e
        # the build carries no usable label array: the preview raster
        # stands in (As solved draws it, stamped PREVIEW), and the note says
        # why
        return VS.preview_label_grid(spec), (
            f"the build's labels cannot be drawn ({e}): the route's "
            f"pre-solve raster stands in for them")


def _geometry_id(field_key, grid, cuts, views, face_budget, cut3d=None):
    """A short id of everything the arrays depend on: a client that holds
    this id holds the arrays. cut3d: the 3-D cut and opening, when either
    is not the default."""
    parts = [field_key, grid.source, grid.pitch_mm,
             sorted((a, k) for a, (k, _at, _w) in cuts.items()),
             sorted(views), face_budget]
    if cut3d is not None:
        parts.append(cut3d)
    text = json.dumps(parts)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# a drive dimension's words: what its button says when hovered, and what
# its gray means
_DIM_HELP = {
    "kind": ("Each electrode by the kinds of drive it carries: RF, "
             "traveling wave, DC ladder; gray: fixed DC only"),
    "rf_group": ("Each electrode by its RF group (a traveling wave's phase "
                 "groups are listed under TW phase)"),
    "tw_phase": "Each electrode by its traveling-wave phase group",
    "dc_ladder": "Each electrode by its DC ladder; gray: on no ladder",
}
_DIM_NONE = {"rf_group": "in no RF group", "tw_phase": "in no wave phase",
             "dc_ladder": "on no ladder"}
_DIM_NOUN = {"kind": "drive kind", "rf_group": "RF group",
             "tw_phase": "TW phase", "dc_ladder": "DC ladder"}
_DIM_PLURAL = {"kind": "kinds", "rf_group": "RF groups",
               "tw_phase": "phase groups", "dc_ladder": "ladders"}


def drive_group(c, key, label, n_electrodes, n_slots, fills_name) -> dict:
    """One group of a drive dimension in a drive slot's color `c`
    (theme.drive_colors): its key, label, slot, colors (light, dark and
    Electric Bugaloo), the dash of its edge, how many electrodes it holds
    and, past the fill set's n_slots colors (`fills_name`, the set's name),
    the note that it is filled in the neutral."""
    return dict(
        key=key, label=label, slot=c["slot"],
        color=dict(token=c["token"], **{m: c[m] for m in MODES}),
        dash_px=c["dash_px"], n_electrodes=int(n_electrodes),
        note=(None if c["slot"] is not None else
              f"past the {n_slots} colors of {fills_name}: filled in the "
              f"neutral"))


def drive_dimensions(spec, neutral=None, fills=None) -> dict:
    """The drive dimensions the deck declares, for filling its electrodes
    by one dimension at a time, and each electrode's groups in each.

    Dimensions, in the tokens' order: 'kind' (drive kind, when the deck
    declares two or more of RF, traveling wave and DC ladder; fixed slots
    RF 1, traveling wave 2, DC ladder 3), 'rf_group' (the RF groups that
    are not a wave's phase groups), 'tw_phase' (the phase groups of the
    traveling waves, is_wave), 'dc_ladder' (the DC ladders). Groups take
    the drive slots in deck order (theme.drive_colors: slots 1-8, slots 5-8
    with a dashed edge, the ninth and later the none color, the neutral);
    each group's color carries its value in every mode. The default is
    'kind' with two or more kinds, else the one dimension the deck
    declares, else None (no drives: every electrode is in the neutral).
    `neutral`: the viewer's electrode neutral per mode (theme.check_neutral),
    the defaults for a mode it leaves out. `fills`: the viewer's electrode
    fill set (theme.check_scheme's 'fills'; the default when None): the
    groups take its colors, and past its count the neutral.

    Returns (drives, members): drives = {dimensions [{id, label, help,
    legend_title, none_label, groups [{key, label, slot, color {token,
    light, dark, bugaloo}, dash_px, n_electrodes, note}], n_none,
    multi_label, n_multi, note}], default, reason, none {token, light,
    dark, bugaloo}, split_px, waves}; members = one {dimension id: [group
    keys, in slot order]} per electrode, in deck order."""
    return _drive_dims([dict(spec=spec, stage=None, label=None)], neutral,
                       fills)


def _drive_dims(parts, neutral=None, fills=None):
    """drive_dimensions over one deck or over the stages of a whole
    assembly (parts: [{spec, stage (its name, or None for a deck), label
    (its label, '1 funnel')}], in flight order). On the whole assembly the
    dimensions are over the union of the stages: Drive kind offered when the
    stages together carry two or more kinds; each stage's groups keyed and
    labeled by their stage ('funnel › RFA', '1 funnel › RFA'), never
    matched across stages by name, their slots in flight order; each group
    keyed by stage carries its stage and its own key (pick_key), the key a
    viewer's pick names it by. members: every stage's electrodes in flight
    order."""
    from ion_gym.engine.commands.drive import is_wave, tw_ladders
    from ion_gym.viz import theme
    staged = any(p["stage"] is not None for p in parts)
    names = dict(rf_group=[], tw_phase=[], dc_ladder=[])
    els, waves = [], []

    def key_of(p, g):
        return g if p["stage"] is None else f"{p['stage']} › {g}"

    owner = {}
    for p in parts:
        spec = p["spec"]
        mine = [t for t in tw_ladders(spec) if is_wave(t)]
        tw_groups = {g for t in mine for g in t["groups"]}
        for g in spec.geometry.rf_groups:
            k = key_of(p, g.name)
            names["tw_phase" if g.name in tw_groups else "rf_group"].append(k)
            owner[k] = (p, g.name)
        for g in spec.geometry.dc_groups:
            k = key_of(p, g.name)
            names["dc_ladder"].append(k)
            owner[k] = (p, g.name)
        els += [(p, el) for el in spec.geometry.electrodes]
        waves += [key_of(p, t["prefix"]) for t in mine]

    def groups_of(p, el, dim):
        if dim == "dc_ladder":
            return [key_of(p, el.dc_group)] if el.dc_group else []
        return [key_of(p, g) for g in el.group_names()
                if key_of(p, g) in names[dim]]

    def label_of(k):
        p, g = owner[k]
        return g if p["stage"] is None else f"{p['label']} › {g}"

    kinds_tok = theme.drive_kinds()
    dim_of_kind = dict(rf="rf_group", tw="tw_phase", dc_ladder="dc_ladder")
    kinds = [k for k in kinds_tok
             if k in dim_of_kind and names[dim_of_kind[k]]]
    labels = theme.drive_dimensions()
    n_slots = theme.scheme_fill_count(fills)
    fills_name = theme.scheme_name("fills", fills)
    members = [dict() for _ in els]
    dims = []
    for dim in labels:
        if dim == "kind":
            if len(kinds) < 2:
                continue
            keys = kinds
            slots = {k: kinds_tok[k]["slot"] for k in kinds}
            glabel = {k: kinds_tok[k]["label"] for k in kinds}
            for m, (p, el) in zip(members, els):
                m[dim] = [k for k in kinds
                          if groups_of(p, el, dim_of_kind[k])]
            none_label = kinds_tok["dc"]["label"]
        else:
            keys = names[dim]
            if not keys:
                continue
            slots = {k: n + 1 for n, k in enumerate(keys)}
            glabel = {k: label_of(k) for k in keys}
            for m, (p, el) in zip(members, els):
                mine = groups_of(p, el, dim)
                m[dim] = [k for k in keys if k in mine]
            none_label = _DIM_NONE[dim]
        colors = theme.drive_colors(max(slots.values()), neutral, fills)
        groups = [drive_group(colors[slots[k] - 1], k, glabel[k],
                              sum(k in m[dim] for m in members), n_slots,
                              fills_name)
                  for k in keys]
        if staged:
            for g in groups:
                p, own = owner.get(g["key"], (None, g["key"]))
                g.update(stage=None if p is None else p["stage"],
                         pick_key=own)
        over = [g["label"] for g in groups if g["slot"] is None]
        dims.append(dict(
            id=dim, label=labels[dim], help=_DIM_HELP[dim],
            legend_title=(f"Electrodes by {_DIM_NOUN[dim]}"
                          + ("" if not staged else
                             ", across the stages" if dim == "kind" else
                             ", keyed by stage") + f" · {fills_name}"),
            none_label=none_label, groups=groups,
            n_none=sum(not m[dim] for m in members),
            multi_label=(f"two or more {_DIM_PLURAL[dim]}: filled in the "
                         f"first, their colors alternating on the edge"),
            n_multi=sum(len(m[dim]) > 1 for m in members),
            note=(None if not over else
                  f"{len(over)} group(s) past the {n_slots} colors of "
                  f"{fills_name} are filled in the neutral: "
                  f"{', '.join(over)}")))
    if not dims:
        default, reason = None, (
            ("no stage declares an" if staged else "the deck declares no")
            + " RF group, traveling wave or DC ladder, so no electrode has "
              "a drive color")
    else:
        default = "kind" if dims[0]["id"] == "kind" else (
            dims[0]["id"] if len(dims) == 1 else None)
        reason = None
        if default is None:
            raise ValueError(f"drive dimensions {[d['id'] for d in dims]}: "
                             f"two or more without a drive kind, which the "
                             f"kinds rule cannot produce")
    return dict(dimensions=dims, default=default, reason=reason,
                none=theme.drive_none(neutral),
                split_px=theme.drive_split_px(),
                waves=waves), members


def electrodes_and_drives(spec, grid, neutral=None, fills=None):
    """Every electrode's drive membership (as data) and the drive
    dimensions (drive_dimensions, with the viewer's `neutral` and fill set
    `fills`). An electrode's `drives` names its groups in each dimension,
    in slot order; `groups` lists its RF groups and dc_group its DC ladder,
    as the deck states them.

    Returns (rows, drives)."""
    import numpy as np
    drives, members = drive_dimensions(spec, neutral, fills)
    present = set(int(v) for v in np.unique(grid.labels))
    rows = []
    for i, el in enumerate(spec.geometry.electrodes, start=1):
        rows.append(dict(
            label=i, name=el.name, is_grid=bool(el.is_grid),
            dc_v=float(spec.dc_effective(el)),
            groups=list(el.group_names()), dc_group=el.dc_group,
            drives=members[i - 1], in_labels=i in present,
            hover_text=drive_text(spec, el),
            note=(None if i in present else
                  ("a grid: the kernel does not treat it as metal, so it "
                   "has no node in the label array" if el.is_grid else
                   "no node of the label array is this electrode's"))))
    return rows, drives


_AUTHORED_ARRAYS = ("runs", "run_offsets", "run_label")


def _authored(spec, grid, views, omit):
    """The authored overlay (viz.authored.authored_overlay) with how it is
    drawn (width and dash, CSS px; its color is colors['authored']). With
    `omit` (the client holds this geometry) each view keeps its metadata
    only. An overlay the core cannot build is not drawn, and its reason
    says why; the rest of the scene stands."""
    from ion_gym.viz.authored import authored_overlay
    from ion_gym.viz.theme import authored_line
    try:
        ov = authored_overlay(spec, grid, views)
    except (ValueError, OSError) as e:
        ov = dict(views={}, reason=(f"the Design overlay cannot be drawn: "
                                    f"{type(e).__name__}: {e}"))
    if omit:
        ov["views"] = {k: {f: v for f, v in d.items()
                           if f not in _AUTHORED_ARRAYS}
                       for k, d in ov["views"].items()}
    ov.update(authored_line())
    return ov


def _marks(spec):
    """The declared bounds and stations, in the deck frame."""
    from ion_gym.physics.stats import enabled_planes
    from ion_gym.viz.viz_core import BOUND_LABEL_SUFFIX
    bounds = [dict(axis=ax, at_mm=float(mm),
                   label=f"{lbl}{BOUND_LABEL_SUFFIX}")
              for lbl, ax, mm in enabled_planes(spec)]
    stations = [dict(name=st.name, kind=st.kind, axis=st.axis,
                     pos_mm=float(st.pos_mm), on_hit=st.on_hit,
                     window={a: [float(lo), float(hi)]
                             for a, (lo, hi) in (st.window or {}).items()})
                for st in (spec.stations or [])]
    return dict(bounds=bounds, stations=stations)


# the arrays of a view's declared metal (viz.declared), left out with `have`
_DECLARED_ARRAYS = ("positions", "index", "tri_label", "runs", "run_offsets",
                    "run_label", "ghost_runs", "ghost_run_offsets",
                    "ghost_run_label")
_MESH_ARRAYS = ("positions", "index", "tri_label", "edges", "edge_label")


def _declared(spec, grid, views, sections, radial, face_budget, cut3, opening,
              omit):
    """The declared metal (viz.declared.declared_metal) of the drawn views;
    with `omit` (the client holds this geometry) each view keeps its
    metadata only, and the 3-D bodies their note."""
    from ion_gym.viz.declared import declared_metal
    d = declared_metal(spec, grid, views, sections, radial, face_budget,
                       cut3, opening)
    if omit:
        d["views"] = {k: {f: x for f, x in v.items()
                          if f not in _DECLARED_ARRAYS}
                      for k, v in d["views"].items()}
        if d["mesh3d"] is not None:
            d["mesh3d"] = {f: x for f, x in d["mesh3d"].items()
                           if f not in _MESH_ARRAYS}
    return d


def draw_block(grid, views, authored, declared, why_not=None) -> dict:
    """The Metal menu's Draw (theme paths.metal.draw): its words, choices
    and default; whether it applies (why_not: the reason it does not); the
    stamp said once for every view under each choice (stamp_labels); and
    Show's toggle under each, which draws the other drawing's outline
    (overlay: its label and help, and why it draws nothing, or None)."""
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.theme import metal_words
    w = metal_words()
    over = w["overlay"]
    solved = over["solved" if grid is None or grid.stamp == VS.SOLVER
                  else "preview"]
    return dict(
        label=w["draw"]["label"], choices=w["draw"]["choices"],
        default=w["draw"]["default"], enabled=why_not is None,
        reason=why_not,
        stamp_labels=(None if grid is None else dict(
            as_designed=VS.designed_stamp_label(grid),
            as_solved=VS.stamp_label(grid, views))),
        overlay=dict(
            as_designed=dict(solved, reason=None),
            as_solved=dict(over["design"], reason=authored.get("reason"))),
        designed_reason=None if declared is None else declared.get("reason"))


def _dimension_reason(spec, dim) -> str:
    """Why a drive dimension of the Colors menu does not apply to the deck,
    measured from what it declares."""
    if dim == "kind":
        return ("the deck declares fewer than two kinds of drive (RF, "
                "traveling wave, DC ladder)")
    if dim == "rf_group":
        return ("the deck declares no RF group" if not spec.geometry.rf_groups
                else "every RF group the deck declares is a traveling wave's "
                     "phase group (listed under TW phase)")
    if dim == "tw_phase":
        return "the deck declares no traveling wave"
    if dim == "dc_ladder":
        return "the deck declares no DC ladder"
    raise ValueError(f"no reason worded for drive dimension {dim!r}")


def _volts(v: float) -> str:
    """A voltage as the legend writes it ('−3500', '0', '87.5')."""
    return f"{v:g}".replace("-", "−")


def _dc_legend(words, electrodes, scale, kept=None, n_stages=None,
               scheme_name=None) -> dict:
    """The DC voltage legend: its title (naming the DC voltage scale in
    force, `scheme_name`) and unit, the scale's stops in every mode, its
    ends (symmetric about 0 V), the ticks, a mark at each voltage the
    electrodes take, with their names, and `kept`: the line saying the
    viewer's picks under the other choices are kept (DC voltage takes none),
    or None. On the whole assembly (n_stages) one scale over every electrode
    of every stage, each named 'stage › electrode'."""
    from ion_gym.viz.theme import MODES
    vs = [float(e["dc_v"]) for e in electrodes]
    lim = max((abs(v) for v in vs), default=0.0)
    lo, hi = -lim, lim
    ticks = [lo, 0.0, hi] if lim > 0 else [0.0]
    marks = {}
    for e in electrodes:
        marks.setdefault(float(e["dc_v"]), []).append(
            e.get("full_name", e["name"]))
    at = (lambda v: 0.5) if lim == 0 else (lambda v: 0.5 + 0.5 * v / lim)
    n = len(electrodes)
    if n_stages is not None:
        text = (f"{n} electrodes in {n_stages} "
                f"{'stage' if n_stages == 1 else 'stages'}"
                + ("" if not n else
                   f", {_volts(min(vs))} to {_volts(max(vs))} V")
                + f" · one scale, {_volts(lo)} to {_volts(hi)} V (its ends "
                  f"at the largest |V| of any stage); each voltage marked "
                  f"above the bar, “stage › electrode” in its tooltip")
    elif n and len(marks) == 1:
        text = f"every electrode at {_volts(vs[0])} V: one color"
    elif n <= 3:
        text = " · ".join(f"{e['name']} {_volts(e['dc_v'])} V"
                          for e in electrodes)
    else:
        text = (f"{n} electrodes, {_volts(min(vs))} to {_volts(max(vs))} V "
                f"(each marked above the bar; names in its tooltip)")
    return dict(title=(f"{words['legend_title']} ({words['unit']})"
                       + ("" if n_stages is None else
                          ", one scale over every stage")
                       + ("" if scheme_name is None else
                          f" · {scheme_name}")),
                unit=words["unit"], lo_v=lo, hi_v=hi,
                stops={m: scale[m] for m in MODES}, rule=scale["rule"],
                ticks=[dict(value=t, text=_volts(t)) for t in ticks],
                marks=[dict(value=v, at=at(v), names=names,
                            text=f"{', '.join(names)}: {_volts(v)} V")
                       for v, names in sorted(marks.items())],
                text=text, kept=kept)


def _each_legend(words, electrodes, entries, stages=None,
                 scheme_name=None) -> dict:
    """The Each electrode legend: its title (naming the fill set in force,
    `scheme_name`), each electrode with a color of its own (deck order, the
    fill set's colors, or the viewer's pick), with its entry's words
    (entries: own, text, pick_title, pick_note, pick_warn), and the rest in
    the neutral, named. On the whole assembly (stages: [{name, label}] in
    flight order) the same per stage, each stage's electrodes the set's
    colors in its own order (stages: [{stage, label, items, rest}]), the
    items and rest also listed whole; each item names its stage and the key
    a pick names it by (pick_key, its own name)."""
    def own(e):
        return e["colors"]["each"]["slot"] is not None \
            or e["colors"]["each"].get("own", False)

    def item(e):
        out = dict(label=e["label"], name=e["name"],
                   color=e["colors"]["each"],
                   **entries[e.get("key", e["name"])])
        if stages is not None:
            out.update(stage=e["stage"], pick_key=e["name"])
        return out

    def rest_of(els):
        rest = [e for e in els if not own(e)]
        return None if not rest else dict(
            count=len(rest), text=f"{len(rest)} more in the neutral",
            names=[e.get("full_name", e["name"]) for e in rest],
            color=rest[0]["colors"]["each"])
    named = "" if scheme_name is None else f" · {scheme_name}"
    out = dict(title=words["legend_title"] + named,
               items=[item(e) for e in electrodes if own(e)],
               rest=rest_of(electrodes))
    if stages is not None:
        out["title"] = f"{words['legend_title']}, each stage its own{named}"
        out["stages"] = []
        for st in stages:
            mine = [e for e in electrodes if e["stage"] == st["name"]]
            out["stages"].append(dict(
                stage=st["name"], label=st["label"],
                items=[item(e) for e in mine if own(e)],
                rest=rest_of(mine)))
    return out


# a pick's forms (view.scene and view.capture picks): exactly one is given
_PICK_FORMS = ("slot", "neutral", "color")
_PICK_DOC = ("Colors the viewer picked, one per legend entry: a list of "
             "{choice, key, and one of slot, neutral or color}. choice: "
             "'each' (key an electrode's name) or a drive dimension (kind, "
             "rf_group, tw_phase, dc_ladder; key a group's key); DC voltage "
             "takes none. slot: one of the electrode family's colors (1 to "
             "8, in the theme's own version); neutral: true, the theme's "
             "electrode neutral; color: '#rrggbb', drawn as given in every "
             "theme. Each pick colors its entry under its own choice only; "
             "a custom color is checked (contrast on each surface and on the "
             "darkest 3-D face, ΔE from the path palette's first color, the "
             "blue hues, a look-alike entry) and warned, never refused. A "
             "malformed pick is refused; one whose electrode or group the "
             "deck does not have is left out with a note. Empty: none.")
_NEUTRAL_DOC = ("The electrode neutral per theme, {mode: choice} (light and "
                "dark; Preferences › Appearance › Electrode neutral): the "
                "color of an electrode at 0 V under DC voltage and of one in "
                "no group under a drive choice; the DC scale's middle follows "
                "it. A mode left out takes its default.")
_SCHEME_DOC = ("The electrodes' DC voltage scale and fill set, {dc, fills} "
               "(Preferences › Appearance › Electrode colors; one choice for "
               "every theme that offers them, each theme drawing its own "
               "version): dc one of theme.scheme_choice_ids('dc'), its stops "
               "re-centered on the electrode neutral; fills one of "
               "theme.scheme_choice_ids('fills'), the colors of Each "
               "electrode and the drive groups in order, past its last color "
               "the neutral. A kind left out takes its default (Teal–orange); "
               "Electric Bugaloo keeps its own colors. The legends and the "
               "statement name the schemes drawn.")


def _check_picks(picks) -> list:
    """The viewer's picks, checked: each {choice, key} and one of slot (a
    slot of the electrode family, 1 to theme.drive_slot_count()), neutral
    (true) or color ('#rrggbb'); choice 'each' or a drive dimension
    (theme.drive_dimensions), never DC voltage; one pick per entry. Returns
    [{choice, key, form, value}]; refuses (ValueError) anything else in
    words that name the pick."""
    from ion_gym.viz import theme
    if picks is None:
        return []
    if not isinstance(picks, list):
        raise ValueError(f"picks is a list of {{choice, key, and one of "
                         f"{list(_PICK_FORMS)}}}, got {picks!r}")
    dims = list(theme.drive_dimensions())
    n = theme.drive_slot_count()
    seen, out = set(), []
    for i, p in enumerate(picks, start=1):
        where = f"pick {i}"
        if not isinstance(p, dict):
            raise ValueError(f"{where} is {p!r}, not {{choice, key, ...}}")
        extra = sorted(set(p) - {"choice", "key", "stage", *_PICK_FORMS})
        if extra:
            raise ValueError(f"{where} has {extra}; a pick is {{choice, key}} "
                             f"(and its stage on the whole assembly) and one "
                             f"of {list(_PICK_FORMS)}")
        cid, key = p.get("choice"), p.get("key")
        stage = p.get("stage")
        if "stage" in p and (not isinstance(stage, str) or not stage):
            raise ValueError(f"{where}: stage {stage!r} names no stage")
        if cid == "dc_voltage":
            raise ValueError(f"{where}: DC voltage takes no pick; its fills "
                             f"are a measurement")
        if cid not in ["each", *dims]:
            raise ValueError(f"{where}: choice {cid!r} is not one a pick "
                             f"applies to: 'each' or a drive dimension {dims}")
        if not isinstance(key, str) or not key:
            raise ValueError(f"{where}: key {key!r} names no electrode (Each "
                             f"electrode) or group (a drive choice)")
        forms = [f for f in _PICK_FORMS if f in p]
        if len(forms) != 1:
            raise ValueError(f"{where} ({key!r}) takes one of "
                             f"{list(_PICK_FORMS)}, got {forms or 'none'}")
        form, value = forms[0], p[forms[0]]
        if form == "slot" and (isinstance(value, bool)
                               or not isinstance(value, int)
                               or not 1 <= value <= n):
            raise ValueError(f"{where} ({key!r}): slot {value!r} is outside "
                             f"1 to {n}, the electrode family's slots")
        if form == "neutral" and value is not True:
            raise ValueError(f"{where} ({key!r}): neutral is true (the "
                             f"theme's electrode neutral), got {value!r}")
        if form == "color" and not theme.is_hex(value):
            raise ValueError(f"{where} ({key!r}): color {value!r} is not "
                             f"#rrggbb")
        if (stage, cid, key) in seen:
            raise ValueError(f"{where}: a second pick for {key!r} under "
                             f"{cid!r}; one pick per entry")
        seen.add((stage, cid, key))
        out.append(dict(choice=cid, key=key, form=form, stage=stage,
                        value=value.lower() if form == "color" else value))
    return out


def _deck_picks(name, picks) -> list:
    """The picks of a view that draws one deck: a pick naming a stage is
    the whole assembly's (subject 'assembly'), refused here in words."""
    staged = [p for p in picks if p["stage"] is not None]
    if staged:
        raise CommandRefused(name, f"pick for {staged[0]['key']!r} names "
                                   f"stage {staged[0]['stage']!r}: a pick "
                                   f"names its stage on the whole assembly "
                                   f"(subject 'assembly') only; this view "
                                   f"draws one deck")
    return picks


def _assembly_picks(picks, names) -> tuple:
    """The whole assembly's picks as its entries are keyed: (picks, dropped).
    A pick under Each electrode or a drive group names its stage and is
    keyed 'stage › key', one memory with Show › that stage. Drive kind's
    entries span the stages, so the whole assembly's own kind picks name no
    stage; a stage's own kind pick belongs to that stage's view and is not
    drawn here. A pick under any other choice naming no stage, or a stage
    the assembly does not have, is left out with a note."""
    out, dropped = [], []
    for p in picks:
        st = p["stage"]
        if p["choice"] == "kind":
            if st is None:
                out.append(p)
            continue
        if st is None or st not in names:
            dropped.append(dict(
                choice=p["choice"], key=p["key"],
                text=(f"{p['key']}: a pick on the whole assembly names its "
                      f"stage; its color is kept, not drawn"
                      if st is None else
                      f"{st} › {p['key']}: the assembly has no stage "
                      f"{st!r}; its color is kept, not drawn")))
            continue
        out.append(dict(p, key=f"{st} › {p['key']}"))
    return out, dropped


def _pick_color(p, palette, none) -> dict:
    """A checked pick's color in every mode, {token, <mode>}: a slot of the
    fill set (`palette`; it follows the theme), the neutral in force (also
    for a slot past the set's last color), or the custom color as given."""
    from ion_gym.viz.theme import MODES
    if p["form"] == "slot":
        if p["value"] > len(palette):
            return dict(none)
        c = palette[p["value"] - 1]
        return dict(token=c["token"], **{m: c[m] for m in MODES})
    if p["form"] == "neutral":
        return dict(none)
    return dict(token="custom", **{m: p["value"] for m in MODES})


def _pick_statement(p, label, color, others, scheme, pw, fam,
                    n_slots) -> dict:
    """What the engine says about one pick drawn for the entry `label`:
    {choice, key, label, source, slot, color, checks (a custom color's,
    theme.picked_color_checks), warning, note, short}: a slot of the fill
    set `fam` (n_slots colors; a slot past them is the neutral, said so)
    and the neutral are the palette's (checked with it), a custom color is
    checked; any pick within the look-alike ΔE of another entry of the same
    legend (`others`: [(label, color)]) is warned. Never refuses."""
    from ion_gym.viz import theme
    spec = theme.fill_check_spec()
    checks, warns = None, []
    if p["form"] == "slot" and p["value"] > n_slots:
        lead = (f"{fam} slot {p['value']} is past its {n_slots} colors: the "
                f"neutral, {color['light']} in Light, {color['dark']} in "
                f"Dark (Preferences › Appearance › Electrode colors). "
                f"Checked with the palette.")
        short = f"{fam} slot {p['value']}, the neutral"
    elif p["form"] == "slot":
        lead = (f"{fam} slot {p['value']}: {color['light']} in Light, "
                f"{color['dark']} in Dark (a palette color follows the "
                f"theme). Checked with the palette.")
        short = f"{fam} slot {p['value']}"
    elif p["form"] == "neutral":
        lead = (f"The neutral: {color['light']} in Light, {color['dark']} in "
                f"Dark (it follows the theme and Preferences › Appearance › "
                f"Electrode neutral). Checked with the palette.")
        short = "the neutral"
    else:
        first = {m: theme.scheme_colors(scheme, m)[0] for m in theme.MODES}
        checks = theme.picked_color_checks(p["value"], first)
        lt, dk = checks["modes"]["light"], checks["modes"]["dark"]
        lead = (f"Custom {p['value']}, drawn as given in every theme. On the "
                f"light surface {lt['flat']:.2f}:1, on the dark "
                f"{dk['flat']:.2f}:1; ΔE {lt['slot1_delta_e']:.1f} (light) and "
                f"{dk['slot1_delta_e']:.1f} (dark) from the ions’ first "
                f"color.")
        warns = list(checks["warnings"])
        short = f"custom {p['value']}"
    near = min(((theme.delta_e(color[m], c[m]), name)
                for name, c in others for m in ("light", "dark")),
               default=None)
    look = None
    if near is not None and near[0] < float(spec["look_alike_delta_e"]):
        look = (f"within ΔE {near[0]:.1f} of {near[1]}’s color: the two "
                f"entries will look alike")

    def sentence(parts):
        text = "; ".join(parts)
        return f" {text[:1].upper()}{text[1:]}." if text else ""
    note = lead + sentence(warns) + sentence([look] if look else [])
    every = warns + ([look] if look else [])
    return dict(choice=p["choice"], key=p["key"], label=label,
                source={"slot": "slot", "neutral": "neutral",
                        "color": "custom"}[p["form"]],
                slot=p["value"] if p["form"] == "slot" else None,
                color=dict(color), checks=checks,
                warning="; ".join(every) if every else None, note=note,
                short=short)


def _offer_note(label, color_text, pw) -> str:
    """The popover's note for an entry with no pick: its color now, and
    what can be picked."""
    return f"{label}: {color_text}. {pw['offer']}"


def _apply_picks(electrodes, drives, picks, scheme, w, fills=None) -> dict:
    """Puts the viewer's checked picks on the entries they name (an
    electrode's Each color, a drive dimension's group color, each marked
    own) and gives every entry its words (entries {choice: {key: {own,
    text, pick_title, pick_note, pick_warn}}}; a group's are set on it).
    A pick whose electrode, group or dimension the deck does not have is
    left out, with a note (dropped). `fills` is the viewer's fill set (the
    palette a slot pick names). Returns {statements, dropped, counts,
    reset, entries}."""
    from ion_gym.viz import theme
    pw = w["pick"]
    fam = theme.scheme_words({"fills": fills} if fills else None)[
        "fills"]["label"]
    n_slots = theme.scheme_fill_count(fills)
    # the fill set's colors (a slot pick follows the theme) and the neutral
    # in force (a neutral pick follows the viewer's choice of it)
    palette = theme.drive_colors(n_slots, None, fills)
    none = drives["none"]
    by = {}
    for p in picks:
        by.setdefault(p["choice"], {})[p["key"]] = p
    labels = dict(theme.drive_dimensions(), each=w["each"]["label"])
    statements, dropped, entries = [], [], {}

    def entry(name, picked, offer):
        return dict(own=picked is not None,
                    text=f"{name} · {pw['own']}" if picked else name,
                    pick_title=f"{name}’s color",
                    pick_note=offer if picked is None else picked["note"],
                    pick_warn=picked is not None
                    and picked["warning"] is not None)

    # Each electrode: an electrode's own color (keyed by its name, or on the
    # whole assembly by 'stage › name')
    def key_of(e):
        return e.get("key", e["name"])

    def full(e):
        return e.get("full_name", e["name"])
    names = {key_of(e): e for e in electrodes}
    mine = by.get("each", {})
    for key, p in mine.items():
        if key not in names:
            dropped.append(dict(choice="each", key=key,
                                text=f"{key}: no electrode of that name; its "
                                     f"color is kept, not drawn"))
            continue
        e = names[key]
        e["colors"]["each"] = dict(e["colors"]["each"],
                                   **_pick_color(p, palette, none), own=True)
    order = ("its place in its stage's order"
             if any("stage" in e for e in electrodes) else
             "its place in deck order")
    each_out = {}
    for e in electrodes:
        p = mine.get(key_of(e))
        c = e["colors"]["each"]
        stmt = None
        if p is not None:
            others = [(full(o), o["colors"]["each"]) for o in electrodes
                      if o is not e]
            stmt = _pick_statement(p, full(e), c, others, scheme, pw, fam,
                                   n_slots)
            statements.append(stmt)
        where = (f"{fam} slot {c['slot']}, {order}"
                 if c["slot"] is not None else
                 f"the neutral, past the {n_slots} colors of {fam} in "
                 f"{order.split('in ', 1)[-1]}")
        each_out[key_of(e)] = dict(entry(full(e), stmt,
                                         _offer_note(full(e), where, pw)),
                                   text=(f"{e['name']} · {pw['own']}"
                                         if stmt else e["name"]))
    entries["each"] = each_out
    # a drive dimension: a group's color
    dims = {d["id"]: d for d in drives["dimensions"]}
    for cid, mine in by.items():
        if cid != "each" and cid not in dims:
            for key in mine:
                dropped.append(dict(
                    choice=cid, key=key,
                    text=f"{key} under {labels[cid]}: the deck has no "
                         f"{labels[cid]} to color by; its color is kept, not "
                         f"drawn"))
    for cid, d in dims.items():
        mine = by.get(cid, {})
        keys = {g["key"] for g in d["groups"]}
        for key in mine:
            if key not in keys:
                dropped.append(dict(choice=cid, key=key,
                                    text=f"{key}: no {_DIM_NOUN[cid]} of that "
                                         f"name; its color is kept, not "
                                         f"drawn"))
        for g in d["groups"]:
            if g["key"] in mine:
                g["color"] = _pick_color(mine[g["key"]], palette, none)
        out = {}
        for g in d["groups"]:
            p = mine.get(g["key"])
            stmt = None
            if p is not None:
                others = [(o["label"], o["color"]) for o in d["groups"]
                          if o is not g]
                if d["n_none"]:
                    others.append((d["none_label"], none))
                stmt = _pick_statement(p, g["label"], g["color"], others,
                                       scheme, pw, fam, n_slots)
                statements.append(stmt)
            where = (f"the {g['label']} group’s color, {fam} slot {g['slot']}"
                     if g["slot"] is not None else
                     f"the neutral, past the {n_slots} colors of {fam}")
            g.update(entry(g["label"], stmt,
                           _offer_note(g["label"], where, pw)))
            out[g["key"]] = {k: g[k] for k in ("own", "text", "pick_title",
                                               "pick_note", "pick_warn")}
        entries[cid] = out
    counts = {}
    for s in statements:
        counts[s["choice"]] = counts.get(s["choice"], 0) + 1
    return dict(statements=statements, dropped=dropped, counts=counts,
                reset={c: f"{pw['reset_all']} ({n})" for c, n in
                       counts.items()},
                entries=entries)


def _kept_line(picked, labels) -> str | None:
    """The DC voltage legend's line on the picks it does not draw: none
    when no pick is drawn under another choice."""
    n = sum(picked["counts"].values())
    if not n:
        return None
    under = [labels[c] for c in picked["counts"]]
    return (f"your {'color' if n == 1 else 'colors'} under "
            f"{' and '.join(under)} {'is' if n == 1 else 'are'} kept; DC "
            f"voltage shows the scale")


def electrode_colors(spec, electrodes, drives, neutral=None, picks=None,
                     scheme=None, stages=None, dropped=None,
                     electrode_scheme=None) -> dict:
    """The Colors menu: each choice in order (the drive dimensions, then DC
    voltage and Each electrode) with its label, help, where its color goes
    (target: every choice fills the electrode, its edge in the axis ink),
    whether the deck can use it and, when not, why; the default (the
    deck's drive default when it declares a drive dimension, else DC
    voltage); and the legends of DC voltage and Each electrode (a drive
    dimension's legend is its groups, in drives). Each electrode's resolved
    colors are set on its row (colors: dc_voltage {<mode>: color}, each: a
    drive slot's color), so a front end interpolates nothing. `neutral`
    (theme.check_neutral) is the viewer's electrode neutral per mode: the
    DC scale's middle and the fill past the drive colors. `picks`
    (_check_picks) are the viewer's colors for legend entries, put on the
    entries they name (an electrode's Each color, a group's color in
    drives) and stated (picks: statements, dropped, counts, reset); the
    popover's words, scopes, the fill set's colors and its name (family) and
    the neutral are `pick`. `scheme`: the path palette a custom pick is
    checked against. `electrode_scheme` (theme.check_scheme; the defaults
    when None) is the viewer's DC voltage scale and fill set: the DC
    colors, Each electrode's colors (the drives were made with the same
    fill set), the legends' titles naming them, and `scheme` (its words:
    theme.scheme_words, the Colors menu's foot among them).

    On the whole assembly (stages: [{name, label, spec}] in flight order;
    the electrodes every stage's, each with its stage, key 'stage › name'
    and full_name '1 funnel › name'; drives _drive_dims over the stages):
    the choices over the union of the stages, one not one stage can use
    disabled with the reason; DC voltage on ONE scale symmetric about 0 V
    over every electrode of every stage (its ends at ± the largest |V| of
    any electrode of any stage: the same color is the same voltage on
    either side of a seam); Each electrode per stage (each stage's
    electrodes the fill set's colors in its own order); `dropped` the
    assembly's picks left out before (_assembly_picks)."""
    from ion_gym.viz import theme
    from ion_gym.viz import view_scene as VS
    sch = theme.check_scheme(electrode_scheme)
    said = theme.scheme_words(sch)
    w = theme.metal_words()["colors"]
    have = {d["id"] for d in drives["dimensions"]}

    def why(dim):
        if stages is None:
            return _dimension_reason(spec, dim)
        return _assembly_dimension_reason([s["spec"] for s in stages], dim)
    choices = [dict(id=dim, label=label, help=_DIM_HELP[dim], target="fill",
                    enabled=dim in have,
                    reason=None if dim in have else why(dim))
               for dim, label in theme.drive_dimensions().items()]
    for cid in ("dc_voltage", "each"):
        choices.append(dict(id=cid, label=w[cid]["label"], help=w[cid]["help"],
                            target="fill", enabled=True, reason=None))
    scale = theme.dc_voltage_scale(neutral, sch["dc"])
    # one scale over every electrode given (every stage's, on the whole
    # assembly)
    lim = max((abs(float(e["dc_v"])) for e in electrodes), default=0.0)
    groups = ([electrodes] if stages is None else
              [[e for e in electrodes if e["stage"] == s["name"]]
               for s in stages])
    for mine in groups:
        # Each electrode: the fill set's colors in deck order, restarting
        # with each stage on the whole assembly
        each = theme.drive_colors(len(mine), neutral, sch["fills"])
        for e, c in zip(mine, each):
            t = 0.5 if lim == 0 else 0.5 + 0.5 * float(e["dc_v"]) / lim
            e["colors"] = dict(
                dc_voltage=dict(token=scale["token"],
                                **{m: theme.scale_color(scale[m], t)
                                   for m in theme.MODES}),
                each=c)
    picked = _apply_picks(electrodes, drives, picks or [],
                          scheme or theme.THEME_SCHEME, w, sch["fills"])
    picked["dropped"] = list(dropped or []) + picked["dropped"]
    labels = dict(theme.drive_dimensions(), each=w["each"]["label"])
    pw = w["pick"]
    pickable = ["each"] + [d["id"] for d in drives["dimensions"]]
    return dict(label=w["label"], title=w["title"], scope=w["scope"],
                foot=w["foot"] if stages is None else VS.ASSEMBLY_COLORS_FOOT,
                scheme=said,
                choices=choices,
                default=drives["default"] or "dc_voltage",
                legends=dict(
                    dc_voltage=_dc_legend(
                        w["dc_voltage"], electrodes, scale,
                        _kept_line(picked, labels),
                        None if stages is None else len(stages),
                        said["dc"]["name"]),
                    each=_each_legend(w["each"], electrodes,
                                      picked["entries"]["each"], stages,
                                      said["fills"]["name"])),
                pick=dict(
                    words={k: pw[k] for k in ("hint", "palette", "neutral",
                                              "custom", "choose", "reset",
                                              "close")},
                    scopes={c: (f"{labels[c]} · {pw['workspace']}" if c ==
                                "each" else f"{labels[c]} · {pw['a_group']} "
                                            f"· {pw['workspace']}")
                            for c in pickable},
                    palette=[dict(slot=c["slot"], token=c["token"],
                                  **{m: c[m] for m in theme.MODES})
                             for c in theme.drive_colors(
                                 said["fills"]["count"], None,
                                 sch["fills"])],
                    neutral=dict(drives["none"]),
                    family=said["fills"]["label"]),
                picks={k: picked[k] for k in ("statements", "dropped",
                                              "counts", "reset")})


def _assembly_dimension_reason(specs, dim) -> str:
    """Why a drive dimension of the Colors menu applies to no stage of the
    whole assembly, measured from what the stages declare."""
    if dim == "kind":
        return ("the stages together declare fewer than two kinds of drive "
                "(RF, traveling wave, DC ladder)")
    if dim == "rf_group":
        return ("no stage declares an RF group"
                if not any(s.geometry.rf_groups for s in specs) else
                "every RF group the stages declare is a traveling wave's "
                "phase group (listed under TW phase)")
    if dim == "tw_phase":
        return "no stage declares a traveling wave"
    if dim == "dc_ladder":
        return "no stage declares a DC ladder"
    raise ValueError(f"no reason worded for drive dimension {dim!r}")


def _assembly_colors(stage_rows, neutral, picks, scheme,
                     electrode_scheme=None) -> tuple:
    """(electrodes, drives, electrode_colors) of the whole assembly: every
    stage's electrodes in flight order (stage_rows: [{name, label, spec,
    grid}]), each numbered across the assembly (label: the stage's own
    label plus the electrodes of the stages before it, label_offset on
    its stage; local_label its own) and named by its stage (stage, key
    'stage › name', full_name '1 stage › name'); the drive dimensions over
    the stages (_drive_dims); the Colors menu over them (electrode_colors
    with stages), the viewer's picks keyed by stage (_assembly_picks), in
    the viewer's DC voltage scale and fill set (`electrode_scheme`,
    theme.check_scheme)."""
    import numpy as np

    from ion_gym.viz import theme
    sch = theme.check_scheme(electrode_scheme)
    drives, members = _drive_dims(
        [dict(spec=r["spec"], stage=r["name"], label=r["label"])
         for r in stage_rows], neutral, sch["fills"])
    rows, offset, k = [], 0, 0
    for r in stage_rows:
        present = set(int(v) for v in np.unique(r["grid"].labels))
        els = r["spec"].geometry.electrodes
        r["label_offset"] = offset
        for i, el in enumerate(els, start=1):
            rows.append(dict(
                label=offset + i, local_label=i, name=el.name,
                stage=r["name"], key=f"{r['name']} › {el.name}",
                full_name=f"{r['label']} › {el.name}",
                is_grid=bool(el.is_grid),
                dc_v=float(r["spec"].dc_effective(el)),
                groups=list(el.group_names()), dc_group=el.dc_group,
                drives=members[k], in_labels=i in present,
                hover_text=drive_text(r["spec"], el), note=None))
            k += 1
        offset += len(els)
    kept, dropped = _assembly_picks(picks, {r["name"] for r in stage_rows})
    colors = electrode_colors(None, rows, drives, neutral, kept, scheme,
                              stages=stage_rows, dropped=dropped,
                              electrode_scheme=sch)
    return rows, drives, colors


@command("view.scene", query=True)
@dataclass
class Scene:
    """What the viewport draws for the loaded deck. Returns the views
    (view_scene.AXIS_TABLE: id, label, kind, axes with name, unit, deck
    axis and trajectory channel, extent in mm, enabled or the reason not,
    stamp, note, primary), the label array each 2-D view draws as cells
    with each electrode's outline as closed runs along the exact staircase
    (sections; an r-z end-on view as rings, with what a hover over them
    names: view_scene.end_on_hover), the 3-D view's surface
    (mesh3d) and what was coarsened to fit its budget (pooled), every
    electrode's drive membership in each drive dimension (electrodes), the
    drive dimensions the outlines are colored by, one at a time, with
    their colors, dashes and the default (drives), the authored overlay
    of each view (authored: the declared shapes, or an STL's faces cut by
    the view, as runs in the cells' frame, SCHEMATIC; the reason where a
    view has none), the fixed colors, the bounds and stations (marks),
    the source (solved or preview) with its stamp and pitches, the
    stamp's words on screen, once for every view (stamp_label: stamp,
    text, title; view_scene.stamp_label), each view's cut (axis, its
    name on screen, node, position, node count, step, text, whether its
    plane crosses metal, the why when it is drawn elsewhere than put, its
    advisory), the view advisories (advisories: {text, level, scope
    'view', label, view}, one per view and slice: a slice that crosses no
    metal stays where it was put and says where it looked and what it
    found; a slice drawn at the domain's nearest edge says why; shown
    with the deck's advisories, never over the views), the cuts as the 3-D view marks them (cut_frames:
    a closed outline of each cut plane in the deck frame), the field
    layer's menu (field_layer: view.field's choices with their labels,
    the steps and the defaults after a solve), the stops of each scale
    kind's default for paths colored by a channel (path_scales: magnitude
    and signed, in light and dark), the 3-D surface's feature edges per
    body (mesh3d.feature_edges, for the metal drawn as outlines only),
    each electrode's drives in words (electrodes hover_text), the Cut
    menu's choices and words (cut_menu) and the 3-D cut drawn (cut3d: a
    plane on a 3-D or planar deck, the surface clipped there and capped
    with the section at the cut node, mesh3d.caps and mesh3d.cut; an r-z
    deck's opening), the Paths menu's Radial row on an r-z deck
    (path_radial: its words, each choice with the z–r section's vertical
    axis, and the one chosen, by which the views list that axis), the
    Metal menu's Draw (draw: As designed, the default, or As solved, with
    the stamp said under each and Show's toggle under each:
    draw_block), the Colors menu (electrode_colors: its choices, default
    and legends; each electrode's resolved fill colors on its row; with
    the viewer's electrode neutral per theme, neutral, the viewer's DC
    voltage scale and fill set, electrode_scheme, named in the legends and
    in its scheme words (the menu's foot among them), and the colors the
    viewer picked for legend entries, picks, each stated with its checks,
    and the popover's words, pick), the
    declared metal of each view (declared: viz.declared, the shapes the
    deck declares filled, and the 3-D view's declared bodies), and
    geometry_id. With have
    equal to geometry_id, the arrays are left out and only the metadata
    returns."""
    views: list | None = field(default=None, metadata={
        "label": "Views", "items": str,
        "doc": "View ids to draw (as the result's views list them); "
               "empty: every view of the deck."})
    source: str = field(default="auto", metadata={
        "label": "Electrodes from",
        "choices": ("auto", "solved", "preview"),
        "doc": "'solved': the build's own label array (refused when the "
               "deck is not solved as it stands); 'preview': the route's "
               "pre-solve raster; 'auto': solved when the session's build "
               "matches the deck's geometry, else the preview."})
    cut_mm: dict | None = field(default=None, metadata={
        "label": "Section cuts", "unit": "mm", "doc": _CUT_DOC})
    rz_end_on: str = field(default="projection", metadata={
        "label": "End-on view", "choices": ("projection", "cut"),
        "applies": _RZ_ONLY,
        "doc": "r-z decks: the end-on view draws every axial node's rings "
               "projected along the axis ('projection'), or the rings of "
               "one axial node ('cut': the x cut, where the field layer "
               "draws that node's field)."})
    have: str | None = field(default=None, metadata={
        "label": "Geometry held",
        "doc": "The geometry_id the client already holds; when it is "
               "current, the arrays are left out."})
    face_budget: int | None = field(default=None, metadata={
        "label": "Surface triangles",
        "doc": "Triangle budget of the 3-D surface; past it the surface is "
               "pooled and the result says so. Empty: 400,000."})
    cut3d: dict | None = field(default=None, metadata={
        "label": "3-D cut",
        "doc": "Cut the 3-D view of a 3-D or planar deck, as {axis, keep}: "
               "the plane normal to axis at that axis's section cut "
               "(cut_mm, one cut per axis), keeping the metal 'below' or "
               "'above' it, capped with the section at the cut node; the "
               "axes are those the deck's sections cut (cut_menu). On the "
               "whole assembly (subject 'assembly'): one plane normal to a "
               "world axis, at cut_mm's position on it (empty: by the "
               "default-cut rule), each stage it crosses cut in its own "
               "frame at its own node, an r-z stage revolved the whole turn "
               "and then cut; {axis: 'none'} for no plane. Empty: the whole "
               "surface; on the whole assembly the default plane, through "
               "its axis (cut_menu plane_default)."})
    opening: str | None = field(default=None, metadata={
        "label": "Opening", "applies": _RZ_ONLY,
        "doc": "r-z decks: the 3-D view's opening, 'quarter' (the revolve "
               "from 90 to 360 degrees), 'half' (180 to 360: the z–r "
               "section faces the camera) or 'none' (the whole revolve, "
               "no cut faces); empty: 'quarter'. On the whole assembly: "
               "'quarter' cuts the quarter between the two world planes "
               "through its axis away from every stage (with no plane), "
               "'none' or empty none."})
    radial: str = _radial_field()
    subject: str | None = _subject_field()
    neutral: dict | None = field(default=None, metadata={
        "label": "Electrode neutral", "doc": _NEUTRAL_DOC})
    picks: list | None = field(default=None, metadata={
        "label": "Picked colors", "doc": _PICK_DOC})
    scheme: str = field(default="ion_gym", metadata={
        "label": "Path palette", "choices": SCHEMES,
        "doc": "The palette the ion paths take by mass (the viewer's path "
               "palette): a custom pick's ΔE is measured from its first "
               "color."})
    electrode_scheme: dict | None = field(default=None, metadata={
        "label": "Electrode colors", "doc": _SCHEME_DOC})

    def colors_asked(self, name):
        """(neutral, picks, electrode_scheme) as asked, checked
        (theme.check_neutral, _check_picks, theme.check_scheme); refused in
        their words."""
        from ion_gym.viz import theme
        try:
            return (theme.check_neutral(self.neutral),
                    _check_picks(self.picks),
                    theme.check_scheme(self.electrode_scheme))
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e

    def run(self, session):
        from ion_gym.physics.sim_build import build_route, solved_field_key
        from ion_gym.viz import path_color as PC
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.theme import view_colors
        name = "view.scene"
        neutral, picks, sch = self.colors_asked(name)
        target = _subject(session, name, self.subject)
        if isinstance(target, str):
            return _assembly_scene(self, session, neutral, picks, sch)
        picks = _deck_picks(name, picks)
        session = target
        spec = _need_deck(session, name)
        try:
            route = build_route(spec)
            field_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"the deck cannot be drawn: "
                                       f"{type(e).__name__}: {e}") from e
        if route.builder == "unwired":
            raise CommandRefused(name, f"route 'unwired' (coords "
                                       f"{route.coords!r}): no builder "
                                       f"makes this deck, so there is no "
                                       f"label array to draw")
        if self.rz_end_on not in ("projection", "cut"):
            raise CommandRefused(name, f"rz_end_on {self.rz_end_on!r}: one "
                                       f"of 'projection', 'cut'")
        if self.rz_end_on == "cut" and route.coords != "rz":
            raise CommandRefused(name, f"rz_end_on 'cut' applies to r-z "
                                       f"decks; this deck's coords are "
                                       f"{route.coords!r}")
        try:
            grid, source_note = _label_grid(session, spec, field_key,
                                            self.source)
            cuts = VS.resolve_cuts(spec, grid, self.cut_mm,
                                   rz_end_on=self.rz_end_on == "cut")
            cut3, opening = scene_cut3d(
                grid, cuts, self.cut3d,
                VS.DEFAULT_OPENING if self.opening is None else self.opening)
            radial = VS.check_radial(grid.kind, self.radial)
            views = VS.view_list(spec, grid, cuts, opening=opening,
                                 radial=radial)
        except CommandRefused:
            raise                       # already says what did not line up
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e
        frames = VS.cut_frames(grid, views)
        known = [v["id"] for v in views]
        if self.views:
            bad = [v for v in self.views if v not in known]
            if bad:
                raise CommandRefused(name, f"no view {bad} on this deck; its "
                                           f"views are {known}")
            views = [v for v in views if v["id"] in self.views]
        if self.face_budget is not None and self.face_budget < 1:
            raise CommandRefused(name, f"face_budget must be at least 1, "
                                       f"got {self.face_budget}")
        gid = _geometry_id(field_key, grid, cuts, [v["id"] for v in views],
                           self.face_budget,
                           cut3d=None if cut3 is None and opening ==
                           VS.DEFAULT_OPENING else [cut3, opening])
        omit = self.have == gid
        sections, mesh3d, pooled, full = {}, None, None, {}
        for v in views:
            if not v["enabled"]:
                continue
            if v["kind"] == "3d":
                if omit:
                    continue
                try:
                    mesh3d, pooled = VS.surface_mesh(
                        spec, grid, self.face_budget, cut=cut3,
                        opening=opening)
                except ValueError as e:
                    raise CommandRefused(name, str(e)) from e
                continue
            if grid.kind == "rz" and v["kind"] == "end-on":
                sec = VS.rz_end_on(grid, None if v["cut"] is None
                                   else v["cut"]["node"])
            else:
                sec = VS.section_cells(spec, grid, v)
            full[v["id"]] = sec
            if omit:
                sec = {k: sec[k] for k in ("kind", "extent_mm", "cell_mm",
                                           "hover") if k in sec}
            sections[v["id"]] = sec
        electrodes, drives = electrodes_and_drives(spec, grid, neutral,
                                                   sch["fills"])
        colors_by = electrode_colors(spec, electrodes, drives, neutral, picks,
                                     self.scheme, electrode_scheme=sch)
        declared = _declared(spec, grid, views, full, radial,
                             self.face_budget, cut3, opening, omit)
        lab, node0 = grid.display_labels()
        h = grid.pitch_mm
        lo = [float(node0[i]) - h / 2 for i in range(lab.ndim)]
        hi = [float(node0[i]) + (lab.shape[i] - 0.5) * h
              for i in range(lab.ndim)]
        notes = [f"electrodes: {source_note}"]
        if grid.banner:
            notes.append(grid.banner)
        if any(e["is_grid"] and not e["in_labels"] for e in electrodes):
            notes.append("grid electrodes are not in the label array (the "
                         "kernel flies through them); they draw with the "
                         "Design overlay")
        authored = _authored(spec, grid, views, omit)
        return dict(
            geometry_id=gid, arrays_omitted=omit, field_key=field_key,
            source=grid.source, stamp=grid.stamp,
            stamp_label=VS.stamp_label(grid, views),
            draw=draw_block(grid, views, authored, declared),
            electrode_colors=colors_by, declared=declared, pitch_mm=h,
            solve_pitch_mm=grid.solve_pitch_mm, banner=grid.banner,
            route=route.builder, coords=route.coords,
            field_dims=route.field_dims, deck_kind=grid.kind,
            default_layout=VS.default_layout(grid),
            domain=dict(lo=lo, hi=hi, axes=list("xyz"[:lab.ndim])),
            axes3d=VS.axes3d(grid.kind), views=views,
            electrodes=electrodes, drives=drives,
            colors=view_colors(),
            sections=sections, mesh3d=mesh3d, pooled=pooled,
            authored=authored, marks=_marks(spec), notes=notes,
            advisories=VS.cut_advisories(views),
            cut_frames=frames, field_layer=FL.menu(),
            path_scales={k: PC.scale_stops(k) for k in PC.SCALE_KINDS},
            cut_menu=cut_menu(grid, cuts),
            cut3d=cut3d_statement(grid, cut3, opening),
            path_radial=(None if VS.radial_menu(grid.kind) is None else
                         dict(VS.radial_menu(grid.kind), chosen=radial)),
            units=dict(_UNITS))


FIELD = "view.field"


def _field_values(session, b, quantity, drive):
    """(values on the build's stored nodes, note): the quantity at the
    drive snapshot (field_layer.node_values), computed once per build,
    quantity and drive, so moving a cut or changing the range or the
    lines reuses it."""
    import weakref
    key =(b.field_key, b.weights_signature, quantity, drive)
    held = session.field_layer_cache
    # the build is held weakly: a replaced build's arrays are not kept
    if held is not None and held["build"]() is b and held["key"] == key:
        return held["payload"]
    try:
        payload = FL.node_values(b.model, quantity, drive)
    except ValueError as e:
        # the core's words: a table drive has no RF peak, a model that
        # does not declare its fields
        raise CommandRefused(FIELD, str(e)) from e
    session.field_layer_cache = dict(key=key, build=weakref.ref(b),
                                     payload=payload)
    return payload


def _field_staleness(spec, b):
    """Whether the build's field is weighted for another drive than the
    deck's (pipeline Weights signatures), with the words and the action a
    front end shows."""
    from ion_gym.engine.pipeline import Stage, signatures
    try:
        now = signatures(spec)[Stage.WEIGHTS]
    except (ValueError, OSError) as e:
        raise CommandRefused(FIELD, f"the deck's drive signature cannot be "
                                    f"computed: {type(e).__name__}: "
                                    f"{e}") from e
    stale = b.weights_signature != now
    return dict(
        stale=stale, field_weights=b.weights_signature, deck_weights=now,
        reason=("the drive changed since the field was weighted (DC, drive "
                "groups or waveforms)" if stale else None),
        banner=("Drive changed: the field is drawn for the voltages before "
                "the edit (hatched) until it is re-weighted: seconds, no "
                "re-solve." if stale else None),
        action=(dict(command="field.solve", label="Re-weight",
                     help="field.solve re-weights the cached bases for the "
                          "current voltages: seconds, no re-solve")
                if stale else None))


def _view_note(grid, view, legend, radial):
    """A view's caption while the field is drawn on it (an r-z section's
    names where the radial choice places the paths)."""
    from ion_gym.viz import view_scene as VS
    cut = view.get("cut")
    if grid.coords == "rz" and view["kind"] == "end-on":
        return (f"metal and field at {cut['text']}, revolved for display · "
                f"paths projected")
    if grid.coords == "rz":
        return (f"{legend}, the solved plane · mirrored about the axis · "
                f"{VS.RZ_RADIAL[radial].paths_note}")
    if cut is not None:
        return view["note"].replace("metal cut at", "metal and field cut at",
                                    1)
    return f"{legend} on the solved plane · paths projected"


@command(FIELD, query=True)
@dataclass
class Field:
    """The solved field as a layer of the views, shaded and contoured.
    Needs a field solved for the deck's geometry (field.solve); refused
    otherwise, and refused in the core's words for what the core cannot
    draw (a table drive has no RF peak). For each 2-D view, the node
    values of the quantity on that view's cut, never resampled (values
    f4, rows on the view's vertical axis, NaN on metal nodes; the same
    cut and cell edges as view.scene's metal): an r-z section is the
    solved plane mirrored about the axis, its end-on view one axial node
    revolved (rings, with that node's metal rings beside them, metal); the
    3-D view shades none and says so, and cut_frames outlines the cuts it
    marks. The quantity
    with its name, symbol and unit; the drive it is drawn at (RF peak or
    DC only) with each drive group's voltage there; one scale for every
    view from every vacuum node of the solved field (lo, hi, the rule,
    the clipped count, and the kind of scale it is drawn on: 'magnitude'
    or 'signed', whose colors are the viewer's choice of that kind in the
    theme's scales.choices, the default named; no colors); the contour
    levels and each view's contour lines (segments with their level);
    the legend's words; the stamp, field key and the Weights signature
    the field was weighted with, and whether the deck's drive has moved
    since (stale, with the banner and the re-weight action); zero, with
    the reason, when every vacuum node reads 0 (nothing to shade);
    csv_refused, why the cuts cannot be exported now (None: they can);
    notes and a status line. With csv, instead: the node values of every
    drawn cut as a CSV file (field_layer.cuts_csv: the same nodes at full
    precision, the deck, field key, quantity and drive in its '#' lines),
    as bytes with the file name, refused as csv_refused says;
    view.field_export writes the same file to disk instead (for a caller
    that takes no download)."""
    quantity: str = field(default=FL.DEFAULTS["quantity"], metadata={
        "label": "Quantity", "choices": tuple(FL.QUANTITIES),
        "doc": "'potential': φ in V; 'e_mag': |E| in V/mm; 'e_axial': the "
               "axial component of E in V/mm, signed."})
    drive: str = field(default=FL.DEFAULTS["drive"], metadata={
        "label": "Drive", "choices": tuple(FL.DRIVES),
        "doc": "'rf_peak': every drive group at the reference peak instant "
               "ω t = π/2 on its own clock (a sine group at amplitude × "
               "cos(phase)), on the DC; 'dc': every drive group at 0 V, "
               "offsets kept. A table drive has no RF peak."})
    range: str = field(default=FL.DEFAULTS["range"], metadata={
        "label": "Range", "choices": tuple(FL.RANGES),
        "doc": "'auto': up to the 99th percentile of |value| over the "
               "vacuum nodes, nodes beyond at the end colors; 'full': the "
               "largest."})
    lines: int = field(default=FL.DEFAULTS["lines"], metadata={
        "label": "Contour lines",
        "doc": f"About how many contour lines (0: none), 0 to "
               f"{FL.LINES_MAX}; the levels are round steps, so the count "
               f"drawn can differ and the result states it."})
    cut_mm: dict | None = field(default=None, metadata={
        "label": "Section cuts", "unit": "mm", "doc": _CUT_DOC})
    views: list | None = field(default=None, metadata={
        "label": "Views", "items": str,
        "doc": "View ids to draw (as view.scene lists them); empty: every "
               "view of the deck."})
    radial: str = _radial_field()
    subject: str | None = _subject_field()
    csv: bool = field(default=False, metadata={
        "label": "Export cuts (CSV)",
        "doc": "Write the node values of every drawn cut as a CSV file, "
               "with the deck, field key, quantity and drive in its header "
               "(true: the file's bytes and name instead of the layer); "
               "refused while the field is drawn for an earlier drive or "
               "reads 0, as csv_refused says."})

    def run(self, session):
        import numpy as np

        from ion_gym.physics.sim_build import build_route, solved_field_key
        from ion_gym.viz import view_scene as VS
        session = _subject(session, FIELD, self.subject)
        if isinstance(session, str):
            raise _not_on_assembly(FIELD, "field")
        spec = _need_deck(session, FIELD)
        try:
            FL.check(self.quantity, self.drive, self.range, self.lines)
            route = build_route(spec)
            field_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(FIELD, str(e)) from e
        b = session.build
        if b is None:
            raise CommandRefused(FIELD, "no field is solved in this session: "
                                        "Solve (field.solve) builds it, then "
                                        "the field is drawn")
        if b.field_key != field_key:
            raise CommandRefused(FIELD, "the solved field is for another "
                                        "geometry (its field key differs "
                                        "from the deck's): Solve "
                                        "(field.solve) draws the field for "
                                        "the deck as it stands")
        rz = route.coords == "rz"
        try:
            grid = VS.solved_label_grid(spec, b.model)
            cuts = VS.resolve_cuts(spec, grid, self.cut_mm, rz_end_on=rz)
            radial = VS.check_radial(grid.kind, self.radial)
            views = VS.view_list(spec, grid, cuts, radial=radial)
        except ValueError as e:
            raise CommandRefused(FIELD, str(e)) from e
        if self.views:
            known = [v["id"] for v in views]
            bad = [v for v in self.views if v not in known]
            if bad:
                raise CommandRefused(FIELD, f"no view {bad} on this deck; "
                                            f"its views are {known}")
            views = [v for v in views if v["id"] in self.views]
        values, note = _field_values(session, b, self.quantity, self.drive)
        if np.shape(values) != grid.labels.shape:
            raise CommandRefused(FIELD, f"the field's nodes {np.shape(values)}"
                                        f" are not the label array's "
                                        f"{grid.labels.shape}")
        stale = _field_staleness(spec, b)
        try:
            scale = FL.field_scale(values, grid.labels, self.quantity,
                                   self.range)
            drive = FL.drive_statement(spec, self.drive)
        except ValueError as e:
            raise CommandRefused(FIELD, str(e)) from e
        if stale["stale"]:
            drive = dict(drive, groups=[], text=(
                f"{drive['label']}: for the drive the field was last "
                f"weighted with, not the deck's current one"))
        from ion_gym.viz import theme
        q = FL.QUANTITIES[self.quantity]
        kind = FL.scale_kind(self.quantity)
        legend_name = f"{q['legend']} {drive['phrase']}"
        zero = scale["zero"] or scale["empty"]
        zero_reason = None
        if scale["zero"]:
            zero_reason = FL.zero_reason(spec, self.quantity, self.drive,
                                         note)
        elif scale["empty"]:
            zero_reason = (f"Auto range is empty: {FL.AUTO_PERCENTILE:g} % of "
                           f"the vacuum nodes read 0 {q['unit']}; choose Full "
                           f"to draw up to {scale['top']:.3g} {q['unit']}.")
        cut_views = [v for v in views if v["enabled"] and v["kind"] != "3d"]
        csv_refused = None
        if stale["stale"]:
            csv_refused = (f"{stale['reason']}, so the cuts drawn are not the "
                           f"deck's: Re-weight (field.solve), then export")
        elif zero:
            csv_refused = f"no cut is drawn: {zero_reason}"
        elif not cut_views:
            csv_refused = f"no cut is drawn: {FL.NOT_IN_3D}"
        if self.csv:
            if csv_refused is not None:
                raise CommandRefused(FIELD, f"the cuts are not exported: "
                                            f"{csv_refused}")
            head = [f"ion_gym {FIELD}: the node values of every drawn cut",
                    f"deck: {spec.name}",
                    f"field key: {b.field_key}; weights signature: "
                    f"{b.weights_signature}; {grid.stamp}",
                    f"quantity: {q['legend']} in {q['unit']}",
                    f"drive: {drive['text']}",
                    "values: the solved field at its nodes, one row per "
                    "node of each cut, not resampled or interpolated, at "
                    "full precision (the layer draws the same nodes in "
                    "single precision); a metal node has no value",
                    f"coordinates: mm in the deck frame, named as the views "
                    f"name them; node pitch {grid.pitch_mm:g} mm"]
            if note is not None:
                head.append(f"note: {note}")
            try:
                out = FL.cuts_csv(spec, grid, cut_views, values,
                                  self.quantity, self.drive,
                                  f"{legend_name} ({q['unit']})", head)
            except ValueError as e:
                raise CommandRefused(FIELD, str(e)) from e
            return dict(
                data=out["data"], filename=out["filename"],
                n_bytes=len(out["data"]), n_rows=out["n_rows"],
                rows=out["rows"], field_key=b.field_key,
                status=(f"{FIELD}: {legend_name}, {out['n_rows']:,} nodes "
                        f"of {len(out['rows'])} cut"
                        f"{'s' if len(out['rows']) != 1 else ''} as "
                        f"{out['filename']}"))
        step, levels = (None, []) if zero else FL.contour_levels(
            scale["lo"], scale["hi"], self.lines)
        out_views, n_drawn, n_cuts = {}, 0, 0
        for v in views:
            if not v["enabled"]:
                continue
            if v["kind"] == "3d":
                out_views[v["id"]] = dict(kind="none", reason=FL.NOT_IN_3D)
                continue
            if zero:
                out_views[v["id"]] = dict(kind="none", reason=zero_reason,
                                          cut=v["cut"])
                continue
            if rz and v["kind"] == "end-on":
                body = FL.end_on_rings(grid, values, v["cut"]["node"], levels,
                                       VS.REVOLVE_SEGMENTS)
                # the metal of the same axial node, as view.scene draws an
                # end-on view (rings and their outlines), so the metal and
                # the field are cut together
                body["metal"] = VS.rz_end_on(grid, v["cut"]["node"])
            else:
                body = FL.section_field(spec, grid, v, values, levels)
            n_drawn += int(np.isfinite(body["values"]).sum())
            n_cuts += 1
            body.update(cut=v["cut"],
                        note=_view_note(grid, v, legend_name, radial))
            out_views[v["id"]] = body
        notes = []
        if note is not None:
            notes.append(note)
        if scale["clipped"] and not zero:
            notes.append(f"{scale['clipped']:,} vacuum nodes beyond the range "
                         f"draw at the end colors (largest "
                         f"{scale['top']:.3g} {q['unit']})")
        if self.lines and not zero and len(levels) != self.lines:
            notes.append(f"{self.lines} lines asked; {len(levels)} drawn at "
                         f"round steps")
        sign = "± " if scale["signed"] else "0 to "
        lines_text = ("no lines" if not levels else
                      f"{len(levels)} lines, every {step:g} {q['unit']}")
        status = (f"view.field: {legend_name}, {n_drawn:,} nodes in {n_cuts} "
                  f"cut{'s' if n_cuts != 1 else ''}"
                  if not zero else f"view.field: {zero_reason}")
        if notes and not zero:
            status += "; " + "; ".join(notes)
        return dict(
            quantity=dict(id=self.quantity, label=q["label"],
                          legend=q["legend"], symbol=q["symbol"],
                          unit=q["unit"], signed=q["signed"]),
            drive=drive,
            range=dict(id=self.range, label=FL.RANGES[self.range]["label"],
                       rule=scale["rule_text"],
                       text=(None if zero else
                             f"{sign}{scale['lim']:.3g} {q['unit']} "
                             + ("(99th percentile)" if self.range == "auto"
                                else "(largest)"))),
            lines=dict(asked=int(self.lines), drawn=len(levels), step=step,
                       levels=list(levels)),
            scale=dict(lo=scale["lo"], hi=scale["hi"], lim=scale["lim"],
                       top=scale["top"], clipped=scale["clipped"],
                       n_nodes=scale["n_nodes"], signed=scale["signed"],
                       kind=kind, choices_token=f"scales.choices.{kind}",
                       default_choice=theme.default_scale(kind),
                       over="every vacuum node of the solved field",
                       interpolation="linear between equally spaced stops; "
                                     "a value beyond lo or hi takes the end "
                                     "color"),
            legend=dict(name=f"{legend_name} ({q['unit']})",
                        lo_text=f"{scale['lo'] + 0.0:.3g}",
                        hi_text=f"{scale['hi'] + 0.0:.3g}",
                        lines_text=lines_text,
                        neutral=("neutral at 0" if scale["signed"] else None)),
            zero=zero, zero_reason=zero_reason, csv_refused=csv_refused,
            views=out_views,
            cut_frames=VS.cut_frames(grid, views),
            stamp=grid.stamp, pitch_mm=grid.pitch_mm, field_key=b.field_key,
            weights_signature=b.weights_signature, staleness=stale,
            cells_note=(f"field: the node values at {grid.pitch_mm:g} mm, "
                        f"one cell per node, not resampled"),
            notes=notes, status=status,
            units=dict(_UNITS, values=q["unit"], lo=q["unit"], hi=q["unit"],
                       lim=q["unit"], top=q["unit"], step=q["unit"],
                       levels=q["unit"], segments="mm", volts="V"))


FIELD_EXPORT = "view.field_export"


def _field_arg(name):
    """view.field's argument `name` (its default and words), for
    view.field_export, which draws the same cuts."""
    f = Field.__dataclass_fields__[name]
    return field(default=f.default, metadata=f.metadata)


def _export_target(session, path, filename):
    """(file, replaced) of the CSV to write: `path` (.csv added when its
    name lacks it, another file kind's ending refused: deckfile.save_name;
    in a folder that exists, refused as every save refuses a missing
    folder: deckfile.save_folder), or a new file named `filename` in the
    session's figure folder (session.figure_dir, else <outputs>/figures),
    never one already there."""
    from pathlib import Path

    from ion_gym.engine.deckfile import save_folder, save_path
    from ion_gym.io.paths import outputs_dir
    if path:
        p = save_path(session, FIELD_EXPORT, path)
        save_folder(FIELD_EXPORT, p.parent)
        return p, p.exists()
    folder = Path(session.figure_dir if session.figure_dir is not None
                  else outputs_dir(CAPTURE_SUBDIR))
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(filename).stem
    p, n = folder / filename, 1
    while p.exists():
        n += 1
        p = folder / f"{stem}_{n}.csv"
    return p, False


@command(FIELD_EXPORT, effect=True)
@dataclass
class FieldExport:
    """The node values of every cut the field layer draws, written as a
    CSV file: the file view.field returns as bytes with csv (the same
    nodes at full precision, the deck, field key, quantity and drive in
    its '#' lines), for a caller that takes no download (MCP). The cuts
    are view.field's for the same quantity, drive, range, cuts, views,
    radial and subject, refused as its csv_refused says (a stale or zero
    field, no cut drawn) and wherever view.field refuses. Writes path (a
    .csv file; one already there is replaced, and the result says so), or
    a new file under the export's own name in the session's figure folder.
    Returns path, n_bytes, n_rows, the rows of each view, the field key,
    replaced and a status line."""
    quantity: str = _field_arg("quantity")
    drive: str = _field_arg("drive")
    range: str = _field_arg("range")
    cut_mm: dict | None = _field_arg("cut_mm")
    views: list | None = _field_arg("views")
    radial: str = _radial_field()
    subject: str | None = _subject_field()
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "CSV file to write (.csv, added when the name lacks it; in a "
               "folder that exists); empty: a "
               "new file in the session's figure folder, named as the "
               "export names it."})

    def run(self, session):
        try:
            out = Field(quantity=self.quantity, drive=self.drive,
                        range=self.range, cut_mm=self.cut_mm,
                        views=self.views, radial=self.radial,
                        subject=self.subject, csv=True).run(session)
        except CommandRefused as e:
            # view.field's refusal, in this command's name
            raise CommandRefused(FIELD_EXPORT,
                                 str(e)[len(e.command) + 2:]) from e
        p, replaced = _export_target(session, self.path, out["filename"])
        p.write_bytes(out["data"])
        n_cuts = len(out["rows"])
        return dict(
            path=str(p), n_bytes=out["n_bytes"], n_rows=out["n_rows"],
            rows=out["rows"], field_key=out["field_key"], replaced=replaced,
            status=(f"{FIELD_EXPORT}: {out['n_rows']:,} nodes of {n_cuts} "
                    f"cut{'s' if n_cuts != 1 else ''} written to {p}"
                    + (" (replaced the file there)" if replaced else "")))


def flown_geometry(run):
    """(flown deck or None, its solved-field key or None, why None): the
    deck the run's provenance captured, and the key of the field it flew
    in. Run provenance stores the deck, not its key, so the key is
    recomputed from the deck; for an STL deck that rehashes the meshes on
    disk, so a mesh changed since the flight reads as another geometry."""
    from ion_gym.io.run_provenance import with_location
    from ion_gym.io.sim_spec import SimSpec
    from ion_gym.physics.sim_build import solved_field_key
    prov = run.provenance or {}
    if prov.get("spec") is None:
        why = prov.get("note") or "the run's provenance records no deck"
        return None, None, (f"run {run.name!r} records no deck it flew "
                            f"({why}), so the geometry its paths flew in is "
                            f"not known")
    try:
        flown = with_location(SimSpec.from_dict(prov["spec"]),
                              prov.get("spec_loaded_from"))
        return flown, solved_field_key(flown), None
    except (ValueError, KeyError, TypeError, OSError) as e:
        return None, None, (f"the field key of the deck run {run.name!r} "
                            f"flew cannot be computed "
                            f"({type(e).__name__}: {e})")


def _series(results, color_by, scheme, charge, label_mode, known=None):
    """(series index per path, series_info): one series per mass (in
    ascending mass, colored from `scheme`, named by ion_label) or per fate
    (colored by theme.fate_color, named by fate_name); a path with no
    recorded mass is its own series, in the theme's 'unknown' color.
    known: the masses to number the series by (ascending), when they are
    more than the paths' own (a live batch: the flight's masses); a path
    mass outside them is refused."""
    import numpy as np

    from ion_gym.physics.ion_envelope import (fate_name, ion_label,
                                              summary_fate, summary_value)
    from ion_gym.viz import theme
    from ion_gym.viz.viz_core import mz_key
    unknown = {m: theme.tokens(m)["colors"]["semantic"]["unknown"]
               for m in theme.MODES}
    if color_by == "fate":
        codes = [summary_fate(r.summary) for r in results]
        keys = sorted(set(codes))
        info = [dict(key=str(k), label=fate_name(k),
                     color=dict(token=f"fate.{k}",
                                **{m: theme.fate_color(k, m)
                                   for m in theme.MODES}))
                for k in keys]
        return np.array([keys.index(c) for c in codes], np.int16), info
    if color_by != "mass":
        raise ValueError(f"color_by {color_by!r}: one of mass, fate")
    masses = [summary_value(r.summary, "mz") for r in results]
    own = {m for m in masses if m is not None}
    if known is None:
        known = sorted(own)
    elif not own <= set(known):
        raise ValueError(f"masses {sorted(own - set(known))} are not among "
                         f"the flight's {sorted(known)}")
    else:
        known = sorted(known)
    pal = {m: theme.scheme_colors(scheme, m) for m in theme.MODES}
    info = [dict(key=mz_key(m), label=ion_label(m, charge, label_mode),
                 color=dict(token=f"{scheme}.{n % len(pal['light'])}",
                            **{md: pal[md][n % len(pal[md])]
                               for md in theme.MODES}))
            for n, m in enumerate(known)]
    if any(m is None for m in masses):
        info.append(dict(key="unknown", label="no recorded mass",
                         color=dict(token="semantic.unknown", **unknown)))
    idx = [len(known) if m is None else known.index(m) for m in masses]
    return np.array(idx, np.int16), info


def _path_color_args(name, color_by, channel, color, slot):
    """Refuses a path color argument given with a color_by that does not
    read it, and color_by 'channel' without a channel."""
    if channel is not None and color_by != "channel":
        raise CommandRefused(name, f"channel applies to color_by 'channel', "
                                   f"not {color_by!r}")
    for arg, v in (("color", color), ("slot", slot)):
        if v is not None and color_by != "one":
            raise CommandRefused(name, f"{arg} applies to color_by 'one', "
                                       f"not {color_by!r}")
    if color_by == "channel" and not channel:
        raise CommandRefused(name, "color_by 'channel' needs channel: one of "
                                   "the run's recorded channels "
                                   "(color_channels)")


def _channel_values(run, cols, channel, kept, records):
    """The channel's value at every record sent, in the order of the
    positions, and its color_channels entry; refuses a
    channel the run did not record (naming its columns) and one that is
    not a color channel."""
    import numpy as np

    from ion_gym.viz import path_color as PC
    offered = PC.color_channels(cols)
    if channel not in cols:
        raise CommandRefused("view.paths", f"run {run.name!r} records no "
                                           f"{channel!r} channel; its columns "
                                           f"are {', '.join(cols)}")
    row = next((c for c in offered if c["id"] == channel), None)
    if row is None:
        raise CommandRefused("view.paths", f"{channel!r} is a position or "
                                           f"velocity component (a deck-frame "
                                           f"name), not a color channel; "
                                           f"color by one of "
                                           f"{[c['id'] for c in offered]}")
    k = cols.index(channel)
    vals = [np.asarray(res.traj, float)[idx][:, k]
            for res, idx in zip(kept, records)]
    return (np.concatenate(vals) if vals else np.zeros(0)), row


def _channel_color(name, values, row):
    """(values as float32, color_scale) of a channel's values per record
    and its color_channels entry: the scale path_color.channel_scale gives
    (kind, range, text), with the channel's id, label, phrase and unit and
    the unknown gray of records with no value; refused in the engine's
    words when no value is finite. One rule for a run's paths and the
    assembly flight's."""
    import numpy as np

    from ion_gym.viz import path_color as PC
    try:
        color_scale = PC.channel_scale(values, row["phrase"], row["unit"])
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    color_scale.update(channel=row["id"], label=row["label"],
                       phrase=row["phrase"], unit=row["unit"],
                       missing_color=_unknown_color())
    return np.asarray(values).astype(np.float32), color_scale


# why live paths take no recorded channel (view.paths live refuses it; the
# live statement's disabled names it for the Paths menu)
LIVE_CHANNEL_WHY = ("live paths are colored by mass, fate or one color: a "
                    "recorded channel's range is known only when the run "
                    "lands")


@command("view.paths", query=True)
@dataclass
class Paths:
    """A stored run's ion paths for the viewport (the active run when name
    is empty). Returns positions (deck frame, mm) and, on an r-z deck
    whose section draws its paths at r (radial 'r'), the radius
    r = sqrt(y^2 + z^2) (derived); the radial choice drawn; times (each
    record's time, decimated as the positions, when the run records t);
    offsets (path p
    is records offsets[p] to offsets[p+1]); per path its ion number, mass,
    fate and series (colored by mass, by fate or in one color, each series
    with its label and color in light and dark); which channel each view
    draws on each axis; how each path's end is marked; the channels a
    path can be colored by (color_channels); the legend's title; and the
    decimation, stated: every record when they fit max_points, else every
    k-th record with the first and last kept, and every j-th ion past
    max_paths. Colored by a channel: values, the channel's value at every
    record sent, and color_scale (the scale kind by the values' sign, the
    range and its text; records with no value in the unknown gray).
    Colored in one color: one_color (each theme's color, its contrast on
    each theme's surface, the warning under 3:1 and the menu's note). A
    run flown on another geometry than the deck's (their solved-field keys
    differ) is not drawn: drawable is false, the reason says why, and no
    arrays are sent. live: the running fly.run's ions finished since
    `since`, before the run is stored, thinned as the stored run will be
    (view_scene.live_path_decimation) and colored by the flight's masses,
    with live: done, total, since, batch, stored (false), j, k, the fate
    counts, the note and disabled (why the live paths take no recorded
    channel, and why no density, while no run is stored). ends: the last
    record of every ion, none thinned,
    for the end marks. On an assembly, subject 'assembly' draws the last
    assembly flight in world coordinates, and subject a stage, once the
    assembly has flown, that stage's part of it in the stage's own frame
    (part names it); a flight from before an edit is drawn, stale stating
    why. An assembly flight's paths take the channels speed, kinetic
    energy and time (no velocity component: its stages fly in frames posed
    against the world)."""
    name: str | None = field(default=None, metadata={
        "label": "Run", "doc": "The stored run; empty: the active run.",
        "choices_from": "runs"})
    color_by: str = field(default="mass", metadata={
        "label": "Color by", "choices": ("mass", "fate", "channel", "one"),
        "choice_labels": {"mass": "Mass", "fate": "Fate",
                          "channel": "Recorded channel",
                          "one": "One color"},
        "doc": "'mass': one color per species, from the color scheme; "
               "'fate': hit metal or left through a bound, the fate colors; "
               "'channel': a channel the run recorded (channel), each record "
               "on the magnitude or signed scale by the values' sign, the "
               "range stated; 'one': every path in one color (color or "
               "slot)."})
    channel: str | None = field(default=None, metadata={
        "label": "Channel",
        "doc": "With color_by 'channel': a channel the run recorded, as "
               "color_channels lists them (the time and the run's record "
               "channels; on an assembly flight the speed, the kinetic "
               "energy and the time)."})
    color: str | None = field(default=None, metadata={
        "label": "Color",
        "doc": "With color_by 'one': a custom color, #rrggbb, drawn as given "
               "in both themes."})
    slot: int | None = field(default=None, metadata={
        "label": "Palette slot",
        "doc": "With color_by 'one': a slot of the color scheme, from 1; "
               "its light value in the light theme, its dark value in the "
               "dark."})
    scheme: str = field(default="ion_gym", metadata={
        "label": "Color scheme", "choices": SCHEMES,
        "doc": "Color palette of the mass colors (as the analysis plots "
               "take it); fate colors stay fixed."})
    label_mode: str | None = _label_mode_field()
    max_points: int = field(default=1_000_000, metadata={
        "label": "Most points",
        "doc": "Most path points sent; past it every path keeps every "
               "k-th record and its first and last."})
    max_paths: int = field(default=5_000, metadata={
        "label": "Most paths",
        "doc": "Most paths sent; past it every j-th ion in ion order."})
    live: bool = field(default=False, metadata={
        "label": "Live flight",
        "doc": "Read the running fly.run's finished ions instead of a "
               "stored run: those finished since the first `since`, in "
               "the order they finished, thinned as the stored run will "
               "be, with live (done, total, stored false, j, k, the note "
               "and the fate counts). Refuses when no fly.run runs, or "
               "when it keeps no trajectories."})
    since: int = field(default=0, metadata={
        "label": "Ions held",
        "doc": "With live: how many finished ions the client already "
               "holds (the done of its last live answer)."})
    ends: bool = field(default=False, metadata={
        "label": "Ends only",
        "doc": "Send only where each ion ended: the last record of every "
               "ion, none thinned, for the end marks."})
    radial: str = _radial_field()
    subject: str | None = _subject_field()

    def run(self, session):
        from ion_gym.engine.runs import get_run
        name = "view.paths"
        target = _subject(session, name, self.subject)
        flown = _stage_flown(session, self.subject)
        if isinstance(target, str) or flown is not None:
            _path_color_args(name, self.color_by, self.channel, self.color,
                             self.slot)
            return _assembly_paths(self, session, flown)
        session = target
        spec = _need_deck(session, name)
        _path_color_args(name, self.color_by, self.channel, self.color,
                         self.slot)
        if self.live:
            return self._live(session, spec)
        if self.since:
            raise CommandRefused(name, f"since applies to live, got since "
                                       f"{self.since} without it")
        return self._answer(session, spec, get_run(session, self.name, name))

    def _live(self, session, spec):
        """The running flight's ions finished since `since`, as a run the
        answer is built from, with the live statement."""
        from ion_gym.engine.runs import Run as StoredRun
        name = "view.paths"
        job = session.job
        live = getattr(job, "live", None)
        if live is None:
            what = ("no job is running" if job is None
                    else f"{job.name} is running, not fly.run")
            raise CommandRefused(name, f"live reads a running fly.run's "
                                       f"finished ions; {what}")
        for arg in ("name", "ends"):
            if getattr(self, arg):
                raise CommandRefused(name, f"{arg} does not apply to live: "
                                           f"live reads the running flight")
        if self.color_by == "channel":
            raise CommandRefused(name, LIVE_CHANNEL_WHY)
        if not live.keep_traj:
            raise CommandRefused(name, f"run {live.name!r} keeps no "
                                       f"trajectories (flown with keep_traj "
                                       f"false): fates and summaries only, "
                                       f"so there are no paths to draw, live "
                                       f"or stored")
        if not 0 <= self.since <= live.total:
            raise CommandRefused(name, f"since {self.since} is outside 0 to "
                                       f"{live.total}, the flight's ions")
        rows, done, fates = live.snapshot(self.since)
        batch = StoredRun(name=live.name, results=[res for _p, res in rows],
                          flight=dict(total=live.total, flown=done,
                                      stopped=False, stop_reason=None,
                                      elapsed_s=0.0),
                          provenance=live.provenance, cols=live.cols)
        out = self._answer(session, spec, batch, live=dict(
            places=[p for p, _res in rows], total=live.total,
            masses=live.masses))
        dec = out.get("decimation") or {}
        from ion_gym.engine.runs import no_active_why
        out["live"] = dict(
            run=live.name, done=done, total=live.total, since=self.since,
            batch=len(rows), stored=False, j=dec.get("path_stride"),
            k=dec.get("stride"), fates=fates,
            note=(f"{done:,} of {live.total:,} ions finished; this batch "
                  f"{len(rows):,} ({dec.get('note', 'none drawn')}); not "
                  f"stored until the run lands"),
            # what the Paths menu cannot offer the live paths, and why:
            # color_by 'channel' (refused here) and the density (view.density
            # bins the active run)
            disabled=dict(channel=LIVE_CHANNEL_WHY,
                          density=(None if session.active is not None
                                   else no_active_why(session))))
        return out

    def _answer(self, session, spec, r, live=None, known=None):
        """The answer for run `r` (a stored run, or a live batch with
        live = {places, total, masses}); known: the masses that number the
        mass colors when they are more than r's own (a live batch: the
        flight's; one species of a run: the run's)."""
        import numpy as np

        from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                                  FATE_NAME, summary_fate,
                                                  summary_value)
        from ion_gym.physics.sim_build import build_route, solved_field_key
        from ion_gym.viz import path_color as PC
        from ion_gym.viz import view_scene as VS
        name = "view.paths"
        try:
            deck_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"the deck's field key cannot be "
                                       f"computed: {type(e).__name__}: "
                                       f"{e}") from e
        flown, run_key, why = flown_geometry(r)
        drawable = why is None and run_key == deck_key
        if why is None and not drawable:
            why = (f"run {r.name!r} flew in another geometry: its deck's "
                   f"solved-field key {run_key} differs from the loaded "
                   f"deck's {deck_key} (geometry, pitch, symmetry, STL "
                   f"contents or solver code changed since the flight)")
        out = dict(run=r.name, geometry_key=run_key, field_key=deck_key,
                   drawable=drawable, reason=None if drawable else why,
                   n_paths=len(r.results), units=dict(_PATH_UNITS))
        if not drawable:
            return out
        cols = (list(r.cols) if r.cols is not None
                else list(spec.column_names()))
        missing = [c for c in ("x", "y", "z") if c not in cols]
        if missing:
            raise CommandRefused(name, f"run {r.name!r} records no "
                                       f"{missing} channel(s); its columns "
                                       f"are {cols}")
        ci = [cols.index(c) for c in ("x", "y", "z")]
        lengths = [0 if res.traj is None else len(res.traj)
                   for res in r.results]
        if not any(lengths) and live is None:
            raise CommandRefused(name, f"run {r.name!r} kept no "
                                       f"trajectories (flown with "
                                       f"keep_traj false), so it has no "
                                       f"paths to draw")
        try:
            if self.ends:
                dec = VS.end_records(lengths)
            elif live is not None:
                dec = VS.live_path_decimation(lengths, live["places"],
                                              live["total"], self.max_points,
                                              self.max_paths)
            else:
                dec = VS.path_decimation(lengths, self.max_points,
                                         self.max_paths)
            charge, charge_note = _flown_charge(session, r)
            kept = [r.results[p] for p in dec["paths"]]
            one = None
            if self.color_by in ("mass", "fate"):
                # a live batch is colored by the flight's masses, so each
                # mass keeps the color the stored run will give it
                series, info = _series(kept, self.color_by, self.scheme,
                                       charge,
                                       self.label_mode or DEFAULT_ION_LABEL,
                                       known=(known if live is None
                                              else live["masses"]))
            else:
                # one color, or a channel's values per record: every path
                # is series 0 (a channel's paths have no series to name)
                series = np.zeros(len(kept), np.int16)
                info = []
            if self.color_by == "one":
                one_info, one = PC.one_color(self.scheme, self.color,
                                             self.slot)
                info = [one_info]
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e
        color_scale, values = None, None
        if self.color_by == "channel":
            values, row = _channel_values(r, cols, self.channel, kept,
                                          dec["records"])
            values, color_scale = _channel_color(name, values, row)
        phrase = {"mass": "by mass", "fate": "by fate", "one": "one color",
                  "channel": (None if color_scale is None
                              else f"by {color_scale['phrase']}")
                  }[self.color_by]
        pos = [np.asarray(res.traj, float)[idx][:, ci]
               for res, idx in zip(kept, dec["records"])]
        counts = [len(p) for p in pos]
        positions = (np.concatenate(pos) if pos
                     else np.zeros((0, 3))).astype(np.float32)
        offsets = np.r_[0, np.cumsum(counts)].astype(np.int32)
        route = build_route(flown)
        kind = VS.deck_kind(route.coords, route.field_dims)
        rows = [row for row in VS.view_rows(kind, _radial(name, kind,
                                                          self.radial))
                if row.h is not None and row.never is None]
        derived = {}
        if any(row.v.channel == "r" for row in rows):
            # the radius an r-z section draws its paths at (radial 'r')
            derived["r"] = np.hypot(positions[:, 1].astype(float),
                                    positions[:, 2].astype(float)
                                    ).astype(np.float32)
        fates = np.array([summary_fate(res.summary) for res in kept],
                         np.int16)
        mass = np.array([np.nan if summary_value(res.summary, "mz") is None
                         else summary_value(res.summary, "mz")
                         for res in kept], np.float64)
        views = {row.id: dict(h=row.h.channel, v=row.v.channel)
                 for row in rows}
        views["3d"] = dict(x="x", y="y", z="z")
        dec_out = {k: v for k, v in dec.items()
                   if k not in ("paths", "records")}
        codes = sorted(set(int(f) for f in fates))
        out.update(
            positions=positions, derived=derived, offsets=offsets,
            channels=dict(x=0, y=1, z=2), views=views,
            ion=np.array([res.index for res in kept], np.int32),
            mass=mass, fate=fates,
            fate_names={str(k): FATE_NAME.get(k, f"fate {k}")
                        for k in codes},
            end_marks={str(k): ("cross" if k in _CROSS_FATES else "dot")
                       for k in codes},
            series=series, series_info=info, color_by=self.color_by,
            scheme=self.scheme, deck_kind=kind,
            radial=self.radial if kind == "rz" else None,
            decimation=dec_out,
            color_channels=PC.color_channels(cols), color_phrase=phrase,
            legend_title=(f"Paths, {phrase}" if self.color_by == "one"
                          else f"Paths {phrase}"))
        times, t_unit = record_times(cols, kept, dec["records"])
        if times is not None:
            out["times"] = times
            out["units"]["times"] = t_unit
        if color_scale is not None:
            out.update(values=values, color_scale=color_scale)
            out["units"]["values"] = color_scale["unit"]
        if one is not None:
            out["one_color"] = one
        if charge_note:
            out["charge_note"] = charge_note
        return out


def _unknown_color():
    """The 'unknown' gray in each mode (semantic.unknown), for a record
    with no value."""
    from ion_gym.viz import theme
    return dict(token="semantic.unknown",
                **{m: theme.tokens(m)["colors"]["semantic"]["unknown"]
                   for m in theme.MODES})


# ------------------------------------------------------------------ capture
# where view.capture writes when the session names no figure folder
# (<outputs>/figures; the MCP server names its own)
CAPTURE_SUBDIR = "figures"
CAPTURE_NOTE = ("the same data drawn by the core's static renderer "
                "(viz_core.render_mpl): the metal as the View's Metal and "
                "Colors draw it (the declared shapes or the solver's own "
                "labels) and the run's recorded paths, true scale, the axial "
                "coordinate horizontal; not a picture of the browser's view")
# the static renderer's panel that cuts the metal normal to each deck axis
# (scene_from_simspec's slice_at keys)
_SLICE_PLANE = {"z": "xy", "y": "xz", "x": "yz"}
# what a capture never draws, whatever the views show: the browser's own
# marks the static renderer has no piece for
CAPTURE_NEVER = ("Show's outline of the other drawing (the Design or the "
                 "solved grid, dashed); an electrode in two or more drive "
                 "groups edged in alternating colors (it is edged in its "
                 "first group's); a density or a running flight's live "
                 "paths (a capture draws the stored run's recorded paths, by "
                 "mass)")
# the capture's own words for its metal (the Metal menu's, from the tokens)
_METAL_WORDS = None


def _metal_words():
    """theme.metal_words, read once (the tokens do not change in a run)."""
    global _METAL_WORDS
    if _METAL_WORDS is None:
        from ion_gym.viz.theme import metal_words
        _METAL_WORDS = metal_words()
    return _METAL_WORDS


def _mode_color(c, mode):
    """A color record's value in a mode."""
    if mode not in c:
        raise ValueError(f"the color record {c.get('token')!r} has no "
                         f"{mode!r} value")
    return c[mode]


def _capture_looks(spec, grid, choice, opacity, mode, neutral=None,
                   picks=None, scheme=None, electrode_scheme=None):
    """({label: (fill or None, edge, dash or None)}, choice row, notes,
    legend, picks, schemes): each electrode's look under a Colors choice at
    an opacity in a theme mode, as the views draw it: every choice fills the
    electrode (a drive choice in its group's color, the neutral in no
    group, the first group's for an electrode in two or more; DC voltage by
    DC; Each electrode its own color), edged in the axis ink, dashed for
    drive slots 5-8; no fill at opacity 0, the edge then in the fill's
    color; the viewer's neutral, picks and DC voltage scale and fill set
    (electrode_scheme) as the views take them (electrode_colors), and its
    statements of them and its words for the schemes (theme.scheme_words).
    An electrode in two or more groups is listed in notes (the views
    alternate their colors on its edge; the capture draws the first).
    Refuses a choice the deck cannot use, with the reason."""
    from ion_gym.viz.theme import check_scheme, view_colors
    sch = check_scheme(electrode_scheme)
    electrodes, drives = electrodes_and_drives(spec, grid, neutral,
                                               sch["fills"])
    ec = electrode_colors(spec, electrodes, drives, neutral, picks, scheme,
                          electrode_scheme=sch)
    rows = {c["id"]: c for c in ec["choices"]}
    cid = ec["default"] if choice is None else choice
    if cid not in rows:
        raise CommandRefused("view.capture", f"colors {cid!r}: one of "
                                             f"{list(rows)}")
    row = rows[cid]
    if not row["enabled"]:
        raise CommandRefused("view.capture", f"colors {cid!r} ({row['label']}) "
                                             f"does not apply: "
                                             f"{row['reason']}")
    axis = view_colors()["axis"][mode]
    none = _mode_color(drives["none"], mode)
    notes = []
    looks = {}
    dim = next((d for d in drives["dimensions"] if d["id"] == cid), None)
    groups = {} if dim is None else {g["key"]: g for g in dim["groups"]}
    for e in electrodes:
        if dim is not None:
            keys = e["drives"].get(cid, [])
            g = groups[keys[0]] if keys else None
            value = none if g is None else _mode_color(g["color"], mode)
            dash = None if g is None else g["dash_px"]
            if len(keys) > 1:
                notes.append(e["name"])
        else:
            c = e["colors"]["dc_voltage" if cid == "dc_voltage" else "each"]
            value = _mode_color(c, mode)
            dash = c.get("dash_px") if cid == "each" else None
        looks[e["label"]] = _fill_look(value, axis, opacity) + (dash,)
    legend = _capture_legend(
        cid, dim, electrodes, looks,
        None if dim is None else {
            g["key"]: _fill_look(_mode_color(g["color"], mode), axis, opacity)
            for g in dim["groups"]},
        _fill_look(none, axis, opacity))
    return looks, row, notes, legend, ec["picks"], ec["scheme"]


def _fill_look(value, axis, opacity):
    """(fill or None, edge) of an electrode filled with `value`: the fill
    edged in the axis ink, or at opacity 0 no fill and the edge in
    `value`."""
    return (None, value) if opacity == 0 else (value, axis)


def _capture_legend(cid, dim, electrodes, looks, group_looks, none_look):
    """The capture's metal legend entries, (label, face, edge): a drive
    dimension's groups each in its own look (and the neutral's when an
    electrode is in none), each DC voltage the electrodes take, or each
    electrode with its own color (the rest in the neutral, counted), in the
    views' legend words (an entry the viewer colored marked as the views
    mark it)."""
    if dim is not None:
        out = [(g.get("text", g["label"]),) + group_looks[g["key"]]
               for g in dim["groups"] if g["n_electrodes"]]
        if dim["n_none"]:
            out.append((dim["none_label"],) + none_look)
        return out
    if cid == "dc_voltage":
        # the caption states the DC scale's range, as the static renderer's
        # DC fill always has; a legend entry per voltage would repeat it
        return []

    def own(e):
        return e["colors"]["each"]["slot"] is not None \
            or e["colors"]["each"].get("own", False)
    words = _metal_words()["colors"]["pick"]["own"]
    out = [(f"{e['name']} · {words}" if e["colors"]["each"].get("own")
            else e["name"], looks[e["label"]][0], looks[e["label"]][1])
           for e in electrodes if own(e)]
    rest = [e for e in electrodes if not own(e)]
    if rest:
        f, ed, _d = looks[rest[0]["label"]]
        out.append((f"{len(rest)} more in the neutral", f, ed))
    return out


def _panel_shapes(runs, offs, labels, looks, opacity, face=True, lines=1.0):
    """[(loops, face RGBA or None, edge, dash)] of one panel: each label's
    closed runs as one shape in its look, the edge at the `lines` opacity
    (an RGBA under 1.0, the color as given at 1.0)."""
    import numpy as np
    from matplotlib.colors import to_rgba
    pts = np.asarray(runs, float)
    offs = np.asarray(offs)
    by = {}
    for r, lab in enumerate(np.asarray(labels)):
        by.setdefault(int(lab), []).append(pts[offs[r]:offs[r + 1]])
    out = []
    for lab, loops in sorted(by.items()):
        fill, edge, dash = looks.get(lab, (None, None, None))
        rgba = (None if not face or fill is None
                else to_rgba(fill, float(opacity)))
        if edge is not None and lines < 1.0:
            edge = to_rgba(edge, float(lines))
        out.append((loops, rgba, edge, dash))
    return out


def _capture_metal(spec, grid, drawn, draw, choice, opacity, mode, radial,
                   neutral=None, picks=None, scheme=None,
                   electrode_scheme=None, lines=1.0):
    """({panel: viz_core.PanelMetal}, basis, statement) of the drawn panels'
    metal as the View draws it: As designed the declared shapes filled
    (viz.declared), As solved the solver's labels as cells, each colored by
    the Colors choice at the opacity in the theme mode, with the viewer's
    neutral, picks and DC voltage scale and fill set (electrode_scheme),
    each electrode's edge at the `lines` opacity; the statement names the
    scheme the choice draws with (the DC voltage scale, or the fill set),
    the lines' opacity under 1.0, and each pick drawn."""
    import numpy as np
    from matplotlib.colors import to_rgba

    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.declared import declared_sections
    from ion_gym.viz.theme import authored_line, view_colors
    from ion_gym.viz.viz_core import PanelMetal
    w = _metal_words()
    looks, row, multi, legend, picked, said = _capture_looks(
        spec, grid, choice, opacity, mode, neutral, picks, scheme,
        electrode_scheme)
    views = [v for v, _p in drawn]
    out, left = {}, []
    if draw == "as_designed":
        sections = {v["id"]: VS.section_cells(spec, grid, v) for v in views}
        dec = declared_sections(spec, grid, views, sections, radial)
        ink = view_colors()["authored"][mode]
        gdash = authored_line()["dash_px"]
        for v, panel in drawn:
            d = dec["views"].get(v["id"])
            if d is None or "runs" not in d:
                left.append(v["label"])
                continue
            shapes = _panel_shapes(d["runs"], d["run_offsets"], d["run_label"],
                                   looks, opacity, lines=lines)
            gr = np.asarray(d["ghost_runs"], float)
            go = np.asarray(d["ghost_run_offsets"])
            shapes += [([gr[go[k]:go[k + 1]]], None, ink, gdash)
                       for k in range(len(d["ghost_run_label"]))]
            out[panel] = PanelMetal(shapes=shapes)
        what = dec["note"]
    elif draw == "as_solved":
        for v, panel in drawn:
            sec = VS.section_cells(spec, grid, v)
            lab = np.asarray(sec["labels"])
            img = np.zeros(lab.shape + (4,))
            for k, (fill, _e, _d) in looks.items():
                if fill is not None:
                    img[lab == k] = to_rgba(fill, float(opacity))
            shapes = _panel_shapes(sec["runs"], sec["run_offsets"],
                                   sec["run_label"], looks, opacity,
                                   face=False, lines=lines)
            out[panel] = PanelMetal(image=img, extent=tuple(sec["extent_mm"]),
                                    shapes=shapes)
        what = (f"the solver's own labels at h {grid.pitch_mm:g} mm "
                f"({grid.stamp})")
    else:
        raise CommandRefused("view.capture", f"draw {draw!r}: one of "
                                             f"{[c['id'] for c in w['draw']['choices']]}")
    draw_label = next(c["label"] for c in w["draw"]["choices"]
                      if c["id"] == draw)
    fills = {f["id"]: f["label"] for f in w["fills"]}
    fill = (fills["outline"] if opacity == 0 else
            fills["solid"] if opacity >= 1 else
            f"{fills['see_through']} at {opacity:g}")
    if row["target"] != "fill":
        raise ValueError(f"Colors choice {row['id']!r} targets "
                         f"{row['target']!r}; every choice fills the "
                         f"electrode, its edge in the axis ink")
    basis = f"metal: {draw_label}, fill by {row['label']}"
    if row["id"] == "dc_voltage":
        vs = [float(spec.dc_effective(el)) for el in spec.geometry.electrodes]
        lim = max((abs(v) for v in vs), default=0.0)
        basis += (f" ({_volts(min(vs))} to {_volts(max(vs))} V on a scale "
                  f"from {_volts(-lim)} to {_volts(lim)} V)" if vs else "")
    # the scheme the choice draws with: the DC voltage scale, else the fill
    # set (Each electrode and every drive choice)
    named = said["dc" if row["id"] == "dc_voltage" else "fills"]["name"]
    statement = (f"metal: {draw_label}, {what}; {w['colors']['label']}: "
                 f"{row['label']}, {named}, on "
                 f"{'the edge' if opacity == 0 else 'the fill, edged in the axis ink'}; "
                 f"{w['fill_label']}: {fill}")
    if lines < 1.0:
        statement += f"; {w['lines']['label']}: {lines:g}"
    if multi:
        statement += (f"; {', '.join(multi)} in the first of their groups' "
                      f"colors (the views alternate them on the edge)")
    mine = [s for s in picked["statements"] if s["choice"] == row["id"]]
    if mine:
        statement += (f"; {w['colors']['pick']['own']}"
                      f"{'' if len(mine) == 1 else 's'}: "
                      + ", ".join(f"{s['label']} {s['short']}" for s in mine))
    gone = [d["text"] for d in picked["dropped"] if d["choice"] == row["id"]]
    if gone:
        statement += "; " + "; ".join(gone)
    if left:
        statement += f"; no declared metal in {', '.join(left)}"
    return out, basis, statement, legend
# the field layer keys a capture takes: view.field's, and the switches the
# views draw it with
_CAPTURE_FIELD_KEYS = ("quantity", "drive", "range", "lines", "contours",
                       "shading")
# the path palette choices (theme palettes.paths), as view.capture offers
_PATH_PALETTES = path_palettes()
# the plot text scale a capture takes (theme font.text_scale)
_TEXT_SCALE = text_scale_range()


# the static renderer's sized roles, in the words a capture's note uses
_TEXT_ROLES = (("title", "title"), ("axis labels", "axis_label"),
               ("ticks", "tick"), ("legend", "annotation"))


def _capture_text(name, scale):
    """(TextSizes, sizes, words): the static renderer's text sizes at the
    plot text scale `scale` (the theme's font sizes times it, none under
    the theme's smallest size), the four sized roles in pt by token name,
    and the words the note states them in, naming any size held at the
    floor. A scale outside the theme's range is refused, naming it."""
    from ion_gym.viz.theme import DEFAULT_MODE, tokens
    from ion_gym.viz.viz_core import TextSizes
    try:
        t = TextSizes.from_theme(scale)
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    base = tokens(DEFAULT_MODE)["font"]["size"]
    floor = _TEXT_SCALE["size_min"]
    sizes = {k: getattr(t, k) for _w, k in _TEXT_ROLES}
    held = [w for w, k in _TEXT_ROLES if base[k] * scale < floor]
    words = (f"text scale {scale:.2f}: "
             + ", ".join(f"{w} {sizes[k]:g} pt" for w, k in _TEXT_ROLES)
             + (f"; {' and '.join(held)} held at the {floor:g} pt floor"
                if held else ""))
    return t, sizes, words


def _panel_of(view, kind):
    """(panel, None): the static renderer's panel that draws a view.scene
    view of a deck kind (view_scene.static_panels: the panel whose
    (horizontal, vertical) deck axes are the view's); (None, reason) for a
    view it has no panel for."""
    from ion_gym.viz import view_scene as VS
    if view["kind"] == "3d":
        return None, ("the static renderer draws sections and projections, "
                      "not the 3-D view")
    for panel, row in VS.static_panels(kind).items():
        if row["id"] == view["id"]:
            return panel, None
    return None, (f"the static renderer has no panel with "
                  f"{view['h_axis']['deck_axis']} horizontal and "
                  f"{view['v_axis']['deck_axis']} vertical (the viewport "
                  f"draws this view)")


def _capture_path(session, path):
    """The PNG to write: `path`, or a new time-stamped file in the
    session's figure folder (session.figure_dir, else <outputs>/figures)."""
    import time
    from pathlib import Path

    from ion_gym.io.paths import outputs_dir
    if path:
        from ion_gym.engine.deckfile import save_path
        # .png added when the name lacks it; another file kind's ending
        # refused (deckfile.save_name)
        return save_path(session, "view.capture", path)
    folder = Path(session.figure_dir if session.figure_dir is not None
                  else outputs_dir(CAPTURE_SUBDIR))
    base = f"{time.strftime('%Y%m%d-%H%M%S')}_view_capture"
    p, n = folder / f"{base}.png", 1
    while p.exists():
        n += 1
        p = folder / f"{base}_{n}.png"
    return p


def _capture_paths(session, spec, name, deck_key):
    """(trajs, fates, masses, run name, note) of the run the capture draws:
    the named run, else the active one; no paths when the session stores no
    run, or when the run flew in another geometry (the note says why)."""
    import numpy as np

    from ion_gym.engine.runs import get_run, no_active_why
    from ion_gym.physics.ion_envelope import summary_fate, summary_value
    if name is None and session.active is None:
        return (None, None, None, None,
                f"{no_active_why(session)}: no paths drawn")
    r = get_run(session, name, "view.capture")
    _flown, run_key, why = flown_geometry(r)
    if why is None and run_key != deck_key:
        why = (f"run {r.name!r} flew in another geometry (its solved-field "
               f"key {run_key} differs from the deck's {deck_key})")
    if why is not None:
        return None, None, None, r.name, f"paths not drawn: {why}"
    cols = (list(r.cols) if r.cols is not None
            else list(spec.column_names()))
    missing = [c for c in ("t", "x", "y", "z") if c not in cols]
    if missing:
        raise CommandRefused("view.capture", f"run {r.name!r} records no "
                                             f"{missing} channel(s); its "
                                             f"columns are {cols}")
    ci = [cols.index(c) for c in ("t", "x", "y", "z")]
    kept = [res for res in r.results
            if res.traj is not None and len(res.traj)]
    trajs = [np.asarray(res.traj, float)[:, ci] for res in kept]
    fates = [str(summary_fate(res.summary)) for res in kept]
    masses = [summary_value(res.summary, "mz") for res in kept]
    return (trajs, fates, masses, r.name,
            f"{len(trajs)} path(s) of run {r.name!r}, as recorded")


def _capture_part(session, stage):
    """(trajs, fates, masses, run, note, charge) of view.capture on a stage
    of a flown assembly: that stage's part of the last assembly flight, as
    view.paths draws it (Show › the stage): every ion that
    entered it, its records mapped into the stage's own deck frame
    (_flight_tracks), never thinned; a stale flight is drawn, its note
    naming the Handoff's reason. `session` holds the assembly."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    name = "view.capture"
    a = session.assembly
    place = _assembly_place(session, name)
    rec, why = _assembly_flight(session, name)
    if rec is None:
        return None, None, None, None, f"paths not drawn: {why}", None
    back = VS.invert_rigid(place["matrices"][stage])
    index = {n: k for k, n in enumerate(a.names)}
    traces, tracks, codes = _flight_tracks(rec, index, stage, back)
    trajs = [np.column_stack([t, p]) for p, _s, t, _v in tracks]
    stale = _flight_stale(session, name)
    note = (f"{len(trajs)} path(s): the assembly flight {rec['name']!r}, "
            f"{stage} part ({len(traces)} of {len(rec['_traces'])} ions "
            f"entered it), in the stage's own frame"
            + (f"; stale: {stale}" if stale is not None else ""))
    return (trajs, [str(c) for c in codes], [tr["mz"] for tr in traces],
            rec["name"], note, int(rec["_charge"]))


def _capture_layer(layer):
    """The field layer a capture is asked to draw, view.field's defaults
    filled in, or CommandRefused naming what does not line up."""
    if layer is None:
        return None
    if not isinstance(layer, dict):
        raise CommandRefused("view.capture", f"field_layer is {{key: value}} "
                                             f"with keys {list(_CAPTURE_FIELD_KEYS)}"
                                             f", got {layer!r}")
    bad = sorted(set(layer) - set(_CAPTURE_FIELD_KEYS))
    if bad:
        raise CommandRefused("view.capture", f"field_layer names {bad}; its "
                                             f"keys are "
                                             f"{list(_CAPTURE_FIELD_KEYS)}")
    out = {k: layer.get(k, FL.DEFAULTS[k]) for k in _CAPTURE_FIELD_KEYS}
    for k in ("contours", "shading"):
        if not isinstance(out[k], bool):
            raise CommandRefused("view.capture", f"field_layer {k} must be "
                                                 f"true or false, got "
                                                 f"{out[k]!r}")
    if isinstance(out["lines"], bool) or not isinstance(out["lines"], int):
        raise CommandRefused("view.capture", f"field_layer lines must be a "
                                             f"whole number, got "
                                             f"{out['lines']!r}")
    try:
        FL.check(out["quantity"], out["drive"], out["range"], out["lines"])
    except ValueError as e:
        raise CommandRefused("view.capture", f"field_layer: {e}") from e
    return out


def _capture_field(session, spec, b, grid, drawn, layer):
    """(FieldSlabs, statement): the field layer on each drawn panel as the
    static renderer draws a field, contour lines (viz_core.draw_view), at
    the views' own levels: view.field's node values (field_layer.
    node_values at the drive snapshot) on each view's cut
    (field_layer.section_field: never resampled, NaN on metal), the one
    scale from every vacuum node and its round-step levels
    (field_layer.field_scale, contour_levels). drawn: [(view, panel)].
    No slabs, and the statement says why, when the layer is off, draws
    no lines, or is zero."""
    import numpy as np

    from ion_gym.viz.viz_core import FieldSlab
    if layer is None or not (layer["contours"] or layer["shading"]):
        return [], "field: not drawn (the field layer is off)"
    q = FL.QUANTITIES[layer["quantity"]]
    values, note = _field_values(session, b, layer["quantity"],
                                 layer["drive"])
    try:
        scale = FL.field_scale(values, grid.labels, layer["quantity"],
                               layer["range"])
        drive = FL.drive_statement(spec, layer["drive"])
    except ValueError as e:
        raise CommandRefused("view.capture", f"field_layer: {e}") from e
    legend = f"{q['legend']} {drive['phrase']}"
    shading = (" Shading is not drawn: the static renderer draws a field as "
               "contour lines." if layer["shading"] else "")
    if scale["zero"] or scale["empty"]:
        why = (FL.zero_reason(spec, layer["quantity"], layer["drive"], note)
               if scale["zero"] else "the Auto range is empty")
        return [], f"field: {legend} not drawn: {why}.{shading}"
    if not layer["contours"] or layer["lines"] == 0:
        why = ("the views draw it as shading only" if not layer["contours"]
               else "the layer draws no contour lines (0 lines)")
        return [], (f"field: {legend} not drawn: {why}, and the static "
                    f"renderer draws a field as contour lines only.")
    step, levels = FL.contour_levels(scale["lo"], scale["hi"], layer["lines"])
    if not len(levels):
        return [], (f"field: {legend} not drawn: its scale holds no contour "
                    f"level.{shading}")
    slabs = []
    for v, panel in drawn:
        body = FL.section_field(spec, grid, v, values, levels)
        vals = np.asarray(body["values"], float)
        h0, h1, v0, v1 = body["extent_mm"]
        ch, cv = body["cell_mm"]
        # a FieldSlab's extent is the node span (first to last node), not
        # the cell edges
        ext = [h0 + ch / 2, h1 - ch / 2, v0 + cv / 2, v1 - cv / 2]
        if grid.kind == "planar" and "z" in (v["h_axis"]["deck_axis"],
                                             v["v_axis"]["deck_axis"]):
            # a planar deck's axial view: the section's line extruded over
            # the declared axial extent (one cell along z), drawn at both
            # ends of it, as the views extrude it
            ax = 1 if v["h_axis"]["deck_axis"] == "z" else 0
            vals = np.repeat(vals, 2, axis=ax)
            if ax == 1:
                ext[0], ext[1] = h0, h1
            else:
                ext[2], ext[3] = v0, v1
        cut = v.get("cut")
        slabs.append(FieldSlab(panel, tuple(ext), vals,
                               f"{legend} ({q['unit']})",
                               at=0.0 if cut is None else float(cut["at_mm"]),
                               levels=tuple(float(x) for x in levels)))
    stale = _field_staleness(spec, b)
    text = (f"field: {legend}, {len(levels)} contour lines every {step:g} "
            f"{q['unit']} on one scale from every vacuum node "
            f"({scale['rule_text']}), in the static renderer's colormap, "
            f"not the views' scale colors.{shading}")
    if stale["stale"]:
        text += (f" Drawn for the drive the field was last weighted with: "
                 f"{stale['reason']}.")
    if note is not None:
        text += f" {note}."
    return slabs, text


@command("view.capture", effect=True)
@dataclass
class Capture:
    """A picture of the loaded deck's views, for reports and MCP: the
    solved electrodes (the session's build of the deck as it stands) and a
    stored run's ion paths, drawn by the core's static renderer
    (viz_core.scene_from_simspec and render_mpl) and written as a PNG.
    Each view is a panel with the axial coordinate horizontal, at true
    scale, cut where the views cut (cut_mm, as view.scene takes it); a 3-D
    deck is drawn in two or more views, never one; an r-z section draws
    its paths where radial places them, as the views do. With field_layer, the
    field the views draw, as contour lines at the views' levels. A view
    the static renderer has no panel for (the 3-D view) or that the deck
    does not draw is left out, with the reason. Returns path, renderer
    'matplotlib', the views drawn (view.scene ids) with the renderer's
    panel for each, the views left out and why (left_out), the stamp, the
    run drawn (or why none), the path palette its paths by mass take (the
    viewer's, sent by a front end; the default for any other caller),
    the plot text scale and the sizes the renderer drew at in pt (text;
    the viewer's scale from a front end, 1 for any other caller), the
    theme it is drawn in (theme: the viewer's from a front end, light for
    any other caller), whether
    the file replaced one (replaced), what was drawn (drawn, the text
    sizes among it, and the station and bound names left out where they
    would overlap) and what was not (not_drawn), and a note saying
    both. The legend names each mass as ion_label does, in label_mode
    with the charge the run flew. The metal takes the viewer's electrode
    neutral, picked colors and DC voltage scale and fill set
    (electrode_scheme) as view.scene does, and the note names the scheme
    and each pick drawn. On a stage of an assembly that has
    flown (subject a stage, no run named), the paths are that stage's part
    of the last assembly flight, in the stage's own frame, as view.paths
    draws them."""
    views: list | None = field(default=None, metadata={
        "label": "Views", "items": str,
        "doc": "View ids to draw (as view.scene lists them; a view the "
               "static renderer cannot draw is left out and named); empty: "
               "every section and projection of the deck the static "
               "renderer draws."})
    cut_mm: dict | None = field(default=None, metadata={
        "label": "Section cuts", "unit": "mm", "doc": _CUT_DOC})
    paths: bool = field(default=True, metadata={
        "label": "Paths",
        "doc": "Draw the run's recorded paths; false: no paths (the views' "
               "Show › Paths off)."})
    field_layer: dict | None = field(default=None, metadata={
        "label": "Field layer",
        "doc": "The field the views draw, as view.field takes it: "
               "{quantity, drive, range, lines}, with the switches "
               "{contours, shading} the views draw it with; a key left out "
               "takes the layer's default. The capture draws contour lines "
               "only and says so. Empty: no field."})
    name: str | None = field(default=None, metadata={
        "label": "Run", "choices_from": "runs",
        "doc": "The stored run whose paths are drawn; empty: the active "
               "run (no paths when no run is stored)."})
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "PNG file to write (.png, added when the name lacks it); "
               "empty: a new file in the session's "
               "figure folder."})
    dpi: int | None = field(default=None, metadata={
        "label": "Resolution",
        "doc": "Dots per inch of the PNG, 1 to 1200 "
               "(view_scene.CAPTURE_DPI_MAX); empty: 150 "
               "(view_scene.CAPTURE_DPI)."})
    scheme: str = field(default="ion_gym", metadata={
        "label": "Plot palette", "choices": SCHEMES,
        "doc": "The plot palette; the paths take it when path_palette is "
               "'same'."})
    path_palette: str = field(default=_PATH_PALETTES["default"], metadata={
        "label": _PATH_PALETTES["label"],
        "choices": tuple(c["id"] for c in _PATH_PALETTES["choices"]),
        "doc": "The colors of the paths by mass: 'same' follows the plot "
               "palette (scheme); any other is that palette."})
    text_scale: float = field(default=_TEXT_SCALE["default"], metadata={
        "label": "Text scale",
        "doc": f"The plot text scale, {_TEXT_SCALE['min']:.1f} to "
               f"{_TEXT_SCALE['max']:.1f}: the theme's font sizes (title, "
               f"axis labels, ticks, legend) times it, none under "
               f"{_TEXT_SCALE['size_min']:g} pt, and the renderer's other "
               f"text times it; the picture's size and dpi do not change. "
               f"A front end sends its viewer's plot text setting."})
    theme: str = field(default=DEFAULT_MODE, metadata={
        "label": "Theme", "choices": MODES,
        "choice_labels": {m: mode_label(m) for m in MODES},
        "doc": "The theme the picture is drawn in (the figure's surface, "
               "text, axes, metal, drive and series colors), as the "
               "viewer sees the views; the note names it. A front end "
               "sends its viewer's theme; light for any other caller."})
    draw: str = field(default=_metal_words()["draw"]["default"], metadata={
        "label": _metal_words()["draw"]["label"],
        "choices": tuple(c["id"] for c in _metal_words()["draw"]["choices"]),
        "choice_labels": {c["id"]: c["label"]
                          for c in _metal_words()["draw"]["choices"]},
        "doc": "The metal drawn, as the View's Metal › Draw: 'as_designed', "
               "the shapes the deck declares filled (SCHEMATIC), or "
               "'as_solved', the solver's own labels as cells."})
    colors: str | None = field(default=None, metadata={
        "label": _metal_words()["colors"]["label"],
        "doc": "What the electrodes' fills show, as the View's Colors: a "
               "drive dimension (kind, rf_group, tw_phase, dc_ladder), "
               "dc_voltage or each, every one on the fill with the edge in "
               "the axis ink; a choice the deck cannot use is refused with "
               "the reason. Empty: the deck's default (view.scene "
               "electrode_colors.default)."})
    opacity: float = field(default=1.0, metadata={
        "label": _metal_words()["opacity"]["label"],
        "doc": "The metal's fill opacity, as the View's Metal › Fill: one of "
               "the Opacity steps (1.0 Solid, a step under it See-through), "
               "or 0 for Outline only."})
    lines: float = field(default=_metal_words()["lines"]["default"], metadata={
        "label": _metal_words()["lines"]["label"],
        "doc": "The opacity of the electrodes' edges, as the View's Metal › "
               "Lines draws them: one of the Opacity steps. A front end "
               "sends the opacity its views draw the edges at (the fill's "
               "while Lines follows the fill: 1.0 over Solid and Outline "
               "only, the See-through step over See-through)."})
    radial: str = _radial_field()
    subject: str | None = _subject_field()
    label_mode: str | None = _label_mode_field()
    neutral: dict | None = field(default=None, metadata={
        "label": "Electrode neutral", "doc": _NEUTRAL_DOC})
    picks: list | None = field(default=None, metadata={
        "label": "Picked colors",
        "doc": _PICK_DOC + " The note names each pick drawn."})
    electrode_scheme: dict | None = field(default=None, metadata={
        "label": "Electrode colors", "doc": _SCHEME_DOC})

    def run(self, session):
        from ion_gym.engine.runs import get_run
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
        from ion_gym.physics.sim_build import solved_field_key
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.viz_core import (SCHEMATIC, VizError, render_mpl,
                                          scene_from_simspec)
        name = "view.capture"
        from ion_gym.viz.theme import check_neutral, check_scheme
        try:
            neutral = check_neutral(self.neutral)
            picks = _check_picks(self.picks)
            sch = check_scheme(self.electrode_scheme)
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e
        target = _subject(session, name, self.subject)
        # the registry has already refused a dpi that is not an integer
        dpi = VS.CAPTURE_DPI if self.dpi is None else int(self.dpi)
        if not 1 <= dpi <= VS.CAPTURE_DPI_MAX:
            raise CommandRefused(name, f"dpi must be 1 to "
                                       f"{VS.CAPTURE_DPI_MAX}, got {dpi}: "
                                       f"above it one picture can hold the "
                                       f"server for minutes")
        text = _capture_text(name, self.text_scale)
        if isinstance(target, str):
            return _assembly_capture(self, session, dpi, text)
        picks = _deck_picks(name, picks)
        # a stage of a flown assembly draws its part of the flight, as
        # view.paths does (unless a stored run is named)
        flown = _stage_flown(session, self.subject)
        holder = session
        session = target
        spec = _need_deck(session, name)
        try:
            field_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"the deck cannot be drawn: "
                                       f"{type(e).__name__}: {e}") from e
        b = session.build
        if b is None or b.field_key != field_key:
            why = ("no field has been solved in this session" if b is None
                   else "the solved field is for another geometry")
            raise CommandRefused(name, f"no solved field for the deck as it "
                                       f"stands ({why}): the capture draws "
                                       f"the solver's own labels; run "
                                       f"field.solve first")
        layer = _capture_layer(self.field_layer)
        try:
            grid = VS.solved_label_grid(spec, b.model)
            cuts = VS.resolve_cuts(spec, grid, self.cut_mm)
            radial = VS.check_radial(grid.kind, self.radial)
            views = VS.view_list(spec, grid, cuts, radial=radial)
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e
        by_id = {v["id"]: v for v in views}
        if self.views:
            bad = [v for v in self.views if v not in by_id]
            if bad:
                raise CommandRefused(name, f"no view {bad} on this deck; its "
                                           f"views are {list(by_id)}")
            asked = [by_id[v] for v in self.views]
        else:
            asked = [v for v in views if v["enabled"]]
        drawn, left_out = [], []
        for v in asked:
            panel, why = ((None, f"not drawn on this deck: {v['reason']}")
                          if not v["enabled"] else _panel_of(v, grid.kind))
            if panel is None:
                left_out.append(dict(id=v["id"], label=v["label"], reason=why))
            else:
                drawn.append((v, panel))
        ids = [v["id"] for v, _p in drawn]
        panels = [p for _v, p in drawn]
        if not drawn:
            raise CommandRefused(name, "none of the views asked is one the "
                                       "static renderer draws: " + "; ".join(
                                           f"{x['label']}: {x['reason']}"
                                           for x in left_out))
        if grid.kind == "volume" and len(panels) < 2:
            raise CommandRefused(name, f"a 3-D deck is drawn in two or more "
                                       f"views, never one projection; asked "
                                       f"for {ids}")
        part_charge = None
        if self.paths and flown is not None and self.name is None:
            trajs, fates, masses, run, paths_note, part_charge = (
                _capture_part(holder, flown))
        elif self.paths:
            trajs, fates, masses, run, paths_note = _capture_paths(
                session, spec, self.name, field_key)
        else:
            trajs = fates = masses = run = None
            paths_note = "paths not drawn: the views draw none (paths off)"
        # the legend names each mass with the charge the run flew (the
        # assembly flight's one charge for a stage's part)
        if part_charge is not None:
            charge, charge_note = (part_charge, None) if trajs else (None, None)
        else:
            charge, charge_note = (_flown_charge(session, get_run(
                session, self.name, name)) if trajs else (None, None))
        # the registry has refused a scheme or a path palette not offered
        mass_scheme = path_scheme(self.path_palette, self.scheme)
        # a planar deck's axial panels draw its section over the declared
        # axial extent, as view.scene's axial views do (SCHEMATIC)
        slab = (VS._axial_extent(spec)
                if grid.kind == "planar" and any(p != "xy" for p in panels)
                else None)
        # the panels cut the metal at the views' cut nodes, a 3-D deck's
        # and a planar deck's axial ones: node k at the label frame's node 0
        # (the declared origin with any mirror offset, as the scene places
        # it) + k pitch. An r-z deck's section takes no cut.
        slice_at = None
        if grid.kind in ("volume", "planar"):
            slice_at = {_SLICE_PLANE[a]: float(grid.node0_mm["xyz".index(a)])
                        + k * grid.pitch_mm for a, (k, _at, _w) in cuts.items()}
        slabs, field_text = _capture_field(session, spec, b, grid, drawn,
                                           layer)
        steps = [float(s) for s in _metal_words()["opacity"]["steps"]]
        if float(self.opacity) != 0.0 and float(self.opacity) not in steps:
            raise CommandRefused(name, f"opacity {self.opacity!r}: 0 (Outline "
                                       f"only) or one of the steps {steps}")
        if float(self.lines) not in steps:
            raise CommandRefused(name, f"lines {self.lines!r}: one of the "
                                       f"steps {steps}")
        panel_metal, metal_basis, metal_text, metal_legend = _capture_metal(
            spec, grid, drawn, self.draw, self.colors, float(self.opacity),
            self.theme, radial, neutral, picks, mass_scheme, sch,
            lines=float(self.lines))
        out = _capture_path(session, self.path)
        replaced = out.exists()
        try:
            sc = scene_from_simspec(
                spec, b.model, field=None, trajs=trajs, fates=fates,
                masses=masses, slab_z_mm=slab, slice_at=slice_at,
                radial=radial,
                title=spec.name + (f" — run {run}" if trajs else ""))
            if slabs:
                sc.fields = slabs
            sc.panel_metal, sc.metal_basis = panel_metal, metal_basis
            sc.metal_legend = metal_legend
            if self.draw == "as_designed":
                # the declared shapes are SCHEMATIC, and the scene's note
                # on its metal says so in place of the solver's mask
                sc.provenance = SCHEMATIC
                sc.notes = [n for n in sc.notes
                            if "solver's own mask" not in n] + [
                    f"{len(spec.geometry.electrodes)} electrode(s); metal "
                    f"drawn as the deck declares it (SCHEMATIC)"]
            # each panel cut where its view cuts states the cut in the
            # view's words (the panel's title)
            for v, p in drawn:
                if v.get("cut") is not None and p in sc.view_axes:
                    sc.view_axes[p]["cut"] = v["cut"]["text"]
            layout_notes = []
            render_mpl(sc, views=panels, field=bool(slabs), path=str(out),
                       dpi=dpi, mass_scheme=mass_scheme, text=text[0],
                       charge=charge,
                       label_mode=self.label_mode or DEFAULT_ION_LABEL,
                       mode=self.theme, layout_notes=layout_notes)
        except (ValueError, VizError, OSError) as e:
            raise CommandRefused(name, f"the capture cannot be drawn: "
                                       f"{type(e).__name__}: {e}") from e
        # where the static renderer cuts the metal as the views do (slice_at:
        # a 3-D deck's panels, a planar deck's axial ones); each panel takes
        # the view's label, axis names and path channels (Scene.view_axes)
        cut_views = [(v, v["cut"]) for v, _p in drawn
                     if v.get("cut") is not None]
        done = [f"views: {', '.join(v['label'] for v, _p in drawn)}"
                + (f", the metal cut at "
                   f"{'; '.join(dict.fromkeys(c['text'] for _v, c in cut_views))}"
                   if cut_views else ""),
                # a cut asked (or the source) outside the domain, drawn at
                # its nearest edge, or a slice that crosses no metal: the
                # cut's advisory, as the views' advisories say it
                *dict.fromkeys(c["advisory"] for _v, c in cut_views
                               if c.get("advisory")),
                metal_text, paths_note, field_text]
        if trajs:
            done.append(f"paths by mass in the path palette "
                        f"{self.path_palette!r} ({mass_scheme})")
        if charge_note:
            done.append(charge_note)
        done.append(text[2])
        done.append(_capture_theme(self.theme))
        # the mark names the renderer left out where they would overlap
        done.extend(layout_notes)
        not_drawn = [f"{x['label']}: {x['reason']}" for x in left_out]
        not_drawn.append(CAPTURE_NEVER)
        note = ((f"Replaced the existing file {str(out)!r}. "
                 if replaced else "") + CAPTURE_NOTE[0].upper()
                + CAPTURE_NOTE[1:] + ". Drawn: "
                + "; ".join(x.rstrip(".") for x in done) + ". Not drawn: "
                + "; ".join(not_drawn) + ".")
        return dict(path=str(out), renderer="matplotlib", views=ids,
                    panels=dict(zip(ids, panels)), left_out=left_out,
                    stamp=sc.stamp(),
                    source="solved", field_key=field_key, run=run,
                    paths=paths_note, field=field_text, dpi=dpi,
                    replaced=replaced,
                    path_palette=dict(id=self.path_palette,
                                      scheme=mass_scheme),
                    text=dict(scale=self.text_scale, sizes_pt=text[1]),
                    theme=self.theme,
                    metal=dict(draw=self.draw, colors=self.colors,
                               opacity=float(self.opacity),
                               lines=float(self.lines), text=metal_text),
                    drawn=done, not_drawn=not_drawn, note=note)


def _capture_theme(mode):
    """The words a capture's note names its theme in."""
    return f"in the {mode_label(mode)} theme"


# ------------------------------------------------------------------ density
ALL_SPECIES = "all"
_DENSITY_UNITS = dict(extent_mm="mm", cell_mm="mm")


def _species_choices(results, charge, label_mode):
    """The Species choices of a run: all ions, then each mass it holds (its
    mz_key, ion label and ion count), ascending."""
    from ion_gym.physics.ion_envelope import ion_label
    from ion_gym.viz.viz_core import run_mass_counts
    counts = run_mass_counts(results)
    return ([dict(id=ALL_SPECIES, label="All ions", n_ions=len(results))]
            + [dict(id=k, label=ion_label(float(k), charge, label_mode),
                    n_ions=n) for k, n in counts.items()])


@command("view.density", query=True)
@dataclass
class Density:
    """Where a stored run's ions spent their time (the active run when
    name is empty), binned into the cells of each 2-D view the deck draws,
    for the viewport to draw in place of the paths. Every record of every
    ion of the chosen species is binned, none thinned; each record counts
    the time it stands for (half the interval to each neighboring record),
    so a cell holds the ion-time spent in it (ion·µs). On an r-z deck the
    section's cells are cells of the z-r plane, not divided by r, each
    record binned where radial draws the paths (its signed x, or r).
    Returns
    per view the counts f4 (nv, nh, rows on the vertical axis), their log10
    (level; NaN where a cell holds no time, which draws nothing), the
    extent, the range (lo and hi of level; count_lo, count_hi) and its
    text; the scale (kind 'density': the viewer's Magnitude choice in its
    density version, log, from the surface); the weight's label and unit;
    the normalization; the cell size and its note; the species chosen and
    offered; the ions and records binned; the status line; and ends, the
    end of every ion of the species (view.paths ends, colored by mass) for
    the end marks. A run flown on another geometry is not drawn: drawable
    false and the reason. Refuses no run, a run that kept no trajectories,
    and a species the run does not hold."""
    name: str | None = field(default=None, metadata={
        "label": "Run", "doc": "The stored run; empty: the active run.",
        "choices_from": "runs"})
    species: str = field(default=ALL_SPECIES, metadata={
        "label": "Species",
        "doc": "'all': every ion; else one mass, by its key as species "
               "lists them."})
    cell_mm: float | None = field(default=None, metadata={
        "label": "Cell size",
        "doc": "The side of a cell, mm; empty: half the solve pitch, "
               "coarsened to a whole multiple of it when a view would hold "
               "more than a million cells (the note says so)."})
    scheme: str = field(default="ion_gym", metadata={
        "label": "Color scheme", "choices": SCHEMES,
        "doc": "Color palette of the end marks' mass colors."})
    label_mode: str | None = _label_mode_field()
    radial: str = _radial_field()
    subject: str | None = _subject_field()

    def run(self, session):
        from ion_gym.engine.runs import Run as StoredRun
        from ion_gym.engine.runs import get_run
        from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                                  summary_value)
        from ion_gym.physics.sim_build import build_route, solved_field_key
        from ion_gym.viz import path_density as PD
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.viz_core import mz_key
        name = "view.density"
        session = _subject(session, name, self.subject)
        if isinstance(session, str):
            raise _not_on_assembly(name, "density")
        spec = _need_deck(session, name)
        r = get_run(session, self.name, name)
        try:
            deck_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"the deck's field key cannot be "
                                       f"computed: {type(e).__name__}: "
                                       f"{e}") from e
        flown, run_key, why = flown_geometry(r)
        drawable = why is None and run_key == deck_key
        if why is None and not drawable:
            why = (f"run {r.name!r} flew in another geometry: its deck's "
                   f"solved-field key {run_key} differs from the loaded "
                   f"deck's {deck_key}")
        out = dict(run=r.name, geometry_key=run_key, field_key=deck_key,
                   drawable=drawable, reason=None if drawable else why,
                   units=dict(_DENSITY_UNITS))
        if not drawable:
            return out
        if not any(res.traj is not None and len(res.traj)
                   for res in r.results):
            raise CommandRefused(name, f"run {r.name!r} kept no trajectories "
                                       f"(flown with keep_traj false), so it "
                                       f"has no records to bin; its fates and "
                                       f"summaries are in Stats")
        charge, charge_note = _flown_charge(session, r)
        label_mode = self.label_mode or DEFAULT_ION_LABEL
        offered = _species_choices(r.results, charge, label_mode)
        chosen = next((c for c in offered if c["id"] == self.species), None)
        if chosen is None:
            raise CommandRefused(name, f"run {r.name!r} holds no species "
                                       f"{self.species!r}; it holds "
                                       f"{[c['id'] for c in offered]}")
        sel = [res for res in r.results
               if self.species == ALL_SPECIES
               or (summary_value(res.summary, "mz") is not None
                   and mz_key(summary_value(res.summary, "mz"))
                   == self.species)]
        sel = [res for res in sel if res.traj is not None and len(res.traj)]
        if not sel:
            raise CommandRefused(name, f"no ion of {chosen['label']} in run "
                                       f"{r.name!r} recorded a trajectory")
        route = build_route(flown)
        kind = VS.deck_kind(route.coords, route.field_dims)
        radial = _radial(name, kind, self.radial)
        rows = [row for row in VS.view_rows(kind, radial)
                if row.h is not None and row.never is None]
        cols = (list(r.cols) if r.cols is not None
                else list(spec.column_names()))
        try:
            d = PD.density([res.traj for res in sel], cols,
                           {row.id: (row.h.channel, row.v.channel)
                            for row in rows},
                           float(spec.geometry.mm_per_gu), self.cell_mm)
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e
        views = {}
        for row in rows:
            v = d["views"][row.id]
            # an r-z section's cells are cells of the z–r plane, not divided
            # by r, the records binned where the radial choice draws them
            section = kind == "rz" and row.id == VS.RADIAL_VIEW
            v.update(label=row.label, text=PD.range_text(v["count_lo"],
                                                         v["count_hi"]),
                     normalization=(
                         f"per cell of the {row.label}"
                         + (f", not divided by r; "
                            f"{VS.RZ_RADIAL[radial].paths_note}"
                            if section else
                            ", every record projected onto it")))
            views[row.id] = v
        primary = views.get(VS.PRIMARY_VIEW[kind]) or views[rows[0].id]
        who = ("every ion" if self.species == ALL_SPECIES
               else f"{chosen['label']} only")
        weight = dict(id="time", label="time spent", unit=PD.COUNT_UNIT,
                      note=("each record weighted by the time it stands for "
                            "(half the interval to each neighboring "
                            "record): the ion-time spent in each cell"))
        status = (f"Density of run {r.name!r} (view.density): "
                  f"{primary['text']} · every record of {who} "
                  f"({d['ions']:,} ions, {d['records']:,} records), none "
                  f"thinned · {weight['label']}, {d['cell_note']} · "
                  f"{primary['normalization']}")
        # the end marks of every ion of the species, colored as the paths
        # by mass are (the run's masses number the colors)
        sub = StoredRun(name=r.name, results=sel, flight=r.flight,
                        provenance=r.provenance, cols=r.cols)
        masses = sorted({float(summary_value(x.summary, "mz"))
                         for x in r.results
                         if summary_value(x.summary, "mz") is not None})
        ends = Paths(name=r.name, scheme=self.scheme,
                     label_mode=self.label_mode, ends=True,
                     radial=radial)._answer(
            session, spec, sub, known=masses)
        out["units"]["counts"] = PD.COUNT_UNIT
        out.update(views=views, species=dict(chosen=self.species,
                                             label=chosen["label"],
                                             choices=offered),
                   weight=weight, cell_mm=d["cell_mm"],
                   cell_note=d["cell_note"], ions=d["ions"],
                   records=d["records"], deck_kind=kind,
                   radial=radial if kind == "rz" else None,
                   scale=dict(kind="density", log=True, from_surface=True,
                              text=primary["text"]),
                   status=status, ends=ends)
        if charge_note:
            out["charge_note"] = charge_note
        return out


# ======================================================= picking and cuts
# Hover, picking and capped cuts in the views: each electrode's drives in
# words, each path record's time, the 3-D cut and the r-z opening
# (view.scene), the exact field at a point (view.probe) and one ion's card
# (view.ion). A front end shows these words; it finds the nearest drawn
# thing and nothing more.

def drive_text(spec, el) -> list:
    """An electrode's drives as a person reads them, one line each: every
    drive group it is in (waveform, amplitude, phase and frequency in its
    display form, offset), its DC (and the ladder rung that sets it), and
    a grid's note."""
    from ion_gym.engine.display import FREQUENCY, shown
    groups = {g.name: g for g in spec.geometry.rf_groups or []}
    lines = []
    for name in el.group_names():
        g = groups.get(name)
        if g is None:
            lines.append(f"{name}: no such drive group in the deck")
            continue
        text = f"{name}: {g.waveform} {float(g.amplitude_v):g} V"
        if g.waveform != "table":
            f, unit = shown(float(g.frequency_hz), FREQUENCY)
            text += f", {float(g.phase_deg):g}°, {f:g} {unit}"
        if float(getattr(g, "offset_v", 0.0)):
            text += f", offset {float(g.offset_v):g} V"
        lines.append(text)
    dc = float(spec.dc_effective(el))
    if el.dc_group:
        rungs = sorted((e for e in spec.geometry.electrodes
                        if e.dc_group == el.dc_group),
                       key=lambda e: (e.dc_index is None, e.dc_index or 0))
        rung = next(n for n, e in enumerate(rungs, start=1) if e is el)
        lines.append(f"DC {dc:g} V: ladder {el.dc_group}, rung {rung} of "
                     f"{len(rungs)}")
    else:
        lines.append(f"DC {dc:g} V")
    if el.is_grid:
        lines.append("a grid: the kernel flies through it")
    return lines


def record_times(cols, kept, records):
    """(times f4, unit) of the records view.paths sends, decimated as the
    positions; (None, None) when the run records no time."""
    import numpy as np

    from ion_gym.io.sim_spec import channel_unit
    if "t" not in cols:
        return None, None
    k = cols.index("t")
    vals = [np.asarray(res.traj, float)[idx][:, k]
            for res, idx in zip(kept, records)]
    return ((np.concatenate(vals) if vals else np.zeros(0)
             ).astype(np.float32), channel_unit("t"))


def scene_cut3d(grid, cuts, cut3d, opening):
    """(cut, opening) of view.scene's 3-D cut, checked: cut is {axis, node,
    at_mm, keep} at the axis's resolved section cut (one cut per axis), or
    None. Refuses a cut on an r-z deck, an axis the sections do not cut, a
    side other than below or above, an opening on a deck that is not r-z,
    and an opening it does not offer."""
    from ion_gym.viz import view_scene as VS
    if opening not in VS.OPENINGS:
        raise ValueError(f"opening {opening!r}: one of {list(VS.OPENINGS)}")
    if opening != VS.DEFAULT_OPENING and grid.kind != "rz":
        raise ValueError(f"opening {opening!r} applies to r-z decks; this "
                         f"deck's 3-D view is cut by a plane (cut3d)")
    if cut3d is None:
        return None, opening
    if grid.kind == "rz":
        raise ValueError(f"an r-z deck's 3-D view takes an opening "
                         f"({', '.join(VS.OPENINGS)}), not a cut plane")
    if not isinstance(cut3d, dict):
        raise ValueError(f"cut3d must be {{axis, keep}}, got {cut3d!r}")
    extra = sorted(set(cut3d) - {"axis", "keep"})
    if extra:
        raise ValueError(f"cut3d names {extra}: it takes axis and keep; the "
                         f"position is the axis's section cut (cut_mm)")
    axis = cut3d.get("axis")
    keep = cut3d.get("keep", VS.DEFAULT_KEEP)
    if axis not in cuts:
        raise ValueError(f"cut3d axis {axis!r}: this deck's sections cut "
                         f"{sorted(cuts)}")
    if keep not in VS.CUT_KEEPS:
        raise ValueError(f"cut3d keep {keep!r}: one of {list(VS.CUT_KEEPS)}")
    k, at, _why = cuts[axis]
    return dict(axis=axis, node=int(k), at_mm=float(at), keep=keep), opening


def cut_menu(grid, cuts) -> dict:
    """The Cut menu as data: the planes (none, and each axis the sections
    cut, by its name on screen), the sides kept, an r-z deck's openings,
    the defaults and the menu's note."""
    from ion_gym.viz import view_scene as VS
    rz = grid.kind == "rz"
    names = VS.axis_table(grid.kind)["names3d"]

    def rows(table):
        return [dict(id=k, label=v["label"], help=v["help"])
                for k, v in table.items()]
    planes = [] if rz else (
        [dict(id="none", label="None", help="No cut: the whole surface")]
        + [dict(id=a, label=names[a],
                help=f"A plane normal to {names[a]}, at the {names[a]} "
                     f"section cut") for a in "xyz" if a in cuts])
    note = ("The 3-D view's opening: its cut faces are the z–r section "
            "itself." if rz else
            "One cut per axis: the sections and the 3-D view share it, so "
            "the section at the cut node is the cap. Drag the plane's "
            "handle in the 3-D view or the cut line in a section; it snaps "
            "to nodes, and the engine cuts on release. Comma and period "
            "step it one node. Paths stay whole: the cut removes metal, "
            "not paths.")
    return dict(title="Cut", planes=planes,
                keeps=[] if rz else rows(VS.CUT_KEEPS),
                openings=rows(VS.OPENINGS) if rz else [],
                opening_default=VS.DEFAULT_OPENING if rz else None,
                keep_default=VS.DEFAULT_KEEP, note=note)


def cut3d_statement(grid, cut, opening) -> dict:
    """The 3-D cut view.scene drew, with its text: the plane and side
    kept ('z ≤ 3 mm (node 6)'), 'none', or an r-z deck's opening."""
    from ion_gym.viz import view_scene as VS
    if grid.kind == "rz":
        start = VS.OPENINGS[opening]["from_deg"]
        return dict(axis=None, keep=None, node=None, at_mm=None,
                    opening=opening,
                    text="none" if start is None else f"opening {start:g}°")
    if cut is None:
        return dict(axis=None, keep=None, node=None, at_mm=None,
                    opening=None, text="none")
    name = VS.axis_table(grid.kind)["names3d"][cut["axis"]]
    return dict(cut, opening=None,
                text=VS.cut_text(name, cut["keep"], cut["at_mm"],
                                 cut["node"]))


def _stored_point(grid, xyz):
    """A deck-frame point (x, y, z) in the label array's stored frame: an
    r-z deck's (axial, r = hypot(y, z)), a planar deck's (x, y), a 3-D
    deck's (x, y, z)."""
    import math
    if grid.coords == "rz":
        return (float(xyz[0]), math.hypot(float(xyz[1]), float(xyz[2])))
    return tuple(float(v) for v in xyz[:grid.labels.ndim])


def _nearest_node(grid, point):
    """The nearest stored node to a stored-frame point (its cell holds the
    point: node-centered), or None outside the cells. A half-node tie
    rounds up, floor(g + 0.5), as the 2-D kernels' metal test picks its
    node (raster2d._metal_nn), so the node the probe names and its in-metal
    answer agree on every 2-D route; on the 3-D routes this node is the one
    that decides "in metal" (Probe)."""
    import math
    idx = []
    for i, p in enumerate(point):
        k = math.floor((p - float(grid.node0_mm[i])) / grid.pitch_mm + 0.5)
        if not 0 <= k < grid.labels.shape[i]:
            return None
        idx.append(k)
    return tuple(idx)


@dataclass
class _MetalRule:
    """The flight's own metal test, for a recorded end point.

    test     the kernel's predicate itself: raster2d._metal_nn on the
             planar and r-z routes (the half-cell shell around each metal
             node, nearest node by floor(g + 0.5)), tracer3d._in_metal_3d
             on the 3-D routes (all eight corners of the cell)
    metal    the array the kernel flies against
    labels   the electrode labels laid out as `metal`
    shape    the node counts the kernel hands the predicate
    to_grid  a recorded deck-frame end (x, y, z) in the kernel's grid
             units, by the route driver's own arithmetic
    """
    test: object
    metal: object
    labels: object
    shape: tuple
    to_grid: object
    masks: dict = field(default_factory=dict)

    def mask(self, label):
        """One electrode's share of the kernel's metal, as its dtype."""
        import numpy as np
        if label not in self.masks:
            self.masks[label] = np.ascontiguousarray(
                ((self.labels == label) & (self.metal > 0))
                .astype(self.metal.dtype))
        return self.masks[label]


def _metal_rule(grid, model):
    """The metal test the solved build's kernel strikes on (_MetalRule),
    for the label grid `grid` of `model`. One rule with the kernel: a
    nearest-node lookup with its own rounding once called a strike on the
    shell at a half-node tie "no metal"."""
    import math

    import numpy as np

    from ion_gym.physics.raster2d import _metal_nn
    from ion_gym.physics.symmetry import mirror_unfold
    from ion_gym.physics.tracer3d import _in_metal_3d
    if grid.labels.ndim == 3:
        # the 3-D drivers fly the stored frame: deck = stored + world_off
        f = model.fly_fields
        inv_h = 1.0 / float(f["h_mm"])
        off = [float(v) for v in f["world_off_mm"]]

        def to_grid(x, y, z):
            return ((x - off[0]) * inv_h, (y - off[1]) * inv_h,
                    (z - off[2]) * inv_h)
        return _MetalRule(_in_metal_3d, np.asarray(f["ele"]),
                          np.asarray(grid.labels), tuple(f["EAx"].shape),
                          to_grid)
    if grid.coords == "rz":
        # build_rz flies the half plane unfolded about the axis, at
        # u = r - u0 with r = sqrt(y² + z²), as tracer_rz computes it
        mm, u0 = float(model.mm_per_gu), float(model.u0)

        def to_grid(x, y, z):
            return (x / mm, (math.sqrt(y * y + z * z) - u0) / mm)
        return _MetalRule(
            _metal_nn,
            np.ascontiguousarray(mirror_unfold(model.ele, 1)
                                 .astype(np.float64)),
            mirror_unfold(np.asarray(grid.labels), 1),
            tuple(model.EzA.shape), to_grid)
    if grid.route in ("planar", "stl2d"):
        # the planar driver flies x, y less the deck's anchor
        mm = float(model.mm_per_gu)
        ax, ay = (float(v) for v in model.anchor_mm)

        def to_grid(x, y, z):
            return ((x - ax) / mm, (y - ay) / mm)
        return _MetalRule(
            _metal_nn,
            np.ascontiguousarray(np.asarray(model.ele).astype(np.float64)),
            np.asarray(grid.labels), tuple(model.ExA.shape), to_grid)
    raise ValueError(f"no metal rule for a {grid.labels.ndim}-D model on "
                     f"route {grid.route!r}")


def _end_labels(rule, summary):
    """The electrodes whose metal the flight's own test finds at an ion's
    recorded end point (_labels_at); () for a summary with no end."""
    from ion_gym.physics.ion_envelope import summary_value
    end = [summary_value(summary, k) for k in ("x_end", "y_end", "z_end")]
    if any(v is None for v in end):
        return ()
    return _labels_at(rule, *(float(v) for v in end))


def _labels_at(rule, x, y, z):
    """The electrodes whose metal the flight's own test finds at a
    deck-frame point: (label,) for one electrode's metal; on the 3-D
    routes, whose test needs all eight corners in metal, every electrode
    of a cell whose corners belong to more than one; () in vacuum."""
    import itertools
    import math
    g = rule.to_grid(x, y, z)
    # the nodes around the point: the candidates, not a rounding rule (the
    # test decides)
    around = [sorted({min(max(math.floor(v) + d, 0), n - 1) for d in (0, 1)})
              for v, n in zip(g, rule.shape)]
    near = sorted({int(rule.labels[i]) for i in itertools.product(*around)}
                  - {0})
    hit = tuple(lab for lab in near
                if rule.test(rule.mask(lab), *g, *rule.shape))
    if hit or len(near) < 2:
        return hit
    return tuple(near) if rule.test(rule.metal, *g, *rule.shape) else ()


# fate 0 is a metal strike (every kernel sets it only in metal, by its own
# test); the electrode is the one whose metal that test finds at the end
STRUCK_NOTE = ("Fate 0 is a metal strike: the electrode named is the one "
               "whose metal the flight's own metal test finds at the ion's "
               "end point.")


def _current_grid(session, spec, run_key=None):
    """(solved labels of the deck as it stands, None) when the session's
    build matches it (and run_key, when given), else (None, why)."""
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import view_scene as VS
    key = solved_field_key(spec)
    b = session.build
    if b is None or b.field_key != key:
        return None, "no field is solved for the deck as it stands"
    if run_key is not None and run_key != key:
        return None, "the run flew in another geometry than the deck's"
    return VS.solved_label_grid(spec, b.model), None


def _struck_by(session, spec, grid, label):
    """Which ions of the active run end in this electrode's metal with a
    metal fate, as text."""
    from ion_gym.engine.runs import get_run, no_active_why
    from ion_gym.physics.ion_envelope import summary_fate
    if session.active is None:
        return no_active_why(session)
    r = get_run(session, None, "view.probe")
    _flown, run_key, why = flown_geometry(r)
    if why is not None:
        return why
    _g, why = _current_grid(session, spec, run_key)
    if why is not None:
        return f"not known: {why}"
    rule = _metal_rule(grid, session.build.model)
    hit = [res.index for res in r.results
           if summary_fate(res.summary) in _CROSS_FATES
           and label in _end_labels(rule, res.summary)]
    shown = ", ".join(str(i) for i in hit[:8]) + (", …" if len(hit) > 8
                                                  else "")
    return (f"{len(hit)} of {len(r.results)} ions in run {r.name!r}"
            + (f" (ions {shown})" if hit else ""))


def _electrode_card(session, spec, grid, label):
    """An electrode's card: its name, label, drives in words, the extent
    of its solved cells and the ions of the active run that end in it."""
    import numpy as np
    el = spec.geometry.electrodes[label - 1]
    lab = np.asarray(grid.labels)
    h = grid.pitch_mm
    names = ["z", "r"] if grid.coords == "rz" else list("xyz"[:lab.ndim])
    parts = []
    for i, n in enumerate(names):
        idx = np.nonzero((lab == label).any(axis=tuple(
            j for j in range(lab.ndim) if j != i)))[0]
        lo = float(grid.node0_mm[i]) + (idx.min() - 0.5) * h
        hi = float(grid.node0_mm[i]) + (idx.max() + 0.5) * h
        if grid.coords == "rz" and i == 1:
            lo = max(lo, 0.0)
        parts.append(f"{n} {lo:.4g} to {hi:.4g}")
    rows = [dict(label="Drive", text=t) for t in drive_text(spec, el)]
    # the declared shapes (Design), in the Solved row's form, above it
    from ion_gym.viz.authored import design_lines
    rows += [dict(label="Design", text=t)
             for t in design_lines(spec, grid, label)]
    rows.append(dict(label="Solved",
                     text=f"label {label} at {h:g} mm: "
                          f"{', '.join(parts)} mm"))
    rows.append(dict(label="Struck by",
                     text=_struck_by(session, spec, grid, label)))
    return dict(label=int(label), name=el.name, title=el.name,
                kind=f"electrode · label {label}", rows=rows,
                note=STRUCK_NOTE)


PROBE = "view.probe"
# a 3-D probe on a metal node where the flight's own metal test
# (tracer3d._in_metal_3d) finds no metal: the node is drawn as metal, an
# ion there flies on
NO_STRIKE_3D = ("an ion here would not strike: the flight's metal test "
                "needs all eight nodes around the point in metal")


@command(PROBE, query=True)
@dataclass
class Probe:
    """The solved field at one point of a 2-D view (a click in the view),
    and what lies there. Needs a field solved for the deck's geometry
    (field.solve); refuses a 3-D view, a view not drawn, and a point
    outside the view's domain or the solved nodes. Returns the point in
    the view's axes and the deck frame, the quantity at the drive snapshot
    (the field layer's choices) interpolated linearly between the nodes
    around the point (4 on a 2-D route, 8 in 3-D), as the kernels sample
    the arrays they fly (|E| from the interpolated components), the
    nearest node with its value and label (a half-node tie rounds up),
    whether the point lies in metal and, if it does, that electrode's card
    (drives in words, its declared shapes' extents (Design,
    authored.design_lines), its solved extent, the active run's ions that
    end in it), the readout's lines and a status line. In metal: on a 2-D
    route, by the flight's own metal test, which picks the same node; on a
    3-D route, when the nearest node is an electrode's, with a Flight row
    on the card when the flight's test (all eight nodes around the point
    in metal) says an ion there would not strike."""
    view: str = field(metadata={
        "label": "View", "doc": "A 2-D view id, as view.scene lists them."})
    h_mm: float = field(metadata={
        "label": "Horizontal", "unit": "mm",
        "doc": "The point on the view's horizontal axis."})
    v_mm: float = field(metadata={
        "label": "Vertical", "unit": "mm",
        "doc": "The point on the view's vertical axis."})
    quantity: str = field(default=FL.DEFAULTS["quantity"], metadata={
        "label": "Quantity", "choices": tuple(FL.QUANTITIES),
        "doc": "As view.field: 'potential', 'e_mag' or 'e_axial'."})
    drive: str = field(default=FL.DEFAULTS["drive"], metadata={
        "label": "Drive", "choices": tuple(FL.DRIVES),
        "doc": "As view.field: 'rf_peak' or 'dc'."})
    cut_mm: dict | None = field(default=None, metadata={
        "label": "Section cuts", "unit": "mm", "doc": _CUT_DOC})
    radial: str = _radial_field()
    subject: str | None = _subject_field()

    def run(self, session):
        import numpy as np
        from scipy.interpolate import RegularGridInterpolator

        from ion_gym.physics.sim_build import solved_field_key
        from ion_gym.viz import view_scene as VS
        session = _subject(session, PROBE, self.subject)
        if isinstance(session, str):
            raise _not_on_assembly(PROBE, "probe")
        spec = _need_deck(session, PROBE)
        try:
            FL.check(self.quantity, self.drive, "auto", 0)
            field_key = solved_field_key(spec)
        except (ValueError, OSError) as e:
            raise CommandRefused(PROBE, str(e)) from e
        b = session.build
        if b is None or b.field_key != field_key:
            raise CommandRefused(PROBE, (
                "no field is solved in this session" if b is None else
                "the solved field is for another geometry (its field key "
                "differs from the deck's)") + ": Solve (field.solve) first")
        try:
            grid = VS.solved_label_grid(spec, b.model)
            cuts = VS.resolve_cuts(spec, grid, self.cut_mm,
                                   rz_end_on=grid.coords == "rz")
            radial = VS.check_radial(grid.kind, self.radial)
            views = {v["id"]: v for v in VS.view_list(spec, grid, cuts,
                                                      radial=radial)}
        except ValueError as e:
            raise CommandRefused(PROBE, str(e)) from e
        v = views.get(self.view)
        if v is None:
            raise CommandRefused(PROBE, f"no view {self.view!r} on this "
                                        f"deck; its views are {list(views)}")
        if v["kind"] == "3d":
            raise CommandRefused(PROBE, "the 3-D view has no single point "
                                        "under the pointer: probe a 2-D "
                                        "view")
        if not v["enabled"]:
            raise CommandRefused(PROBE, f"view {self.view!r} is not drawn on "
                                        f"this deck: {v['reason']}")
        h, w = float(self.h_mm), float(self.v_mm)
        hn, vn = v["h_axis"]["name"], v["v_axis"]["name"]
        e0, e1, e2, e3 = v["extent_mm"]
        at_text = f"{hn} {h:.4g}, {vn} {w:.4g} mm"
        if not (e0 <= h <= e1 and e2 <= w <= e3):
            raise CommandRefused(PROBE, f"the point ({at_text}) is outside "
                                        f"the view's domain ({hn} {e0:g} to "
                                        f"{e1:g}, {vn} {e2:g} to {e3:g} mm)")
        deck = {"x": 0.0, "y": 0.0, "z": 0.0}
        deck[v["h_axis"]["deck_axis"]] = h
        deck[v["v_axis"]["deck_axis"]] = w
        if v["cut"] is not None:
            deck[v["cut"]["axis"]] = float(v["cut"]["at_mm"])
        point = _stored_point(grid, (deck["x"], deck["y"], deck["z"]))
        axes = [grid.node_mm(i) for i in range(grid.labels.ndim)]
        for i, p in enumerate(point):
            if not axes[i][0] <= p <= axes[i][-1]:
                raise CommandRefused(PROBE, (
                    f"the point ({at_text}) lies outside the solved nodes "
                    f"({axes[i][0]:g} to {axes[i][-1]:g} mm on stored axis "
                    f"{i}): the field is known between nodes only"))
        values, note = _field_values(session, b, self.quantity, self.drive)
        xi = np.asarray([point], float)
        if self.quantity == "e_mag":
            comps = b.model.efield_at_drive(self.drive)
            value = float(np.sqrt(sum(
                RegularGridInterpolator(axes, np.asarray(c, float))(xi)[0]
                ** 2 for c in comps.values())))
        else:
            value = float(RegularGridInterpolator(
                axes, np.asarray(values, float))(xi)[0])
        node = _nearest_node(grid, point)
        # the flight's own metal test at the point (_metal_rule). On a 2-D
        # route it picks the node _nearest_node names, so it is the answer;
        # on a 3-D route it needs all eight nodes around the point in metal,
        # so the drawn, solved node decides and the test only says whether
        # an ion there would strike
        labs = _labels_at(_metal_rule(grid, b.model),
                          deck["x"], deck["y"], deck["z"])
        no_strike = False
        if grid.labels.ndim == 3:
            node_label = int(grid.labels[node])
            no_strike = node_label != 0 and not labs
            labs = (node_label,) if node_label != 0 else ()
        q = FL.QUANTITIES[self.quantity]
        drive = FL.DRIVES[self.drive]
        stale = _field_staleness(spec, b)
        names = ["z", "r"] if grid.coords == "rz" else list("xyz")
        node_at = ", ".join(f"{names[i]} {axes[i][k]:.4g}"
                            for i, k in enumerate(node))
        value_text = f"{q['symbol']} = {value:.4g} {q['unit']}"
        corners = 2 ** grid.labels.ndim
        lines = [f"{value_text} {drive['phrase']}", f"at {at_text}",
                 f"linear between the {corners} nodes around it, as the "
                 f"kernel samples the field"]
        electrode = None
        if len(labs) == 1:
            electrode = _electrode_card(session, spec, grid, labs[0])
            lines.append(f"in {electrode['name']}'s metal (label {labs[0]})")
            if no_strike:
                electrode["rows"].append(dict(label="Flight",
                                              text=NO_STRIKE_3D))
                lines.append(NO_STRIKE_3D)
        elif labs:
            held = [spec.geometry.electrodes[k - 1].name for k in labs]
            lines.append(f"in metal: the point's cell is the metal of "
                         f"{' and '.join(held)} (labels "
                         f"{', '.join(str(k) for k in labs)})")
        # the view's cut drawn at the domain's nearest edge: the point lies
        # on the cut drawn, and the cut's advisory says why it is there (a
        # slice that only crosses no metal is not the point's business:
        # the line above says whether the point is in metal)
        if v["cut"] is not None and v["cut"].get("moved"):
            lines.append(v["cut"]["advisory"])
        if note is not None:
            lines.append(note)
        if stale["stale"]:
            lines.append(stale["reason"])
        return dict(
            view=self.view, point=dict(h_mm=h, v_mm=w), text=at_text,
            deck_point=deck, value=value, value_text=value_text,
            quantity=dict(id=self.quantity, label=q["label"],
                          symbol=q["symbol"], unit=q["unit"]),
            drive=dict(id=self.drive, label=drive["label"],
                       phrase=drive["phrase"]),
            node=dict(index=list(node), value=float(values[node]),
                      label=int(grid.labels[node]),
                      text=f"node {list(node)} at {node_at} mm"),
            in_metal=bool(labs), electrode=electrode, lines=lines,
            stale=stale["stale"], stamp=grid.stamp, field_key=b.field_key,
            units=dict(h_mm="mm", v_mm="mm", value=q["unit"]),
            status=f"view.probe: {value_text} {drive['phrase']} at "
                   f"{at_text} ({v['label']})")


ION = "view.ion"


@command(ION, query=True)
@dataclass
class Ion:
    """One ion of a stored run, for the card shown when its path is picked.
    Returns its species, birth and end (time, position in the deck's axes, an r-z
    deck's in the z–r section's as radial places the paths, and kinetic
    energy, from its first and last records, undecimated), its
    fate code and name, the electrode its end point lies in (fate 0 is a
    metal strike: named for it only, as the electrode whose metal the
    flight's own metal test finds at the end point), the records kept,
    the card's rows and a status line. The species is named in
    label_mode, as view.paths names its series."""
    ion: int = field(metadata={
        "label": "Ion", "doc": "The ion number, as view.paths' ion lists "
                               "it."})
    name: str | None = field(default=None, metadata={
        "label": "Run", "doc": "The stored run; empty: the active run.",
        "choices_from": "runs"})
    radial: str = _radial_field()
    subject: str | None = _subject_field()
    label_mode: str | None = _label_mode_field()

    def run(self, session):
        import math

        import numpy as np

        from ion_gym.engine.runs import get_run
        from ion_gym.io.sim_spec import channel_unit
        from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                                  fate_name, ion_label,
                                                  summary_fate,
                                                  summary_value)
        from ion_gym.physics.kinematics import ke_ev
        from ion_gym.physics.sim_build import build_route
        from ion_gym.viz import view_scene as VS
        target = _subject(session, ION, self.subject)
        flown = _stage_flown(session, self.subject)
        if isinstance(target, str) or flown is not None:
            return _assembly_ion(self, session, flown)
        session = target
        spec = _need_deck(session, ION)
        r = get_run(session, self.name, ION)
        res = next((x for x in r.results if x.index == int(self.ion)), None)
        if res is None:
            ions = [x.index for x in r.results]
            raise CommandRefused(ION, f"run {r.name!r} has no ion "
                                      f"{self.ion}; its ions are "
                                      f"{min(ions)} to {max(ions)}"
                                 if ions else f"run {r.name!r} has no ions")
        if res.traj is None or not len(res.traj):
            raise CommandRefused(ION, f"ion {self.ion} of run {r.name!r} "
                                      f"kept no records (flown with "
                                      f"keep_traj false)")
        cols = (list(r.cols) if r.cols is not None
                else list(spec.column_names()))
        traj = np.asarray(res.traj, float)
        flown, run_key, why = flown_geometry(r)
        route = build_route(flown if flown is not None else spec)
        kind = VS.deck_kind(route.coords, route.field_dims)
        # an r-z position in the z–r section's words: z, and the radial
        # choice's axis (the signed x, or r)
        across = VS.RZ_RADIAL[_radial(ION, kind, self.radial)].axis
        mass = summary_value(res.summary, "mz")
        charge, charge_note = _flown_charge(session, r)
        species = ("no recorded mass" if mass is None else
                   ion_label(mass, charge,
                             self.label_mode or DEFAULT_ION_LABEL))
        t_unit = channel_unit("t")

        def state(row):
            c = {k: float(row[cols.index(k)]) for k in
                 ("t", "x", "y", "z", "vx", "vy", "vz") if k in cols}
            off = (math.hypot(c["y"], c["z"]) if across.channel == "r"
                   else c[across.channel])
            where = (f"z {c['x']:.4g}, {across.name} {off:.4g} mm"
                     if kind == "rz" else
                     f"x {c['x']:.4g}, y {c['y']:.4g}, z {c['z']:.4g} mm")
            ke = None
            if mass is not None and all(k in c for k in ("vx", "vy", "vz")):
                ke = float(ke_ev(mass, c["vx"] ** 2 + c["vy"] ** 2
                                 + c["vz"] ** 2))
            text = (f"t {c['t']:.4g} {t_unit} at " if "t" in c else "at ")
            text += where + ("" if ke is None else f", {ke:.4g} eV")
            return dict(c, ke_ev=ke, text=text)

        born, ended = state(traj[0]), state(traj[-1])
        code = summary_fate(res.summary)
        struck, struck_text = None, "—"
        if code in _CROSS_FATES:
            grid, why_not = (None, why) if why is not None else \
                _current_grid(session, spec, run_key)
            if grid is None:
                struck_text = f"not known: {why_not}"
            else:
                labs = _end_labels(_metal_rule(grid, session.build.model),
                                   res.summary)
                names = [spec.geometry.electrodes[k - 1].name for k in labs]
                if len(labs) == 1:
                    struck = dict(label=labs[0], name=names[0])
                    struck_text = (f"{names[0]} (the end point lies in its "
                                   f"metal)")
                elif labs:
                    struck_text = (f"— (the end point's cell is the metal "
                                   f"of {' and '.join(names)})")
                else:
                    struck_text = "— (the end point lies in no metal)"
        fate = dict(code=code, name=fate_name(code))
        rows = [dict(label="Born", text=born["text"]),
                dict(label="Ended", text=ended["text"]),
                dict(label="Fate", text=f"{fate['name']} (fate {code})"),
                dict(label="Struck", text=struck_text),
                dict(label="Records", text=f"{len(traj):,} recorded"),
                dict(label="Run", text=r.name)]
        note = STRUCK_NOTE if code in _CROSS_FATES else None
        if charge_note:
            note = charge_note if note is None else f"{note} {charge_note}"
        return dict(run=r.name, ion=int(self.ion), title=f"Ion {self.ion}",
                    species=species, born=born, ended=ended, fate=fate,
                    struck=struck, records=int(len(traj)), rows=rows,
                    note=note, units=dict(t=t_unit, ke_ev="eV"),
                    status=f"view.ion: ion {self.ion} of run {r.name!r}, "
                           f"{species}, {fate['name']}")


# ------------------------------------------------------- the whole assembly
# The View's Show › Whole assembly: view.scene,
# view.paths, view.ion and view.capture with subject 'assembly'. Each
# stage's metal is its own section (solved labels, or the preview raster,
# stamped as for any deck), placed by its declared pose
# (view_scene.assembly_placement); each seam is drawn at its declared exit;
# the paths are the last assembly flight's, which staged_flight records in
# world coordinates, thinned by the one rule (view_scene.path_decimation).
# view.field, view.density and view.probe refuse it in
# view_scene.ASSEMBLY_NOT_DRAWN's words. The 3-D view draws the whole
# assembly for any declared
# poses: each stage's own 3-D surface with the matrix that places it
# (staged_flight.stage_deck_to_world), under the viewer's Draw (its
# declared bodies, or its solved metal) and Colors (over every stage: one
# DC scale, groups and picks keyed by stage); its sections are drawn where
# the axial section above places every stage, else where every stage's
# own axis lies on the assembly's (the two world sections through it); its
# end-on view never. One cut routine, in the world frame (the Cut menu's
# plane or quarter, asked for by name): each stage cut alike in its own
# frame, an r-z stage revolved the whole turn first.
# Show › a stage, once the assembly has flown, draws that stage's part of
# the flight in its own frame; a flight from before an edit is drawn,
# stated stale.

def _assembly_place(session, name):
    """The open assembly's placement: each stage's spec, deck kind and the
    matrix that places its deck frame in the world (matrices: staged_flight.
    stage_deck_to_world), the world axis the 3-D view runs along (axial:
    view_scene.world_axial of stage 1), and the axial section's placement
    (view_scene.assembly_placement: kind, view and offsets) or, where it
    cannot place every stage, None for each with its reason (why)."""
    from ion_gym.engine import assembly as A
    from ion_gym.physics.sim_build import build_route
    from ion_gym.physics.staged_flight import stage_deck_to_world
    from ion_gym.viz import view_scene as VS
    a = session.assembly
    rows, specs, mats = [], {}, {}
    try:
        for n in a.names:
            spec = A.stage_spec(session, n)
            route = build_route(spec)
            pose = A.entry(a, n).get("pose")
            rows.append((n, VS.deck_kind(route.coords, route.field_dims),
                         pose))
            specs[n] = spec
            mats[n] = stage_deck_to_world(spec, pose)
    except (ValueError, OSError) as e:
        raise CommandRefused(name, f"the whole assembly is not drawn: "
                                   f"{e}") from e
    if not rows:
        raise CommandRefused(name, "the whole assembly is not drawn: the "
                                   "assembly has no stages")
    try:
        sec, why = VS.assembly_placement(rows), None
    except ValueError as e:
        sec, why = dict(kind=None, view=None, offsets=None), str(e)
    first, kind0, _p = rows[0]
    axial = VS.world_axial(kind0, mats[first])
    line = VS.axis_line(kind0, mats[first])
    return dict(sec, why=why, specs=specs, matrices=mats,
                kinds={n: k for n, k, _p in rows}, axial=axial, line=line,
                along=_along_why(line, axial),
                world_why=(None if why is None else
                           _world_sections_why(rows, mats, line, axial)))


def _along_why(line, axial):
    """None when the first stage's own axis runs along world `axial` by its
    pose (the whole assembly's axis: its quarter and its world sections are
    about it), else why not."""
    import numpy as np
    e = np.zeros(3)
    e[_AXES.index(axial)] = 1.0
    if float(np.linalg.norm(np.cross(line[1], e))) > 1e-9:
        return (f"the first stage's own axis is not along world {axial} by "
                f"its pose, so the assembly has no world axis to cut or "
                f"section it about")
    return None


def _world_sections_why(rows, mats, line, axial):
    """None when the whole assembly with no axial section draws its two
    world sections through its axis (the sections through the shared axis:
    each stage's own axis lies on it by its pose, and each is a 3-D or an
    r-z deck whose own section is that plane), else the reason they are
    not drawn (worded to follow "the sections are not drawn because ")."""
    from ion_gym.viz import view_scene as VS
    along = _along_why(line, axial)
    if along is not None:
        return along
    p0 = line[0]
    for n, kind, _pose in rows:
        if kind not in ("rz", "volume"):
            return (f"stage {n!r} is a {kind} deck, whose section through "
                    f"the assembly's axis is not one of its own sections")
        if not VS.on_line(*VS.axis_line(kind, mats[n]), line):
            return (f"stage {n!r}'s own axis does not lie on the assembly's "
                    f"axis by its pose, so its section there is not its own "
                    f"section through its axis")
        for w in VS.world_transverse(axial):
            if VS.plane_in_deck(mats[n], w, float(p0[_AXES.index(w)])) is None:
                return (f"stage {n!r} is turned about the axis by its pose, "
                        f"so the world {w} plane through the axis is oblique "
                        f"in its own frame")
    return None


def _world_kind(place):
    """The view table the whole assembly's paths are named by: the axial
    section's deck kind, else the 3-D deck's (world x, y and z)."""
    return place["kind"] or "volume"


def _assembly_key(session, name, place):
    """A short id of what the whole assembly's metal is: each stage's
    solved-field key and the matrix that places it (the paths' and the
    scene's field_key)."""
    from ion_gym.engine import assembly as A
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import view_scene as VS
    try:
        parts = [[n, solved_field_key(A.stage_spec(session, n)),
                  VS.matrix_list(place["matrices"][n])]
                 for n in session.assembly.names]
    except (ValueError, OSError) as e:
        raise CommandRefused(name, f"a stage's field key cannot be "
                                   f"computed: {type(e).__name__}: {e}") from e
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def _axis_name(view, deck_axis):
    """A deck axis's name in a 2-D view (its horizontal or vertical axis),
    else the deck axis itself."""
    for ax in (view["h_axis"], view["v_axis"]):
        if ax["deck_axis"] == deck_axis:
            return ax["name"]
    return deck_axis


_AXES = "xyz"


def _stage_axis(spec, grid, deck_axis):
    """The index of the display labels' axis a stage's own `deck_axis`
    steps along: an r-z stage's axial x, or its radial nodes for y and z
    (the revolve is the same at every angle); a 3-D or planar stage's own
    axis where its sections cut it; None where they do not."""
    from ion_gym.viz import view_scene as VS
    if grid.kind == "rz":
        return 0 if deck_axis == "x" else 1
    if deck_axis not in VS.resolve_cuts(spec, grid):
        return None
    return _AXES.index(deck_axis)


def _assembly_cut_axes(place, names, grids) -> dict:
    """The world axes the whole assembly's 3-D cut is offered on, each with
    the step and a node position it steps through: {axis: (pitch mm,
    world position of a node, or None)}. Every world axis is offered (a
    plane through a stage it cannot cut is refused, naming the stage). The
    nodes are those of the finest stage that steps the axis with its own
    nodes under its pose (a multiple of 90 degrees; an r-z stage along its
    axis or across it, at its radial nodes; the first in flight order of
    equal pitch), carried across the world; with no such stage, the finest
    stage's pitch from the world box's edge (None)."""
    from ion_gym.viz import view_scene as VS
    finest = min(float(grid.pitch_mm) for _spec, grid in grids)
    out = {}
    for axis in _AXES:
        best = None
        for n, (spec, grid) in zip(names, grids):
            M = place["matrices"][n]
            m = VS.plane_in_deck(M, axis, 0.0)
            j = None if m is None else _stage_axis(spec, grid, m[0])
            if j is None:
                continue
            _lab, node0 = grid.display_labels()
            origin = (float(M[_AXES.index(axis)][3])
                      + m[2] * float(node0[j]))
            if best is None or grid.pitch_mm < best[0]:
                best = (float(grid.pitch_mm), origin)
        out[axis] = best if best is not None else (finest, None)
    return out


def _stage_metal_planes(grid, j):
    """Which display-label nodes along axis j a stage's plane there cuts
    metal at: a 3-D or planar stage's own (view_scene.metal_planes); an r-z
    stage along its axis, its rings at that node; across it, the revolve
    reaches every plane closer to the axis than its outermost metal."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    lab, node0 = grid.display_labels()
    has = VS.metal_planes(lab, j)
    if grid.kind != "rz" or j == 0 or not has.any():
        return has
    r = np.abs(float(node0[1]) + np.arange(lab.shape[1]) * grid.pitch_mm)
    return r <= r[has].max() + 1e-9


def _world_metal_planes(place, names, grids, axis, info):
    """Which of the whole assembly's cut nodes along world `axis` (info:
    world_cut_axis) have a plane that cuts metal: a stage whose metal the
    plane cuts in the plane of its own axis that the world plane maps to
    under its pose (a multiple of 90 degrees; _stage_metal_planes). A
    stage node marks every world node within half its pitch."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    first, step = info["first_mm"], info["step_mm"]
    out = np.zeros(info["n_nodes"], bool)
    i = _AXES.index(axis)
    for n, (spec, grid) in zip(names, grids):
        M = place["matrices"][n]
        m = VS.plane_in_deck(M, axis, 0.0)
        j = None if m is None else _stage_axis(spec, grid, m[0])
        lab, node0 = grid.display_labels()
        if j is None or j >= lab.ndim:
            continue
        s = m[2]
        h = float(grid.pitch_mm)
        for k in np.flatnonzero(_stage_metal_planes(grid, j)):
            w = s * (float(node0[j]) + k * h) + float(M[i][3])
            lo = int(np.ceil((w - 0.5 * h - first) / step - 1e-9))
            hi = int(np.floor((w + 0.5 * h - first) / step + 1e-9))
            lo, hi = max(lo, 0), min(hi, info["n_nodes"] - 1)
            if lo <= hi:
                out[lo:hi + 1] = True
    return out


# where the whole assembly's default plane goes when its first stage's
# source is not set: the world nodes' middle (as a deck's goes through its
# domain's middle node)
ASSEMBLY_MIDDLE = "through the middle of the whole assembly"


def _assembly_cut_places(first):
    """The places the whole assembly's plane stays where it was put, as an
    advisory names them (view_scene.slice_advisory): as set, through the
    first stage's source, or through the assembly's middle with that
    source not set."""
    from ion_gym.viz import view_scene as VS
    return {VS.CUT_AS_ASKED: VS.CUT_PLACES[VS.CUT_AS_ASKED],
            VS.CUT_THROUGH_SOURCE: f"through {first}'s ion source",
            ASSEMBLY_MIDDLE: (f"through the middle of the whole assembly, "
                              f"as {first}'s ion source is not set")}


def _assembly_default_cut(place, stages, axis, info):
    """(world position, why) of the whole assembly's 3-D cut when cut_mm
    names none: the default-cut rule (view_scene._default_cut) on the world
    nodes: through the first stage's source position, posed into the
    world (at the assembly's nearest node when it lies outside, and the
    why says so); a first stage whose source is not set has no source
    position: through the middle node. The plane is never moved to find
    metal: one that crosses none says so in the advisory (_assembly_cut)."""
    from ion_gym.viz import view_scene as VS
    first = stages[0]["name"]
    s0 = place["specs"][first].source
    if not s0.is_set:
        return (info["first_mm"] + (info["n_nodes"] - 1) // 2
                * info["step_mm"], ASSEMBLY_MIDDLE)
    src = VS.apply_matrix(place["matrices"][first],
                          [[float(s0.x0_mm), float(s0.y0_mm),
                            float(s0.z0_mm)]])[0]
    at = float(src[_AXES.index(axis)])
    if info["first_mm"] <= at <= info["last_mm"]:
        return at, VS.CUT_THROUGH_SOURCE
    return at, (f"the source position (world {axis} = {at:g} mm) is "
                f"outside the whole assembly, so the cut is at its nearest "
                f"node")


def _assembly_cut_menu(axes, place) -> dict:
    """The whole assembly's Cut menu as data, as cut_menu states a deck's:
    the planes (none, and each world axis offered), the sides kept, the
    openings (none, or the quarter cut away from every stage, about the
    assembly's axis: offered when the first stage's axis runs along a
    world axis), the defaults (plane_default: the first world axis across
    the assembly's axis, the default-cut rule placing it), the plane and
    the opening exclusive (one or the other), and the note."""
    from ion_gym.viz import view_scene as VS
    names = VS.axis_table("volume")["names3d"]
    planes = [dict(id="none", label="None", help="No cut: every stage whole")]
    planes += [dict(id=a, label=names[a],
                    help=f"A plane normal to world {names[a]} through the "
                         f"whole assembly: every stage it crosses is cut in "
                         f"its own frame") for a in _AXES if a in axes]
    across = [a for a in VS.world_transverse(place["axial"]) if a in axes]
    return dict(title="Cut", planes=planes,
                keeps=[dict(id=k, label=v["label"], help=v["help"])
                       for k, v in VS.CUT_KEEPS.items()],
                openings=([] if place["along"] is not None else
                          [dict(id=k, label=v["label"], help=v["help"])
                           for k, v in VS.ASSEMBLY_OPENINGS.items()]),
                opening_default=(None if place["along"] is not None else
                                 VS.ASSEMBLY_OPENING_DEFAULT),
                plane_default=across[0] if across else None,
                exclusive=True, keep_default=VS.DEFAULT_KEEP,
                note=VS.ASSEMBLY_CUT_NOTE)


def _rz_stage_cut(spec, grid, lab_text, b, at_deck, keep):
    """(cut, text) of an r-z stage the whole assembly's plane crosses: the
    plane in its own frame (deck axis b at at_deck) snapped to its nearest
    node (along its axis, or its radial nodes across it), the side kept,
    and the words: a plane through its axis caps it with its own z–r
    section, one normal to its axis with its rings at that node, any
    other plane along the axis with the revolve's own cut."""
    from ion_gym.viz import view_scene as VS
    lab, node0 = grid.display_labels()
    j = _stage_axis(spec, grid, b)
    h = float(grid.pitch_mm)
    k = int(min(max(round((at_deck - float(node0[j])) / h), 0),
                lab.shape[j] - 1))
    at = float(round(float(node0[j]) + k * h, 9))
    cut = dict(axis=b, node=k, at_mm=at, keep=keep)
    name = VS.axis_table("rz")["names3d"][b]
    said = VS.cut_text(name, keep, at, k)
    if b == "x":
        return cut, (f"{lab_text}: cut at its own {said}, revolved the whole "
                     f"turn, capped with its rings at that node")
    if at == 0.0:
        return cut, (f"{lab_text}: cut at the plane through its axis, "
                     f"revolved the whole turn, capped with its own z–r "
                     f"section")
    return cut, (f"{lab_text}: cut at its own {said}, off its axis, revolved "
                 f"the whole turn, capped with the revolve's own cut there")


def _assembly_cut(cmd, name, session, place, stages, grids, boxes, box3d,
                  axes, c):
    """(plan, statement) of the whole assembly's 3-D cut (c, the cut3d
    asked or the default plane: {axis, keep} with the world axis; its
    position cut_mm {axis: mm}, or the default-cut rule,
    _assembly_default_cut). The world position snaps to the nodes the axis
    steps through (_assembly_cut_axes); each stage's world box then places
    it: wholly kept (drawn whole), wholly cut away (not drawn), or crossed:
    an r-z stage revolved the whole turn and cut at its own nearest node
    (_rz_stage_cut), any other by its own 3-D cut at the plane mapped into
    its deck frame (view_scene.plane_in_deck), resolved and checked as
    view.scene does for that stage alone (resolve_cuts, scene_cut3d). A
    crossed stage the plane is oblique in, or whose own cut axes leave the
    mapped axis out, refuses the cut, naming the stage. plan: per stage
    {side, cut, quarter, text}. The statement says whether the plane
    crosses metal of any stage (crosses_metal, _world_metal_planes), and
    its advisory, led by the 3-D view, says where it looked and what it
    found when it crosses none, and why when the source position put it
    at the assembly's nearest node (view_scene.slice_advisory)."""
    from ion_gym.engine import assembly as A
    from ion_gym.engine.commands.assembly import pose_text
    from ion_gym.viz import view_scene as VS
    if not isinstance(c, dict):
        raise CommandRefused(name, f"cut3d must be {{axis, keep}}, got "
                                   f"{c!r}")
    extra = sorted(set(c) - {"axis", "keep"})
    if extra:
        raise CommandRefused(name, f"cut3d names {extra}: it takes axis and "
                                   f"keep; the position is cut_mm")
    axis, keep = c.get("axis"), c.get("keep", VS.DEFAULT_KEEP)
    if axis not in axes:
        raise CommandRefused(name, f"cut3d axis {axis!r}: the whole assembly "
                                   f"is cut on world {sorted(axes)}")
    if keep not in VS.CUT_KEEPS:
        raise CommandRefused(name, f"cut3d keep {keep!r}: one of "
                                   f"{list(VS.CUT_KEEPS)}")
    cut_mm = dict(cmd.cut_mm or {})
    extra = sorted(set(cut_mm) - {axis})
    if extra:
        raise CommandRefused(name, f"cut_mm names {extra}: on the whole "
                                   f"assembly it places the 3-D cut plane, "
                                   f"on its axis {axis!r}")
    label = VS.axis_table("volume")["names3d"][axis]
    pitch, origin = axes[axis]
    if origin is None:                  # no stage steps it: from the box
        origin = float(box3d[2 * _AXES.index(axis)]) + 0.5 * pitch
    try:
        info = VS.world_cut_axis(axis, label, box3d, pitch, origin)
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    lo, hi = info.pop("lo_mm"), info.pop("hi_mm")
    if axis in cut_mm:
        v = cut_mm[axis]
        # a bool is an int to Python; a cut is a position in mm
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise CommandRefused(name, f"the {axis} cut must be a number in "
                                       f"mm, got {v!r} ({type(v).__name__})")
        at, why = float(v), "as asked"
        if not lo <= at <= hi:
            raise CommandRefused(name, f"the {axis} cut at {at:g} mm is "
                                       f"outside the whole assembly ({lo:g} "
                                       f"to {hi:g} mm on world {axis})")
    else:
        at, why = _assembly_default_cut(place, stages, axis, info)
    node, at = VS.snap_world_cut(info, at)
    crosses = bool(_world_metal_planes(
        place, [st["name"] for st in stages], grids, axis, info)[node])
    plan = []
    for st, (spec, grid), box in zip(stages, grids, boxes):
        n, lab = st["name"], st["label"]
        side = VS.stage_cut_side(box, axis, at, keep)
        if side in ("whole", "removed"):
            plan.append(_uncut(side, lab))
            continue
        m = VS.plane_in_deck(place["matrices"][n], axis, at)
        if m is None:
            raise CommandRefused(
                name, f"stage {n!r} is posed at "
                      f"{pose_text(A.entry(session.assembly, n))}, "
                      f"so the world {axis} plane is oblique in its own "
                      f"frame, and a stage's 3-D cut is a plane normal to "
                      f"one of its own axes: move the cut off the stage, or "
                      f"Show the stage to cut it in its own frame")
        b, at_deck, s = m
        if grid.kind == "rz":
            cut, text = _rz_stage_cut(spec, grid, lab, b, at_deck,
                                      VS.deck_keep(keep, s))
            plan.append(dict(side="cut", cut=cut, quarter=None, text=text))
            continue
        own = VS.resolve_cuts(spec, grid)
        if b not in own:
            raise CommandRefused(name, f"stage {n!r}: the world {axis} plane "
                                       f"is normal to its own {b} axis, and "
                                       f"its 3-D view is cut on "
                                       f"{sorted(own)} only")
        try:
            cuts = VS.resolve_cuts(spec, grid, {b: at_deck})
            cut3, _op = scene_cut3d(grid, cuts, dict(
                axis=b, keep=VS.deck_keep(keep, s)), VS.DEFAULT_OPENING)
        except ValueError as e:
            raise CommandRefused(name, f"stage {n!r}: {e}") from e
        said = cut3d_statement(grid, cut3, VS.DEFAULT_OPENING)["text"]
        plan.append(dict(side="cut", cut=cut3, quarter=None,
                         text=f"{lab}: cut at its own {said}, capped with "
                              f"its own section there"))
    text = VS.world_cut_text(label, keep, at)
    places = _assembly_cut_places(stages[0]["name"])
    stmt = dict(info, node=node, at_mm=at, keep=keep, opening=None, why=why,
                text=text, crosses_metal=crosses,
                moved=None if why in places else why,
                advisory=VS.slice_advisory(f"3-D · {text}", why, crosses,
                                           places),
                stages=[dict(name=st["name"], label=st["label"],
                             side=p["side"], text=p["text"], cut=p["cut"],
                             quarter=None)
                        for st, p in zip(stages, plan)])
    return plan, stmt


def _uncut(side, lab):
    """A stage the whole assembly's cut leaves whole or takes away."""
    return dict(side=side, cut=None, quarter=None,
                text=(f"{lab}: wholly on the kept side, drawn whole"
                      if side == "whole" else
                      f"{lab}: wholly on the side cut away, not drawn"))


def _assembly_quarter(name, session, place, stages, grids, boxes):
    """(plan, statement) of the whole assembly's quarter opening: the two
    world planes through its axis (the first stage's own axis as its pose
    places it, view_scene.ASSEMBLY_QUARTER_ABOUT), the quarter on the +
    side of both cut away from every stage alike. Each stage's world box
    places it: wholly outside the quarter (whole), wholly inside (not
    drawn), or crossed: both planes mapped into its frame
    (view_scene.quarter_in_deck) and snapped to its own nearest nodes, an
    r-z stage revolved the whole turn first. A crossed stage a plane is
    oblique in, or a 3-D or planar stage whose sections do not cut the
    mapped axis, refuses the quarter, naming the stage. plan: per stage
    {side, cut, quarter, text}."""
    from ion_gym.engine import assembly as A
    from ion_gym.engine.commands.assembly import pose_text
    from ion_gym.viz import view_scene as VS
    if place["along"] is not None:
        raise CommandRefused(name, f"opening 'quarter': {place['along']}")
    p0 = place["line"][0]
    planes = [(w, float(round(float(p0[_AXES.index(w)]), 9)))
              for w in VS.world_transverse(place["axial"])]
    plan = []
    for st, (spec, grid), box in zip(stages, grids, boxes):
        n, lab = st["name"], st["label"]
        side = VS.quarter_side(box, planes)
        if side in ("whole", "removed"):
            plan.append(_uncut(side, lab))
            continue
        q = VS.quarter_in_deck(place["matrices"][n], planes)
        if q is None:
            raise CommandRefused(
                name, f"stage {n!r} is posed at "
                      f"{pose_text(A.entry(session.assembly, n))}, so a "
                      f"world plane of the quarter is oblique in its own "
                      f"frame: Show the stage to open it in its own frame")
        lab2, node0 = grid.display_labels()
        h = float(grid.pitch_mm)
        names3d = VS.axis_table(grid.kind)["names3d"]
        snapped, words = [], []
        for p in q:
            j = _stage_axis(spec, grid, p["axis"])
            if j is None:
                raise CommandRefused(
                    name, f"stage {n!r}: a world plane of the quarter is "
                          f"normal to its own {p['axis']} axis, and its 3-D "
                          f"view is cut on {sorted(VS.resolve_cuts(spec, grid))}"
                          f" only")
            k = int(min(max(round((p["at_mm"] - float(node0[j])) / h), 0),
                        lab2.shape[j] - 1))
            at = float(round(float(node0[j]) + k * h, 9))
            snapped.append(dict(p, at_mm=at, node=k))
            words.append(f"{names3d[p['axis']]} = {at:g} mm (node {k})")
        if grid.kind == "rz" and all(p["at_mm"] == 0.0 for p in snapped):
            text = (f"{lab}: the quarter cut away, revolved the whole turn, "
                    f"capped with its own z–r section on both planes")
        elif grid.kind == "rz":
            text = (f"{lab}: the quarter cut away at its own "
                    f"{' and '.join(words)}, revolved the whole turn, capped "
                    f"with the revolve's own cuts there")
        else:
            text = (f"{lab}: the quarter cut away at its own "
                    f"{' and '.join(words)}, the cut faces its cells' own")
        plan.append(dict(side="opening", cut=None, quarter=snapped, text=text))
    (b, ab), (c, ac) = planes
    detail = (f"{b} ≥ {ab:g} mm and {c} ≥ {ac:g} mm cut away (world), "
              f"about the assembly's axis")
    stmt = dict(axis=None, keep=None, node=None, at_mm=None,
                opening="quarter", why=VS.ASSEMBLY_QUARTER_ABOUT,
                planes=[dict(axis=w, at_mm=at) for w, at in planes],
                text=VS.ASSEMBLY_OPENINGS["quarter"]["label"], detail=detail,
                advisory=None,
                stages=[dict(name=st["name"], label=st["label"],
                             side=p["side"], text=p["text"], cut=None,
                             quarter=p["quarter"])
                        for st, p in zip(stages, plan)])
    return plan, stmt


def _assembly_cut_asked(cmd, name):
    """(plane, opening) the whole assembly is asked to be cut by: plane
    None for the default plane (no cut3d), 'none' for no plane ({axis:
    'none'}), else the cut3d asked; opening one of
    view_scene.ASSEMBLY_OPENINGS (empty: none). Refuses an end-on cut, an
    opening it does not offer, the quarter with a plane (one or the other)
    and cut_mm with no plane."""
    from ion_gym.viz import view_scene as VS
    if cmd.rz_end_on != "projection":
        raise CommandRefused(name, f"rz_end_on: "
                                   f"{VS.ASSEMBLY_NOT_DRAWN['cut']}")
    opening = (VS.ASSEMBLY_OPENING_DEFAULT if cmd.opening is None
               else cmd.opening)
    if opening not in VS.ASSEMBLY_OPENINGS:
        raise CommandRefused(name, f"opening {opening!r}: the whole "
                                   f"assembly's openings are "
                                   f"{list(VS.ASSEMBLY_OPENINGS)}; "
                                   f"{VS.ASSEMBLY_NOT_DRAWN['cut']}")
    c = cmd.cut3d
    plane = "none" if isinstance(c, dict) and c.get("axis") == "none" else c
    if opening != VS.ASSEMBLY_OPENING_DEFAULT and isinstance(plane, dict):
        raise CommandRefused(name, f"cut3d {c!r} and opening {opening!r}: the "
                                   f"whole assembly is cut by the plane or by "
                                   f"the opening, not both (cut3d {{axis: "
                                   f"'none'}} for no plane)")
    if cmd.cut_mm and (plane == "none"
                       or opening != VS.ASSEMBLY_OPENING_DEFAULT):
        raise CommandRefused(name, f"cut_mm on the whole assembly places its "
                                   f"3-D cut plane (cut3d), and none is "
                                   f"asked: {VS.ASSEMBLY_NOT_DRAWN['cut']}")
    return plane, opening


def _assembly_scene(cmd, session, neutral=None, picks=(),
                    electrode_scheme=None):
    """view.scene with subject 'assembly': the views (the 3-D view always;
    the axial section where view_scene.assembly_placement places every
    stage; else, where every stage's own axis lies on the assembly's axis,
    the two world sections through that axis, each stage's own section
    there (_world_sections_why); else the sections and the end-on view not
    drawn, with the reason), each stage's 3-D surface in its own deck frame
    (stage_meshes: the solver's or the preview's; stage_declared: its
    declared bodies, or None where it has none; aligned with
    assembly.stages, as view.scene's mesh3d) with the matrix that places it
    in the world (assembly.stages[k].matrix, 4 x 4, row-major) and its
    world box, each stage's section placed in the world where a section is
    drawn (stage_sections; stage_declared_sections, its declared fill),
    each stage's stamp, state and electrodes, the stages' stamps in words
    once for every view (stamp_label, view_scene.assembly_stamp_label) and
    under each Draw (draw: As designed the default; a stage with no
    declared body draws its solved metal, stamped MIXED), the seams at the
    declared exits (with their world outlines), the stations (in the
    sections' frame where they are drawn, and as world outlines:
    assembly.stations3d), the Colors over every stage (electrodes,
    numbered across the assembly; drives; electrode_colors: one DC scale,
    Each per stage, groups and the viewer's picks keyed by stage), and the
    words the views show. One cut routine (_assembly_cut_asked): the
    default plane through the assembly's axis, a world plane (cut3d, and
    cut_mm), none, or the quarter (opening): every stage cut alike in its
    own frame, an r-z stage revolved the whole turn first; cut_menu offers
    them, and the cut3d statement says where each stage lies against the
    cut."""
    from ion_gym.engine import assembly as A
    from ion_gym.engine.commands.assembly import field_state, pose_text
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import assembly_metal as AM
    from ion_gym.viz import path_color as PC
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.theme import authored_line, view_colors
    name = "view.scene"
    plane, opening = _assembly_cut_asked(cmd, name)
    if cmd.face_budget is not None and cmd.face_budget < 1:
        raise CommandRefused(name, f"face_budget must be at least 1, got "
                                   f"{cmd.face_budget}")
    a = session.assembly
    place = _assembly_place(session, name)
    kind, view_id = place["kind"], place["view"]
    radial = _radial(name, _world_kind(place), cmd.radial)
    from ion_gym.viz.declared import declared_sections
    stages, parts, ids, stations, seams, rows = [], [], [], [], [], None
    grids, boxes, stations3d, why3d = [], [], [], None
    stage_rows, stage_views, designed2d = [], [], []
    for i, n in enumerate(a.names):
        spec = place["specs"][n]
        M = place["matrices"][n]
        try:
            key = solved_field_key(spec)
            grid, note = _label_grid(A.StageView(session, n), spec, key,
                                     cmd.source)
            views = VS.view_list(spec, grid, VS.resolve_cuts(spec, grid),
                                 radial=radial if grid.kind == "rz" else None)
        except CommandRefused as e:
            said = str(e).removeprefix(f"{e.command}: ")
            raise CommandRefused(name, f"stage {n!r}: {said}") from e
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"stage {n!r} cannot be drawn: "
                                       f"{type(e).__name__}: {e}") from e
        try:
            dbox = VS.deck_box(spec, grid)
        except ValueError as e:
            dbox = None
            why3d = why3d or f"stage {n!r} has no 3-D view: {e}"
        st = A.entry(a, n)
        v = None
        if view_id is not None:
            v = next(x for x in views if x["id"] == view_id)
            rows = rows if rows is not None else views
            off = place["offsets"][n]
            own = VS.section_cells(spec, grid, v)
            sec = VS.place_section(own, v, off)
            parts.append(sec)
            stations += VS.place_stations(_marks(spec)["stations"], off, n)
            designed2d.append(_placed_declared(
                declared_sections, spec, grid, v, own, radial,
                (1.0, off[VS._DECK_AXIS[v["h_axis"]["deck_axis"]]]),
                (1.0, off[VS._DECK_AXIS[v["v_axis"]["deck_axis"]]])))
        else:
            off = [float(x) for x in (list((st.get("pose") or {}).get(
                "offset_mm") or []) + [0.0, 0.0, 0.0])[:3]]
        wbox = None if dbox is None else VS.world_box(dbox, M)
        if dbox is not None:
            stations3d += [dict(name=f"{n} › {m['name']}", kind=m["kind"],
                                on_hit=m["on_hit"], stage=n,
                                outline_mm=VS.station_outline(m, dbox, M))
                           for m in _marks(spec)["stations"]]
        state = field_state(session, n)
        electrodes, _drives = electrodes_and_drives(spec, grid)
        label = f"{i + 1} {n}"
        stages.append(dict(
            index=i + 1, name=n, label=label, pose_text=pose_text(st),
            offset_mm=off, stamp=grid.stamp, source=grid.source,
            pitch_mm=grid.pitch_mm, solve_pitch_mm=grid.solve_pitch_mm,
            banner=grid.banner, field_key=key, field=state,
            extent_mm=parts[-1]["extent_mm"] if v is not None else [],
            kind=grid.kind, matrix=VS.matrix_list(M), box_mm=wbox,
            note=f"electrodes: {note}",
            text=f"{label} · {grid.stamp} · {state['label']}",
            electrodes=[dict(label=e["label"], name=e["name"],
                             hover_text=e["hover_text"])
                        for e in electrodes]))
        grids.append((spec, grid))
        boxes.append(wbox)
        stage_rows.append(dict(name=n, label=label, spec=spec, grid=grid))
        stage_views.append(views)
        ids.append([key, grid.source, grid.pitch_mm, VS.matrix_list(M)])
        ex = st.get("exit")
        if ex and i + 1 < len(a.names):
            at = float(ex["value_mm"])
            seams.append(dict(
                index=i + 1, label=f"seam {i + 1} → {i + 2}", from_stage=n,
                to_stage=a.names[i + 1], axis=ex["axis"], at_mm=at,
                sign=int(ex.get("sign", 1)),
                text=(f"seam {i + 1} → {i + 2} · "
                      f"{ex['axis'] if v is None else _axis_name(v, ex['axis'])}"
                      f" = {at:g} mm")))
    box3d = None if why3d is not None else VS.union_box(boxes)
    # the Colors over every stage: one DC scale, Each per stage, the groups
    # and the viewer's picks keyed by stage
    electrodes, drives, colors_by = _assembly_colors(
        stage_rows, neutral, list(picks), cmd.scheme, electrode_scheme)
    for s, r in zip(stages, stage_rows):
        s["label_offset"] = r["label_offset"]
    # one cut routine: the world plane (the default through the axis, one
    # asked, or none) or the quarter, every stage cut alike in its own frame
    cut_why = why3d
    cut_axes = ({} if cut_why is not None
                else _assembly_cut_axes(place, a.names, grids))
    menu = None if cut_why is not None else _assembly_cut_menu(cut_axes,
                                                                place)
    none_stmt = dict(axis=None, keep=None, node=None, at_mm=None,
                     opening=None, text="none", advisory=None)
    if cut_why is not None:
        if plane not in (None, "none") or opening == "quarter":
            raise CommandRefused(name, f"cut3d: {cut_why}")
        plan, cut_stmt = None, none_stmt
    elif opening == "quarter":
        plan, cut_stmt = _assembly_quarter(name, session, place, stages,
                                           grids, boxes)
    elif plane == "none" or (plane is None and menu["plane_default"] is None):
        plan, cut_stmt = None, none_stmt
    elif plane is not None:
        plan, cut_stmt = _assembly_cut(cmd, name, session, place, stages,
                                       grids, boxes, box3d, cut_axes, plane)
    else:
        # the default plane: a stage it cannot cut (a plane oblique in a
        # turned stage) leaves the assembly uncut, and the advisory says why
        axis = menu["plane_default"]
        try:
            plan, cut_stmt = _assembly_cut(
                cmd, name, session, place, stages, grids, boxes, box3d,
                cut_axes, dict(axis=axis, keep=VS.DEFAULT_KEEP))
        except CommandRefused as e:
            said = str(e).removeprefix(f"{name}: ")
            plan, cut_stmt = None, dict(
                none_stmt, why=said,
                advisory=(f"3-D · none: the default plane, normal to world "
                      f"{axis} through the assembly's axis, is not drawn: "
                      f"{said}"))
    cut_stmt["default"] = plane is None and opening != "quarter"
    # with no axial section, the two world sections through the
    # assembly's axis where every stage's own axis lies on it
    world = None
    if view_id is None and place["world_why"] is None:
        world = _world_sections(place, a.names, grids, stage_views,
                                declared_sections)
        stations = world.pop("_stations")
    for s in seams:
        k = s["index"] - 1
        s["outline_mm"] = (None if box3d is None else VS.plane_outline(
            s["axis"], s["at_mm"], VS.union_box(boxes[k:k + 2])))
    stamps = list(dict.fromkeys(s["stamp"] for s in stages))
    stamp = stamps[0] if len(stamps) == 1 else "MIXED (each stage its own)"
    if view_id is not None:
        ext = [p["extent_mm"] for p in parts]
        box = [min(e[0] for e in ext), max(e[1] for e in ext),
               min(e[2] for e in ext), max(e[3] for e in ext)]
    else:
        rows = [dict(id=r.id, label=r.label, kind=r.kind,
                     h_axis=None if r.h is None else r.h.as_dict(),
                     v_axis=None if r.v is None else r.v.as_dict(),
                     cut=None, extent_mm=None, enabled=True, reason=None,
                     stamp=stamp, note="", primary=False)
                for r in VS.world_rows(place["axial"])]
    out_views = []
    for row in rows:
        v = dict(row)
        if v["id"] == view_id:
            v.update(extent_mm=box, stamp=stamp, cut=None, primary=True,
                     note=(f"each stage's own section, placed by its "
                           f"declared pose, never resampled · the seams "
                           f"dashed at the declared exits · "
                           f"{VS.RZ_RADIAL[radial].paths_note}, world "
                           f"frame"))
        elif v["kind"] == "3d":
            v.update(enabled=why3d is None, reason=why3d, extent_mm=box3d,
                     stamp=stamp, cut=None, primary=view_id is None,
                     note=("" if why3d is not None else VS.ASSEMBLY_3D_NOTE
                           + ("" if plan is None else
                              f" · cut {cut_stmt.get('detail') or cut_stmt['text']}")))
        elif world is not None and v["id"] in world:
            v.update(enabled=True, reason=None,
                     extent_mm=world[v["id"]]["extent_mm"], stamp=stamp,
                     cut=None, primary=False, note=world[v["id"]]["note"])
        elif world is not None:
            v.update(enabled=False, reason=VS.ASSEMBLY_NOT_DRAWN["views"],
                     extent_mm=None, cut=None, primary=False, note="")
        elif view_id is None:
            v.update(enabled=False,
                     reason=VS.sections_not_drawn(place["world_why"]),
                     extent_mm=None, cut=None, primary=False, note="")
        elif v["enabled"]:
            v.update(enabled=False, reason=VS.ASSEMBLY_NOT_DRAWN["views"],
                     extent_mm=None, cut=None, primary=False, note="")
        out_views.append(v)
    if cmd.views:
        known = [v["id"] for v in out_views]
        bad = [v for v in cmd.views if v not in known]
        if bad:
            raise CommandRefused(name, f"no view {bad} on this assembly; its "
                                       f"views are {known}")
        out_views = [v for v in out_views if v["id"] in cmd.views]
    gid = hashlib.sha256(json.dumps(
        [VS.SUBJECT_ASSEMBLY, view_id, ids, [v["id"] for v in out_views],
         cmd.face_budget, world is not None] + ([] if plan is None else [[
             cut_stmt["axis"], cut_stmt["keep"], cut_stmt["at_mm"],
             cut_stmt["opening"]]])
    ).encode()).hexdigest()[:16]
    omit = cmd.have == gid
    # each stage's sections where they are drawn: the solved (or preview)
    # cells, and the declared fill (As designed)
    if view_id is not None:
        secs, decl = {view_id: parts}, {view_id: designed2d}
    elif world is not None:
        secs = {k: w["parts"] for k, w in world.items()}
        decl = {k: w["declared"] for k, w in world.items()}
    else:
        secs, decl = {}, {}
    if omit:
        secs = {k: [{f: p[f] for f in ("kind", "extent_mm", "cell_mm")}
                    for p in ps] for k, ps in secs.items()}
        decl = {k: [None if p is None else
                    {f: x for f, x in p.items() if f not in _DECLARED_ARRAYS}
                    for p in ps] for k, ps in decl.items()}
    # each stage's 3-D surface in its own deck frame, cut by the one cut
    # routine (the matrix in assembly.stages places it): the solver's or
    # the preview's (stage_meshes), and its declared bodies
    # (stage_declared; a stage with none draws its solved metal under As
    # designed, stamped MIXED)
    drawn3d = any(v["kind"] == "3d" and v["enabled"] for v in out_views)
    meshes, declared3d, pooled, fallback, revolved = [], [], [], {}, []
    for k, ((spec, grid), s) in enumerate(zip(grids, stages)):
        side = None if plan is None else plan[k]
        if not drawn3d or (side is not None and side["side"] == "removed"):
            meshes.append(None)
            declared3d.append(None)
            s["designed"] = None
            continue
        cut = None if side is None else side["cut"]
        quarter = None if side is None else side["quarter"]
        if grid.kind == "rz" and (cut is not None or quarter is not None):
            revolved.append(s["label"])
        dmesh, dwhy = _stage_declared3d(spec, grid, cmd.face_budget, cut,
                                        quarter)
        if dmesh is None:
            fallback[s["label"]] = dwhy
        s["designed"] = dict(drawn=dmesh is not None, reason=dwhy,
                             note=None if dmesh is None else dmesh["note"])
        if omit:
            meshes.append(None)
            declared3d.append(None)
            continue
        try:
            mesh, pool = AM.stage_surface(spec, grid, cmd.face_budget, cut,
                                          quarter)
        except ValueError as e:
            raise CommandRefused(name, f"stage {s['name']!r}: {e}") from e
        meshes.append(mesh)
        declared3d.append(dmesh)
        if pool is not None:
            pooled.append(f"{s['label']}: {pool['note']}")
    unsolved = [s["name"] for s in stages if s["source"] != "solved"]
    banners = []
    if unsolved:
        one = len(unsolved) == 1
        banners.append(
            f"Not solved: {', '.join(unsolved)} "
            f"{'is' if one else 'are'} not solved as "
            f"{'it stands' if one else 'they stand'}: Draw › As solved "
            f"draws the route's pre-solve raster (PREVIEW). Solve all "
            f"stages (I/O › Assembly) to draw the solved metal.")
    banners += [f"{s['label']}: {s['banner']}" for s in stages if s["banner"]]
    where = "; ".join(f"{s['label']} at {s['pose_text']} ({s['stamp']}, "
                      f"{s['field']['label']})" for s in stages)
    joins = "; ".join(f"{s['label']} at {s['from_stage']}'s declared exit"
                      for s in seams)
    status = (f"Whole assembly in the world frame: {where}"
              + (f"; {joins}" if joins else "") + ". Each stage keeps its "
              "own stamp; nothing is placed by inference.")
    if plan is not None:
        status += (f" Cut {cut_stmt.get('detail') or cut_stmt['text']}: "
                   + "; ".join(p["text"] for p in plan) + ".")
    sources = {s["source"] for s in stages}
    wkind = _world_kind(place)
    if view_id is not None:
        domain = dict(lo=[box[0], box[2]], hi=[box[1], box[3]],
                      axes=["x", "y"])
    elif box3d is not None:
        domain = dict(lo=box3d[0::2], hi=box3d[1::2], axes=["x", "y", "z"])
    else:
        domain = None
    authored = dict(views={}, reason=VS.ASSEMBLY_DESIGN_OVERLAY_WHY,
                    **authored_line())
    return dict(
        geometry_id=gid, arrays_omitted=omit,
        field_key=_assembly_key(session, name, place),
        source=sources.pop() if len(sources) == 1 else "mixed",
        stamp=stamp, stamp_label=VS.assembly_stamp_label(stages),
        pitch_mm=min(s["pitch_mm"] for s in stages),
        solve_pitch_mm=min(s["solve_pitch_mm"] for s in stages),
        banner=" ".join(banners) or None, route="assembly",
        coords="rz" if kind == "rz" else "xyz",
        field_dims=2 if kind == "rz" else 3, deck_kind=wkind,
        default_layout="one_large", domain=domain,
        draw=_assembly_draw(stages, fallback, revolved, authored),
        electrode_colors=colors_by,
        axes3d=VS.axes3d(wkind), views=out_views, electrodes=electrodes,
        drives=drives, colors=view_colors(), sections={},
        stage_sections=secs, stage_declared_sections=decl,
        stage_meshes=meshes, stage_declared=declared3d, mesh3d=None,
        pooled=dict(note="; ".join(pooled)) if pooled else None,
        authored=authored,
        marks=dict(bounds=[], stations=stations, seams=seams), notes=[],
        # the 3-D view's plane, as a deck's slices say theirs
        advisories=VS.view_advisories(
            (v["id"], cut_stmt.get("advisory")) for v in out_views
            if v["kind"] == "3d"),
        cut_frames=[], field_layer=None,
        path_scales={k: PC.scale_stops(k) for k in PC.SCALE_KINDS},
        cut_menu=menu, cut3d=cut_stmt,
        path_radial=(None if VS.radial_menu(wkind) is None else
                     dict(VS.radial_menu(wkind), chosen=radial)),
        subject=VS.SUBJECT_ASSEMBLY,
        assembly=dict(
            name=a.doc.get("name") or "assembly", stages=stages, seams=seams,
            stations3d=stations3d, axial=place["axial"],
            sections_reason=(None if view_id is not None or world is not None
                             else VS.sections_not_drawn(place["world_why"])),
            status=status, unavailable=dict(
                {k: VS.ASSEMBLY_NOT_DRAWN[k]
                 for k in ("field", "density", "probe")},
                **({} if cut_why is None else {"cut": cut_why}))),
        units=dict(_UNITS))


def _stage_declared3d(spec, grid, budget, cut, quarter):
    """(mesh, reason) of one stage's declared bodies under the whole
    assembly's cut (declared.declared_surface: an r-z stage revolved the
    whole turn, then cut); (None, why) where it has none to draw."""
    from ion_gym.viz.declared import declared_surface
    try:
        return declared_surface(spec, grid, budget, cut=cut, opening="none",
                                quarter=quarter)
    except (ValueError, OSError) as e:
        return None, (f"the declared bodies cannot be drawn: "
                      f"{type(e).__name__}: {e}")


def _assembly_draw(stages, fallback, revolved, authored) -> dict:
    """The Metal menu's Draw on the whole assembly (draw_block's shape):
    As designed the default, each stage's declared shapes placed by its
    pose (stamped SCHEMATIC, or MIXED naming each stage with no declared
    body: view_scene.assembly_designed_label); As solved each stage's
    solved or preview metal (view_scene.assembly_solved_label, naming each
    r-z stage revolved from its solved section). Show's toggle under As
    designed draws the solved (or preview) grids' outline; under As solved
    the Design overlay is a stage's own (authored's reason)."""
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.theme import metal_words
    w = metal_words()
    over = w["overlay"]
    solved = all(s["stamp"] == VS.SOLVER for s in stages)
    return dict(
        label=w["draw"]["label"], choices=w["draw"]["choices"],
        default=w["draw"]["default"], enabled=True, reason=None,
        stamp_labels=dict(
            as_designed=VS.assembly_designed_label(stages, fallback),
            as_solved=VS.assembly_solved_label(stages, revolved)),
        overlay=dict(
            as_designed=dict(over["solved" if solved else "preview"],
                             reason=None),
            as_solved=dict(over["design"], reason=authored["reason"])),
        designed_reason=None)


def _placed_declared(declared_sections, spec, grid, v, sec, radial, h_map,
                     v_map):
    """A stage's declared fill of its 2-D view v (declared_sections, from
    its own section cells `sec` where an electrode declares no shape),
    placed in a world section (assembly_metal.place_section); None where
    the outline rules cannot read the deck."""
    from ion_gym.viz import assembly_metal as AM
    try:
        d = declared_sections(spec, grid, [v], {v["id"]: sec},
                              radial if grid.kind == "rz" else None)
    except (ValueError, OSError):
        return None
    own = d["views"].get(v["id"])
    return None if own is None else AM.place_section(own, h_map, v_map)


def _world_sections(place, names, grids, stage_views, declared_sections):
    """The whole assembly's two world sections through its axis (where
    _world_sections_why found every stage's own axis on it): {view id:
    {parts, declared, extent_mm, note}} for the two section rows of
    view_scene.world_rows, each stage's own section in the plane (an r-z
    stage its z–r section, the same in every plane through its axis; a 3-D
    stage its own section cut at the plane mapped into its frame, at its
    own node) placed by its pose (assembly_metal.place_section: the cells
    flipped where an axis runs against the world's, nothing resampled);
    and '_stations': each stage's stations whose axis runs along a world
    axis, at their world position, named by stage."""
    import numpy as np

    from ion_gym.viz import assembly_metal as AM
    from ion_gym.viz import view_scene as VS
    axial = place["axial"]
    ia = _AXES.index(axial)
    p0 = place["line"][0]
    out = {}
    for row in VS.world_rows(axial)[:2]:
        wv = row.v.deck_axis
        iv = _AXES.index(wv)
        wc = ({"x", "y", "z"} - {axial, wv}).pop()
        at_c = float(p0[_AXES.index(wc)])
        parts, decl = [], []
        for n, (spec, grid), views in zip(names, grids, stage_views):
            M = np.asarray(place["matrices"][n], float)
            if grid.kind == "rz":
                v = next(x for x in views if x["id"] == VS.RADIAL_VIEW)
            else:
                d, at_d, _s = VS.plane_in_deck(M, wc, at_c)
                own = VS.view_list(spec, grid,
                                   VS.resolve_cuts(spec, grid, {d: at_d}))
                v = next(x for x in own if x["kind"] == "section"
                         and x["cut"] is not None and x["cut"]["axis"] == d)
            hd = _AXES.index(v["h_axis"]["deck_axis"])
            h_map = (float(M[ia, hd]), float(M[ia, 3]))
            if grid.kind == "rz":
                # the z–r section is the same in every plane through the
                # axis: its signed radius runs along the world axis across
                v_map = (1.0, float(p0[iv]))
            else:
                vd = _AXES.index(v["v_axis"]["deck_axis"])
                v_map = (float(M[iv, vd]), float(M[iv, 3]))
            sec = VS.section_cells(spec, grid, v)
            parts.append(AM.place_section(sec, h_map, v_map))
            decl.append(_placed_declared(declared_sections, spec, grid, v,
                                         sec, None, h_map, v_map))
        ext = [p["extent_mm"] for p in parts]
        out[row.id] = dict(
            parts=parts, declared=decl,
            extent_mm=[min(e[0] for e in ext), max(e[1] for e in ext),
                       min(e[2] for e in ext), max(e[3] for e in ext)],
            note=(f"world, {wc} = {at_c:g} mm: each stage's own section in "
                  f"the plane through the assembly's axis, placed by its "
                  f"declared pose, never resampled · the seams dashed at "
                  f"the declared exits · paths projected"))
    stations = []
    for n, (spec, _grid) in zip(names, grids):
        M = np.asarray(place["matrices"][n], float)
        for m in _marks(spec)["stations"]:
            col = M[:3, _AXES.index(m["axis"])]
            i = int(np.argmax(np.abs(col)))
            if abs(abs(float(col[i])) - 1.0) > 1e-9:
                continue
            stations.append(dict(m, name=f"{n} › {m['name']}", axis=_AXES[i],
                                 pos_mm=float(col[i]) * float(m["pos_mm"])
                                 + float(M[i, 3]), window={}))
    out["_stations"] = stations
    return out


def _assembly_flight(session, name):
    """The last assembly flight's record, and None with the reason when
    there is none. A flight from before an edit (the beam, a drive or a
    stage's geometry: commands.assembly._stale) is kept and drawn, stated
    stale until the next flight."""
    rec = session.assembly.held.flight
    if rec is None:
        return None, ("no assembly flight yet: fly the whole assembly "
                      "(Fly › Flight › What flies) and its paths are drawn "
                      "here")
    return rec, None


def _flight_stale(session, name):
    """The Handoff's stale reason for the last assembly flight
    (commands.assembly.handoff_view), None while it is the assembly as it
    stands; refused in the engine's words when a stage's signature cannot
    be computed."""
    from ion_gym.engine.commands.assembly import handoff_view
    try:
        stale = handoff_view(session)
    except (ValueError, OSError) as e:
        raise CommandRefused(name, f"a stage's signature cannot be "
                                   f"computed: {type(e).__name__}: {e}") from e
    return stale["reason"] if stale is not None and stale["stale"] else None


def _stage_flown(session, subject):
    """The stage whose part of the last assembly flight a view command
    draws: `subject` when it names a stage
    of an assembly that has flown, else None (the stage's own runs, as any
    deck's)."""
    from ion_gym.viz import view_scene as VS
    a = session.assembly
    if (subject is None or subject == VS.SUBJECT_ASSEMBLY or a is None
            or a.held.flight is None):
        return None
    return subject


def _assembly_fates(rec):
    """{ion: fate code} of an assembly flight, in the kernels' fate codes
    (ion_envelope.FATE_NAME): 6 (station detect) for a detected ion, else
    the kernel's end in the stage it ended in."""
    from ion_gym.physics.ion_envelope import UNKNOWN_FATE
    out = {}
    for r in rec["_per_ion"]:
        out[r["i"]] = (6 if r["arrived"] else UNKNOWN_FATE
                       if r.get("end_kind") is None else int(r["end_kind"]))
    return out


def _flight_tracks(rec, index, stage, back):
    """(traces, tracks, codes) of an assembly flight record: each kept
    ion's trace, its (positions, stage index per record, times, speeds),
    and its fate code. The speeds (mm/us, the same in every frame) are None
    for a record made before the flight kept them. stage None: the whole
    flight in world coordinates, every
    region in flight order. stage a name: only the ions that entered it,
    only its region's records, mapped by `back` (the inverse of the matrix
    that placed the stage) into the stage's own deck frame, the fate the
    ion's own where it ended there, else the end its stage's kernel
    reported at the seam. One rule for view.paths and view.capture."""
    import numpy as np

    from ion_gym.viz import view_scene as VS
    fates = _assembly_fates(rec)
    traces, tracks, codes = [], [], []
    for tr in rec["_traces"]:
        regions = [rg for rg in tr["regions"]
                   if stage is None or rg["name"] == stage]
        if not regions:
            continue                    # the ion never entered the stage
        pts = [np.column_stack([np.asarray(rg[c], float) for c in "xyz"])
               for rg in regions]
        if stage is not None:
            pts = [VS.apply_matrix(back, p) for p in pts]
        at = [np.full(len(p), index[rg["name"]], np.int16)
              for p, rg in zip(pts, regions)]
        t = [np.asarray(rg["t_us"], float) for rg in regions]
        v = (np.concatenate([np.asarray(rg["speed"], float)
                             for rg in regions])
             if all("speed" in rg for rg in regions) else None)
        traces.append(tr)
        tracks.append((np.concatenate(pts), np.concatenate(at),
                       np.concatenate(t), v))
        codes.append(fates[tr["i"]] if regions[-1] is tr["regions"][-1]
                     else int(regions[-1]["kind"]))
    return traces, tracks, codes


# The record channels an assembly flight's paths are colored by beside the
# time: the speed every kept trace carries (staged_flight.fly_staged) and
# the kinetic energy from it and the ion's mass. Both are magnitudes, the
# same in every stage's frame; no velocity component is offered. Ids,
# labels and units are sim_spec.OPTIONAL_CHANNELS', as on a deck's run.
ASSEMBLY_PATH_CHANNELS = ("speed", "ke_ev")
# The channels named along a frame's axis: the assembly's stages fly in
# frames posed against the world, so none of them is one quantity along a
# whole path.
_AXIS_CHANNELS = ("x", "y", "z", "vx", "vy", "vz", "ke_x", "ke_y", "ke_z",
                  "e_x", "e_y", "e_z")


def _either(phrases):
    """'a, b or c' of a list of phrases."""
    return (phrases[0] if len(phrases) == 1
            else f"{', '.join(phrases[:-1])} or {phrases[-1]}")


def _assembly_channel(name, channel, offered, kept_speed):
    """The color_channels entry of `channel` on the assembly flight, or
    refused naming why: a flight recorded before the speed was kept; a
    component along a frame's axis; a channel the flight does not keep."""
    from ion_gym.io.sim_spec import OPTIONAL_CHANNELS
    row = next((c for c in offered if c["id"] == channel), None)
    if row is not None:
        return row
    choices = _either([c["phrase"] for c in offered])
    if channel in ASSEMBLY_PATH_CHANNELS and not kept_speed:
        kept = _either([OPTIONAL_CHANNELS[c][0]
                        for c in ASSEMBLY_PATH_CHANNELS])
        raise CommandRefused(name, f"this flight was recorded before "
                                   f"velocities were kept: fly the "
                                   f"assembly again to color its paths by "
                                   f"{kept}; color this one by {choices}")
    if channel in _AXIS_CHANNELS:
        raise CommandRefused(name, f"{channel!r} is a component along one "
                                   f"frame's axis, and the assembly's "
                                   f"stages fly in frames posed against the "
                                   f"world, so it is not one quantity along "
                                   f"a path: color by {choices}")
    raise CommandRefused(name, f"the assembly flight keeps the time and the "
                               f"speed of every record (the kinetic energy "
                               f"from the speed and the ion's mass), not "
                               f"{channel!r}: color by {choices}")


def _assembly_values(channel, sel, mass):
    """The channel's value at every record sent (sel: each kept path's
    (positions, stages, times, speeds) as decimated), in the positions'
    order: the time, the speed, or the kinetic energy from the speed and
    the path's ion mass (kinematics.ke_ev, the conversion every kernel's
    ke_ev channel uses)."""
    import numpy as np

    from ion_gym.physics.kinematics import ke_ev
    if channel == "t":
        vals = [s[2] for s in sel]
    elif channel == "speed":
        vals = [s[3] for s in sel]
    elif channel == "ke_ev":
        vals = [ke_ev(m, s[3] * s[3]) for s, m in zip(sel, mass)]
    else:
        raise ValueError(f"channel {channel!r}: the assembly flight's are "
                         f"t, {', '.join(ASSEMBLY_PATH_CHANNELS)}")
    return np.concatenate(vals) if vals else np.zeros(0)


def _assembly_paths(cmd, session, stage=None):
    """view.paths with subject 'assembly': the last assembly flight's
    paths in world coordinates, continuous across the seams (each stage's
    records in flight order), thinned by view_scene.path_decimation and
    said so, each record's stage (stage, indexing stages), colored by mass,
    fate, one color or a recorded channel (the speed, the kinetic energy
    and the time, color_channels as a deck run lists them; the values and
    the color scale as a run's; refused for a component and, on a flight
    recorded before the speed was kept, for the speed and the kinetic
    energy), for the axial section where it is drawn and the 3-D
    view; drawable false with the reason before a flight; stale (the
    Handoff's reason) once the beam, a drive or a stage changed since it,
    the paths kept.

    With `stage` (Show › a stage once the assembly has flown): that
    stage's part of the flight, in the stage's own deck frame and for every
    view that stage draws. The flight records world coordinates only, so
    each record of the stage's region is mapped back by the inverse of the
    matrix that placed it (staged_flight.stage_deck_to_world: a rigid
    move, nothing resampled); the ions that never entered the stage are
    left out; each part's fate is the ion's own where it ended in the stage,
    else the end its stage's kernel reported at the seam; part names it."""
    from types import SimpleNamespace

    import numpy as np

    from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL, FATE_NAME
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import path_color as PC
    from ion_gym.viz import view_scene as VS
    name = "view.paths"
    what = ("the whole assembly draws the last assembly flight"
            if stage is None else
            f"Show › {stage} draws its part of the last assembly flight")
    for arg, given in (("live", cmd.live), ("name", cmd.name is not None),
                       ("since", bool(cmd.since)), ("ends", cmd.ends)):
        if given:
            raise CommandRefused(name, f"{arg} applies to a stored run; "
                                       f"{what}")
    a = session.assembly
    place = _assembly_place(session, name)
    if stage is None:
        kind = _world_kind(place)
        radial = _radial(name, kind, cmd.radial)
        field_key = _assembly_key(session, name, place)
        rows = [r for r in VS.view_rows(kind, radial)
                if r.id == place["view"]]
        if place["view"] is None and place["world_why"] is None:
            # the two world sections through the assembly's axis
            rows = list(VS.world_rows(place["axial"])[:2])
    else:
        kind = place["kinds"][stage]
        radial = _radial(name, kind, cmd.radial)
        try:
            field_key = solved_field_key(place["specs"][stage])
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"the stage's field key cannot be "
                                       f"computed: {type(e).__name__}: "
                                       f"{e}") from e
        rows = [r for r in VS.view_rows(kind, radial)
                if r.h is not None and r.never is None]
        back = VS.invert_rigid(place["matrices"][stage])
    rec, why = _assembly_flight(session, name)
    out = dict(run=None if a.held.flight is None else a.held.flight["name"],
               geometry_key=None,
               subject=VS.SUBJECT_ASSEMBLY if stage is None else stage,
               field_key=field_key, drawable=rec is not None, reason=why,
               n_paths=0, units=dict(_PATH_UNITS, times="us"))
    if rec is None:
        return out
    index = {n: k for k, n in enumerate(a.names)}
    traces, tracks, part_codes = _flight_tracks(
        rec, index, stage, None if stage is None else back)
    # the channels offered: the speed and the kinetic energy once the
    # flight keeps the speed of every record, and the time, as
    # path_color.color_channels lists a deck run's
    kept_speed = all("speed" in rg for tr in rec["_traces"]
                     for rg in tr["regions"])
    offered = PC.color_channels(
        ["t"] + (list(ASSEMBLY_PATH_CHANNELS) if kept_speed else []))
    chan = (_assembly_channel(name, cmd.channel, offered, kept_speed)
            if cmd.color_by == "channel" else None)
    try:
        dec = VS.path_decimation([len(p) for p, _s, _t, _v in tracks],
                                 cmd.max_points, cmd.max_paths)
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    kept = [traces[p] for p in dec["paths"]]
    codes = [part_codes[p] for p in dec["paths"]]
    try:
        if cmd.color_by in ("mass", "fate"):
            series, info = _series(
                [SimpleNamespace(summary=dict(kind=c, mz=tr["mz"]))
                 for c, tr in zip(codes, kept)],
                cmd.color_by, cmd.scheme, rec["_charge"],
                cmd.label_mode or DEFAULT_ION_LABEL)
        else:
            series, info = np.zeros(len(kept), np.int16), []
        one = None
        if cmd.color_by == "one":
            one_info, one = PC.one_color(cmd.scheme, cmd.color, cmd.slot)
            info = [one_info]
    except ValueError as e:
        raise CommandRefused(name, str(e)) from e
    # each kept path's (positions, stages, times, speeds) at the records
    # sent; no speeds on a flight recorded before they were kept
    sel = [tuple(None if arr is None else arr[idx] for arr in tracks[p])
           for p, idx in zip(dec["paths"], dec["records"])]
    positions = (np.concatenate([s[0] for s in sel]) if sel
                 else np.zeros((0, 3))).astype(np.float32)
    mass = np.array([tr["mz"] for tr in kept], np.float64)
    color_scale, values = None, None
    if chan is not None:
        values, color_scale = _channel_color(
            name, _assembly_values(chan["id"], sel, mass), chan)
    derived = {}
    if any(row.v.channel == "r" for row in rows):
        derived["r"] = np.hypot(positions[:, 1].astype(float),
                                positions[:, 2].astype(float)
                                ).astype(np.float32)
    phrase = {"mass": "by mass", "fate": "by fate", "one": "one color",
              "channel": (None if color_scale is None
                          else f"by {color_scale['phrase']}")
              }[cmd.color_by]
    used = sorted(set(codes))
    views = {row.id: dict(h=row.h.channel, v=row.v.channel) for row in rows}
    views["3d"] = dict(x="x", y="y", z="z")
    if stage is not None:
        k = index[stage]
        out["part"] = dict(
            stage=stage, label=f"{k + 1} {stage}",
            text=(f"the assembly flight “{rec['name']}”, {stage} part "
                  f"({len(traces)} of {len(rec['_traces'])} ions entered "
                  f"it), in the stage's own frame"))
    out.update(
        geometry_key=out["field_key"], n_paths=len(traces),
        positions=positions, derived=derived,
        offsets=np.r_[0, np.cumsum([len(s[0]) for s in sel])].astype(
            np.int32),
        channels=dict(x=0, y=1, z=2), views=views,
        ion=np.array([tr["i"] for tr in kept], np.int32),
        mass=mass, fate=np.array(codes, np.int16),
        fate_names={str(k): FATE_NAME.get(k, f"fate {k}") for k in used},
        end_marks={str(k): ("cross" if k in _CROSS_FATES else "dot")
                   for k in used},
        series=series, series_info=info, color_by=cmd.color_by,
        scheme=cmd.scheme, deck_kind=kind, radial=radial,
        decimation={k: v for k, v in dec.items()
                    if k not in ("paths", "records")},
        color_channels=offered, color_phrase=phrase,
        legend_title=(f"Paths, {phrase}" if cmd.color_by == "one"
                      else f"Paths {phrase}"),
        times=(np.concatenate([s[2] for s in sel]) if sel
               else np.zeros(0)).astype(np.float32),
        stage=(np.concatenate([s[1] for s in sel]) if sel
               else np.zeros(0, np.int16)).astype(np.int16),
        stages=[dict(index=k + 1, name=n, label=f"{k + 1} {n}")
                for k, n in enumerate(a.names)],
        stale=_flight_stale(session, name))
    if one is not None:
        out["one_color"] = one
    if color_scale is not None:
        out.update(values=values, color_scale=color_scale)
        out["units"]["values"] = color_scale["unit"]
    return out


def _assembly_capture(cmd, session, dpi, text):
    """view.capture with subject 'assembly': the whole assembly drawn by
    the core's static renderer: each stage's solved metal (its own scene,
    scene_from_simspec) placed by its pose (scene_translate), joined in one
    world frame (scene_join) with the seams dashed and the last assembly
    flight's paths; written as a PNG at the text sizes `text`
    (_capture_text)."""
    from ion_gym.engine import assembly as A
    from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
    from ion_gym.physics.sim_build import solved_field_key
    from ion_gym.viz import view_scene as VS
    from ion_gym.viz.viz_core import (Rays, VizError, render_mpl,
                                      scene_from_simspec, scene_join,
                                      scene_translate)
    name = "view.capture"
    if cmd.cut_mm:
        raise CommandRefused(name, f"cut_mm: "
                                   f"{VS.ASSEMBLY_NOT_DRAWN['cut']}")
    if cmd.field_layer is not None:
        raise CommandRefused(name, VS.ASSEMBLY_NOT_DRAWN["field"])
    if cmd.name is not None:
        raise CommandRefused(name, "name applies to a stored run; the whole "
                                   "assembly draws the last assembly flight")
    a = session.assembly
    place = _assembly_place(session, name)
    kind, view_id = place["kind"], place["view"]
    if view_id is None:
        raise CommandRefused(name, f"the static renderer draws the whole "
                                   f"assembly's axial section, and it has "
                                   f"none: {place['why']}; the viewport "
                                   f"draws its 3-D view, and its world "
                                   f"sections where every stage's own axis "
                                   f"lies on the assembly's")
    radial = _radial(name, kind, cmd.radial)
    rows = {r.id: r for r in VS.view_rows(kind, radial)}
    if cmd.views and list(cmd.views) != [view_id]:
        bad = [v for v in cmd.views if v != view_id]
        raise CommandRefused(name, f"views {bad}: the capture draws the "
                                   f"whole assembly's axial section "
                                   f"({view_id}) only")
    panel = next(p for p, w in VS.static_panels(kind, radial).items()
                 if w["id"] == view_id)
    unsolved = []
    for n in a.names:
        b = A.stage_build(session, n)
        try:
            key = solved_field_key(A.stage_spec(session, n))
        except (ValueError, OSError) as e:
            raise CommandRefused(name, f"stage {n!r} cannot be drawn: "
                                       f"{type(e).__name__}: {e}") from e
        if b is None or b.field_key != key:
            unsolved.append(n)
    if unsolved:
        raise CommandRefused(name, f"the capture draws each stage's solver "
                                   f"labels, and {', '.join(unsolved)} "
                                   f"{'is' if len(unsolved) == 1 else 'are'} "
                                   f"not solved as it stands: Solve all "
                                   f"stages (I/O › Assembly) first")
    rays, run, paths_note = None, None, ("paths not drawn: the views draw "
                                         "none (paths off)")
    if cmd.paths:
        rec, why = _assembly_flight(session, name)
        if rec is None:
            paths_note = f"paths not drawn: {why}"
        else:
            import numpy as np
            fates = _assembly_fates(rec)
            run = rec["name"]
            rays = Rays(paths=[np.concatenate([np.column_stack(
                [np.asarray(rg[c], float) for c in "xyz"])
                for rg in tr["regions"]]) for tr in rec["_traces"]],
                fates=[str(fates[tr["i"]]) for tr in rec["_traces"]],
                masses=[float(tr["mz"]) for tr in rec["_traces"]],
                label="assembly flight")
            stale = _flight_stale(session, name)
            paths_note = (f"{len(rays.paths)} path(s) of the assembly flight "
                          f"{run!r}, in world coordinates, as recorded"
                          + ("" if stale is None else f" (stale: {stale})"))
    seams = []
    for i, n in enumerate(a.names[:-1]):
        ex = A.entry(a, n).get("exit")
        if ex:
            seams.append((ex["axis"], float(ex["value_mm"]),
                          f"seam {i + 1} → {i + 2}"))
    asm_name = a.doc.get("name") or "assembly"
    try:
        scenes, notes = [], []
        for i, n in enumerate(a.names):
            spec = A.stage_spec(session, n)
            sc = scene_from_simspec(spec, A.stage_build(session, n).model,
                                    field=None, radial=radial,
                                    title=f"{i + 1} {n}")
            # the stage's own bounds stay its own: the whole assembly draws
            # its metal, its stations, the seams and the flight's paths
            sc.bound_marks = []
            scenes.append(scene_translate(sc, place["offsets"][n]))
            notes.append(f"{i + 1} {n}: placed at offset_mm "
                         f"{place['offsets'][n]} (its declared pose); "
                         f"{sc.notes[0]}")
        notes.append("each stage's metal drawn from its own solver mask; "
                     "the stages' own bounds are not drawn")
        joined = scene_join(f"{run or asm_name} — whole assembly", scenes,
                            rays=rays, seams=seams, notes=notes)
        mass_scheme = path_scheme(cmd.path_palette, cmd.scheme)
        out = _capture_path(session, cmd.path)
        replaced = out.exists()
        layout_notes = []
        render_mpl(joined, views=[panel], field=False, path=str(out),
                   dpi=dpi, mass_scheme=mass_scheme, text=text[0],
                   charge=rec["_charge"] if rays else None,
                   label_mode=cmd.label_mode or DEFAULT_ION_LABEL,
                   mode=cmd.theme, layout_notes=layout_notes)
    except (ValueError, VizError, OSError) as e:
        raise CommandRefused(name, f"the capture cannot be drawn: "
                                   f"{type(e).__name__}: {e}") from e
    left_out = [dict(id=r.id, label=r.label,
                     reason=(r.never or (_panel_of(dict(kind=r.kind), kind)[1]
                                         if r.kind == "3d" else
                                         VS.ASSEMBLY_NOT_DRAWN["views"])))
                for r in rows.values() if r.id != view_id]
    done = [f"views: {rows[view_id].label} of the whole assembly, each "
            f"stage's solved metal placed by its declared pose, the seams "
            f"dashed", paths_note,
            f"field: not drawn: {VS.ASSEMBLY_NOT_DRAWN['field']}"]
    if rays:
        done.append(f"paths by mass in the path palette "
                    f"{cmd.path_palette!r} ({mass_scheme})")
    done.append(text[2])
    done.append(_capture_theme(cmd.theme))
    done.extend(layout_notes)
    not_drawn = [f"{x['label']}: {x['reason']}" for x in left_out]
    not_drawn.append(f"the metal's Draw, Colors and Fill: "
                     f"{VS.ASSEMBLY_CAPTURE_METAL}")
    not_drawn.append(CAPTURE_NEVER)
    note = ((f"Replaced the existing file {str(out)!r}. " if replaced else "")
            + CAPTURE_NOTE[0].upper() + CAPTURE_NOTE[1:] + ". Drawn: "
            + "; ".join(x.rstrip(".") for x in done) + ". Not drawn: "
            + "; ".join(not_drawn) + ".")
    return dict(path=str(out), renderer="matplotlib", views=[view_id],
                panels={view_id: panel}, left_out=left_out,
                stamp=joined.stamp(), source="solved",
                field_key=_assembly_key(session, name, place), run=run,
                paths=paths_note, field=done[2], dpi=dpi, replaced=replaced,
                path_palette=dict(id=cmd.path_palette, scheme=mass_scheme),
                text=dict(scale=cmd.text_scale, sizes_pt=text[1]),
                theme=cmd.theme,
                drawn=done, not_drawn=not_drawn, note=note,
                subject=VS.SUBJECT_ASSEMBLY)


def _assembly_ion(cmd, session, stage=None):
    """view.ion with subject 'assembly' (or a stage of an assembly that has
    flown, whose paths are its part of the flight): one ion of the last
    assembly flight for its card: where it was born and ended (world frame:
    in the axial section's axes where the whole assembly draws one, else x,
    y and z; and the stage), its fate, the stages it entered and the
    records kept."""
    import math

    import numpy as np

    from ion_gym.engine.commands.assembly import handoff_view
    from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL, fate_name,
                                              ion_label)
    from ion_gym.viz import view_scene as VS
    if cmd.name is not None:
        raise CommandRefused(ION, "name applies to a stored run; the "
                                  "assembly flight's ion is read from the "
                                  "last assembly flight")
    a = session.assembly
    place = _assembly_place(session, ION)
    radial = _radial(ION, _world_kind(place) if stage is None
                     else place["kinds"][stage], cmd.radial)
    sectioned = place["view"] is not None
    rec, why = _assembly_flight(session, ION)
    if rec is None:
        raise CommandRefused(ION, why)
    tr = next((t for t in rec["_traces"] if t["i"] == int(cmd.ion)), None)
    if tr is None:
        ions = [t["i"] for t in rec["_traces"]]
        raise CommandRefused(ION, f"the assembly flight {rec['name']!r} has "
                                  f"no ion {cmd.ion}; its ions are "
                                  f"{min(ions)} to {max(ions)}" if ions else
                                  f"the assembly flight {rec['name']!r} kept "
                                  f"no paths")
    per = next(r for r in rec["_per_ion"] if r["i"] == tr["i"])
    labels = {n: f"{k + 1} {n}" for k, n in enumerate(a.names)}
    across = VS.RZ_RADIAL[radial].axis

    def state(rg, k):
        x, y, z = (float(np.asarray(rg[c])[k]) for c in "xyz")
        t = float(np.asarray(rg["t_us"])[k])
        off = math.hypot(y, z) if across.channel == "r" else y
        at = (f"z {x:.4g}, {across.name} {off:.4g}" if sectioned else
              f"x {x:.4g}, y {y:.4g}, z {z:.4g}")
        return dict(t=t, x=x, y=y, z=z, stage=rg["name"],
                    text=(f"t {t:.4g} us at {at} mm (world), in "
                          f"{labels[rg['name']]}"))

    regions = tr["regions"]
    born, ended = state(regions[0], 0), state(regions[-1], -1)
    code = _assembly_fates(rec)[tr["i"]]
    species = ion_label(tr["mz"], rec["_charge"],
                        cmd.label_mode or DEFAULT_ION_LABEL)
    what = (f"detected in {labels.get(per.get('station'), per.get('station'))}"
            if per["arrived"] else per["why"])
    n_rec = sum(len(rg["t_us"]) for rg in regions)
    rows = [dict(label="Born", text=born["text"]),
            dict(label="Ended", text=ended["text"]),
            dict(label="Fate", text=f"{what} (fate {code}, "
                                    f"{fate_name(code)})"),
            dict(label="Stages",
                 text=" → ".join(labels[rg["name"]] for rg in regions)),
            dict(label="Records", text=f"{n_rec:,} recorded"),
            dict(label="Run", text=rec["name"])]
    stale = handoff_view(session)
    return dict(run=rec["name"], ion=int(cmd.ion), title=f"Ion {cmd.ion}",
                species=species, born=born, ended=ended,
                fate=dict(code=code, name=fate_name(code), why=what),
                stage=ended["stage"], struck=None, records=int(n_rec),
                rows=rows, note=stale["reason"] if stale["stale"] else None,
                units=dict(t="us"),
                status=f"view.ion: ion {cmd.ion} of the assembly flight "
                       f"{rec['name']!r}, {species}, ended in "
                       f"{labels[ended['stage']]}: {what}")
