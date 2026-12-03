"""The viewport's scene as plain data: which views a deck has, what each
axis is called, and the electrode labels each view draws.

Every front end that draws a deck's electrodes asks here, so they agree
on four things:

  * the view table (AXIS_TABLE): for each kind of deck, the views it
    offers, each axis's name on screen, its unit, the deck axis behind it
    (for metal, bounds and stations) and the recorded channel behind it
    (for ion paths). An r-z deck stores the axial coordinate in the deck's
    x slot and flies in 3-D with r = sqrt(y^2 + z^2); its section reads
    z (axial, horizontal) against r, and its end-on view reads x and y.
    The section's paths are placed by the radial choice (RZ_RADIAL,
    view_rows): at their signed x across the section plane (the default),
    or at r.
    Planar and 3-D decks keep x, y and z, with z horizontal in every
    axial view.
  * the label frame (LabelGrid): the electrode label array (int16, 0 for
    vacuum, i for electrode i in deck order) with the world position of
    node 0 and the pitch, so node i sits at node0 + i * pitch. A metal
    node owns the half cell around it (node-centered, the registration
    of viz_core.mask_rects_mm), so a cell's edges are at node +/- pitch/2.
  * display equals solver input: after a solve the labels are the build's
    own array (model.ele), the one the kernel flew through; before one,
    the route's own pre-solve raster on the same lattice, stamped
    PREVIEW, at the preview pitch (io.stl_upload.preview_pitch), with both
    pitches stated when it is coarser than the solve's.
  * sections: each 2-D view's labels as an image of cells (rows are the
    vertical axis, columns the horizontal one) and the exact staircase
    of its electrode boundaries (exposed cell edges), never a contour.

All lengths are mm. Arrays are numpy; a front end sends them as they are.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ion_gym.physics.symmetry import mirror_unfold
from ion_gym.viz.viz_core import SCHEMATIC, SOLVER

VIEW_UNIT = "mm"
STAMP_PREVIEW = "PREVIEW"
SOURCES = ("auto", "solved", "preview")

# deck axis name -> array axis
_DECK_AXIS = {"x": 0, "y": 1, "z": 2}


@dataclass(frozen=True)
class AxisRow:
    """One screen axis of a view: its name on screen, the deck axis whose
    coordinate it shows for metal, bounds and stations, the recorded
    trajectory channel it shows for ion paths ('r' is the derived radius
    sqrt(y^2 + z^2)), and whether it is the axial coordinate."""
    name: str
    deck_axis: str
    channel: str
    axial: bool = False

    def as_dict(self) -> dict:
        return dict(name=self.name, unit=VIEW_UNIT,
                    deck_axis=self.deck_axis, channel=self.channel,
                    axial=self.axial)


@dataclass(frozen=True)
class ViewRow:
    """One view of the table: id, label, kind ('section', 'end-on' or
    '3d'), the horizontal and vertical axes (None for '3d'), and, for a
    view the deck kind never draws, the reason."""
    id: str
    label: str
    kind: str
    h: AxisRow | None
    v: AxisRow | None
    never: str | None = None


_Z_AXIAL = AxisRow("z", "z", "z", axial=True)
_X, _Y = AxisRow("x", "x", "x"), AxisRow("y", "y", "y")
_NAMES_XYZ = {"x": "x", "y": "y", "z": "z"}

# THE axis-name table, one row per view, per deck kind: 'rz' (coords rz),
# 'planar' (coords xyz, a 2-D field) and 'volume' (coords xyz, a 3-D
# field). A view's axis names, units and channels are read here and
# nowhere else.
AXIS_TABLE = {
    "rz": dict(
        # deck axis -> its name on screen in the 3-D view
        names3d={"x": "z", "y": "x", "z": "y"},
        views=(
            ViewRow("zr", "z–r section", "section",
                    AxisRow("z", "x", "x", axial=True),
                    AxisRow("r", "y", "r")),
            ViewRow("zy", "z–y", "section",
                    AxisRow("z", "x", "x", axial=True),
                    AxisRow("y", "z", "z"),
                    never="identical to the z–r section: the deck is "
                          "axisymmetric"),
            ViewRow("xy", "x–y end-on", "end-on",
                    AxisRow("x", "y", "y"), AxisRow("y", "z", "z")),
            ViewRow("3d", "3-D", "3d", None, None),
        )),
    "planar": dict(
        names3d=_NAMES_XYZ,
        views=(
            ViewRow("xy", "x–y section", "section", _X, _Y),
            ViewRow("zx", "z–x", "section", _Z_AXIAL, _X),
            ViewRow("zy", "z–y", "section", _Z_AXIAL, _Y),
            ViewRow("3d", "3-D", "3d", None, None),
        )),
    "volume": dict(
        names3d=_NAMES_XYZ,
        views=(
            ViewRow("zx", "z–x", "section", _Z_AXIAL, _X),
            ViewRow("zy", "z–y", "section", _Z_AXIAL, _Y),
            ViewRow("xy", "x–y end-on", "end-on", _X, _Y),
            ViewRow("3d", "3-D", "3d", None, None),
        )),
}

# each deck kind's primary view (the large one in the 'one_large' layout)
PRIMARY_VIEW = {"rz": "zr", "planar": "xy", "volume": "zx"}


@dataclass(frozen=True)
class RadialChoice:
    """One way an r-z deck's z–r section places the ion paths on its
    vertical axis (the Paths menu's Radial row): its id, its label and
    help, the vertical axis it gives the section (name, deck axis, the
    recorded channel the paths are drawn at), the section's note on where
    the paths are, and the section's title under the choice (its axes'
    names: 'z–x section' under Signed, 'z–r section' under r)."""
    id: str
    label: str
    help: str
    axis: AxisRow
    paths_note: str
    section_label: str

    def as_dict(self) -> dict:
        return dict(id=self.id, label=self.label, help=self.help,
                    v_axis=self.axis.as_dict(), paths_note=self.paths_note,
                    section_label=self.section_label)


# THE r-z path placement table. The section's metal is the solved half
# plane mirrored about the axis along the deck's y; 'signed' draws each
# record at its own deck y, the section plane's transverse coordinate,
# which the end-on and 3-D views name x (an orbit about the axis swings
# between + and -, as the mirrored metal does); 'r' draws it at its
# distance from the axis, r = sqrt(y^2 + z^2) >= 0. Only the z–r section
# changes: the end-on and 3-D views draw the recorded x, y and z as ever.
RADIAL_VIEW = "zr"
RADIAL_LABEL = "Radial"
RADIAL_HELP = ("Where the axial section draws each path point across the "
               "axis, and so its title: z–x under Signed x, z–r under "
               "Distance r. Only that section changes; the end-on and 3-D "
               "views draw the recorded position.")
RZ_RADIAL = {
    "signed": RadialChoice(
        "signed", "Signed x",
        "Each point at its signed position across the section plane: x, "
        "the end-on view's horizontal axis (the deck's y). An orbit about "
        "the axis swings between + and −, as the mirrored metal does; a "
        "point off the plane is projected onto it.",
        AxisRow("x", "y", "y"),
        "paths at their signed x, across the section plane",
        "z–x section"),
    "r": RadialChoice(
        "r", "Distance r",
        "Each point at its distance from the axis, r = √(y² + z²), never "
        "negative: for clearance questions, such as how near the ions come "
        "to an ion funnel's rings. An orbit about the axis draws as one "
        "line, and a crossing of the axis looks like a bounce.",
        AxisRow("r", "y", "r"),
        "paths at r = sqrt(y² + z²), the distance from the axis",
        "z–r section"),
}
DEFAULT_RADIAL = "signed"


def rz_signed_radius(y, z, pitch_mm):
    """(rho, cut_at) of an r-z path's records on the mirrored sheet: each
    record once, at rho = sign(y) * sqrt(y^2 + z^2), y the section plane's
    signed coordinate (RZ_RADIAL 'signed' draws the recorded y); y = 0
    counts as the + side. cut_at[i] is True where the path changes sides
    between records i - 1 and i and the straight step between them, in
    the y-z plane, passes more than one node pitch from the axis: an ion
    going round the axis, not through it, so a drape breaks there instead
    of drawing a chord across the sheet. A crossing through the axis (the
    step passing within a pitch of it) is drawn as one. The engine's PE
    landscape drape and pe_view.pe_figure_3d both place r-z paths by this
    rule."""
    y = np.asarray(y, float)
    z = np.asarray(z, float)
    side = np.where(y < 0.0, -1.0, 1.0)
    rho = side * np.hypot(y, z)
    cut_at = np.zeros(len(rho), bool)
    if len(rho) > 1:
        # the y-z step's nearest approach to the axis
        y0, z0, dy, dz = y[:-1], z[:-1], np.diff(y), np.diff(z)
        dd = dy * dy + dz * dz
        t = np.clip(-(y0 * dy + z0 * dz) / np.where(dd > 0.0, dd, 1.0),
                    0.0, 1.0)
        nearest = np.hypot(y0 + t * dy, z0 + t * dz)
        cut_at[1:] = (side[1:] != side[:-1]) & (nearest > pitch_mm)
    return rho, cut_at


def check_radial(kind: str, radial: str | None) -> str:
    """The radial choice in force for a deck kind: the default when None;
    refuses an unknown choice, and any choice but the default on a deck
    that is not r-z (only an r-z section has a radial axis)."""
    if radial is None:
        return DEFAULT_RADIAL
    if radial not in RZ_RADIAL:
        raise ValueError(f"radial {radial!r}: one of {list(RZ_RADIAL)}")
    if kind != "rz" and radial != DEFAULT_RADIAL:
        raise ValueError(f"radial {radial!r} applies to r-z decks; this "
                         f"deck is {kind}")
    return radial


def radial_menu(kind: str) -> dict | None:
    """The Paths menu's Radial row for a deck kind (None off r-z): its
    label and help, the view it changes, the default, and each choice
    (RadialChoice.as_dict)."""
    if kind != "rz":
        return None
    return dict(label=RADIAL_LABEL, help=RADIAL_HELP, view=RADIAL_VIEW,
                default=DEFAULT_RADIAL,
                choices=[c.as_dict() for c in RZ_RADIAL.values()])


def view_rows(kind: str, radial: str | None = None) -> tuple:
    """The deck kind's view rows with the paths placed by `radial`
    (check_radial): on r-z the z–r section's vertical axis is the choice's
    axis and its title the choice's (section_label: 'z–x section' under
    Signed), and a row the deck never draws because it repeats the
    section names it by that title; every other row, and every other
    kind, as the table has it. The table itself keeps r on that axis and
    in the title: the stored half plane r >= 0 that a hot-spot map and
    the PE sheet lie on."""
    radial = check_radial(kind, radial)
    rows = axis_table(kind)["views"]
    if kind != "rz":
        return rows
    choice = RZ_RADIAL[radial]
    table = next(r.label for r in rows if r.id == RADIAL_VIEW)
    return tuple(
        ViewRow(r.id, choice.section_label, r.kind, r.h, choice.axis,
                r.never) if r.id == RADIAL_VIEW else
        ViewRow(r.id, r.label, r.kind, r.h, r.v,
                r.never.replace(table, choice.section_label))
        if r.never is not None else r for r in rows)


def deck_kind(coords: str, field_dims: int) -> str:
    """The table key of a deck: 'rz', 'planar' or 'volume'."""
    if coords == "rz":
        return "rz"
    if coords == "xyz" and int(field_dims) == 2:
        return "planar"
    if coords == "xyz" and int(field_dims) == 3:
        return "volume"
    raise ValueError(f"no view table for coords {coords!r} with a "
                     f"{field_dims}-D field")


def axis_table(kind: str) -> dict:
    """The table's entry for a deck kind; refuses any other."""
    if kind not in AXIS_TABLE:
        raise ValueError(f"no view table for deck kind {kind!r}; known: "
                         f"{sorted(AXIS_TABLE)}")
    return AXIS_TABLE[kind]


def axial_row(kind: str) -> AxisRow:
    """The axial axis of a deck kind's view table: the horizontal axis of
    its axial views (z on every kind; recorded as channel x on an r-z deck,
    which stores the axial coordinate in the deck's x slot, and as z on a
    planar or 3-D deck). One axis for every axial view, so the first is
    taken."""
    for row in axis_table(kind)["views"]:
        if row.h is not None and row.h.axial:
            return row.h
    raise ValueError(f"the view table of deck kind {kind!r} has no axial "
                     f"axis")


def static_panels(kind: str, radial: str | None = None) -> dict:
    """{panel: view}: each view of the deck kind's table that the static
    renderer (viz_core.render_mpl) draws, under the panel whose
    (horizontal, vertical) deck axes are the view's (viz_core._AXES), as
    data: its id, label and both axes (AxisRow.as_dict), the paths placed
    by `radial` (view_rows). A view the deck kind never draws, the 3-D
    view, and a view no panel has the axes of (an r-z deck's end-on view:
    y horizontal, z vertical) are left out."""
    from ion_gym.viz.viz_core import _AXES
    out = {}
    for row in view_rows(kind, radial):
        if row.h is None or row.never is not None:
            continue
        pair = (_DECK_AXIS[row.h.deck_axis], _DECK_AXIS[row.v.deck_axis])
        for panel, axes in _AXES.items():
            if tuple(axes) == pair:
                out[panel] = dict(id=row.id, label=row.label,
                                  h=row.h.as_dict(), v=row.v.as_dict())
    return out


def axes3d(kind: str) -> list:
    """The 3-D view's axes: each deck axis with its name on screen."""
    names = axis_table(kind)["names3d"]
    return [dict(deck_axis=a, name=names[a], unit=VIEW_UNIT)
            for a in ("x", "y", "z")]


# ------------------------------------------------------------ label frame
@dataclass
class LabelGrid:
    """The electrode labels a view draws, in the deck frame.

    labels      int16, (nx, ny) on the 2-D routes or (nx, ny, nz) on the
                3-D routes, deck axis order; 0 vacuum, i electrode i (in
                deck order). As the route stores them: an r-z deck holds
                the half plane r >= 0 (axis 1 is r, node 0 on the axis);
                display unfolds it by the one mirror rule.
    pitch_mm    node spacing of `labels`
    node0_mm    world (deck-frame) position of node 0 on each axis of
                `labels`
    source      'solved' (the build's own labels) or 'preview' (the
                route's pre-solve raster)
    stamp       SOLVER-DERIVED or PREVIEW
    solve_pitch_mm  the deck's own pitch (the solve's)
    banner      the preview note when its pitch is coarser than the
                solve's (both pitches stated), else None
    route, coords   the build route and the deck's coordinates
    """
    labels: np.ndarray
    pitch_mm: float
    node0_mm: tuple
    source: str
    stamp: str
    solve_pitch_mm: float
    banner: str | None
    route: str
    coords: str

    @property
    def kind(self) -> str:
        """The deck kind of the view table ('rz', 'planar', 'volume')."""
        return deck_kind(self.coords, self.labels.ndim)

    def node_mm(self, axis: int) -> np.ndarray:
        """Node positions along one axis of `labels` (mm)."""
        return (float(self.node0_mm[axis])
                + np.arange(self.labels.shape[axis]) * self.pitch_mm)

    def display_labels(self) -> tuple:
        """(labels, node0_mm) as a display shows the whole instrument: the
        r-z half plane unfolded about the axis (mirror_unfold, the rule
        the solve and every other display use); every other route as
        stored (a mirrored 3-D build already holds the full domain)."""
        if self.coords == "rz":
            ny = self.labels.shape[1]
            return (mirror_unfold(self.labels, 1),
                    (self.node0_mm[0], -(ny - 1) * self.pitch_mm))
        return self.labels, tuple(self.node0_mm)


def _check_labels(spec, ele, what):
    """Refuse a label array that is not int16-like electrode labels of
    this deck (a boolean mask would paint every conductor as electrode
    1)."""
    a = np.asarray(ele)
    if a.dtype == bool or not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{what}: the label array is {a.dtype}, not integer "
                         f"electrode labels; it cannot say which electrode "
                         f"a node belongs to")
    n = len(spec.geometry.electrodes)
    if a.size and (int(a.min()) < 0 or int(a.max()) > n):
        raise ValueError(f"{what}: labels run {int(a.min())} to "
                         f"{int(a.max())}, outside 0..{n} for the deck's {n} "
                         f"electrodes")
    return a.astype(np.int16, copy=False)


def solved_label_grid(spec, model) -> LabelGrid:
    """The labels of a solved build: model.ele, the array the kernel flew
    through, placed where the model places node 0 (world_off_mm on the 3-D
    routes, which composes the mirror offset with the declared origin;
    anchor_mm on the planar routes; the axis on r-z, which flies the
    frame the deck is authored in)."""
    from ion_gym.physics.sim_build import build_route
    from ion_gym.viz.viz_core import world_off
    route = build_route(spec)
    ele = _check_labels(spec, model.ele, f"{route.builder} build")
    h = getattr(model, "mm_per_gu", None) or getattr(model, "h_mm", None)
    if h is None:
        raise ValueError(f"{type(model).__name__} states neither mm_per_gu "
                         f"nor h_mm, so its labels cannot be placed in mm")
    if ele.ndim == 3:
        node0 = tuple(float(v) for v in world_off(model))
    elif route.coords == "rz":
        node0 = (0.0, 0.0)
    elif route.builder in ("planar", "stl2d"):
        node0 = tuple(float(v) for v in model.anchor_mm)
    else:
        raise ValueError(f"no label frame for a {ele.ndim}-D model on route "
                         f"{route.builder!r}")
    return LabelGrid(labels=ele, pitch_mm=float(h), node0_mm=node0,
                     source="solved", stamp=SOLVER,
                     solve_pitch_mm=float(spec.geometry.mm_per_gu),
                     banner=None, route=route.builder, coords=route.coords)


def preview_label_grid(spec) -> LabelGrid:
    """The route's own pre-solve raster as labels, at the preview pitch
    (io.stl_upload.preview_pitch, sim_build.preview_pitch with the 2-D STL
    route under the voxel budget too: the solve pitch unless that would
    exceed the preview budgets). Each route rasterizes as its builder does, on the
    builder's lattice, so at the solve pitch the preview IS the build's
    label array:

      planar   raster2d.anchored_grid and electrode_mask per non-grid
               electrode (build_planar_model)
      r-z      electrode_mask on the (z, r) node grid from 0
               (build_rz_model)
      stl2d    build_stl.stl_masks_2d, the builder's own voxelizer
      3-D      sim_build.preview_masks3d (stl_masks_3d, shapes_masks_3d,
               scene_masks_3d), unfolded on declared mirror axes at the
               build's offsets.
    A route with no pre-solve raster is refused by name."""
    import copy

    from ion_gym.io.stl_upload import preview_pitch
    from ion_gym.physics import sim_build
    route = sim_build.build_route(spec)
    h_solve = float(spec.geometry.mm_per_gu)
    hp, note = preview_pitch(spec)
    sp = spec
    if hp != h_solve:
        sp = copy.deepcopy(spec)
        sim_build.set_pitch(sp, hp)
    h = float(sp.geometry.mm_per_gu)
    if route.builder == "planar":
        from ion_gym.physics.raster2d import (anchored_grid, electrode_mask,
                                              plane_grid_views)
        xs, ys, anchor = anchored_grid(sp)
        X, Y = plane_grid_views(xs, ys, what="view preview raster")
        lab = np.zeros((len(xs), len(ys)), np.int16)
        for idx, el in enumerate(sp.geometry.electrodes, start=1):
            if getattr(el, "is_grid", False):
                continue                # grids are not metal to the kernel
            lab[electrode_mask(el, X, Y)] = idx
        node0 = (float(anchor[0]), float(anchor[1]))
    elif route.builder == "rz":
        from ion_gym.io.lattice import gu_nodes
        from ion_gym.physics.raster2d import electrode_mask, plane_grid_views
        g = sp.geometry
        nz = gu_nodes(g.width_mm, h, axis="z", what="width_mm axial extent")
        nr = gu_nodes(g.height_mm, h, axis="r", what="height_mm radial extent")
        Z, R = plane_grid_views(np.arange(nz) * h, np.arange(nr) * h,
                                what="view preview raster")
        lab = np.zeros((nz, nr), np.int16)
        for idx, el in enumerate(g.electrodes, start=1):
            if getattr(el, "is_grid", False):
                continue
            if not el.shapes:
                raise ValueError(f"r-z preview: electrode {el.name!r} has no "
                                 f"inline shapes (the r-z builder needs them)")
            lab[electrode_mask(el, Z, R)] = idx
        node0 = (0.0, 0.0)
    elif route.builder == "stl2d":
        from ion_gym.physics.build_stl import stl_masks_2d
        masks = stl_masks_2d(sp)
        shape = next(iter(masks.values())).shape
        lab = np.zeros(shape, np.int16)
        for idx in sorted(masks):
            lab[masks[idx]] = idx
        node0 = (0.0, 0.0)              # PlanarModel's default anchor
    elif route.builder in sim_build.SOLID_3D_BUILDERS:
        got = sim_build.preview_masks3d(sp)
        if got is None:
            raise ValueError(f"{spec.name!r}: the 3-D preview raster is over "
                             f"its voxel budget even at {h:g} mm/gu")
        masks, h, origin, mirror = got
        shape = next(iter(masks.values())).shape
        lab = np.zeros(shape, np.int16)
        for idx in sorted(masks):
            lab[masks[idx]] = idx       # as build_stl3d labels its masks
        for a in "xyz":
            if mirror and a in mirror:
                lab = mirror_unfold(lab, _DECK_AXIS[a])
        node0 = tuple(float(v) for v in origin)
    else:
        raise ValueError(f"{spec.name!r}: route {route.builder!r} has no "
                         f"pre-solve raster to draw")
    return LabelGrid(labels=lab, pitch_mm=float(h), node0_mm=node0,
                     source="preview", stamp=STAMP_PREVIEW,
                     solve_pitch_mm=h_solve, banner=note,
                     route=route.builder, coords=route.coords)


# ------------------------------------------------------------------ views
def default_layout(grid: LabelGrid) -> str:
    """'four' (four equal views) for a 3-D deck, 'one_large' (the primary
    view large, the others small) for r-z and planar decks."""
    return "four" if grid.labels.ndim == 3 else "one_large"


def _cell_edges(node_mm, pitch):
    """Cell edges of node-centered cells: node +/- pitch/2."""
    n = np.asarray(node_mm, float)
    return np.concatenate([n - 0.5 * pitch, [n[-1] + 0.5 * pitch]])


def _domain_cells(grid, labels_node0, axis):
    """(first node, last node, lo cell edge, hi cell edge) on one axis of
    the display labels (mm)."""
    lab, node0 = labels_node0
    x0 = float(node0[axis])
    x1 = x0 + (lab.shape[axis] - 1) * grid.pitch_mm
    return x0, x1, x0 - 0.5 * grid.pitch_mm, x1 + 0.5 * grid.pitch_mm


def _source_point(spec):
    s = spec.source
    return dict(x=float(s.x0_mm), y=float(s.y0_mm), z=float(s.z0_mm))


CUT_AS_ASKED = "as asked"
CUT_THROUGH_SOURCE = "through the source position"
# where a deck with no source position (SourceSpec.is_set false; a deck made
# from meshes starts so) cuts an axis no cut names: the domain's middle node
CUT_DOMAIN_MIDDLE = "through the middle of the domain"
SOURCE_NOT_SET = "the ion source is not set"
# what a slice found when it crosses no metal of the labels drawn: said as
# an advisory, never by moving the slice (a section through vacuum is a
# legitimate picture: the field and the paths are still drawn there)
CUT_NO_METAL = "this slice crosses no metal"
# each place a slice stays where it was put, as an advisory names it
CUT_PLACES = {
    CUT_AS_ASKED: "as set",
    CUT_THROUGH_SOURCE: "through the ion source",
    CUT_DOMAIN_MIDDLE: f"through the middle of the domain, as "
                       f"{SOURCE_NOT_SET}",
}
# the advisories a view states (view.scene's advisories): about where the
# views are cut, not about the deck's physics (deck.advisories)
VIEW_ADVISORY = dict(level="advisory", scope="view", label="View")


def metal_planes(labels, axis):
    """Which nodes along one axis of a label array have a plane holding
    any electrode label (bool per node)."""
    lab = np.asarray(labels)
    others = tuple(i for i in range(lab.ndim) if i != axis)
    return np.any(lab > 0, axis=others)


def _plane_has_metal(disp, axis, k):
    return bool(np.any(np.take(disp[0], k, axis=axis) > 0))


def slice_advisory(head, why, crosses, places=CUT_PLACES):
    """The advisory a slice states, or None: `head` names the view and the
    slice ('z–x · y = 10 mm'). A slice where it was put (`why` one of
    `places`: as set, through the ion source, or a default place with no
    source) says where it looked and what it found when it crosses no
    metal ('z–x · y = 10 mm (through the ion source): this slice crosses
    no metal') and says nothing when it crosses metal; a slice drawn
    elsewhere than put (at the domain's nearest edge) always says why,
    and adds the finding when it crosses no metal."""
    if why in places:
        return None if crosses else f"{head} ({places[why]}): {CUT_NO_METAL}"
    return f"{head}: {why}" + ("" if crosses else f"; {CUT_NO_METAL}")


def view_advisories(pairs):
    """The view advisories (VIEW_ADVISORY) of (view id, text) pairs, each
    naming the view it is about: a text of None is skipped, and a text
    said twice is said once (the first view's)."""
    out, seen = [], set()
    for view_id, text in pairs:
        if text is None or text in seen:
            continue
        seen.add(text)
        out.append(dict(VIEW_ADVISORY, text=text, view=view_id))
    return out


def cut_advisories(views):
    """The view advisories of the views' cuts (cut_info's, or
    exported_views'), one per view and slice."""
    return view_advisories((v["id"], v["cut"]["advisory"]) for v in views
                           if v.get("cut") is not None)


def _default_cut(spec, grid, disp, a, x0, x1, lo, hi):
    """(at_mm, why) of an axis no cut names (the default-cut rule, for
    every deck): through the source position, whatever the labels hold
    there; a source position outside the domain is cut at the domain's
    nearest edge node, and the why says so. A deck whose source is not
    set (SourceSpec.is_set) has no source position: its cut goes through
    the domain's middle node. The slice is never moved to find metal: one
    that crosses none says so in its advisory (cut_info)."""
    if not spec.source.is_set:
        n = disp[0].shape[_DECK_AXIS[a]]
        return x0 + (n - 1) // 2 * grid.pitch_mm, CUT_DOMAIN_MIDDLE
    at = _source_point(spec)[a]
    if lo <= at <= hi:
        return at, CUT_THROUGH_SOURCE
    return (min(max(at, x0), x1),
            f"the ion source (at {at:g} mm) is outside the domain, so the "
            f"slice is at its nearest edge")


def resolve_cuts(spec, grid: LabelGrid, cut_mm=None, rz_end_on=False) -> dict:
    """{deck axis: (index, at_mm, why)} for the section cuts a deck's
    views take: on a 3-D deck all three axes; on a planar deck x and y
    (its axial views cut the x-y section along a line); on r-z none, or,
    with rz_end_on, the axial axis x, where the end-on view shows one
    axial node. cut_mm names a position per axis, and a cut named there
    is never moved but to the domain; an axis left out takes the
    default-cut rule (_default_cut): through the source position, or
    with no source set, through the domain's middle node. No cut is
    moved to find metal. A position outside the domain, asked
    or the source's, is
    cut at the domain's nearest edge node, and its why says what was
    asked and that it moved (one rule for every caller: view.scene,
    view.field, view.capture, view.probe)."""
    cut_mm = dict(cut_mm or {})
    bad = sorted(set(cut_mm) - set("xyz"))
    if bad:
        raise ValueError(f"cut_mm names axes {bad}; the axes are x, y, z")
    if grid.coords == "rz":
        extra = sorted(set(cut_mm) - {"x"})
        if extra:
            raise ValueError(f"cut_mm names {extra}: an r-z deck's section "
                             f"is the whole axisymmetric plane; only its "
                             f"end-on view takes a cut, along the axis (x)")
        if cut_mm and not rz_end_on:
            raise ValueError("an r-z deck's views take no cut unless the "
                             "end-on view shows one axial node (rz_end_on "
                             "'cut'): cut_mm names x, that view's axial cut")
        axes = "x" if rz_end_on else ""
    elif grid.labels.ndim == 3:
        axes = "xyz"
    else:
        axes = "xy"
    extra = sorted(set(cut_mm) - set(axes))
    if extra:
        raise ValueError(f"cut_mm names {extra}, which this "
                         f"{grid.labels.ndim}-D raster does not have")
    disp = grid.display_labels()
    out = {}
    for a in axes:
        x0, x1, lo, hi = _domain_cells(grid, disp, _DECK_AXIS[a])
        if a in cut_mm:
            v = cut_mm[a]
            # a bool is an int to Python; a cut is a position in mm
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"the {a} cut must be a number in mm, got "
                                 f"{v!r} ({type(v).__name__})")
            at, why = float(v), CUT_AS_ASKED
            if not np.isfinite(at):
                raise ValueError(f"the {a} cut must be a finite position in "
                                 f"mm, got {at!r}")
            if not lo <= at <= hi:
                # no axis named: the note leads with the slice's own name
                why = (f"the slice asked ({at:g} mm) is outside the domain "
                       f"({lo:g} to {hi:g} mm), so it is at the domain's "
                       f"nearest edge")
                at = min(max(at, x0), x1)
        else:
            at, why = _default_cut(spec, grid, disp, a, x0, x1, lo, hi)
        n = disp[0].shape[_DECK_AXIS[a]]
        k = int(np.clip(round((at - x0) / grid.pitch_mm), 0, n - 1))
        out[a] = (k, x0 + k * grid.pitch_mm, why)
    return out


def cut_info(grid: LabelGrid, tab: dict, axis: str, cut: tuple,
             view_label: str) -> dict:
    """A resolved cut as a view states it: the deck axis, its name on
    screen (the 3-D view's name for it), the node and its position, the
    node count, the pitch (one node per step), the first and last nodes'
    positions, why it is there, whether its plane crosses metal of the
    labels drawn (crosses_metal), its text, e.g. 'y = 5 mm (node 10)', the
    why when it is drawn elsewhere than put (moved: at the domain's
    nearest edge; else None), and its advisory (slice_advisory: led by
    the view's label and the slice, so it says which of the views' slices
    it is about; None when there is nothing to say)."""
    k, at, why = cut
    disp = grid.display_labels()
    lab, node0 = disp
    i = _DECK_AXIS[axis]
    h = grid.pitch_mm
    name = tab["names3d"][axis]
    crosses = _plane_has_metal(disp, i, int(k))
    return dict(axis=axis, name=name, node=int(k), at_mm=float(at), why=why,
                crosses_metal=crosses,
                moved=None if why in CUT_PLACES else why,
                advisory=slice_advisory(f"{view_label} · {name} = {at:g} mm",
                                        why, crosses),
                n_nodes=int(lab.shape[i]), step_mm=float(h),
                first_mm=float(node0[i]),
                last_mm=float(node0[i]) + (lab.shape[i] - 1) * h,
                text=f"{name} = {at:g} mm (node {int(k)})")


def cut_frames(grid: LabelGrid, views: list) -> list:
    """The cuts the 2-D views take, as the 3-D view marks them: for each
    view with a cut, a closed outline of the cut plane across the 3-D
    view's extent in the deck frame (an r-z deck's axial cut: the circle
    of the revolved solid's reach), with the cut's text and axis."""
    return cut_frames_of(grid.coords, views)


def cut_frames_of(coords: str, views: list) -> list:
    """cut_frames for views of a deck in `coords` ('rz' or 'xyz'), with or
    without a label grid (exported_views has none: its cuts name no
    node)."""
    three = next((v for v in views if v["kind"] == "3d" and v["enabled"]),
                 None)
    if three is None:
        return []
    ext = three["extent_mm"]
    span = {a: (ext[2 * i], ext[2 * i + 1]) for i, a in enumerate("xyz")}
    out, seen = [], set()
    for v in views:
        c = v.get("cut")
        if c is None or c["axis"] in seen:
            continue
        seen.add(c["axis"])
        a, at = c["axis"], c["at_mm"]
        if coords == "rz":
            r = span["y"][1]
            th = _arc(0.0, 360.0, REVOLVE_SEGMENTS)
            pts = np.stack([np.full(th.size, at), r * np.cos(th),
                            r * np.sin(th)], 1)
            pts[-1] = pts[0]
        else:
            p, q = [b for b in "xyz" if b != a]
            corners = [(span[p][0], span[q][0]), (span[p][1], span[q][0]),
                       (span[p][1], span[q][1]), (span[p][0], span[q][1]),
                       (span[p][0], span[q][0])]
            pts = np.zeros((5, 3))
            for n, (pv, qv) in enumerate(corners):
                pts[n, _DECK_AXIS[a]] = at
                pts[n, _DECK_AXIS[p]] = pv
                pts[n, _DECK_AXIS[q]] = qv
        out.append(dict(axis=a, node=c["node"], at_mm=at, text=c["text"],
                        points=pts.astype(np.float32)))
    return out


def _axial_extent(spec):
    ext = spec.geometry.axial_extent_mm
    if ext is None:
        return None
    lo, hi = float(ext[0]), float(ext[1])
    if not hi > lo:
        raise ValueError(f"axial_extent_mm {list(ext)!r} is not increasing")
    return lo, hi


def view_list(spec, grid: LabelGrid, cuts: dict, opening=None,
              radial=None) -> list:
    """The views this deck offers, in the table's order, each with its id,
    label, kind, axes (name, unit, deck axis, channel, axial; an r-z
    section's vertical axis as `radial` places the paths, view_rows), the
    cut it takes (axis and position) or None, its extent in mm (cell
    edges: [h_lo, h_hi, v_lo, v_hi]; the 3-D view: [x_lo, x_hi, y_lo,
    y_hi, z_lo, z_hi]), whether it is drawn and, when not, why, its stamp,
    a note for its header (an r-z 3-D view's names its opening, OPENINGS;
    None: the default), and whether it is the deck's primary view."""
    kind = grid.kind
    tab = axis_table(kind)
    radial = check_radial(kind, radial)
    lab, node0 = grid.display_labels()
    h = grid.pitch_mm
    edges = [_cell_edges(node0[i] + np.arange(lab.shape[i]) * h, h)
             for i in range(lab.ndim)]
    span = {a: (float(edges[i][0]), float(edges[i][-1]))
            for a, i in _DECK_AXIS.items() if i < lab.ndim}
    planar = kind == "planar"
    ax_ext = _axial_extent(spec) if planar else None
    if planar and ax_ext is not None:
        span["z"] = ax_ext
    if grid.coords == "rz":
        r = span["y"][1]
        span["z"] = (-r, r)             # the revolved solid's reach
    out = []
    for row in view_rows(kind, radial):
        v = dict(id=row.id, label=row.label, kind=row.kind,
                 h_axis=None if row.h is None else row.h.as_dict(),
                 v_axis=None if row.v is None else row.v.as_dict(),
                 cut=None, extent_mm=None, enabled=True, reason=None,
                 stamp=grid.stamp, note="", primary=False)
        out.append(v)
        if row.never is not None:
            v.update(enabled=False, reason=row.never)
            continue
        if row.kind == "3d":
            if planar and ax_ext is None:
                v.update(enabled=False,
                         reason="the deck declares no axial extent "
                                "(geometry.axial_extent_mm), so its 2-D "
                                "section has no depth to extrude")
                continue
            v["extent_mm"] = [c for a in "xyz" for c in span[a]]
            v["note"] = _note_3d(grid, planar, opening)
            if planar:
                v["stamp"] = SCHEMATIC
            continue
        if row.kind not in ("section", "end-on"):
            raise ValueError(f"view {row.id!r}: kind {row.kind!r} is not "
                             f"one of section, end-on, 3d")
        ha, va = row.h.deck_axis, row.v.deck_axis
        if planar and "z" in (ha, va) and ax_ext is None:
            v.update(enabled=False,
                     reason="the deck declares no axial extent "
                            "(geometry.axial_extent_mm): a planar solve "
                            "has no structure along z to show")
            continue
        v["extent_mm"] = [*span[ha], *span[va]]
        cut_axis = ({"x", "y", "z"} - {ha, va}).pop()
        if grid.coords == "rz" and row.kind == "end-on" and "x" in cuts:
            v["cut"] = cut_info(grid, tab, "x", cuts["x"], row.label)
            v["note"] = (f"metal at {v['cut']['text']}, revolved about the "
                         f"axis · paths projected")
        elif grid.coords == "rz":
            v["note"] = ("the solved half plane mirrored about the axis · "
                         + RZ_RADIAL[radial].paths_note
                         if row.kind == "section" else
                         "the section revolved about the axis, projected "
                         "along it · paths projected")
        elif cut_axis in cuts:
            v["cut"] = cut_info(grid, tab, cut_axis, cuts[cut_axis],
                                row.label)
            v["note"] = f"metal cut at {v['cut']['text']} · paths projected"
        elif planar and cut_axis == "z":
            v["note"] = "the solved plane · paths projected"
        else:
            raise ValueError(f"view {row.id!r}: no cut on the {cut_axis} "
                             f"axis was resolved")
        if planar and "z" in (ha, va):
            lo, hi = ax_ext
            v["stamp"] = SCHEMATIC
            v["note"] += (f" · extruded over the declared axial extent z = "
                          f"{lo:g} to {hi:g} mm (the 2-D solve saw no axial "
                          f"structure)")
    for v in out:
        v["primary"] = v["id"] == PRIMARY_VIEW[kind]
    return out


EXPORTED_NOTE_3D = ("the meshes' own triangles (SCHEMATIC): nothing is "
                    "rasterized until a pitch is set")
# Where a section of meshes not yet in a deck is cut: the middle of their
# box, as the deck they make (its source not set) is cut through the middle
# of its domain, the meshes' box with an even margin
EXPORTED_MIDDLE = "through the middle of the meshes"
EXPORTED_PLACES = {EXPORTED_MIDDLE: "through the middle of the meshes, as "
                                    "the deck they make has no ion source "
                                    "set"}


def faces_cross(face_coords, at):
    """Whether a plane at `at` (mm) along one axis cuts the meshes, from
    each face's three vertex positions on that axis ((F, 3), mm): a face
    crosses it when it has a vertex strictly on each side (a plane through
    a mesh's extreme vertex only touches it, a section of no width)."""
    c = np.asarray(face_coords, float).reshape(-1, 3)
    if c.size == 0:
        return False
    return bool(np.any((c.min(axis=1) < at) & (at < c.max(axis=1))))


def exported_views(lo, hi, cuts) -> list:
    """The views of meshes not yet in a deck, drawn as their files give
    them, rigidly placed (SCHEMATIC): the 3-D deck kind's view table
    (AXIS_TABLE 'volume': the three principal sections and the 3-D view),
    whatever the meshes are and however they will be solved. Each section
    cuts where `cuts` says ({axis: (at_mm, why, crosses)}: the middle of
    the meshes, EXPORTED_MIDDLE, and whether a face crosses that plane,
    faces_cross); extents are the box [lo, hi] (mm, per deck axis),
    there being no lattice and so no cells. Each view as view_list states
    one: id, label, kind, axes, cut {axis, name, at_mm, why, crosses_metal,
    moved (None: nothing moves it), advisory (slice_advisory: a slice that
    crosses no face says so), text} (no node: no lattice), extent_mm,
    enabled, reason, stamp, note, primary."""
    tab = axis_table("volume")
    span = {a: (float(lo[i]), float(hi[i])) for a, i in _DECK_AXIS.items()}
    out = []
    for row in view_rows("volume"):
        v = dict(id=row.id, label=row.label, kind=row.kind,
                 h_axis=None if row.h is None else row.h.as_dict(),
                 v_axis=None if row.v is None else row.v.as_dict(),
                 cut=None, extent_mm=None, enabled=True, reason=None,
                 stamp=SCHEMATIC, note="",
                 primary=row.id == PRIMARY_VIEW["volume"])
        out.append(v)
        if row.kind == "3d":
            v["extent_mm"] = [c for a in "xyz" for c in span[a]]
            v["note"] = EXPORTED_NOTE_3D
            continue
        if row.kind not in ("section", "end-on"):
            raise ValueError(f"view {row.id!r}: kind {row.kind!r} is not "
                             f"one of section, end-on, 3d")
        ha, va = row.h.deck_axis, row.v.deck_axis
        c = ({"x", "y", "z"} - {ha, va}).pop()
        name = tab["names3d"][c]
        v["extent_mm"] = [*span[ha], *span[va]]
        at, why, crosses = cuts[c]
        v["cut"] = dict(axis=c, name=name, node=None, at_mm=float(at),
                        why=why, crosses_metal=bool(crosses), moved=None,
                        advisory=slice_advisory(
                            f"{row.label} · {name} = {float(at):g} mm", why,
                            crosses, EXPORTED_PLACES),
                        text=f"{name} = {float(at):g} mm")
        v["note"] = f"the meshes cut at {v['cut']['text']} (SCHEMATIC)"
    return out


# ------------------------------------------------------------- stamp label
# The stamp's words on screen, said once for every view: what the metal the
# views draw is. Captures, reports and figures keep the stamps themselves
# (SOLVER-DERIVED, PREVIEW, SCHEMATIC).
STAMP_WORDS = {SOLVER: "solved grid", STAMP_PREVIEW: "before solving"}
STAMP_MEANS = (f"A solved deck draws the solver's own grid (stamp {SOLVER}); "
               f"one not yet solved, its route's pre-solve raster (stamp "
               f"{STAMP_PREVIEW}).")


def _words_of(stamp: str) -> str:
    if stamp not in STAMP_WORDS:
        raise ValueError(f"stamp {stamp!r} has no words on screen; the metal "
                         f"is stamped one of {sorted(STAMP_WORDS)}")
    return STAMP_WORDS[stamp]


def _and(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else \
        f"{', '.join(items[:-1])} and {items[-1]}"


def stamp_label(grid: LabelGrid, views: list) -> dict:
    """The stamp of the metal every view draws, as the screen says it once
    for all views: {stamp, text, title}. text: "Metal: solved grid · h 0.5
    mm" (SOLVER-DERIVED) or "Metal: before solving · h 1 mm" (PREVIEW, at
    the pitch drawn); title: what the stamp means, the solve's pitch when
    the preview's is coarser, and the drawn views stamped SCHEMATIC (a
    planar deck's section extruded)."""
    words = _words_of(grid.stamp)
    h = grid.pitch_mm
    if grid.stamp == SOLVER:
        title = (f"The metal every view draws is the solver's own grid "
                 f"(stamp {SOLVER}), at the pitch it solved on, h {h:g} mm.")
    else:
        at = (f"at h {h:g} mm, coarser than the solve's h "
              f"{grid.solve_pitch_mm:g} mm" if h != grid.solve_pitch_mm
              else f"at the solve's pitch, h {h:g} mm")
        title = (f"Not solved yet: the metal every view draws is the route's "
                 f"pre-solve raster (stamp {STAMP_PREVIEW}), {at}. Solve to "
                 f"draw the solved grid.")
    extruded = [v["label"] for v in views
                if v["enabled"] and v["stamp"] == SCHEMATIC]
    if extruded:
        title += (f" The {_and(extruded)} "
                  f"{'view draws' if len(extruded) == 1 else 'views draw'} "
                  f"the section extruded over the declared axial extent "
                  f"(stamp {SCHEMATIC}): the 2-D solve saw no axial "
                  f"structure.")
    return dict(stamp=grid.stamp, text=f"Metal: {words} · h {h:g} mm",
                title=title)


DESIGNED_STAMP_TEXT = "Metal: declared shapes · not the solved grid"


def designed_stamp_label(grid: LabelGrid) -> dict:
    """The stamp said once for every view while the views draw the declared
    shapes (the View's Draw › As designed): {stamp SCHEMATIC, text, title}.
    The title says what is drawn, where the solver's grid is (solved, or the
    route's pre-solve raster before a solve, with its pitch), and that hover
    and pick read the solver's grid."""
    from ion_gym.viz.theme import metal_words
    w = metal_words()
    draw = {c["id"]: c["label"] for c in w["draw"]["choices"]}
    h = grid.pitch_mm
    title = (f"The views draw the shapes the deck declares, smooth (stamp "
             f"{SCHEMATIC}): what was designed, not what the solver "
             f"received. ")
    if grid.stamp == SOLVER:
        over = w["overlay"]["solved"]["label"]
        title += (f"The solver's grid is h {h:g} mm; Show › {over} draws its "
                  f"outline, or Draw › {draw['as_solved']} draws it.")
    else:
        over = w["overlay"]["preview"]["label"]
        title += (f"Not solved yet: Show › {over} draws the route's pre-solve "
                  f"raster, h {h:g} mm.")
    title += " Hover and pick read the solver's grid."
    return dict(stamp=SCHEMATIC, text=DESIGNED_STAMP_TEXT, title=title)


def assembly_stamp_label(stages: list) -> dict:
    """The whole assembly's stamps as the screen says them once for all
    views: {stamp, text, title}, from view.scene's assembly stages (label,
    stamp, pitch_mm). text: "Metal: solved grid, 2 stages", "Metal: before
    solving, 2 stages", or the stages not solved by name ("Metal: 2 lens2
    before solving, 1 of 2 stages solved"); stamp: SOLVER-DERIVED when
    every stage is solved, else PREVIEW; title: each stage's own stamp and
    pitch."""
    n = len(stages)
    if n == 0:
        raise ValueError("an assembly with no stages has no stamp to say")
    count = f"{n} {'stage' if n == 1 else 'stages'}"
    each = "; ".join(f"{s['label']}: {_words_of(s['stamp'])} · h "
                     f"{s['pitch_mm']:g} mm ({s['stamp']})" for s in stages)
    unsolved = [s["label"] for s in stages if s["stamp"] != SOLVER]
    if not unsolved:
        text = f"Metal: {STAMP_WORDS[SOLVER]}, {count}"
    elif len(unsolved) == n:
        text = f"Metal: {STAMP_WORDS[STAMP_PREVIEW]}, {count}"
    else:
        text = (f"Metal: {_and(unsolved)} {STAMP_WORDS[STAMP_PREVIEW]}, "
                f"{n - len(unsolved)} of {count} solved")
    title = f"Each stage draws its own metal: {each}. {STAMP_MEANS}"
    if unsolved:
        title += " Solve all stages (I/O › Assembly) to draw the solved metal."
    return dict(stamp=STAMP_PREVIEW if unsolved else SOLVER, text=text,
                title=title)


STAMP_MIXED = "MIXED"


def assembly_solved_label(stages: list, revolved: list) -> dict:
    """assembly_stamp_label under Draw › As solved with the whole
    assembly's cut: each r-z stage drawn revolved from its solved section
    (`revolved`: those stages' labels) is named in the text and the title,
    since its own 3-D view draws its revolve as a cutaway."""
    out = assembly_stamp_label(stages)
    if revolved:
        out["text"] += f" · {_and(revolved)} {REVOLVED_SOLVED}"
        out["title"] += (f" {_and(revolved)}: the solved section revolved the "
                         f"whole turn, then cut, as the whole assembly's cut "
                         f"asks ({REVOLVED_SOLVED}).")
    return out


def assembly_designed_label(stages: list, fallback: dict) -> dict:
    """The whole assembly's stamp under Draw › As designed: {stamp, text,
    title}. Every stage draws its declared shapes, placed by its pose:
    SCHEMATIC, the deck's words (DESIGNED_STAMP_TEXT). A stage with no
    declared body (fallback: {label: reason}) draws its solved (or
    preview) metal instead: MIXED, naming the stage and why. The title says
    where each stage's solver grid is and that hover and pick read it."""
    each = "; ".join(f"{s['label']}: {_words_of(s['stamp'])} · h "
                     f"{s['pitch_mm']:g} mm ({s['stamp']})" for s in stages)
    lead = (f"The views draw each stage's declared shapes, placed by its "
            f"pose (stamp {SCHEMATIC}): what was designed, not what the "
            f"solver received.")
    if not fallback:
        return dict(stamp=SCHEMATIC, text=DESIGNED_STAMP_TEXT,
                    title=(f"{lead} The solvers' grids: {each}. Hover and "
                           f"pick read the solver's grid."))
    named = _and(list(fallback))
    stamp = {s["label"]: s["stamp"] for s in stages}
    why = "; ".join(f"{lab}: {r}" for lab, r in fallback.items())
    return dict(
        stamp=STAMP_MIXED,
        text=(f"Metal: declared shapes · {named} "
              f"{_words_of(stamp[next(iter(fallback))])}"
              if len(fallback) == 1 else
              f"Metal: declared shapes · {named} from their grids"),
        title=(f"{lead} {named} {'draws its' if len(fallback) == 1 else 'draw their'} "
               f"solved or preview metal instead ({STAMP_MIXED}): {why}. The "
               f"solvers' grids: {each}. Hover and pick read the solver's "
               f"grid."))


def _note_3d(grid, planar, opening=None):
    if grid.coords == "rz":
        start = OPENINGS[DEFAULT_OPENING if opening is None
                         else opening]["from_deg"]
        if start is None:
            return "the section revolved about the axis (the whole turn)"
        return (f"the section revolved about the axis "
                f"({CUTAWAY_TO_DEG - start:g}° cutaway)")
    if planar:
        return ("the 2-D section extruded over the declared axial extent "
                "(SCHEMATIC: the solve saw no axial structure)")
    return "the exposed surface of the voxel labels"


# --------------------------------------------------------------- sections
def _runs(rows):
    """Runs of one nonzero value along the last axis of a 2-D int array:
    (row, start, stop, value) arrays, stop exclusive."""
    rows = np.asarray(rows)
    n_r, n = rows.shape
    pad = np.zeros((n_r, n + 2), rows.dtype)
    pad[:, 1:-1] = rows
    r, c = np.nonzero(pad[:, 1:] != pad[:, :-1])
    if r.size < 2:
        e = np.zeros(0, int)
        return e, e, e, np.zeros(0, rows.dtype)
    same = r[:-1] == r[1:]
    r0, s, e = r[:-1][same], c[:-1][same], c[1:][same]
    val = pad[r0, s + 1]
    keep = val != 0
    return r0[keep], s[keep], e[keep], val[keep]


def staircase_edges(img, h_edges, v_edges):
    """The exact staircase of a label image's electrode boundaries.

    img is (nb, na): rows on the vertical axis, columns on the horizontal
    one; h_edges (na + 1) and v_edges (nb + 1) are the cell edges in mm.
    Returns (edges f4 (K, 2, 2) as [[h0, v0], [h1, v1]], edge_label i2
    (K)): every cell edge between a label and anything else, labeled with
    the metal side, merged along runs of one label. Where two electrodes
    touch, the shared edge is listed once for each."""
    img = np.asarray(img)
    he, ve = np.asarray(h_edges, float), np.asarray(v_edges, float)
    nb, na = img.shape
    if he.size != na + 1 or ve.size != nb + 1:
        raise ValueError(f"staircase_edges: image {img.shape} needs "
                         f"{na + 1} h edges and {nb + 1} v edges, got "
                         f"{he.size} and {ve.size}")
    segs, labs = [], []
    zero_row = np.zeros((1, na), img.dtype)
    p = np.concatenate([zero_row, img, zero_row], axis=0)   # (nb + 2, na)
    below, above = p[:-1], p[1:]                             # (nb + 1, na)
    diff = below != above
    for owner in (below, above):
        b, s, e, val = _runs(np.where(diff, owner, 0))
        segs.append(np.stack([np.stack([he[s], ve[b]], 1),
                              np.stack([he[e], ve[b]], 1)], 1))
        labs.append(val)
    zero_col = np.zeros((nb, 1), img.dtype)
    q = np.concatenate([zero_col, img, zero_col], axis=1)   # (nb, na + 2)
    left, right = q[:, :-1].T, q[:, 1:].T                    # (na + 1, nb)
    diff = left != right
    for owner in (left, right):
        a, s, e, val = _runs(np.where(diff, owner, 0))
        segs.append(np.stack([np.stack([he[a], ve[s]], 1),
                              np.stack([he[a], ve[e]], 1)], 1))
        labs.append(val)
    return (np.concatenate(segs).astype(np.float32),
            np.concatenate(labs).astype(np.int16))


def _directed_edges(img):
    """Every boundary edge of every label of a 2-D image, directed so the
    label lies on its left, merged along runs: (start (K, 2), end (K, 2),
    label (K)) in integer corner indices (column into the h edges, row into
    the v edges)."""
    img = np.asarray(img)
    nb, na = img.shape
    starts, ends, labs = [], [], []
    zero_row = np.zeros((1, na), img.dtype)
    p = np.concatenate([zero_row, img, zero_row], axis=0)   # (nb + 2, na)
    below, above = p[:-1], p[1:]                             # (nb + 1, na)
    diff = below != above
    # along +h the left side is +v: a label above runs +h, below runs -h
    for owner, forward in ((above, True), (below, False)):
        b, s, e, val = _runs(np.where(diff, owner, 0))
        a0 = np.stack([s, b], 1)
        a1 = np.stack([e, b], 1)
        starts.append(a0 if forward else a1)
        ends.append(a1 if forward else a0)
        labs.append(val)
    zero_col = np.zeros((nb, 1), img.dtype)
    q = np.concatenate([zero_col, img, zero_col], axis=1)   # (nb, na + 2)
    left, right = q[:, :-1].T, q[:, 1:].T                    # (na + 1, nb)
    diff = left != right
    # along +v the left side is -h: a label on the left runs +v
    for owner, forward in ((left, True), (right, False)):
        a, s, e, val = _runs(np.where(diff, owner, 0))
        a0 = np.stack([a, s], 1)
        a1 = np.stack([a, e], 1)
        starts.append(a0 if forward else a1)
        ends.append(a1 if forward else a0)
        labs.append(val)
    return (np.concatenate(starts).astype(np.int64),
            np.concatenate(ends).astype(np.int64),
            np.concatenate(labs))


def _chain_loops(S, E):
    """The directed edges of one label's boundary chained into closed
    loops of corner indices, each ending on its first corner. Where the
    boundary touches itself at a corner (two cells meeting diagonally),
    the loop turns left, so each such cell keeps its own loop. Refuses an
    edge that leads nowhere (an open boundary cannot be an outline)."""
    out = {}
    for j, s in enumerate(map(tuple, S)):
        out.setdefault(s, []).append(j)
    used = np.zeros(len(S), bool)
    loops = []
    for i0 in range(len(S)):
        if used[i0]:
            continue
        first = tuple(S[i0])
        pts = [first]
        i = i0
        while True:
            used[i] = True
            end = tuple(E[i])
            pts.append(end)
            if end == first:
                break
            cand = [j for j in out.get(end, ()) if not used[j]]
            if not cand:
                raise ValueError(f"outline_runs: the boundary edge ending at "
                                 f"corner {end} leads to no unused edge; "
                                 f"the label's boundary is not closed")
            din = E[i] - S[i]
            # the sharpest left turn first (cross product, largest first)
            i = max(cand, key=lambda j: int(din[0] * (E[j] - S[j])[1]
                                            - din[1] * (E[j] - S[j])[0]))
        loops.append(pts)
    return loops


def outline_runs(img, h_edges, v_edges):
    """Each electrode's outline in a label image as closed joined runs, so
    a dash or an alternating color pattern runs continuously along it.

    img is (nb, na), rows on the vertical axis; h_edges (na + 1) and
    v_edges (nb + 1) are the cell edges in mm. Returns (runs f4 (P, 2) as
    [h, v] points, run_offsets i4 (R + 1): run r is points run_offsets[r]
    to run_offsets[r + 1], each closed (its last point repeats its first),
    run_label i2 (R)). A run follows the exact staircase (the exposed cell
    edges of its label, corners only), counterclockwise around metal and
    clockwise around a hole; each label's runs are complete on their own,
    so where two electrodes touch, the shared edge is in both."""
    img = np.asarray(img)
    he, ve = np.asarray(h_edges, float), np.asarray(v_edges, float)
    nb, na = img.shape
    if he.size != na + 1 or ve.size != nb + 1:
        raise ValueError(f"outline_runs: image {img.shape} needs {na + 1} h "
                         f"edges and {nb + 1} v edges, got {he.size} and "
                         f"{ve.size}")
    S, E, lab = _directed_edges(img)
    pts, offs, labels = [], [0], []
    for v in np.unique(lab):
        sel = lab == v
        for loop in _chain_loops(S[sel], E[sel]):
            c = np.asarray(loop)
            pts.append(np.stack([he[c[:, 0]], ve[c[:, 1]]], 1))
            offs.append(offs[-1] + len(c))
            labels.append(v)
    return ((np.concatenate(pts) if pts else np.zeros((0, 2))
             ).astype(np.float32),
            np.asarray(offs, np.int32), np.asarray(labels, np.int16))


def section_image(spec, grid: LabelGrid, view: dict, values=None):
    """A 2-D section view's cut of a per-node array: (img (nb, na) with
    rows on the view's vertical axis, h_edges (na + 1), v_edges (nb + 1),
    extruded). `values` is an array on the label array's own nodes (the
    stored frame: an r-z half plane is unfolded about the axis by the one
    mirror rule, as the labels are); None takes the labels. A planar
    deck's axial views cut the section along the line the view's cut
    names and extrude it over the declared axial extent: extruded names
    the screen axis ('h' or 'v') that is that one extruded cell, else
    None. The same nodes, cut and cell edges as the labels, by
    construction."""
    if view["kind"] not in ("section", "end-on") or (
            view["kind"] == "end-on" and grid.kind == "rz"):
        raise ValueError(f"view {view['id']!r} ({view['kind']}) is not a "
                         f"section of the label array")
    lab, node0 = grid.display_labels()
    if values is None:
        arr = lab
    else:
        if np.shape(values) != grid.labels.shape:
            raise ValueError(f"section_image: values {np.shape(values)} are "
                             f"not on the label array's nodes "
                             f"{grid.labels.shape}")
        arr = (mirror_unfold(values, 1) if grid.coords == "rz"
               else np.asarray(values))
    h = grid.pitch_mm
    ha = _DECK_AXIS[view["h_axis"]["deck_axis"]]
    va = _DECK_AXIS[view["v_axis"]["deck_axis"]]
    cut = view["cut"]

    def edges_of(i):
        return _cell_edges(node0[i] + np.arange(lab.shape[i]) * h, h)

    extruded = None
    if lab.ndim == 3:
        ca = _DECK_AXIS[cut["axis"]]
        k = int(round((cut["at_mm"] - node0[ca]) / h))
        sl = np.take(arr, k, axis=ca)               # remaining axes in order
        rest = [i for i in range(3) if i != ca]
        img = sl if rest == [va, ha] else sl.T
        he, ve = edges_of(ha), edges_of(va)
    elif lab.ndim == 2 and "z" not in (view["h_axis"]["deck_axis"],
                                       view["v_axis"]["deck_axis"]):
        img = arr if (va, ha) == (0, 1) else arr.T
        he, ve = edges_of(ha), edges_of(va)
    elif lab.ndim == 2:
        # planar axial view: the section's line at the cut, extruded
        ca = _DECK_AXIS[cut["axis"]]
        k = int(round((cut["at_mm"] - node0[ca]) / h))
        line = np.take(arr, k, axis=ca)             # along the other axis
        lo, hi = _axial_extent(spec)
        if view["h_axis"]["deck_axis"] == "z":
            img = line[:, None]                     # (n, 1): rows on v
            he, ve = np.array([lo, hi]), edges_of(va)
            extruded = "h"
        else:
            img = line[None, :]
            he, ve = edges_of(ha), np.array([lo, hi])
            extruded = "v"
    else:
        raise ValueError(f"no section of a {lab.ndim}-D label array")
    return img, he, ve, extruded


def section_cells(spec, grid: LabelGrid, view: dict) -> dict:
    """A 2-D section view's labels as cells: labels i2 (nb, na) with rows
    on the view's vertical axis; extent_mm the cell edges [h_lo, h_hi,
    v_lo, v_hi]; cell_mm the cell size on each axis; and each electrode's
    outline along the exact staircase as closed runs (runs, run_offsets,
    run_label: outline_runs). A planar deck's axial views cut its section along
    the line the view's cut names and extrude it over the declared axial
    extent (one cell along z)."""
    img, he, ve, _ext = section_image(spec, grid, view)
    img = np.ascontiguousarray(img, dtype=np.int16)
    runs, run_offsets, run_label = outline_runs(img, he, ve)
    return dict(kind="cells", labels=img,
                extent_mm=[float(he[0]), float(he[-1]), float(ve[0]),
                           float(ve[-1])],
                cell_mm=[float(he[1] - he[0]), float(ve[1] - ve[0])],
                runs=runs, run_offsets=run_offsets, run_label=run_label)


# ------------------------------------------------------------------ meshes
# the 3-D surface's default triangle budget; past it the voxel surface is
# block-pooled and the revolve coarsened, and the result says so
DEFAULT_FACE_BUDGET = 400_000
# coarsest block-pooling stride the voxel surface goes to before it draws
# over the budget (and says so)
MAX_POOL_STRIDE = 16
# azimuthal segments of a full turn for a revolved r-z solid (the end-on
# rings and the 3-D cutaway), the core's revolve default
REVOLVE_SEGMENTS = 72
# the r-z 3-D view's sweep, in degrees from +y toward +z: the quarter
# from 0 to CUTAWAY_FROM_DEG is left open
CUTAWAY_FROM_DEG = 90.0
CUTAWAY_TO_DEG = 360.0
# fewest azimuthal steps the cutaway is coarsened to under the budget
MIN_CUTAWAY_SEGMENTS = 9
# the r-z 3-D view's openings (the Cut menu), in menu order: the
# sweep runs from from_deg to CUTAWAY_TO_DEG (None: the whole turn, with no
# cut faces); quarter is the cutaway above
OPENINGS = {
    "quarter": dict(label="Quarter", from_deg=CUTAWAY_FROM_DEG,
                    help="The revolve from 90° to 360°: a quarter cut away"),
    "half": dict(label="Half", from_deg=180.0,
                 help="The revolve from 180° to 360°: the z–r section faces "
                      "the camera"),
    "none": dict(label="None", from_deg=None,
                 help="The whole revolve, with no cut faces"),
}
DEFAULT_OPENING = "quarter"
# the side of a 3-D cut plane the 3-D view keeps, in menu order
CUT_KEEPS = {
    "below": dict(label="Below", sign="≤",
                  help="Keep the metal below the plane (lower coordinate)"),
    "above": dict(label="Above", sign="≥",
                  help="Keep the metal above the plane (higher coordinate)"),
}
DEFAULT_KEEP = "below"


def _plane_rects(E):
    """Rectangles covering each plane of a boolean (n_plane, n_b, n_c)
    array exactly: (plane, b0, b1, c0, c1), inclusive cell ranges. Runs
    along c, then equal runs on consecutive b rows merged."""
    n_p, n_b, n_c = E.shape
    row, s, e, _v = _runs(E.reshape(n_p * n_b, n_c).astype(np.int8))
    if row.size == 0:
        z = np.zeros(0, int)
        return z, z, z, z, z
    plane, b = row // n_b, row % n_b
    order = np.lexsort((b, e, s, plane))
    plane, b, s, e = plane[order], b[order], s[order], e[order]
    new = np.ones(plane.size, bool)
    new[1:] = ((plane[1:] != plane[:-1]) | (s[1:] != s[:-1])
               | (e[1:] != e[:-1]) | (b[1:] != b[:-1] + 1))
    start = np.flatnonzero(new)
    stop = np.r_[start[1:], plane.size] - 1
    return plane[start], b[start], b[stop], s[start], e[start] - 1


def _shift_empty(a, axis, step):
    """a moved by one cell along axis so each cell holds its neighbor on
    the `step` side (+1: the high side); cells past the edge are empty."""
    out = np.zeros_like(a)
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    if step > 0:
        src[axis], dst[axis] = slice(1, None), slice(None, -1)
    else:
        src[axis], dst[axis] = slice(None, -1), slice(1, None)
    out[tuple(dst)] = a[tuple(src)]
    return out


def _voxel_surface_halves(occ, offset, stride):
    """The exposed surface of one occupancy as quads and edges in
    half-pitch units from node 0 (pooled cell k of an axis covers nodes
    offset + k*stride to offset + (k+1)*stride - 1): quads (Q, 4, 3) int,
    edges (E, 2, 3) int. Coplanar exposed faces are merged into
    rectangles; an edge is where a face stops continuing in its plane (a
    crease or a rim), listed once."""
    def lo(k, ax):
        return 2 * (offset[ax] + k * stride) - 1

    def hi(k, ax):
        return 2 * (offset[ax] + (k + 1) * stride) - 1

    quads, edges = [], []
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        for side in (-1, 1):
            exposed = occ & ~_shift_empty(occ, a, side)
            E = np.moveaxis(exposed, (a, b, c), (0, 1, 2))
            p, b0, b1, c0, c1 = _plane_rects(E)
            if p.size:
                A = lo(p, a) if side < 0 else hi(p, a)
                B0, B1, C0, C1 = lo(b0, b), hi(b1, b), lo(c0, c), hi(c1, c)
                q = np.zeros((p.size, 4, 3), np.int64)
                for k, (bb, cc) in enumerate(((B0, C0), (B1, C0),
                                              (B1, C1), (B0, C1))):
                    q[:, k, a], q[:, k, b], q[:, k, c] = A, bb, cc
                quads.append(q)
            # rims: where a face stops continuing in its plane along one
            # in-plane axis (d), as runs along the other (t)
            for d, t in ((1, 2), (2, 1)):
                ax_d, ax_t = (b, c) if d == 1 else (c, b)
                for step in (-1, 1):
                    F = E & ~_shift_empty(E, d, step)
                    Ft = np.moveaxis(F, (0, d, t), (0, 1, 2))
                    n0, n1, n2 = Ft.shape
                    row, s, e, _v = _runs(Ft.reshape(n0 * n1, n2)
                                          .astype(np.int8))
                    if row.size == 0:
                        continue
                    pa, pd = row // n1, row % n1
                    seg = np.zeros((row.size, 2, 3), np.int64)
                    seg[:, :, a] = (lo(pa, a) if side < 0
                                    else hi(pa, a))[:, None]
                    seg[:, :, ax_d] = (lo(pd, ax_d) if step < 0
                                       else hi(pd, ax_d))[:, None]
                    seg[:, 0, ax_t] = lo(s, ax_t)
                    seg[:, 1, ax_t] = hi(e - 1, ax_t)
                    edges.append(seg)
    q = (np.concatenate(quads) if quads else np.zeros((0, 4, 3), np.int64))
    if edges:
        e = np.unique(np.concatenate(edges).reshape(-1, 6),
                      axis=0).reshape(-1, 2, 3)
    else:
        e = np.zeros((0, 2, 3), np.int64)
    return q, e


def _pool_any(occ, s):
    """Block-any pooling by stride s: a block with any metal is metal, so
    a thin feature survives."""
    if s <= 1:
        return occ
    a = np.pad(occ, [(0, (-n) % s) for n in occ.shape],
               constant_values=False)
    nx, ny, nz = (n // s for n in a.shape)
    return a.reshape(nx, s, ny, s, nz, s).any(axis=(1, 3, 5))


def _mesh_dict(pos, idx, tl, ed, el, dim):
    """Lists of parts -> one mesh: positions f4 (V, dim), index i4 (T, 3),
    tri_label i2 (T), edges f4 (E, 2, dim), edge_label i2 (E)."""
    def cat(parts, empty, dtype):
        return (np.concatenate(parts) if parts else empty).astype(dtype)
    return dict(
        positions=cat(pos, np.zeros((0, dim)), np.float32),
        index=cat(idx, np.zeros((0, 3)), np.int32),
        tri_label=cat(tl, np.zeros(0), np.int16),
        edges=cat(ed, np.zeros((0, 2, dim)), np.float32),
        edge_label=cat(el, np.zeros(0), np.int16))


def _quad_parts(P, nv):
    """Index rows for quads whose four corners are consecutive in P."""
    base = nv + 4 * np.arange(len(P) // 4)
    return [np.stack([base, base + 1, base + 2], 1),
            np.stack([base, base + 2, base + 3], 1)]


def _voxel_surface(labels, node0, h, stride):
    """The exposed surface of a 3-D label array at a pooling stride, each
    electrode on its own (over its bounding box, aligned to the stride)."""
    from scipy.ndimage import find_objects
    o = np.asarray(node0, float)
    pos, idx, tl, ed, el = [], [], [], [], []
    nv = 0
    for i, sl in enumerate(find_objects(labels), start=1):
        if sl is None:
            continue                    # an electrode with no node here
        start = [(x.start // stride) * stride for x in sl]
        crop = labels[tuple(slice(a, x.stop) for a, x in zip(start, sl))]
        q, e = _voxel_surface_halves(_pool_any(crop == i, stride), start,
                                     stride)
        if len(q):
            P = o + q.reshape(-1, 3) * (0.5 * h)
            pos.append(P)
            idx += _quad_parts(P, nv)
            tl.append(np.full(2 * len(q), i))
            nv += len(P)
        if len(e):
            ed.append(o + e * (0.5 * h))
            el.append(np.full(len(e), i))
    return _mesh_dict(pos, idx, tl, ed, el, dim=3)


def _surface_volume(grid, budget, cut=None, crop=None):
    """A 3-D deck's voxel surface within `budget` triangles: block-any
    pooled (the stride grown with the triangle count) until it fits, up
    to MAX_POOL_STRIDE. With a cut (cut_surface), the label cells on the
    kept side only, clipped at the plane and capped. `crop` (labels, node0,
    pitch) -> labels takes cells out before the surface is built (the
    whole assembly's quarter)."""
    lab, node0 = grid.display_labels()
    if crop is not None:
        lab = crop(lab, node0, grid.pitch_mm)
    if cut is not None:
        lab = _crop_labels(lab, cut)
    h = grid.pitch_mm
    stride = 1
    mesh = _voxel_surface(lab, node0, h, 1)
    first = len(mesh["index"])
    while len(mesh["index"]) > budget and stride < MAX_POOL_STRIDE:
        grow = int(np.ceil(stride * np.sqrt(len(mesh["index"]) / budget)))
        stride = min(MAX_POOL_STRIDE, max(stride + 1, grow))
        mesh = _voxel_surface(lab, node0, h, stride)
    n = len(mesh["index"])
    pooled = None
    if stride > 1:
        pooled = dict(
            what="voxel surface", stride=stride, faces_before=first,
            faces_after=n, pitch_mm=h, pooled_pitch_mm=h * stride,
            budget=budget,
            note=(f"surface pooled in blocks of {stride} x {stride} x "
                  f"{stride} nodes (a block with any metal draws whole): "
                  f"{n:,} of {first:,} triangles; labels at {h:g} mm, "
                  f"drawn at {h * stride:g} mm"
                  + ("" if n <= budget else
                     f"; still over the {budget:,}-triangle budget at the "
                     f"coarsest stride")))
    mesh.update(stamp=grid.stamp, caps=None, cutaway=None,
                note="the exposed faces of the label cells, coplanar "
                     "faces merged")
    if cut is not None:
        mesh = cut_surface(mesh, lab, node0, h, cut)
    return mesh, pooled


def _arc(deg0, deg1, n):
    return np.linspace(np.radians(deg0), np.radians(deg1), n + 1)


def _half_plane_edges(grid):
    """The r-z section's staircase in (z, r), clipped to r >= 0 (the half
    the revolve sweeps): (segments (K, 2, 2) float, labels (K))."""
    lab, node0 = grid.display_labels()
    h = grid.pitch_mm
    he = _cell_edges(node0[0] + np.arange(lab.shape[0]) * h, h)
    ve = _cell_edges(node0[1] + np.arange(lab.shape[1]) * h, h)
    seg, sl = staircase_edges(lab.T, he, ve)
    seg = seg.astype(float)
    keep = np.maximum(seg[:, 0, 1], seg[:, 1, 1]) > 0
    seg, sl = seg[keep], sl[keep]
    seg[:, :, 1] = np.maximum(seg[:, :, 1], 0.0)
    keep = ~np.all(seg[:, 0] == seg[:, 1], axis=1)
    return seg[keep], sl[keep]


def _half_plane_rects(grid):
    """Rectangles of each label over the half plane r >= 0 (the cut
    faces): {label: (z0, z1, r0, r1) arrays, mm}."""
    lab = grid.labels                                   # (nz, nr), r >= 0
    h = grid.pitch_mm
    out = {}
    for i in np.unique(lab):
        if i == 0:
            continue
        _p, b0, b1, c0, c1 = _plane_rects((lab == i).T[None])  # b r, c z
        out[int(i)] = ((c0 - 0.5) * h, (c1 + 0.5) * h,
                       np.maximum((b0 - 0.5) * h, 0.0), (b1 + 0.5) * h)
    return out


def _surface_revolved(grid, budget, opening=DEFAULT_OPENING):
    """An r-z deck's 3-D view: the section's staircase swept about the
    axis from the opening's from_deg (OPENINGS) to CUTAWAY_TO_DEG, with the
    two cut faces (caps) drawn as the section itself; the whole turn, with
    no caps, for opening 'none'. A point at axial z, radius r and angle t
    is (z, r cos t, r sin t) in the deck frame, t from +y toward +z. The
    sweep is coarsened to meet the budget, and says so."""
    if opening not in OPENINGS:
        raise ValueError(f"opening {opening!r}: one of {list(OPENINGS)}")
    from_deg = OPENINGS[opening]["from_deg"]
    capped = from_deg is not None
    start = from_deg if capped else 0.0
    seg, sl = _half_plane_edges(grid)
    rects = _half_plane_rects(grid) if capped else {}
    n_cap_tris = 4 * sum(len(r[0]) for r in rects.values())
    sweep = CUTAWAY_TO_DEG - start
    full = int(round(REVOLVE_SEGMENTS * sweep / 360.0))
    n = full
    if 2 * len(seg) * n + n_cap_tris > budget:
        n = max(MIN_CUTAWAY_SEGMENTS,
                int((budget - n_cap_tris) // max(2 * len(seg), 1)))
    th = _arc(start, CUTAWAY_TO_DEG, n)
    ct, st = np.cos(th), np.sin(th)
    pos, idx, tl, ed, el = [], [], [], [], []
    nv = 0
    j = np.arange(n)
    for ((z0, r0), (z1, r1)), lab_ in zip(seg, sl):
        pos.append(np.stack([np.r_[np.full(n + 1, z0), np.full(n + 1, z1)],
                             np.r_[r0 * ct, r1 * ct],
                             np.r_[r0 * st, r1 * st]], 1))
        a, b = nv + j, nv + n + 1 + j
        idx += [np.stack([a, b, b + 1], 1), np.stack([a, b + 1, a + 1], 1)]
        tl.append(np.full(2 * n, lab_))
        nv += 2 * (n + 1)
    # rims: an arc at every staircase corner off the axis
    corners = {}
    for (p0, p1), lab_ in zip(seg, sl):
        for z, r in (p0, p1):
            if r > 0:
                corners.setdefault(int(lab_), set()).add((float(z),
                                                          float(r)))
    for lab_, pts in sorted(corners.items()):
        for z, r in sorted(pts):
            arc = np.stack([np.full(n + 1, z), r * ct, r * st], 1)
            ed.append(np.stack([arc[:-1], arc[1:]], 1))
            el.append(np.full(n, lab_))
    surface = _mesh_dict(pos, idx, tl, ed, el, dim=3)
    # caps: the section on the two cut planes, outlined by its staircase
    cpos, cidx, ctl, ced, cel = [], [], [], [], []
    nv = 0
    for t in ((th[0], th[-1]) if capped else ()):
        c, s = np.cos(t), np.sin(t)
        for lab_, (z0, z1, r0, r1) in sorted(rects.items()):
            P = np.stack([np.stack([zz, rr * c, rr * s], 1)
                          for zz, rr in ((z0, r0), (z1, r0), (z1, r1),
                                         (z0, r1))], 1).reshape(-1, 3)
            cpos.append(P)
            cidx += _quad_parts(P, nv)
            ctl.append(np.full(2 * len(z0), lab_))
            nv += len(P)
        ced.append(np.stack([seg[:, :, 0], seg[:, :, 1] * c,
                             seg[:, :, 1] * s], 2))
        cel.append(sl)
    caps = None
    if capped:
        caps = _mesh_dict(cpos, cidx, ctl, ced, cel, dim=3)
        caps["note"] = CAPS_NOTE
    tris = len(surface["index"]) + (0 if caps is None else len(caps["index"]))
    pooled = None
    if n < full:
        pooled = dict(
            what="revolve", segments=n, segments_full=full,
            faces_before=2 * len(seg) * full + n_cap_tris,
            faces_after=tris, pitch_mm=grid.pitch_mm,
            pooled_pitch_mm=grid.pitch_mm, budget=budget,
            note=(f"the revolve drawn in {n} of {full} azimuthal steps over "
                  f"{sweep:g}°: {tris:,} triangles"
                  + ("" if tris <= budget else
                     f", still over the {budget:,}-triangle budget")))
    surface.update(stamp=grid.stamp, caps=caps,
                   cutaway=dict(about="x", from_deg=start,
                                to_deg=CUTAWAY_TO_DEG,
                                angle="from +y toward +z", opening=opening,
                                open_deg=[0.0, start] if capped else None),
                   note=(f"the section revolved about the axis, {sweep:g}° "
                         f"cutaway; the cut faces are the section itself"
                         if capped else
                         "the section revolved about the axis, the whole "
                         "turn (no opening, no cut faces)"))
    return surface, pooled


def _surface_extruded(spec, grid, budget, cut=None, crop=None):
    """A planar deck's 3-D view: its x-y section's staircase extruded over
    the declared axial extent, capped at both ends (SCHEMATIC: the 2-D
    solve saw no axial structure). The section is drawn in full; a
    section over the budget says so. With a cut on x or y (cut_surface),
    the section on the kept side only, clipped at the plane and capped.
    `crop` as _surface_volume's."""
    lab, node0 = grid.display_labels()
    if crop is not None:
        lab = crop(lab, node0, grid.pitch_mm)
    if cut is not None:
        lab = _crop_labels(lab, cut)
    h = grid.pitch_mm
    z0, z1 = _axial_extent(spec)
    img = lab.T                                         # rows y, cols x
    he = _cell_edges(node0[0] + np.arange(lab.shape[0]) * h, h)
    ve = _cell_edges(node0[1] + np.arange(lab.shape[1]) * h, h)
    seg, sl = staircase_edges(img, he, ve)
    seg = seg.astype(float)
    pos, idx, tl, ed, el = [], [], [], [], []
    nv = 0
    if len(seg):
        k = len(seg)
        P = np.stack([np.c_[seg[:, 0], np.full(k, z0)],
                      np.c_[seg[:, 1], np.full(k, z0)],
                      np.c_[seg[:, 1], np.full(k, z1)],
                      np.c_[seg[:, 0], np.full(k, z1)]], 1).reshape(-1, 3)
        pos.append(P)
        idx += _quad_parts(P, nv)
        tl.append(np.repeat(sl, 2))
        nv += len(P)
    for i in np.unique(lab):
        if i == 0:
            continue
        _p, b0, b1, c0, c1 = _plane_rects((img == i)[None])  # b y, c x
        xa, xb, ya, yb = he[c0], he[c1 + 1], ve[b0], ve[b1 + 1]
        for z in (z0, z1):
            zz = np.full(len(xa), z)
            P = np.stack([np.c_[xa, ya, zz], np.c_[xb, ya, zz],
                          np.c_[xb, yb, zz], np.c_[xa, yb, zz]],
                         1).reshape(-1, 3)
            pos.append(P)
            idx += _quad_parts(P, nv)
            tl.append(np.full(2 * len(xa), i))
            nv += len(P)
    for z in (z0, z1):
        ed.append(np.concatenate([seg, np.full(seg.shape[:2] + (1,), z)], 2))
        el.append(sl)
    for i in np.unique(sl):
        # the edges along z at the staircase's corners
        pts = np.unique(seg[sl == i].reshape(-1, 2), axis=0)
        ed.append(np.stack([np.c_[pts, np.full(len(pts), z0)],
                            np.c_[pts, np.full(len(pts), z1)]], 1))
        el.append(np.full(len(pts), i))
    mesh = _mesh_dict(pos, idx, tl, ed, el, dim=3)
    tris = len(mesh["index"])
    pooled = None
    if tris > budget:
        pooled = dict(what="extrusion", stride=1, faces_before=tris,
                      faces_after=tris, pitch_mm=h, pooled_pitch_mm=h,
                      budget=budget,
                      note=(f"the extruded section is {tris:,} triangles, "
                            f"over the {budget:,} budget; drawn in full"))
    mesh.update(stamp=SCHEMATIC, caps=None, cutaway=None,
                note=(f"the x-y section extruded over z = {z0:g} to {z1:g} "
                      f"mm (SCHEMATIC: the 2-D solve saw no axial "
                      f"structure)"))
    if cut is not None:
        mesh = cut_surface(mesh, lab, node0, h, cut, extrude=(z0, z1))
    return mesh, pooled


def surface_mesh(spec, grid: LabelGrid, face_budget=None, cut=None,
                 opening=DEFAULT_OPENING):
    """The 3-D view's surface for any deck kind, within face_budget
    triangles (DEFAULT_FACE_BUDGET when None): (mesh, pooled).

    mesh: positions f4 (V, 3) in the deck frame (mm), index i4 (T, 3),
    tri_label i2 (T), edges f4 (E, 2, 3), edge_label i2 (E); caps (the
    cut faces, the same fields: the section at the cut, or None); cutaway
    (the r-z sweep, or None); cut (the 3-D cut, or None); stamp; note.
    Triangles are not wound consistently: draw both sides. pooled: what
    was coarsened to meet the budget, with both pitches and the triangle
    counts, or None. `cut` (cut_surface: axis, node, at_mm, keep) cuts a
    3-D or planar deck's surface; `opening` (OPENINGS) is an r-z deck's."""
    budget = int(DEFAULT_FACE_BUDGET if face_budget is None else face_budget)
    if budget < 1:
        raise ValueError(f"face_budget must be at least 1, got {budget}")
    kind = grid.kind
    if cut is not None and kind == "rz":
        raise ValueError("an r-z deck's 3-D view takes an opening, not a "
                         "cut plane")
    if opening != DEFAULT_OPENING and kind != "rz":
        raise ValueError(f"opening {opening!r} applies to r-z decks; this "
                         f"deck is {kind}")
    if kind == "volume":
        mesh, pooled = _surface_volume(grid, budget, cut)
    elif kind == "rz":
        mesh, pooled = _surface_revolved(grid, budget, opening)
    elif kind == "planar":
        if _axial_extent(spec) is None:
            raise ValueError("a planar deck with no declared axial extent "
                             "has no 3-D view")
        mesh, pooled = _surface_extruded(spec, grid, budget, cut)
    else:
        raise ValueError(f"no 3-D surface for deck kind {kind!r}")
    mesh.setdefault("cut", None)
    mesh["feature_edges"] = feature_edges(mesh)
    return mesh, pooled


def feature_edges(mesh) -> dict:
    """Each 3-D body's feature edges, as the view draws the metal with no
    fill (Outline only): the surface's own edges (edges, where a face stops
    continuing in its plane: creases and rims, each labeled by its
    electrode in edge_label) and, on an r-z cutaway, the section on the two
    cut faces (caps edges). Returns bodies (every electrode with a
    triangle: label, n_edges on the surface, n_cap_edges), n_edges in
    all, bare (the labels of bodies with triangles and no edge, which
    Outline only cannot show) and the note a front end shows."""
    caps = mesh.get("caps")
    tri = [np.asarray(mesh["tri_label"])]
    if caps is not None:
        tri.append(np.asarray(caps["tri_label"]))
    labels = np.unique(np.concatenate(tri))
    surf = np.asarray(mesh["edge_label"])
    cap = (np.asarray(caps["edge_label"]) if caps is not None
           else np.zeros(0, np.int16))
    bodies = [dict(label=int(i), n_edges=int((surf == i).sum()),
                   n_cap_edges=int((cap == i).sum())) for i in labels]
    bare = [b["label"] for b in bodies
            if b["n_edges"] + b["n_cap_edges"] == 0]
    note = ("outline only: each body's feature edges (where a face stops "
            "continuing in its plane"
            + ("; the section on the two cut faces" if caps is not None
               else "") + "), no fill")
    if bare:
        note += (f"; {len(bare)} body(ies) have no edge to draw: "
                 f"{', '.join(map(str, bare))}")
    return dict(bodies=bodies, n_edges=int(surf.size + cap.size), bare=bare,
                note=note)


END_ON_STACKED = "the end-on view stacks every axial node"


def end_on_hover(lab, node) -> dict:
    """What hover over an r-z end-on view names, in its words: the
    radius's name, every electrode label in axial order (by its first
    axial node; the order a hover lists the rings under the pointer in),
    and, when the view stacks every axial node, the note saying so (None
    at one node)."""
    first = {}
    for i in np.unique(lab):
        if i:
            first[int(i)] = int(np.nonzero((lab == i).any(axis=1))[0][0])
    return dict(radius="r",
                axial_order=sorted(first, key=lambda i: (first[i], i)),
                note=END_ON_STACKED if node is None else None)


def rz_end_on(grid: LabelGrid, node: int | None = None) -> dict:
    """An r-z deck's end-on view: each electrode's radial extent (over
    every axial node, or at one axial node) as rings about the axis, as a
    2-D mesh in the view's (x, y), the deck's (y, z): positions f4 (V,
    2), index i4 (T, 3), tri_label i2 (T), the ring circles as closed
    runs (runs, run_offsets, run_label; as outline_runs), extent_mm, and
    what a hover names (hover: end_on_hover). A
    node at radius j h owns [(j - 1/2) h, (j + 1/2) h], the axis node
    [0, h/2]. Projected (node None), rings of different electrodes at one
    radius overlap; at one node (the view's axial cut) each ring of cells
    is that node's own label."""
    lab = grid.labels if node is None else grid.labels[int(node)][None, :]
    h = grid.pitch_mm
    n = REVOLVE_SEGMENTS
    th = _arc(0.0, 360.0, n)
    ct, st = np.cos(th), np.sin(th)
    pos, idx, tl, runs, run_label = [], [], [], [], []
    nv = 0
    j = np.arange(n)
    for i in np.unique(lab):
        if i == 0:
            continue
        _r, s, e, _v = _runs((lab == i).any(axis=0).astype(np.int8)[None])
        for j0, j1 in zip(s, e - 1):
            r_in, r_out = max((j0 - 0.5) * h, 0.0), (j1 + 0.5) * h
            pos.append(np.stack([np.r_[r_in * ct, r_out * ct],
                                 np.r_[r_in * st, r_out * st]], 1))
            a, b = nv + j, nv + n + 1 + j
            idx += [np.stack([a, b, b + 1], 1),
                    np.stack([a, b + 1, a + 1], 1)]
            tl.append(np.full(2 * n, i))
            nv += 2 * (n + 1)
            for r in ((r_in, r_out) if r_in > 0 else (r_out,)):
                c = np.stack([r * ct, r * st], 1)
                c[-1] = c[0]                # closed: the last is the first
                runs.append(c)
                run_label.append(i)
    mesh = _mesh_dict(pos, idx, tl, [], [], dim=2)
    for k in ("edges", "edge_label"):
        del mesh[k]                     # the outlines are the runs
    r = (lab.shape[1] - 0.5) * h
    mesh.update(hover=end_on_hover(lab, node))
    mesh.update(kind="mesh", extent_mm=[-r, r, -r, r],
                runs=(np.concatenate(runs) if runs else np.zeros((0, 2))
                      ).astype(np.float32),
                run_offsets=np.r_[0, np.cumsum([len(c) for c in runs])
                                  ].astype(np.int32),
                run_label=np.asarray(run_label, np.int16))
    return mesh


# ----------------------------------------------------------------- 3-D cuts
# A capped cut plane through a 3-D or planar deck's 3-D
# view at a node of one deck axis: the label cells on the kept side, the
# cut node's own cells ending at the node, so the cap, the section at that
# node, lies on the plane. The cap is exactly what the section view at that
# node draws: its cells in the metal, its staircase in each electrode's
# drive color. Caps are never pooled.
CAPS_NOTE = ("the cut faces: the section itself, as every 2-D section draws "
             "it (the metal, each electrode's staircase in its drive color)")


def cut_text(name: str, keep: str, at_mm: float, node: int) -> str:
    """A 3-D cut as a person reads it, e.g. 'z ≤ 3 mm (node 6)'."""
    return f"{name} {CUT_KEEPS[keep]['sign']} {at_mm:g} mm (node {int(node)})"


def _crop_labels(lab, cut):
    """The display labels with every node past the cut node, on the side
    not kept, set to vacuum."""
    ax = _DECK_AXIS[cut["axis"]]
    k = int(cut["node"])
    if not 0 <= k < lab.shape[ax]:
        raise ValueError(f"cut node {k} is outside 0..{lab.shape[ax] - 1} "
                         f"on {cut['axis']}")
    if cut["keep"] not in CUT_KEEPS:
        raise ValueError(f"keep {cut['keep']!r}: one of {list(CUT_KEEPS)}")
    out = np.array(lab, copy=True)
    sl = [slice(None)] * out.ndim
    sl[ax] = slice(k + 1, None) if cut["keep"] == "below" else slice(None, k)
    out[tuple(sl)] = 0
    return out


def _section_on_plane(img, he, ve, put):
    """A label image (rows on the vertical axis) as a mesh on a plane:
    each label's cells as rectangles (merged) and its staircase edges,
    labeled; `put` places (N, 2) [h, v] points in the deck frame."""
    pos, idx, tl = [], [], []
    nv = 0
    for i in np.unique(img):
        if i == 0:
            continue
        _p, b0, b1, c0, c1 = _plane_rects((img == i)[None])    # b v, c h
        ha, hb, va, vb = he[c0], he[c1 + 1], ve[b0], ve[b1 + 1]
        corners = np.stack([np.c_[ha, va], np.c_[hb, va], np.c_[hb, vb],
                            np.c_[ha, vb]], 1).reshape(-1, 2)
        P = put(corners)
        pos.append(P)
        idx += _quad_parts(P, nv)
        tl.append(np.full(2 * len(ha), i))
        nv += len(P)
    seg, sl = staircase_edges(img, he, ve)
    ed = [put(seg.reshape(-1, 2).astype(float)).reshape(-1, 2, 3)]
    return _mesh_dict(pos, idx, tl, ed, [sl], dim=3)


def cut_surface(mesh, lab, node0, h, cut, extrude=None):
    """A surface built from cropped labels (_crop_labels), clipped at the
    cut plane and capped: every vertex past the plane moved onto it (the
    cut node's cells end at the node), the triangles and edges that then
    lie in the plane dropped, and `caps` the section at the cut node on
    the plane (_section_on_plane). `extrude` (z0, z1): a planar deck's
    extrusion, whose section at an x or y node is one line of cells drawn
    over the extrusion's depth."""
    ax = _DECK_AXIS[cut["axis"]]
    k = int(cut["node"])
    at = float(node0[ax]) + k * h
    a32 = np.float32(at)
    P = np.array(mesh["positions"], np.float32, copy=True)
    E = np.array(mesh["edges"], np.float32, copy=True)
    clip = np.minimum if cut["keep"] == "below" else np.maximum
    P[:, ax] = clip(P[:, ax], a32)
    E[:, :, ax] = clip(E[:, :, ax], a32)
    on = P[:, ax] == a32
    idx = np.asarray(mesh["index"])
    keep_t = ~on[idx].all(axis=1)
    keep_e = ~(E[:, :, ax] == a32).all(axis=1)

    def edges_of(i):
        return _cell_edges(node0[i] + np.arange(lab.shape[i]) * h, h)

    sl = np.take(lab, k, axis=ax)
    if extrude is None:
        p, q = [i for i in range(3) if i != ax]
        img, he, ve = sl.T, edges_of(p), edges_of(q)
    else:
        if ax == 2:
            raise ValueError("a planar deck's 3-D view is cut on x or y: its "
                             "section has no z structure to cut")
        p, q = 1 - ax, 2
        img, he, ve = sl[None, :], edges_of(p), np.asarray(extrude, float)

    def put(hv):
        out = np.zeros((len(hv), 3))
        out[:, ax] = at
        out[:, p] = hv[:, 0]
        out[:, q] = hv[:, 1]
        return out

    caps = _section_on_plane(img, he, ve, put)
    caps["note"] = CAPS_NOTE
    name = cut["axis"]
    out = dict(mesh, positions=P, index=idx[keep_t],
               tri_label=np.asarray(mesh["tri_label"])[keep_t],
               edges=E[keep_e],
               edge_label=np.asarray(mesh["edge_label"])[keep_e], caps=caps,
               cut=dict(axis=name, node=k, at_mm=at, keep=cut["keep"],
                        text=cut_text(name, cut["keep"], at, k)))
    out["note"] = (f"{mesh['note']}; kept {cut_text(name, cut['keep'], at, k)}"
                   f", capped with the section at that node")
    return out


# ---------------------------------------------------------------- capture
# view.capture's default resolution: a picture for a screen, a report page
# or an MCP client (viz_core.DEFAULT_DPI, 300, is the print default)
CAPTURE_DPI = 150
# the most view.capture draws at: 4x the print default. The raster grows with
# dpi squared, so above it one request can hold the server for minutes and
# ask for tens of GB
CAPTURE_DPI_MAX = 1200


# ------------------------------------------------------------------ paths
# what one view.paths result carries at most by default: 1,000,000 points
# (12 MB of float32 positions; 2,000 ions of 500 records draw in full) and
# 5,000 paths. They bound the transfer, not the GPU.
DEFAULT_MAX_POINTS = 1_000_000
DEFAULT_MAX_PATHS = 5_000


def _ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def path_decimation(lengths, max_points=DEFAULT_MAX_POINTS,
                    max_paths=DEFAULT_MAX_PATHS) -> dict:
    """Which ions and which of their records a path drawing sends, by the
    one rule, stated:

      1. more than max_paths paths: every j-th ion in ion order,
         j = ceil(n / max_paths);
      2. every record when the kept paths' records fit max_points;
      3. otherwise a uniform record stride k on every path, the first and
         the last record always kept (the last is where the ion ended),
         k = the smallest stride from ceil(total / max_points) up that
         fits.

    lengths: records per path, in ion order (0: a path with no records,
    which draws nothing). Returns paths (the kept path positions in
    `lengths`), records (one index array per kept path), path_stride (j),
    stride (k), first_and_last_kept, points_total, points_sent,
    paths_total, paths_sent, max_points, max_paths, path_rule and note.
    Refuses limits below 1, and a max_points too small to hold the first
    and last record of every path drawn."""
    lengths = np.asarray(lengths, dtype=np.int64)
    max_points, max_paths = int(max_points), int(max_paths)
    if max_points < 1 or max_paths < 1:
        raise ValueError(f"max_points and max_paths must be at least 1, got "
                         f"{max_points} and {max_paths}")
    n = len(lengths)
    j = max(1, int(np.ceil(n / max_paths)))
    paths = np.arange(0, n, j)
    kept = lengths[paths]
    total = int(lengths.sum())
    sub = int(kept.sum())

    def sent(k):
        tail = (kept > 0) & ((kept - 1) % k != 0)
        return int((-(-kept // k)).sum() + tail.sum())

    k = 1
    if sub > max_points:
        floor = int(np.minimum(kept, 2).sum())
        if floor > max_points:
            raise ValueError(f"max_points {max_points:,} cannot hold the first "
                             f"and last record of the {len(paths):,} paths "
                             f"drawn ({floor:,} points); raise max_points or "
                             f"lower max_paths")
        k = int(np.ceil(sub / max_points))
        while sent(k) > max_points:
            k += 1
    records = []
    for L in kept:
        idx = np.arange(0, L, k)
        if L and idx[-1] != L - 1:
            idx = np.append(idx, L - 1)
        records.append(idx)
    points = sum(len(r) for r in records)
    path_rule = ("every path" if j == 1 else
                 f"every {_ordinal(j)} ion in ion order: {len(paths):,} of "
                 f"{n:,} paths")
    rec_rule = ("every record" if k == 1 else
                f"every {_ordinal(k)} record; first and last kept")
    return dict(paths=paths, records=records, path_stride=j, stride=k,
                first_and_last_kept=True, points_total=total,
                points_sent=points, paths_total=n, paths_sent=len(paths),
                max_points=max_points, max_paths=max_paths,
                path_rule=path_rule,
                note=f"{points:,} of {total:,} points ({rec_rule}); "
                     f"{path_rule}",
                rule=(f"Every record is sent while a run fits "
                      f"{max_points:,} points; past that, every k-th record "
                      f"of each path with its first and last kept, and "
                      f"every j-th ion past {max_paths:,} paths. The note "
                      f"says which."))


def live_path_decimation(lengths, places, total,
                         max_points=DEFAULT_MAX_POINTS,
                         max_paths=DEFAULT_MAX_PATHS) -> dict:
    """path_decimation for a batch of a flight that is still running, so
    the live paths are the ones the stored run will draw:

      1. the ion rule is the stored run's, with j = ceil(total / max_paths)
         from the flight's ion count, known when it starts: an ion is kept
         when its place in the flight's ion order is a multiple of j;
      2. the batch's kept ions take their share of max_points (max_points
         times the batch's kept ions over the flight's kept ions, rounded
         up), and within it the record rule of path_decimation applies:
         every record when they fit, else every k-th with the first and
         last kept.

    lengths: records per ion of the batch; places: each ion's place in the
    flight's ion order (0 to total - 1). Returns path_decimation's keys
    (paths: positions in `lengths`) with the counts and note of the batch,
    the batch's point share (batch_points) and the live rule. Refuses what
    path_decimation refuses, and places that
    do not match lengths or lie outside the flight."""
    lengths = np.asarray(lengths, dtype=np.int64)
    places = np.asarray(places, dtype=np.int64)
    total, max_points, max_paths = int(total), int(max_points), int(max_paths)
    if max_points < 1 or max_paths < 1:
        raise ValueError(f"max_points and max_paths must be at least 1, got "
                         f"{max_points} and {max_paths}")
    if places.shape != lengths.shape:
        raise ValueError(f"{len(places)} places for {len(lengths)} ions")
    if len(places) and (places.min() < 0 or places.max() >= total):
        raise ValueError(f"an ion's place is outside the flight's 0 to "
                         f"{total - 1}")
    j = max(1, int(np.ceil(total / max_paths)))
    keep = np.flatnonzero(places % j == 0)
    flight_kept = len(range(0, total, j))
    share = max(1, int(np.ceil(max_points * len(keep) / flight_kept))) \
        if flight_kept else 1
    sub = path_decimation(lengths[keep], share, max(1, len(keep)))
    k = sub["stride"]
    path_rule = ("every path" if j == 1 else
                 f"every {_ordinal(j)} ion in ion order: {flight_kept:,} of "
                 f"{total:,} paths when the run lands")
    rec_rule = ("every record" if k == 1 else
                f"every {_ordinal(k)} record; first and last kept")
    return dict(sub, paths=keep[sub["paths"]], path_stride=j,
                paths_total=len(lengths), paths_sent=len(keep),
                max_points=max_points, max_paths=max_paths,
                path_rule=path_rule, batch_points=share,
                note=f"{sub['points_sent']:,} of {sub['points_total']:,} "
                     f"points of this batch ({rec_rule}); {path_rule}",
                rule=(f"Live paths are thinned as the stored run will "
                           f"be: every j-th ion of the flight's {total:,} "
                           f"past {max_paths:,} paths, j known when it "
                           f"starts; each batch takes its share of "
                           f"{max_points:,} points."))


def end_records(lengths) -> dict:
    """path_decimation's answer for the end marks of every ion: each path
    with records sends only its last record (where the ion ended), none
    thinned. lengths: records per path, in ion order."""
    lengths = np.asarray(lengths, dtype=np.int64)
    paths = np.flatnonzero(lengths > 0)
    records = [np.array([int(lengths[p]) - 1]) for p in paths]
    n = len(lengths)
    return dict(paths=paths, records=records, path_stride=1, stride=None,
                first_and_last_kept=False, points_total=int(lengths.sum()),
                points_sent=len(paths), paths_total=n, paths_sent=len(paths),
                path_rule="every ion's end",
                note=(f"the end of each of {len(paths):,} ions, none "
                      f"thinned"),
                rule=("End marks: the last record of every ion that "
                      "recorded one, none thinned."))


# ------------------------------------------------------- the whole assembly
# The View's Show on an assembly: the whole assembly in the world
# frame, or one stage in its own frame. The whole assembly draws each
# stage's own section (its labels as that stage's view draws them, never
# resampled or blended across stages) placed by the stage's declared pose,
# each seam dashed at its declared exit (world coordinates), and the
# assembly flight's paths, which staged_flight records in world
# coordinates. Placement is exact only where a pose moves a section without
# turning it out of the drawn plane; anything else is refused with the
# reason, never placed by inference. The 3-D view draws the whole
# assembly for any declared poses: each stage's
# own 3-D surface in its deck frame with the matrix that places it in the
# world (staged_flight.stage_deck_to_world, the frame the flight's paths
# are in), the seams and stations as world outlines.
SUBJECT_ASSEMBLY = "assembly"
SHOW_LABEL = "Show"
SHOW_HELP = ("What the View draws: the whole assembly in the world frame, "
             "or one stage in its own frame. The stage being edited does "
             "not change.")


def show_choices(names) -> list:
    """The View's Show choices on an assembly whose stages are `names`, in
    flight order: the whole assembly, then each stage by number and name
    (the subject the view commands take, and its label)."""
    return ([dict(id=SUBJECT_ASSEMBLY, label="Whole assembly")]
            + [dict(id=n, label=f"{k + 1} {n}") for k, n in enumerate(names)])


ASSEMBLY_VIEW = RADIAL_VIEW
ASSEMBLY_KIND = "rz"
# what the whole assembly does not draw, in the words a front end shows
# where the tool would be (the whole assembly draws metal, seams and paths
# only)
ASSEMBLY_NOT_DRAWN = dict(
    views=("the end-on view draws one stage at a time: seen along the "
           "axis, the stages lie over one another (View › Show › a stage)"),
    field=("the whole assembly draws no field: each stage's field is its "
           "own and is never joined across a seam; Show one stage to draw "
           "its field"),
    density=("the whole assembly draws the assembly flight's paths; a path "
             "density is binned on one stage's cells (Show one stage)"),
    probe=("the whole assembly has no one field under the pointer: each "
           "stage's field is its own; Show one stage to read a point"),
    cut=("a section's cut and an r-z end-on cut are one stage's (Show one "
         "stage); the whole assembly is cut by one plane in the world "
         "frame (cut3d), or by the quarter opening (opening), every stage "
         "alike"))


# what the whole assembly's capture (view.capture, the static renderer)
# draws of the metal, where the View draws the viewer's Draw and Colors
ASSEMBLY_CAPTURE_METAL = ("the capture of the whole assembly draws each "
                          "stage's solved metal, outlined by its solver "
                          "grid; the View draws the Draw and Colors chosen "
                          "(Show one stage to capture them)")
# why the whole assembly draws no Design overlay (Show's toggle under Draw ›
# As solved): a stage's Design outlines are drawn on that stage
ASSEMBLY_DESIGN_OVERLAY_WHY = ("the whole assembly draws no Design outlines "
                               "over its solved metal: Draw › As designed "
                               "draws each stage's declared shapes, and a "
                               "stage's Design outlines are drawn on that "
                               "stage (Show one stage)")
# the Colors menu's foot on the whole assembly (on a deck: the tokens'
# paths.metal.colors.foot)
ASSEMBLY_COLORS_FOOT = ("Every choice fills each electrode of every stage; "
                        "its edge stays in the axis ink. DC voltage: one "
                        "scale over every stage, so the same color is the "
                        "same voltage across a seam. Each electrode: each "
                        "stage its own eight, in its own order. Groups and "
                        "your colors are keyed by stage.")


def _pose_parts(pose) -> tuple:
    """(offset [x, y, z] mm, rot_deg or None) of a stage's declared pose
    block, as staged_flight reads it (offset_mm; rot_deg all zero is no
    rotation)."""
    pose = pose or {}
    off = [float(v) for v in (list(pose.get("offset_mm") or [])
                              + [0.0, 0.0, 0.0])[:3]]
    rot = pose.get("rot_deg")
    if rot is not None and not any(abs(float(r)) > 0.0 for r in rot):
        rot = None
    return off, rot


def assembly_placement(stages) -> dict:
    """How the whole assembly's axial section places each stage, or
    ValueError with the reason it cannot (worded to follow "the sections
    are not drawn: "). stages: [(name, kind, pose)] in flight order (kind:
    deck_kind; pose: the document's pose block).

    Drawn: every stage an r-z deck (the axial section, ASSEMBLY_VIEW, on
    one shared axis), each posed by a translation along that axis only
    (offset_mm [dx, 0, 0], no rotation), so a stage's own section is placed
    by adding dx to its axial coordinates: exact, nothing resampled.
    Refused: stages of different kinds (one frame would draw one stage's
    section in another's by inference), any other kind (a planar or 3-D
    stage's section is a cut whose world plane the axial section does not
    draw),
    a rotation, and an r-z stage off the shared axis (its section is not in
    the drawn plane, and r about the world axis is not its r).

    Returns kind, view and offsets {name: [dx, dy, dz]}."""
    if not stages:
        raise ValueError("the assembly has no stages to draw")
    kinds = {name: kind for name, kind, _pose in stages}
    if len(set(kinds.values())) > 1:
        said = ", ".join(f"{n}: {k}" for n, k in kinds.items())
        raise ValueError(f"the stages are of different kinds ({said}), and "
                         f"one section would draw one stage's section in "
                         f"another's by inference")
    kind = stages[0][1]
    if kind != ASSEMBLY_KIND:
        raise ValueError(f"an axial section is drawn for r-z stages on one "
                         f"axis, and this assembly's stages are {kind}")
    offsets = {}
    for name, _kind, pose in stages:
        off, rot = _pose_parts(pose)
        if rot is not None:
            raise ValueError(f"stage {name!r} is posed with a rotation "
                             f"(rot_deg {list(rot)}), and the section places "
                             f"stages by a translation along the axis only: "
                             f"a turned section is not placed by inference")
        if off[1] != 0.0 or off[2] != 0.0:
            raise ValueError(f"stage {name!r} is posed off the shared axis "
                             f"(offset_mm {off}), so its section is not in "
                             f"the drawn plane")
        offsets[name] = off
    return dict(kind=kind, view=ASSEMBLY_VIEW, offsets=offsets)


def place_section(sec: dict, view: dict, offset) -> dict:
    """A stage's section (section_cells) placed in the world by its pose's
    translation: the extent and the outline runs moved by the offset along
    the view's horizontal and vertical deck axes. The labels are the
    stage's own, untouched."""
    dh = float(offset[_DECK_AXIS[view["h_axis"]["deck_axis"]]])
    dv = float(offset[_DECK_AXIS[view["v_axis"]["deck_axis"]]])
    out = dict(sec)
    e = sec["extent_mm"]
    out["extent_mm"] = [float(e[0]) + dh, float(e[1]) + dh,
                        float(e[2]) + dv, float(e[3]) + dv]
    runs = np.asarray(sec["runs"], dtype=np.float32)
    if runs.size:
        runs = runs + np.asarray([dh, dv], dtype=np.float32)
    out["runs"] = runs.astype(np.float32)
    return out


def place_stations(stations: list, offset, owner: str) -> list:
    """A stage's stations (view.scene marks) in the world: each plane moved
    by the offset along its axis, its window by the offset along the
    window's axes, named with its stage."""
    out = []
    for st in stations:
        out.append(dict(st, name=f"{owner} › {st['name']}",
                        pos_mm=float(st["pos_mm"])
                        + float(offset[_DECK_AXIS[st["axis"]]]),
                        window={a: [float(lo) + float(offset[_DECK_AXIS[a]]),
                                    float(hi) + float(offset[_DECK_AXIS[a]])]
                                for a, (lo, hi) in st["window"].items()}))
    return out


# ------------------------------------------------- the whole assembly in 3-D
# The whole assembly's 3-D view note, in its header (view.scene's views).
ASSEMBLY_3D_NOTE = ("each stage's metal as its own 3-D view draws it, placed "
                    "by its declared pose, never resampled · the seams "
                    "dashed at the declared exits · the assembly flight's "
                    "paths in world coordinates")


def sections_not_drawn(why: str) -> str:
    """The reason a whole assembly's section or end-on tile is not drawn
    when the assembly has no axial section (assembly_placement's refusal,
    `why`)."""
    return (f"the whole assembly is drawn in 3-D only: its sections are not "
            f"drawn because {why}; the sections and the end-on view draw "
            f"one stage at a time (View › Show › a stage)")


def world_axial(kind: str, matrix) -> str:
    """The world axis nearest a stage's own axis (its axial deck axis,
    axial_row) turned by its pose matrix (4 x 4): the axis the whole
    assembly's 3-D view runs left to right."""
    e = np.zeros(3)
    e[_DECK_AXIS[axial_row(kind).deck_axis]] = 1.0
    d = np.asarray(matrix, float)[:3, :3] @ e
    return "xyz"[int(np.argmax(np.abs(d)))]


def world_rows(axial: str) -> tuple:
    """The whole assembly's view rows in the world frame when it has no
    axial section: the two sections through the world axis `axial` and the
    end-on view across it (none drawn: their tiles state why), and the
    3-D view. With axial z they are the 3-D deck table's rows."""
    b, c = {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}[axial]
    A = AxisRow(axial, axial, axial, axial=True)
    B, C = AxisRow(b, b, b), AxisRow(c, c, c)
    return (ViewRow(f"{axial}{b}", f"{axial}–{b}", "section", A, B),
            ViewRow(f"{axial}{c}", f"{axial}–{c}", "section", A, C),
            ViewRow(f"{b}{c}", f"{b}–{c} end-on", "end-on", B, C),
            ViewRow("3d", "3-D", "3d", None, None))


def deck_box(spec, grid: LabelGrid) -> list:
    """The deck-frame box [x0, x1, y0, y1, z0, z1] (mm) of what a stage's
    3-D view spans: the label cells on a 3-D deck; on an r-z deck its
    axial cells and the revolved reach on y and z; on a planar deck its x-y
    cells over the declared axial extent (refused without one)."""
    lab, node0 = grid.display_labels()
    h = grid.pitch_mm
    lo = [float(node0[i]) - h / 2 for i in range(lab.ndim)]
    hi = [float(node0[i]) + (lab.shape[i] - 0.5) * h
          for i in range(lab.ndim)]
    kind = grid.kind
    if kind == "volume":
        return [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]
    if kind == "rz":
        r = hi[1]
        return [lo[0], hi[0], -r, r, -r, r]
    if kind == "planar":
        ext = _axial_extent(spec)
        if ext is None:
            raise ValueError("a planar deck with no declared axial extent "
                             "has no 3-D view")
        return [lo[0], hi[0], lo[1], hi[1], ext[0], ext[1]]
    raise ValueError(f"no 3-D box for deck kind {kind!r}")


def _box_corners(box) -> np.ndarray:
    return np.array([[x, y, z] for x in box[0:2] for y in box[2:4]
                     for z in box[4:6]], float)


def apply_matrix(matrix, pts) -> np.ndarray:
    """Points (N, 3) mm moved by a 4 x 4 rigid matrix (rotation and
    translation): M[:3, :3] @ p + M[:3, 3] for each."""
    M = np.asarray(matrix, float)
    return np.asarray(pts, float) @ M[:3, :3].T + M[:3, 3]


def invert_rigid(matrix) -> np.ndarray:
    """The inverse of a 4 x 4 rigid matrix: R^T and -R^T t (exact for a
    rotation, no general inverse)."""
    M = np.asarray(matrix, float)
    out = np.eye(4)
    out[:3, :3] = M[:3, :3].T
    out[:3, 3] = -M[:3, :3].T @ M[:3, 3]
    return out


def world_box(box, matrix) -> list:
    """The world box of a deck-frame box placed by a 4 x 4 matrix: the
    axis-aligned extent of its eight corners mapped."""
    w = apply_matrix(matrix, _box_corners(box))
    lo, hi = w.min(axis=0), w.max(axis=0)
    return [float(lo[0]), float(hi[0]), float(lo[1]), float(hi[1]),
            float(lo[2]), float(hi[2])]


def union_box(boxes) -> list:
    """The smallest box holding every box [x0, x1, y0, y1, z0, z1]."""
    return [float(f(b[k] for b in boxes))
            for k, f in zip(range(6), (min, max) * 3)]


def plane_outline(axis: str, at: float, box) -> list:
    """The closed outline (four points, mm) of the plane normal to `axis`
    at `at`, over `box` on the other two axes."""
    i = _DECK_AXIS[axis]
    p, q = [k for k in range(3) if k != i]
    out = []
    for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
        pt = [0.0, 0.0, 0.0]
        pt[i] = float(at)
        pt[p] = float(box[2 * p + u])
        pt[q] = float(box[2 * q + v])
        out.append(pt)
    return out


def station_outline(st: dict, box, matrix) -> list:
    """A stage's station (view.scene marks: its deck axis, position and
    window) as a closed world outline: the plane over its window, or over
    the stage's deck box on an axis the window leaves open, placed by the
    stage's matrix."""
    b = list(box)
    for a, (lo, hi) in st["window"].items():
        b[2 * _DECK_AXIS[a]], b[2 * _DECK_AXIS[a] + 1] = float(lo), float(hi)
    pts = plane_outline(st["axis"], st["pos_mm"], b)
    return [[float(v) for v in p] for p in apply_matrix(matrix, pts)]


def matrix_list(matrix) -> list:
    """A 4 x 4 matrix as the rows a front end reads (row-major)."""
    return [[float(v) for v in row] for row in np.asarray(matrix, float)]


# ------------------------------------------- the whole assembly's 3-D cut
# One cut routine for the whole assembly's 3-D view, in the world frame
# (the Cut menu's cut, asked for on the whole assembly by name): one plane,
# or the quarter about the assembly's axis (ASSEMBLY_OPENINGS). Each stage
# the cut crosses is cut in its own frame (the plane mapped into its deck
# frame by the inverse of its matrix): a 3-D or planar stage by its own 3-D
# cut (cut_surface, at its own nearest node), capped with its own section
# there; an r-z stage revolved the whole turn and then cut
# (assembly_metal.revolved_surface, or its declared bodies trimmed), capped
# with its own section; a stage wholly on the kept side is drawn whole, and
# one wholly on the other side is not drawn. The position steps through
# the nodes of the finest stage that steps the axis, carried across the
# world box.
ASSEMBLY_CUT_NOTE = ("One plane through the whole assembly, in the world "
                     "frame: every stage it crosses is cut in its own frame "
                     "at its own nearest node and capped with its own "
                     "section there, an r-z stage revolved the whole turn "
                     "and then cut. The opening cuts every stage the same "
                     "way, about the assembly's axis. A stage wholly on the "
                     "side cut away is not drawn. Drag the plane's handle in "
                     "the 3-D view; it snaps to the finest stage's nodes, "
                     "and the engine cuts on release. Comma and period step "
                     "it one node. Paths stay whole: the cut removes metal, "
                     "not paths.")
# the whole assembly's openings (the Cut menu's Opening row), in menu
# order: none, or the quarter between the two world planes through the
# assembly's axis (ASSEMBLY_QUARTER_ABOUT), cut away from every stage; Half
# is the plane at the axis, so it has no row of its own
ASSEMBLY_OPENINGS = {
    "none": dict(label="None", help="No opening: the plane, or every stage "
                                    "whole"),
    "quarter": dict(label="Quarter · every stage",
                    help="Two world planes through the assembly's axis: the "
                         "quarter between them cut away from every stage, "
                         "each capped with its own sections"),
}
ASSEMBLY_OPENING_DEFAULT = "none"
# where the whole assembly's quarter is (a named default, every assembly):
# the quarter on the + side of both world axes across its axis, about the
# axis of its first stage as its pose places it (that stage's own axial
# axis through its own transverse zero)
ASSEMBLY_QUARTER_ABOUT = ("the quarter on the + side of both world axes "
                          "across the assembly's axis, about the first "
                          "stage's own axis as its pose places it")
# an r-z stage drawn under As solved with a plane or the quarter: its own
# 3-D view's revolve is a cutaway, so the solved section is revolved the
# whole turn and then cut
REVOLVED_SOLVED = "revolved from its solved section"


def world_transverse(axial: str) -> tuple:
    """The two world axes across the whole assembly's axis `axial`, in the
    order its views name them (world_rows): its sections' vertical axes."""
    return {"x": ("y", "z"), "y": ("z", "x"), "z": ("x", "y")}[axial]


def axis_line(kind: str, matrix) -> tuple:
    """(point, direction) of a stage's own axis in the world: its axial deck
    axis (axial_row) through its deck frame's transverse zero, placed by
    its 4 x 4 pose matrix."""
    M = np.asarray(matrix, float)
    e = np.zeros(3)
    e[_DECK_AXIS[axial_row(kind).deck_axis]] = 1.0
    return M[:3, 3].copy(), M[:3, :3] @ e


def on_line(point, direction, line, tol=1e-9) -> bool:
    """Whether a stage's axis (point, direction) lies on the world line
    (point, direction): parallel, and its point on the line."""
    p0, d0 = (np.asarray(v, float) for v in line)
    d = np.asarray(direction, float)
    if np.linalg.norm(np.cross(d, d0)) > tol:
        return False
    off = np.asarray(point, float) - p0
    return float(np.linalg.norm(np.cross(off, d0))) <= tol * max(
        1.0, float(np.linalg.norm(off)))


def quarter_in_deck(matrix, planes) -> list | None:
    """The whole assembly's quarter in a stage's deck frame: for each world
    plane (axis, at_mm) its deck axis, position and sign (plane_in_deck),
    the quarter cut away being where sign * (deck coordinate - position)
    >= 0 on both; None where a plane is oblique in that frame."""
    out = []
    for axis, at in planes:
        m = plane_in_deck(matrix, axis, at)
        if m is None:
            return None
        b, at_deck, s = m
        out.append(dict(axis=b, at_mm=float(at_deck), sign=int(s)))
    return out


def quarter_side(box, planes) -> str:
    """Where a stage's world box lies against the quarter cut away
    (planes: the two world (axis, at_mm), the quarter on their + sides):
    'removed' (wholly inside it), 'whole' (wholly outside it) or
    'opening' (the quarter crosses it)."""
    lo = [float(box[2 * _DECK_AXIS[a]]) >= float(at) for a, at in planes]
    out = [float(box[2 * _DECK_AXIS[a] + 1]) <= float(at) for a, at in planes]
    if all(lo):
        return "removed"
    if any(out):
        return "whole"
    return "opening"


def crop_quarter(quarter, deck_axes="xyz"):
    """A crop (labels, node0, pitch) -> labels that empties the cells past
    both planes of a deck-frame quarter (quarter_in_deck; each plane's own
    node kept, as a 3-D cut keeps its node): for _surface_volume and
    _surface_extruded. Refuses a plane on an axis the labels do not have
    (a planar deck's z)."""
    def crop(lab, node0, h):
        mask = np.ones(lab.shape, bool)
        for p in quarter:
            i = deck_axes.index(p["axis"])
            if i >= lab.ndim:
                raise ValueError(f"the quarter's plane on its own "
                                 f"{p['axis']} crosses a section with no "
                                 f"{p['axis']} structure")
            x = float(node0[i]) + np.arange(lab.shape[i]) * h
            past = p["sign"] * (x - p["at_mm"]) > 0.5 * h
            shape = [1] * lab.ndim
            shape[i] = lab.shape[i]
            mask &= past.reshape(shape)
        out = np.array(lab, copy=True)
        out[mask] = 0
        return out
    return crop


def world_cut_text(name: str, keep: str, at_mm: float) -> str:
    """The whole assembly's cut as a person reads it, e.g. 'z ≤ 20 mm
    (world)'."""
    return f"{name} {CUT_KEEPS[keep]['sign']} {at_mm:g} mm (world)"


def plane_in_deck(matrix, axis: str, at_mm: float):
    """The world plane normal to `axis` at `at_mm`, in a stage's deck frame
    (the inverse of its 4 x 4 matrix, world = M @ deck): (deck axis,
    position mm, sign: +1 where the deck axis runs along the world axis, -1
    against it), or None where the plane is oblique in that frame (the pose
    turns the stage by other than a multiple of 90 degrees)."""
    M = np.asarray(matrix, float)
    i = _DECK_AXIS[axis]
    n = M[i, :3]                          # world[i] = n . deck + M[i, 3]
    b = int(np.argmax(np.abs(n)))
    if abs(abs(float(n[b])) - 1.0) > 1e-9:
        return None
    s = 1 if n[b] > 0 else -1
    return "xyz"[b], s * (float(at_mm) - float(M[i, 3])), s


def deck_keep(keep: str, sign: int) -> str:
    """The side a stage keeps in its own frame of a world cut keeping
    `keep`, its deck axis running along (+1) or against (-1) the world
    axis."""
    if keep not in CUT_KEEPS:
        raise ValueError(f"keep {keep!r}: one of {list(CUT_KEEPS)}")
    if sign > 0:
        return keep
    return "above" if keep == "below" else "below"


def world_cut_axis(axis: str, name: str, box, step: float,
                   origin: float) -> dict:
    """The positions the whole assembly's cut steps through along world
    `axis`: the nodes origin + k * step inside the world box (cell edges),
    stated as cut_info states a section's cut (its name, the node count,
    the step and the first and last nodes' positions)."""
    i = _DECK_AXIS[axis]
    lo, hi = float(box[2 * i]), float(box[2 * i + 1])
    k0 = int(np.ceil((lo - origin) / step - 1e-9))
    k1 = int(np.floor((hi - origin) / step + 1e-9))
    if k1 < k0:
        raise ValueError(f"no node of the {step:g} mm step lies inside the "
                         f"whole assembly on world {axis} ({lo:g} to "
                         f"{hi:g} mm)")
    return dict(axis=axis, name=name, n_nodes=k1 - k0 + 1,
                step_mm=float(step),
                first_mm=float(round(origin + k0 * step, 9)),
                last_mm=float(round(origin + k1 * step, 9)),
                lo_mm=lo, hi_mm=hi)


def snap_world_cut(axis_info: dict, at_mm: float) -> tuple:
    """(node, position) of the world cut's node nearest `at_mm`."""
    n, step = axis_info["n_nodes"], axis_info["step_mm"]
    first = axis_info["first_mm"]
    k = int(np.clip(round((float(at_mm) - first) / step), 0, n - 1))
    return k, float(round(first + k * step, 9))


def stage_cut_side(box, axis: str, at_mm: float, keep: str):
    """Where a stage's world box lies against the whole assembly's cut:
    'crossed' (the plane passes through it), else 'whole' (wholly on the
    kept side) or 'removed' (wholly on the side cut away)."""
    i = _DECK_AXIS[axis]
    lo, hi = float(box[2 * i]), float(box[2 * i + 1])
    if lo < at_mm < hi:
        return "crossed"
    below = hi <= at_mm
    return "whole" if below == (keep == "below") else "removed"
