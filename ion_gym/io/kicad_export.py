"""Deck copper -> KiCad: a pair of board files (one per copper layer), or
a footprint library with a symbol for the same copper.

Every planar-board deck uses this one exporter (the bent flatapole's DC
tile planes and the SLIM U-turn boards alike). Its rules:
TWO MIRRORED BOARD FILES, never one board flipped (a flip maps an
ordered ladder i onto N+1-i and breaks the facing-pair taps); in the
board files the copper is net-assigned ZONES without vias. The footprint
library (emit_footprint_library) instead makes every copper piece a
custom pad with a via at its centre and gives the nets a symbol, so the
copper enters a KiCad project through its schematic.

Which copper, which board (configuration-agnostic):
  * A board is a copper layer of the deck: every polygon shape of an
    exported electrode carries an extrude (axis, lo_mm, hi_mm); the
    exported polygons must sit on exactly two layers with one common
    axis. The layer further along that axis is TOP, the other BOT.
  * An electrode is exported when `include(electrode)` is true (default:
    every electrode). The flatapole passes "no RF group", because its
    rods are machined, not copper.
  * Net names: the electrode name with a side token (side_tokens,
    default TOP/BOT) removed. An electrode named with a token must sit
    on that board only (refused otherwise), so TILE_TOP_01 and
    TILE_BOT_01 are the one net TILE_01 on the two boards. An electrode
    without a token keeps its name and may have copper on both boards
    (the U-turn decks write both boards from one electrode).
  * Polygon points are used in the order the deck stores them, which
    for every extrude axis is the cyclic in-plane order (axis z: x, y;
    axis y: z, x; axis x: y, z), so one transform serves every axis.
  * Shapes other than extruded polygons on an exported electrode are
    refused: a cutout (a hole in copper) has no zone counterpart here
    yet, and a box/cylinder is not planar copper.

Each board file is drawn as seen looking AT its ion-facing copper: TOP
maps the deck's in-plane (a, b) directly onto KiCad (x, y-down), BOT is
the exact b-mirror, so an ordered ladder runs the same way along a on
both files. The Edge.Cuts rectangle is the copper extent plus
board_margin_mm, an optional solder-mask aperture covers the copper
region (mask_policy "open_all"; "none" keeps mask), and optional mount
holes get a drill circle and a copper keepout zone. A keepout that would
reach any exported copper is refused before anything is written,
because the filled copper would then differ from the deck the solver
used.

Format honesty: kiutils (the [cad] extra) writes the KiCad 6 file format
(version 20211014). KiCad 9 opens it and migrates on save. Zones are
written UNFILLED -- fill in KiCad (Edit > Fill All Zones / "B"). Copper
thickness is a fab stackup choice and does not map into this 2-D export.

Verification, each a refusal: side-token and net-set consistency between
boards, polygon validity, no token KiCad cannot parse, exact vertex
round-trip of every zone through a re-parse, exact mirror correspondence
between the two boards, and (for ladder_prefixes) ladder order preserved
along a on both boards.
"""
import math
import re
from pathlib import Path

import numpy as np

SIDES = ("TOP", "BOT")
KEEPOUT_SEGMENTS = 32            # polygon segments approximating a keepout circle
EDGE_WIDTH_MM = 0.1              # Edge.Cuts line width
ZONE_MIN_THICKNESS_MM = 0.1      # below the narrowest copper and gap of the decks
# Zone clearance: when KiCad fills a zone it keeps this far from copper of
# every other net (or the netclass clearance, whichever is larger). A zone
# that lies closer than this to another net is filled SMALLER than drawn,
# so the fabricated copper would differ from the deck the solver used.
# The default is the fab gap between nets of the TW/RF boards, 0.2 mm (kiutils
# writes 0.254 mm, KiCad's 10 mil, when none is given). emit_board_pair
# refuses a clearance larger than the smallest gap between exported nets on
# either board; a board with narrower gaps passes its own value.
ZONE_CLEARANCE_MM = 0.2

# THERMAL RELIEF, named defaults. kiutils 1.4.8 interpolates
# FillSettings.thermalGap and .thermalBridgeWidth into the zone s-expression
# UNCONDITIONALLY -- alone among its optional fields, they carry no
# `is not None` guard -- so leaving them unset wrote the literal token
# `None` and KiCad refused the board at load ("need a number for
# 'thermal_gap' ... line 70, offset 28"). They must therefore be numbers.
# They cannot affect the copper of these boards: thermal relief applies
# only where a PAD meets a zone, and the board files carry no footprints
# or pads. Once pads exist, set them in KiCad's Zone Properties and KiCad
# owns them.
THERMAL_GAP_MM = 0.5
THERMAL_BRIDGE_WIDTH_MM = 0.5

# Tokens that are never valid anywhere in a .kicad_pcb. Python's None is
# the one that actually shipped; nan/inf would arrive the same way, from a
# degenerate coordinate, and are just as unloadable.
_NON_NUMERIC_TOKEN = re.compile(r"(?<=[\s(])(None|nan|NaN|inf|-inf)(?=[\s)])")


def _kiutils():
    """kiutils, imported on use, with the install hint when absent."""
    try:
        from kiutils.board import Board
        from kiutils.items.common import Net, Position
        from kiutils.items.gritems import GrCircle, GrRect
        from kiutils.items.zones import (FillSettings, Hatch, KeepoutSettings, Zone,
                                         ZonePolygon)
    except ImportError as e:
        raise ImportError("KiCad export needs kiutils: pip install -e .[cad] "
                          "(or pip install kiutils)") from e
    return dict(Board=Board, Net=Net, Position=Position, GrCircle=GrCircle,
                GrRect=GrRect, FillSettings=FillSettings, Hatch=Hatch,
                KeepoutSettings=KeepoutSettings, Zone=Zone, ZonePolygon=ZonePolygon)


def _refuse_non_numeric_tokens(path):
    """REFUSE a written board that contains a token KiCad cannot parse.

    The round-trip check cannot see this class: kiutils reads its OWN
    malformed output back (`None` returns as the string "None" and every
    vertex still matches). Self-consistency cannot witness an
    exchange-format defect, so assert the property KiCad enforces and
    report it in KiCad's own terms (1-based line and offset)."""
    # KiCad writes its S-expression boards as UTF-8 on every platform; the
    # platform default (cp1252 on Windows) would misread non-ASCII net names
    text = Path(path).read_text(encoding="utf-8")
    bad = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for m in _NON_NUMERIC_TOKEN.finditer(line):
            key = re.findall(r"\(([a-z_]+)\s+[^()\s]*$", line[:m.start()])
            bad.append((line_no, m.start() + 1, m.group(1), key[-1] if key else "?"))
    if bad:
        line_no, offset, token, key = bad[0]
        raise ValueError(
            f"{Path(path).name}: wrote {len(bad)} token(s) KiCad cannot parse; first is "
            f"{token!r} for '{key}' at line {line_no}, offset {offset}. A value left at "
            f"None reaches the file as the literal word; give it a number.")


def _layers(spec, include):
    """{layer key (axis, lo, hi): side} for the exported electrodes, the
    two layers ordered along their common axis (TOP = further along)."""
    keys = set()
    for e in spec.geometry.electrodes:
        if not include(e):
            continue
        for sh in e.shapes:
            if sh.type != "polygon":
                raise ValueError(f"electrode {e.name!r}: shape type {sh.type!r} has no "
                                 f"board-copper counterpart in this exporter (extruded "
                                 f"polygons only; a cutout would need a zone hole)")
            ex = sh.params.get("extrude")
            if not ex:
                raise ValueError(f"electrode {e.name!r}: polygon without an extrude, so "
                                 f"it sits on no copper layer")
            keys.add((ex["axis"], round(float(ex["lo_mm"]), 9), round(float(ex["hi_mm"]), 9)))
    if len(keys) != 2 or len({k[0] for k in keys}) != 1:
        raise ValueError(f"deck {spec.name!r}: exported copper sits on layers "
                         f"{sorted(keys)}; a board pair needs exactly two layers with one "
                         f"common extrude axis")
    lo, hi = sorted(keys, key=lambda k: k[1])
    return {hi: "TOP", lo: "BOT"}


def board_electrodes(spec, side, *, include=lambda e: True, side_tokens=SIDES):
    """(net_name, polygons) per exported electrode with copper on one
    board, in deck order. Polygons are lists of (a, b) in mm, in the
    deck's stored in-plane order. Refuses a side token that disagrees
    with the layer its copper sits on."""
    if side not in SIDES:
        raise ValueError(f"side {side!r} is not one of {SIDES}")
    layer_side = _layers(spec, include)
    tok_side = dict(zip(side_tokens, SIDES))
    out = []
    for e in spec.geometry.electrodes:
        if not include(e):
            continue
        parts = e.name.split("_")
        tokens = [t for t in parts if t in side_tokens]
        if len(tokens) > 1:
            raise ValueError(f"electrode {e.name!r}: more than one side token {tokens}")
        net = "_".join(t for t in parts if t not in side_tokens)
        polys = []
        for sh in e.shapes:
            ex = sh.params["extrude"]
            on = layer_side[(ex["axis"], round(float(ex["lo_mm"]), 9),
                             round(float(ex["hi_mm"]), 9))]
            if tokens and tok_side[tokens[0]] != on:
                raise ValueError(f"electrode {e.name!r}: named for the {tokens[0]} board but "
                                 f"has copper on the {on} board")
            if on != side:
                continue
            poly = [(float(a), float(b)) for a, b in sh.params["points_mm"]]
            if len(poly) < 3:
                raise ValueError(f"electrode {e.name!r}: polygon with {len(poly)} vertices")
            polys.append(poly)
        if polys:
            out.append((net, polys))
    if not out:
        raise ValueError(f"no {side} board copper on deck {spec.name!r}: nothing to export")
    return out


def _extent(electrode_rows):
    xs = [x for _, polys in electrode_rows for poly in polys for x, _ in poly]
    ys = [y for _, polys in electrode_rows for poly in polys for _, y in poly]
    return min(xs), min(ys), max(xs), max(ys)


def _transform(side, extent, sheet_origin_mm):
    """Deck in-plane (a, b) -> KiCad sheet (x, y) for one board: TOP maps
    directly, BOT is the exact b-mirror."""
    x_lo, y_lo, _x_hi, y_hi = extent
    ox, oy = sheet_origin_mm

    def top(x, y):
        return (round(x - x_lo + ox, 9), round(y - y_lo + oy, 9))

    def bot(x, y):
        return (round(x - x_lo + ox, 9), round(y_hi - y + oy, 9))

    return top if side == "TOP" else bot


def _point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if (y0 > y) != (y1 > y):
            if x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
                inside = not inside
    return inside


def _dist_to_poly_edge(x, y, poly):
    best = math.inf
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / L2))
        best = min(best, math.hypot(x - (x0 + t * dx), y - (y0 + t * dy)))
    return best


def keepout_copper_clearance(spec, mount_holes, *, include=lambda e: True,
                             side_tokens=SIDES):
    """Smallest gap, mm, between any mount-hole keepout circle and any
    exported copper polygon (deck in-plane frame, either board), with the
    net it is measured to and the hole. Negative means the keepout reaches
    into copper. The same positions serve both boards, so both are
    measured."""
    worst = (math.inf, None, None)
    for side in SIDES:
        for net, polys in board_electrodes(spec, side, include=include,
                                           side_tokens=side_tokens):
            for poly in polys:
                for hole in mount_holes:
                    hx, hy, _drill, keep = (float(v) for v in hole)
                    edge = _dist_to_poly_edge(hx, hy, poly)
                    gap = (-edge if _point_in_poly(hx, hy, poly) else edge) - keep / 2.0
                    if gap < worst[0]:
                        worst = (gap, net, (hx, hy))
    return worst


def _keepout_circle(cx, cy, dia_mm):
    r = dia_mm / 2.0
    return [(cx + r * math.cos(2 * math.pi * k / KEEPOUT_SEGMENTS),
             cy + r * math.sin(2 * math.pi * k / KEEPOUT_SEGMENTS))
            for k in range(KEEPOUT_SEGMENTS)]


def min_net_gap(rows):
    """Smallest distance (mm) between polygons of different nets in one
    board's rows [(net, polygons)], measured between outlines (exact for
    disjoint polygons: the closest pair includes a vertex), with the two
    nets. Pairs whose boxes lie farther apart than the running minimum
    cannot set it and are skipped."""
    import numpy as np
    items = [(net, np.asarray(p, float)) for net, polys in rows for p in polys]
    boxes = [np.r_[q.min(axis=0), q.max(axis=0)] for _, q in items]
    best, who = math.inf, None

    def pseg(P, A, B):
        AB = B - A
        L2 = np.maximum((AB ** 2).sum(axis=1), 1e-300)
        w = P[:, None, :] - A[None]
        t = np.clip((w * AB[None]).sum(axis=2) / L2[None], 0.0, 1.0)
        d = w - t[..., None] * AB[None]
        return np.hypot(d[..., 0], d[..., 1]).min()
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (ni, pi), (nj, pj) = items[i], items[j]
            if ni == nj:
                continue
            bi, bj = boxes[i], boxes[j]
            sep = max(bi[0] - bj[2], bj[0] - bi[2], bi[1] - bj[3], bj[1] - bi[3], 0.0)
            if sep >= best:
                continue
            d = min(pseg(pi, pj, np.roll(pj, -1, axis=0)), pseg(pj, pi, np.roll(pi, -1, axis=0)))
            if d < best:
                best, who = float(d), (ni, nj)
    return best, who


def _emit_one(rows, side, path, *, extent, net_numbers, board_margin_mm, mask_policy,
              mask_margin_mm, mount_holes, sheet_origin_mm, thermal_gap_mm,
              thermal_bridge_width_mm, zone_clearance_mm):
    K = _kiutils()
    Position = K["Position"]
    tf = _transform(side, extent, sheet_origin_mm)
    board = K["Board"].create_new()
    for name in sorted(net_numbers, key=net_numbers.get):
        board.nets.append(K["Net"](number=net_numbers[name], name=name))
    expected = {}
    for net, polys in rows:
        for poly in polys:
            pts = [tf(x, y) for x, y in poly]
            expected.setdefault(net, []).append(pts)
            board.zones.append(K["Zone"](
                net=net_numbers[net], netName=net, layers=["F.Cu"],
                hatch=K["Hatch"](style="edge", pitch=0.5),
                clearance=zone_clearance_mm, minThickness=ZONE_MIN_THICKNESS_MM,
                fillSettings=K["FillSettings"](
                    yes=True, thermalGap=thermal_gap_mm,
                    thermalBridgeWidth=thermal_bridge_width_mm),
                polygons=[K["ZonePolygon"](coordinates=[
                    Position(X=x, Y=y) for x, y in pts])]))
    x_lo, y_lo, x_hi, y_hi = extent
    ox, oy = sheet_origin_mm
    w, h = x_hi - x_lo, y_hi - y_lo
    board.graphicItems.append(K["GrRect"](
        start=Position(X=round(ox - board_margin_mm, 9), Y=round(oy - board_margin_mm, 9)),
        end=Position(X=round(ox + w + board_margin_mm, 9), Y=round(oy + h + board_margin_mm, 9)),
        layer="Edge.Cuts", width=EDGE_WIDTH_MM))
    if mask_policy == "open_all":
        board.graphicItems.append(K["GrRect"](
            start=Position(X=round(ox - mask_margin_mm, 9), Y=round(oy - mask_margin_mm, 9)),
            end=Position(X=round(ox + w + mask_margin_mm, 9),
                         Y=round(oy + h + mask_margin_mm, 9)),
            layer="F.Mask", width=0.0, fill="solid"))
    elif mask_policy != "none":
        raise ValueError(f"mask_policy {mask_policy!r}: use 'open_all' or 'none' "
                         f"(per-electrode apertures are not implemented -- they need "
                         f"polygon offsetting)")
    for hole in mount_holes:
        if len(hole) != 4:
            raise ValueError(f"mount hole {hole!r}: expected (a_mm, b_mm, drill_mm, "
                             f"keepout_dia_mm)")
        hx, hy, drill, keep = (float(v) for v in hole)
        cx, cy = tf(hx, hy)
        board.graphicItems.append(K["GrCircle"](
            center=Position(X=cx, Y=cy), end=Position(X=round(cx + drill / 2.0, 9), Y=cy),
            layer="Edge.Cuts", width=EDGE_WIDTH_MM))
        board.zones.append(K["Zone"](
            net=0, netName="", layers=["F.Cu", "B.Cu"], name=f"keepout_{hx:g}_{hy:g}",
            hatch=K["Hatch"](style="edge", pitch=0.5), minThickness=ZONE_MIN_THICKNESS_MM,
            keepoutSettings=K["KeepoutSettings"](
                tracks="not_allowed", vias="not_allowed", pads="not_allowed",
                copperpour="not_allowed", footprints="allowed"),
            polygons=[K["ZonePolygon"](coordinates=[
                Position(X=round(x, 9), Y=round(y, 9))
                for x, y in _keepout_circle(cx, cy, keep)])]))
    board.to_file(str(path))
    # KiCad-parseability FIRST: the round-trip below cannot see this class
    _refuse_non_numeric_tokens(path)
    back = K["Board"].from_file(str(path))
    got = {}
    for z in back.zones:
        if z.netName:
            got.setdefault(z.netName, []).append(
                [(c.X, c.Y) for c in z.polygons[0].coordinates])
    if got != expected:
        raise ValueError(f"{path.name}: re-parsed zones differ from the deck polygons; "
                         f"refusing the written board")
    return expected


def emit_board_pair(spec, out_dir, *, stem, include=lambda e: True, side_tokens=SIDES,
                    ladder_prefixes=(), board_margin_mm=5.0, mask_policy="open_all",
                    mask_margin_mm=1.0, mount_holes=(), sheet_origin_mm=(50.0, 50.0),
                    thermal_gap_mm=THERMAL_GAP_MM,
                    thermal_bridge_width_mm=THERMAL_BRIDGE_WIDTH_MM,
                    zone_clearance_mm=ZONE_CLEARANCE_MM, overwrite=False):
    """Write <stem>_top.kicad_pcb and <stem>_bot.kicad_pcb from the deck's
    copper and cross-verify the pair. ladder_prefixes: net-name prefixes
    (e.g. "TILE_") of numbered ladders whose order along the in-plane a
    axis must hold on both boards. mount_holes: (a_mm, b_mm, drill_mm,
    keepout_dia_mm) in the deck's in-plane frame. zone_clearance_mm: the
    clearance written on every copper zone; refused when it exceeds the
    smallest gap between two exported nets on either board (the fill would
    pull the copper back from that gap). Returns report lines."""
    out_dir = Path(out_dir)
    paths = {side: out_dir / f"{stem}_{side.lower()}.kicad_pcb" for side in SIDES}
    clashes = [p.name for p in paths.values() if p.exists() and not overwrite]
    if clashes:
        raise FileExistsError(f"{clashes} exist in {out_dir}; set the overwrite flag to "
                              f"replace the board pair")
    kw = dict(include=include, side_tokens=side_tokens)
    hole_line = None
    if mount_holes:
        gap, net, at = keepout_copper_clearance(spec, mount_holes, **kw)
        if gap < 0:
            raise ValueError(
                f"mount hole at ({at[0]:.3f}, {at[1]:.3f}) mm: its keepout reaches "
                f"{-gap:.3f} mm into {net} copper, so the filled board would differ from "
                f"the deck; shrink the drill or keepout, or move the hole")
        hole_line = (f"  mount holes: {len(mount_holes)} per board, smallest "
                     f"keepout-to-copper gap {gap:.3f} mm (to {net}); no electrode copper "
                     f"is cut")
    rows = {side: board_electrodes(spec, side, **kw) for side in SIDES}
    if not zone_clearance_mm > 0:
        raise ValueError(f"zone_clearance_mm must be > 0, got {zone_clearance_mm!r}")
    gaps = {side: min_net_gap(rows[side]) for side in SIDES}
    for side, (g, who) in gaps.items():
        if g < zone_clearance_mm - 1e-9:
            raise ValueError(f"{side} board: {who[0]} and {who[1]} are {g:.4f} mm apart, less than "
                             f"the zone clearance {zone_clearance_mm:g} mm; KiCad's fill would "
                             f"pull the copper back from that gap. Give a zone clearance no "
                             f"larger than the smallest gap")
    nets = {side: sorted({net for net, _ in rows[side]}) for side in SIDES}
    if nets["TOP"] != nets["BOT"]:
        raise ValueError(f"TOP/BOT net sets differ: only TOP "
                         f"{sorted(set(nets['TOP']) - set(nets['BOT']))}, only BOT "
                         f"{sorted(set(nets['BOT']) - set(nets['TOP']))}")
    _kiutils()                           # refuse before the folder is touched
    out_dir.mkdir(parents=True, exist_ok=True)
    net_numbers = {name: i + 1 for i, name in enumerate(nets["TOP"])}
    extent = _extent(rows["TOP"] + rows["BOT"])
    zones_by = {}
    for side in SIDES:
        zones_by[side] = _emit_one(
            rows[side], side, paths[side], extent=extent, net_numbers=net_numbers,
            board_margin_mm=board_margin_mm, mask_policy=mask_policy,
            mask_margin_mm=mask_margin_mm, mount_holes=mount_holes,
            sheet_origin_mm=sheet_origin_mm, thermal_gap_mm=thermal_gap_mm,
            thermal_bridge_width_mm=thermal_bridge_width_mm, zone_clearance_mm=zone_clearance_mm)
    # exact mirror correspondence between the two boards
    _x_lo, y_lo, _x_hi, y_hi = extent
    oy = sheet_origin_mm[1]
    worst = 0.0
    for net in nets["TOP"]:
        top_polys, bot_polys = zones_by["TOP"][net], zones_by["BOT"][net]
        if len(top_polys) != len(bot_polys):
            raise ValueError(f"net {net}: {len(top_polys)} top vs {len(bot_polys)} "
                             f"bottom polygons")
        for tp, bp in zip(top_polys, bot_polys):
            if len(tp) != len(bp):
                raise ValueError(f"net {net}: a top polygon has {len(tp)} vertices, its "
                                 f"bottom twin {len(bp)}")
            for (tx, ty), (bx, by) in zip(tp, bp):
                mirrored_y = round((y_hi - y_lo) - (ty - oy) + oy, 9)
                worst = max(worst, abs(bx - tx), abs(by - mirrored_y))
    if worst > 1e-9:
        raise ValueError(f"board pair mirror mismatch: {worst:.3e} mm")
    for side in SIDES:
        for prefix in ladder_prefixes:
            ladder = sorted(n for n in nets[side]
                            if n.startswith(prefix) and n[len(prefix):].isdigit())
            cx = []
            for n in ladder:
                pts = [p for poly in zones_by[side][n] for p in poly]
                cx.append(sum(x for x, _ in pts) / len(pts))
            if cx != sorted(cx):
                raise ValueError(f"{side}: {prefix} ladder centroids are not monotone "
                                 f"along a -- order broken")
    n_zones = sum(len(v) for v in zones_by["TOP"].values())
    lines = [f"kicad pair '{stem}': {len(nets['TOP'])} nets, {n_zones} copper zones per "
             f"board, extent {extent[2] - extent[0]:.3f} x {extent[3] - extent[1]:.3f} mm "
             f"+ {board_margin_mm:g} mm board margin",
             f"  mask: {mask_policy}",
             f"  zone clearance {zone_clearance_mm:g} mm; smallest gap between nets "
             + ", ".join(f"{side} {g:.4f} mm ({who[0]} / {who[1]})"
                         for side, (g, who) in gaps.items())]
    lines.append(hole_line or "  mount holes: none")
    for side in SIDES:
        lines.append(f"  wrote {paths[side].name} ({paths[side].stat().st_size / 1e3:.0f} kB), "
                     f"round-trip exact")
    lines.append("  pair checks: net sets identical, exact mirror"
                 + (f", ladder order ({', '.join(ladder_prefixes)}) preserved on both boards"
                    if ladder_prefixes else ""))
    lines.append("  KiCad 6 format (kiutils); KiCad 9 opens and migrates on save; fill zones "
                 "with Edit > Fill All Zones")
    return lines


def read_board_pair(spec, out_dir, *, stem, include=lambda e: True, side_tokens=SIDES,
                    sheet_origin_mm=(50.0, 50.0)):
    """The copper zones of a written pair, back in the deck's in-plane
    frame: {side: {net: [polygon, ...]}}, each polygon a list of (a, b) mm,
    by the inverse of the transform emit_board_pair applied (the extent is
    recomputed from the deck's exported copper, as the writer does). Each
    zone's clearance is returned too: {side: {net: [clearance, ...]}}.
    Keepout zones (no net) are left out; a copper zone with more than one
    outline or with fill data is refused (the writer never makes one)."""
    K = _kiutils()
    out_dir = Path(out_dir)
    rows = {side: board_electrodes(spec, side, include=include, side_tokens=side_tokens)
            for side in SIDES}
    x_lo, y_lo, _x_hi, y_hi = _extent(rows["TOP"] + rows["BOT"])
    ox, oy = sheet_origin_mm
    polys, clear = {}, {}
    for side in SIDES:
        path = out_dir / f"{stem}_{side.lower()}.kicad_pcb"
        board = K["Board"].from_file(str(path))
        polys[side], clear[side] = {}, {}
        for z in board.zones:
            if not z.netName:
                continue                     # keepout zone: no copper
            if len(z.polygons) != 1 or z.filledPolygons:
                raise ValueError(f"{path.name}: zone on {z.netName} has {len(z.polygons)} "
                                 f"outlines and {len(z.filledPolygons)} filled polygons; the "
                                 f"writer makes one unfilled outline per zone")
            pts = []
            for c in z.polygons[0].coordinates:
                a = c.X - ox + x_lo
                b = (c.Y - oy + y_lo) if side == "TOP" else (y_hi - (c.Y - oy))
                pts.append((a, b))
            polys[side].setdefault(z.netName, []).append(pts)
            clear[side].setdefault(z.netName, []).append(float(z.clearance))
    return polys, clear


def read_board_sheet(path):
    """What one written .kicad_pcb holds, in KiCad's own sheet coordinates
    (mm, Y down, as KiCad draws the board): {"zones": [(net, [(X, Y), ...])],
    "edge": [(X0, Y0), (X1, Y1)] the Edge.Cuts rectangle, "keepouts":
    [[(X, Y), ...]]}. Refuses a board without exactly one Edge.Cuts
    rectangle (the writer makes one)."""
    K = _kiutils()
    board = K["Board"].from_file(str(path))
    zones, keep = [], []
    for z in board.zones:
        pts = [(c.X, c.Y) for c in z.polygons[0].coordinates]
        if z.netName:
            zones.append((z.netName, pts))
        else:
            keep.append(pts)
    edges = [g for g in board.graphicItems
             if type(g).__name__ == "GrRect" and g.layer == "Edge.Cuts"]
    if len(edges) != 1:
        raise ValueError(f"{Path(path).name}: {len(edges)} Edge.Cuts rectangles, expected one")
    e = edges[0]
    return dict(zones=zones, edge=[(e.start.X, e.start.Y), (e.end.X, e.end.Y)], keepouts=keep)


# ---------------------------------------------------------------- footprint library
SYMBOL_PIN_PITCH_MM = 2.54       # KiCad schematic grid
SYMBOL_PIN_LENGTH_MM = 2.54
FOOTPRINT_TEXT_MM = 1.0           # reference and value text height in the footprint


def _fp_kiutils():
    """kiutils footprint and symbol classes, imported when used (the [cad] extra)."""
    try:
        from kiutils.footprint import (Attributes, DrillDefinition, Footprint, FpRect, FpText,
                                       Pad, PadOptions)
        from kiutils.items.common import Effects, Fill, Font, Position, Property, Stroke
        from kiutils.items.gritems import GrPoly
        from kiutils.items.syitems import SyRect
        from kiutils.symbol import Symbol, SymbolLib, SymbolPin
    except ImportError as e:
        raise ImportError("the KiCad library writer needs kiutils: install the [cad] extra "
                          "(pip install -e '.[cad]')") from e
    return dict(Attributes=Attributes, DrillDefinition=DrillDefinition, Footprint=Footprint,
                FpRect=FpRect, FpText=FpText, Pad=Pad, PadOptions=PadOptions, Effects=Effects,
                Fill=Fill, Font=Font, Position=Position, Property=Property, Stroke=Stroke,
                GrPoly=GrPoly, SyRect=SyRect, Symbol=Symbol, SymbolLib=SymbolLib,
                SymbolPin=SymbolPin)


def footprint_pads(spec, *, include=lambda e: True, side_tokens=SIDES, via_od_mm,
                   via_drill_mm, min_via_margin_mm, margin_tol_mm=0.0, origin_ab=None,
                   no_via_nets=()):
    """The pads of a footprint library for a deck's board copper, both
    boards, in footprint coordinates (mm, KiCad Y down, origin at the
    centre of the copper extent; BOT is the b-mirror of TOP, as the board
    files; origin_ab, a point (a, b) in the deck's in-plane frame, moves
    the footprint origin there instead, e.g. the point where the footprint
    meets a neighbouring board): {side: [(pin, net, polygon, via site,
    outline distance)]},
    plus the pin table {net: pin} (pins 1.. in deck order of the exported
    electrodes) and the extent. Every copper piece gets one via at
    fab_copper.pad_centre of its outline. Refuses: different net sets on
    the two boards, a drill not smaller than the via, and any via whose
    copper (via_od_mm / 2) lies less than min_via_margin_mm - margin_tol_mm
    inside its piece's outline (margin_tol_mm: the deviation the outlines
    were flattened with, so a stripe exactly via_od_mm + 2 margins wide
    passes). no_via_nets: nets whose pieces carry no via (their site is
    still the pad anchor, and the margin check skips them); a name that is
    not an exported net is refused."""
    from ion_gym.physics.fab_copper import pad_centre
    if not (via_od_mm > via_drill_mm > 0):
        raise ValueError(f"need via_od_mm > via_drill_mm > 0, got {via_od_mm}, {via_drill_mm}")
    if not min_via_margin_mm >= 0:
        raise ValueError(f"min_via_margin_mm must be >= 0, got {min_via_margin_mm!r}")
    rows = {side: board_electrodes(spec, side, include=include, side_tokens=side_tokens)
            for side in SIDES}
    nets = [n for n, _ in rows["TOP"]]
    if nets != [n for n, _ in rows["BOT"]]:
        raise ValueError(f"the two boards carry different nets: TOP {nets}, BOT "
                         f"{[n for n, _ in rows['BOT']]}; one symbol cannot serve both")
    pins = {n: k + 1 for k, n in enumerate(nets)}
    unknown = sorted(set(no_via_nets) - set(nets))
    if unknown:
        raise ValueError(f"no_via_nets {unknown} are not exported nets ({nets})")
    extent = _extent(rows["TOP"] + rows["BOT"])
    x_lo, y_lo, x_hi, y_hi = extent
    out, short = {}, []
    for side in SIDES:
        tf = _transform(side, extent, (0.0, 0.0))
        cx, cy = ((0.5 * (x_hi - x_lo), 0.5 * (y_hi - y_lo)) if origin_ab is None
                  else tf(*origin_ab))
        out[side] = []
        for net, polys in rows[side]:
            for poly in polys:
                q = [(round(x - cx, 9), round(y - cy, 9)) for x, y in (tf(*v) for v in poly)]
                site, d = pad_centre(q)
                margin = d - 0.5 * via_od_mm
                if net not in no_via_nets and margin < min_via_margin_mm - margin_tol_mm - 1e-9:
                    short.append((side, net, tuple(np.round(site, 4)), round(margin, 4)))
                out[side].append((pins[net], net, q, (round(float(site[0]), 6),
                                                       round(float(site[1]), 6)), d))
    if short:
        raise ValueError(f"{len(short)} via(s) closer than {min_via_margin_mm} mm (less "
                         f"{margin_tol_mm} mm) to their piece's edge (via OD {via_od_mm} mm); "
                         f"first: {short[0]}")
    return out, pins, (x_hi - x_lo, y_hi - y_lo)


def emit_footprint_library(spec, out_dir, *, lib, name, include=lambda e: True,
                           side_tokens=SIDES, via_od_mm, via_drill_mm, min_via_margin_mm,
                           margin_tol_mm=0.0, mask_margin_mm, origin_ab=None, reference="E",
                           description="", overwrite=False, no_via_nets=()):
    """A KiCad library for a deck's two-board copper: <lib>.pretty with
    footprints <name>_TOP and <name>_BOT, and <lib>.kicad_sym with one
    symbol <name> whose pins are the nets (pin k on every pad numbered k,
    so placing the symbol and updating the PCB from the schematic assigns
    every net). Per copper piece: a custom SMD pad on F.Cu with the piece's
    exact outline, anchored at its via site, and a plated through-hole pad
    of via_od_mm with a via_drill_mm drill at that site, same number (the
    via down to B.Cu for routing). F.Mask: one filled rectangle over the
    whole copper extent plus mask_margin_mm, so no solder mask covers the
    face the ions see (pads, gaps between them, the margin); no paste.
    F.CrtYd and F.Fab: the same rectangle. The symbol's footprint field
    names <lib>:<name>_TOP; use <name>_BOT on the other board. The symbol
    is excluded from the BOM (it is board copper, not a part). Every file
    is read back: pads vertex-exact, numbers and nets, pins. Pieces of
    no_via_nets get the copper pad only (no through-hole pad); see
    footprint_pads. Returns report lines."""
    K = _fp_kiutils()
    P = K["Position"]
    out_dir = Path(out_dir)
    pads, pins, (w, h) = footprint_pads(spec, include=include, side_tokens=side_tokens,
                                        via_od_mm=via_od_mm, via_drill_mm=via_drill_mm,
                                        min_via_margin_mm=min_via_margin_mm,
                                        margin_tol_mm=margin_tol_mm, origin_ab=origin_ab,
                                        no_via_nets=no_via_nets)
    pretty = out_dir / f"{lib}.pretty"
    sym_path = out_dir / f"{lib}.kicad_sym"
    targets = [pretty / f"{name}_{side}.kicad_mod" for side in SIDES] + [sym_path]
    if not overwrite:
        exist = [t.name for t in targets if t.exists()]
        if exist:
            raise FileExistsError(f"{exist} exist in {out_dir}; pass overwrite=True to replace")
    pretty.mkdir(parents=True, exist_ok=True)
    m = mask_margin_mm
    lines = [f"KiCad library {lib}: symbol {name} ({len(pins)} pins), footprints "
             f"{name}_TOP and {name}_BOT in {pretty.name}"]
    for side in SIDES:
        allp = np.concatenate([np.asarray(q) for _, _, q, _, _ in pads[side]])
        box = (allp[:, 0].min() - m, allp[:, 1].min() - m, allp[:, 0].max() + m,
               allp[:, 1].max() + m)
        fp = K["Footprint"].create_new(library_id=f"{name}_{side}", value=f"{name}_{side}")
        fp.description = (description + " " if description else "") + (
            f"{side} board. Custom SMD pads = electrode copper; plated through-hole pads = vias "
            f"{via_od_mm:g}/{via_drill_mm:g} mm; F.Mask opened over the whole electrode area.")
        fp.attributes = K["Attributes"](type="smd", excludeFromBom=True)
        for it in fp.graphicItems:
            if type(it).__name__ == "FpText":
                rank = {"reference": -1.5, "value": 1.5, "user": 3.0}[it.type]
                edge = box[1] if rank < 0 else box[3]
                it.position = P(X=0.0, Y=round(edge + rank * FOOTPRINT_TEXT_MM, 6))
                it.layer = "F.Fab"        # no silk screen on the face the ions see
        for layer in ("F.Mask", "F.CrtYd", "F.Fab"):
            fp.graphicItems.append(K["FpRect"](
                start=P(X=round(box[0], 9), Y=round(box[1], 9)),
                end=P(X=round(box[2], 9), Y=round(box[3], 9)), layer=layer,
                width=0.0 if layer == "F.Mask" else 0.05,
                fill="solid" if layer == "F.Mask" else None))
        for pin, net, q, site, _d in pads[side]:
            sx, sy = site
            prim = K["GrPoly"](coordinates=[P(X=round(x - sx, 9), Y=round(y - sy, 9))
                                            for x, y in q], width=0.0, fill="yes")
            fp.pads.append(K["Pad"](
                number=str(pin), type="smd", shape="custom", position=P(X=sx, Y=sy),
                size=P(X=via_od_mm, Y=via_od_mm), layers=["F.Cu"],
                customPadOptions=K["PadOptions"](clearance="outline", anchor="circle"),
                customPadPrimitives=[prim], pinFunction=net))
            if net in no_via_nets:
                continue
            fp.pads.append(K["Pad"](
                number=str(pin), type="thru_hole", shape="circle", position=P(X=sx, Y=sy),
                size=P(X=via_od_mm, Y=via_od_mm),
                drill=K["DrillDefinition"](diameter=via_drill_mm), layers=["*.Cu"],
                pinFunction=net))
        path = pretty / f"{name}_{side}.kicad_mod"
        fp.to_file(str(path))
        _refuse_non_numeric_tokens(path)
        back = K["Footprint"].from_file(str(path))
        smd = [pd for pd in back.pads if pd.type == "smd"]
        th = [pd for pd in back.pads if pd.type == "thru_hole"]
        n_via = sum(1 for _, net, *_ in pads[side] if net not in no_via_nets)
        if len(smd) != len(pads[side]) or len(th) != n_via:
            raise ValueError(f"{path.name}: read back {len(smd)} copper and {len(th)} via pads, "
                             f"wrote {len(pads[side])} and {n_via}")
        worst = 0.0
        for pd, (pin, net, q, site, _d) in zip(smd, pads[side]):
            if pd.number != str(pin):
                raise ValueError(f"{path.name}: pad number {pd.number} read back for pin {pin}")
            pts = [(c.X + pd.position.X, c.Y + pd.position.Y)
                   for c in pd.customPadPrimitives[0].coordinates]
            if len(pts) != len(q):
                raise ValueError(f"{path.name}: pin {pin} outline has {len(pts)} vertices, "
                                 f"wrote {len(q)}")
            worst = max(worst, float(np.max(np.abs(np.asarray(pts) - np.asarray(q)))))
        dmin = min(d for _, net, *_r, d in pads[side] if net not in no_via_nets)
        lines.append(f"  {path.name}: {len(smd)} copper pads + {len(th)} vias"
                     + (f" (none on {', '.join(sorted(no_via_nets))})" if no_via_nets else "")
                     + f", read back within "
                     f"{worst:.1e} mm; smallest via-copper margin to its piece's edge "
                     f"{dmin - 0.5 * via_od_mm:.3f} mm; F.Mask opening {box[2] - box[0]:.2f} x "
                     f"{box[3] - box[1]:.2f} mm")
    # symbol: pins split over two sides of a rectangle body
    names = sorted(pins, key=pins.get)
    n_left = (len(names) + 1) // 2
    g = SYMBOL_PIN_PITCH_MM
    chars = max(len(n) for n in names)
    half_w = g * max(4, int(np.ceil(chars * 0.5)))
    rows_n = max(n_left, len(names) - n_left)
    top_y = round(g * np.ceil(g * (rows_n - 1) / 2.0 / g), 6)
    body = K["Symbol"](entryName=name, unitId=0, styleId=1)     # written as <name>_0_1
    body.graphicItems.append(K["SyRect"](
        start=P(X=-half_w, Y=round(top_y + g, 6)), end=P(X=half_w, Y=round(top_y - g * rows_n, 6)),
        stroke=K["Stroke"](width=0.254), fill=K["Fill"](type="background")))
    unit = K["Symbol"](entryName=name, unitId=1, styleId=1)     # written as <name>_1_1
    for k, nm in enumerate(names):
        left = k < n_left
        r = k if left else k - n_left
        unit.pins.append(K["SymbolPin"](
            electricalType="passive", graphicalStyle="line", length=SYMBOL_PIN_LENGTH_MM,
            name=nm, number=str(pins[nm]),
            nameEffects=K["Effects"](font=K["Font"](height=1.27, width=1.27)),
            numberEffects=K["Effects"](font=K["Font"](height=1.27, width=1.27)),
            position=P(X=-(half_w + SYMBOL_PIN_LENGTH_MM) if left else half_w
                       + SYMBOL_PIN_LENGTH_MM, Y=round(top_y - g * r, 6),
                       angle=0 if left else 180)))
    eff = K["Effects"](font=K["Font"](height=1.27, width=1.27))
    hid = K["Effects"](font=K["Font"](height=1.27, width=1.27), hide=True)
    sym = K["Symbol"](entryName=name, inBom=False, onBoard=True,
                      properties=[K["Property"]("Reference", reference, 0,
                                                P(X=0, Y=round(top_y + 2 * g, 6), angle=0), eff),
                                  K["Property"]("Value", name, 1,
                                                P(X=0, Y=round(top_y - g * (rows_n + 1), 6),
                                                  angle=0), eff),
                                  K["Property"]("Footprint", f"{lib}:{name}_TOP", 2,
                                                P(X=0, Y=round(top_y - g * (rows_n + 2), 6),
                                                  angle=0), hid),
                                  K["Property"]("Datasheet", "", 3, P(X=0, Y=0, angle=0), hid),
                                  K["Property"]("Description", description or name, 4,
                                                P(X=0, Y=0, angle=0), hid)],
                      units=[body, unit])
    lib_obj = K["SymbolLib"](generator="ion_gym", symbols=[sym])
    lib_obj.to_file(str(sym_path))
    _refuse_non_numeric_tokens(sym_path)
    back = K["SymbolLib"].from_file(str(sym_path))
    got = {p.name: p.number for s_ in back.symbols for u in s_.units for p in u.pins}
    if got != {n: str(k) for n, k in pins.items()}:
        raise ValueError(f"{sym_path.name}: pins read back {got}, wrote {pins}")
    lines.append(f"  {sym_path.name}: symbol {name}, reference {reference}, pins "
                 + ", ".join(f"{k} {n}" for n, k in sorted(pins.items(), key=lambda t: t[1]))
                 + f"; footprint field {lib}:{name}_TOP (set {name}_BOT on the other board)")
    lines.append("  KiCad 6 format (kiutils); KiCad 9 opens and migrates the library on save")
    return lines


# --------------------------------------------------------------------------- routed blocks
COPPER_ORDINALS = {"F.Cu": 0, **{f"In{k}.Cu": k for k in range(1, 31)}, "B.Cu": 31}


def emit_routed_block(footprint_file, out_path, *, lib_id, reference, copper_layers,
                      dielectric_mm, eps_r, cu_mm, tracks, planes, plane_net, outline_mm,
                      margin_mm, zone_clearance_mm=ZONE_CLEARANCE_MM, overwrite=False):
    """A board holding one placed footprint and its routing, to copy into a
    larger board: the footprint at the origin with every pad on the net
    named by its pin function, tracks with nets on named copper layers,
    plane zones (unfilled; KiCad fills them, clearing every other net) on
    plane_net, Edge.Cuts round outline_mm plus margin_mm, and the
    stackup.

    copper_layers: KiCad copper layer names top to bottom (F.Cu first,
    B.Cu last); dielectric_mm: the dielectric between each neighbouring
    pair (len(copper_layers) - 1), with eps_r; cu_mm: copper thickness.
    tracks: [(net, layer, (x0, y0), (x1, y1), width_mm)]; planes: layers
    that carry a plane_net zone; outline_mm: (xmin, ymin, xmax, ymax).
    Refuses: a track or plane on a layer not in copper_layers, a track net
    that no pad carries, plane_net equal to a pad net, and anything that
    does not read back (track count per net and layer, zones, pad nets).
    Returns report lines."""
    import uuid
    K = _kiutils()                       # the install hint before any bare import
    from kiutils.board import Board
    from kiutils.footprint import Footprint
    from kiutils.items.brditems import LayerToken, Segment, Stackup, StackupLayer
    P = K["Position"]
    out_path = Path(out_path)
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} exists; pass overwrite=True to replace")
    if copper_layers[0] != "F.Cu" or copper_layers[-1] != "B.Cu":
        raise ValueError(f"copper_layers must run F.Cu ... B.Cu, got {copper_layers}")
    unknown = [ly for ly in copper_layers if ly not in COPPER_ORDINALS]
    if unknown:
        raise ValueError(f"unknown copper layers {unknown}")
    if len(dielectric_mm) != len(copper_layers) - 1:
        raise ValueError(f"{len(copper_layers)} copper layers need {len(copper_layers) - 1} "
                         f"dielectrics, got {len(dielectric_mm)}")
    fp = Footprint.from_file(str(footprint_file))
    lib, name = lib_id.split(":", 1)
    fp.libraryNickname, fp.entryName = lib, name
    fp.position = P(X=0.0, Y=0.0)
    for it in fp.graphicItems:
        if type(it).__name__ == "FpText" and it.type == "reference":
            it.text = reference
    pad_nets = sorted({pd.pinFunction for pd in fp.pads})
    if plane_net in pad_nets:
        raise ValueError(f"plane net {plane_net!r} is also a pad net")
    bad_layer = sorted({t[1] for t in tracks if t[1] not in copper_layers}
                       | {ly for ly in planes if ly not in copper_layers})
    if bad_layer:
        raise ValueError(f"tracks/planes on layers {bad_layer} not in {copper_layers}")
    bad_net = sorted({t[0] for t in tracks} - set(pad_nets))
    if bad_net:
        raise ValueError(f"tracks on nets {bad_net} that no pad of {Path(footprint_file).name} "
                         f"carries")
    board = Board.create_new()
    numbers = {n: k + 1 for k, n in enumerate(pad_nets + [plane_net])}
    for n, k in numbers.items():
        board.nets.append(K["Net"](number=k, name=n))
    for pd in fp.pads:
        pd.net = K["Net"](number=numbers[pd.pinFunction], name=pd.pinFunction)
    # copper layers in the layer table
    board.layers = ([LayerToken(ordinal=COPPER_ORDINALS[ly], name=ly,
                                type="power" if ly in planes else "signal")
                     for ly in copper_layers]
                    + [ly for ly in board.layers if ly.name not in ("F.Cu", "B.Cu")])
    st = [StackupLayer(name="F.Mask", type="Top Solder Mask", thickness=0.01)]
    for k, ly in enumerate(copper_layers):
        st.append(StackupLayer(name=ly, type="copper", thickness=cu_mm))
        if k < len(dielectric_mm):
            st.append(StackupLayer(name=f"dielectric {k + 1}",
                                   type="core" if k % 2 else "prepreg",
                                   thickness=float(dielectric_mm[k]), material="FR4",
                                   epsilonR=float(eps_r), lossTangent=0.02))
    st.append(StackupLayer(name="B.Mask", type="Bottom Solder Mask", thickness=0.01))
    board.setup.stackup = Stackup(layers=st, copperFinish="None")
    board.footprints.append(fp)
    for net, ly, a, b, w in tracks:
        board.traceItems.append(Segment(start=P(X=round(float(a[0]), 6), Y=round(float(a[1]), 6)),
                                        end=P(X=round(float(b[0]), 6), Y=round(float(b[1]), 6)),
                                        width=float(w), layer=ly, net=numbers[net],
                                        tstamp=str(uuid.uuid4())))
    x0, y0, x1, y1 = outline_mm
    rect = [(x0 - margin_mm, y0 - margin_mm), (x1 + margin_mm, y0 - margin_mm),
            (x1 + margin_mm, y1 + margin_mm), (x0 - margin_mm, y1 + margin_mm)]
    for ly in planes:
        board.zones.append(K["Zone"](
            net=numbers[plane_net], netName=plane_net, layers=[ly],
            hatch=K["Hatch"](style="edge", pitch=0.5), clearance=zone_clearance_mm,
            minThickness=ZONE_MIN_THICKNESS_MM,
            fillSettings=K["FillSettings"](yes=True, thermalGap=0.2, thermalBridgeWidth=0.3),
            polygons=[K["ZonePolygon"](coordinates=[P(X=round(x, 6), Y=round(y, 6))
                                                    for x, y in rect])]))
    board.graphicItems.append(K["GrRect"](
        start=P(X=round(x0 - margin_mm, 6), Y=round(y0 - margin_mm, 6)),
        end=P(X=round(x1 + margin_mm, 6), Y=round(y1 + margin_mm, 6)),
        layer="Edge.Cuts", width=EDGE_WIDTH_MM))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    board.to_file(str(out_path))
    _refuse_non_numeric_tokens(out_path)
    back = Board.from_file(str(out_path))
    num2name = {n.number: n.name for n in back.nets}
    want, got = {}, {}
    for net, ly, *_ in tracks:
        want[(net, ly)] = want.get((net, ly), 0) + 1
    for t in back.traceItems:
        key = (num2name[t.net], t.layer)
        got[key] = got.get(key, 0) + 1
    if want != got:
        raise ValueError(f"{out_path.name}: tracks read back per (net, layer) differ from those "
                         f"written")
    zl = sorted(z.layers[0] for z in back.zones if z.netName == plane_net)
    if zl != sorted(planes):
        raise ValueError(f"{out_path.name}: plane zones read back on {zl}, wrote {sorted(planes)}")
    pn = {(pd.number, pd.net.name if pd.net else None) for pd in back.footprints[0].pads}
    if any(nm is None for _, nm in pn):
        raise ValueError(f"{out_path.name}: a pad read back without a net")
    copper = [ly.name for ly in back.layers if ly.name in COPPER_ORDINALS]
    return [f"  {out_path.name}: {lib_id} as {reference}, {len(back.traceItems)} tracks on "
            f"{sorted({t[1] for t in tracks})}, {plane_net} planes on {sorted(planes)}, copper "
            f"{copper}, dielectrics {[round(d, 4) for d in dielectric_mm]} mm (FR-4 {eps_r:g}), "
            f"Edge.Cuts {x1 - x0 + 2 * margin_mm:.2f} x {y1 - y0 + 2 * margin_mm:.2f} mm"]
