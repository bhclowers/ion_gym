"""The field layer of the views: the solved field drawn under the metal.

One rule for every front end (the web client's Field menu, view.field):

  * the quantity (QUANTITIES): the potential, |E| or the axial component
    of E, each with its name, symbol and unit;
  * the drive snapshot (physics.waveform.SNAPSHOTS): every drive group at
    the reference peak instant (RF peak) or at 0 V (DC only), read from
    the model's own potential_at_drive and efield_at_drive, the arrays the
    kernel flies, on every route;
  * the node values on each 2-D view's cut, exactly at the solved nodes
    (never resampled; NaN on metal nodes), with the same cut and cell
    edges as the view's metal (view_scene.section_image);
  * one scale for every view, from every vacuum node of the solved field
    (field_scale): Auto clips at the 99th percentile of |value|, Full
    takes the largest; |E| reads 0 to the limit, the signed quantities
    -limit to +limit with the neutral at 0;
  * contour levels (pe_view.pe_contour_levels, the one level rule) and
    their lines on each cut (marching squares on the node values, a cell
    touching metal skipped);
  * the same node values of every drawn cut as a CSV (cuts_csv), at full
    precision, for Export cuts (CSV).

Lengths are mm, potentials V, fields V/mm. Arrays are numpy.
"""
from __future__ import annotations

import math

import numpy as np

from ion_gym.viz import theme

# the quantities, in menu order: label (the menu's word), legend (the
# legend row's name), symbol, unit, signed (a diverging scale with its
# neutral at 0) and help
QUANTITIES = {
    "potential": dict(label="Potential", legend="Potential φ", symbol="φ",
                      unit="V", signed=True,
                      help="The potential φ in V; the signed scale, neutral "
                           "at 0 V"),
    "e_mag": dict(label="|E|", legend="|E|", symbol="|E|", unit="V/mm",
                  signed=False,
                  help="The field magnitude in V/mm; the magnitude scale"),
    "e_axial": dict(label="E axial", legend="E axial (z component)",
                    symbol="E_z", unit="V/mm", signed=True,
                    help="The axial component of E in V/mm, signed; the "
                         "signed scale, neutral at 0"),
}
# the drive snapshots (physics.waveform.SNAPSHOTS), in menu order
DRIVES = {
    "rf_peak": dict(label="RF peak", phrase="at RF peak",
                    help="Every drive group at the reference peak instant "
                         "ω t = π/2 on its own clock (a sine group at its "
                         "amplitude times cos(phase)), on the DC: the one "
                         "convention for every view"),
    "dc": dict(label="DC only", phrase="DC only",
               help="Every drive group at 0 V (offsets kept): the static "
                    "field the DC sets"),
}
RANGES = {
    "auto": dict(label="Auto",
                 help="Vacuum nodes up to the 99th percentile of |value|; "
                      "nodes beyond draw at the end colors"),
    "full": dict(label="Full",
                 help="Every vacuum node, the largest included"),
}
# Auto's clip: this percentile of |value| over the vacuum nodes (numpy's
# 'lower' method: a node value, never an interpolated one)
AUTO_PERCENTILE = 99.0
# the field controls of the theme tokens ('field'): shading and contours,
# each switched apart, with the opacity and line counts they step through
_CONTROLS = theme.field_controls()
# the contour line counts the menu steps through (contours off draws none;
# view.field still takes 0 for no levels)
LINE_STEPS = tuple(_CONTROLS["contours"]["lines"]["steps"])
# the shading opacities the menu steps through
OPACITY_STEPS = tuple(_CONTROLS["shading"]["opacity"]["steps"])
# the layer after a solve: the potential at RF peak, Auto range, contours
# on in the scale color and shading off (switched on, at its default
# opacity), so ion paths over the field keep their own colors
DEFAULTS = dict(quantity="potential", drive="rf_peak", range="auto",
                lines=_CONTROLS["contours"]["lines"]["default"],
                shading=_CONTROLS["shading"]["default"],
                contours=_CONTROLS["contours"]["default"],
                opacity=_CONTROLS["shading"]["opacity"]["default"])
# the most contour lines view.field takes
LINES_MAX = max(LINE_STEPS)
# how the 3-D view treats the field
NOT_IN_3D = ("the 3-D view shades no field (a 3-D field is never one "
             "projection); it marks the cuts the sections show")
OFF = dict(_CONTROLS["off"])


def menu() -> dict:
    """The Field menu as data: the choices of each control with their
    labels and help (each quantity with the kind of scale it is drawn
    on), the line counts and opacities it steps through, and the defaults
    after a solve. A front end shows these words."""
    def rows(table):
        return [dict(id=k, label=v["label"], help=v["help"])
                for k, v in table.items()]
    quantities = [dict(r, kind=scale_kind(r["id"])) for r in rows(QUANTITIES)]
    return dict(off=dict(OFF), quantities=quantities,
                drives=rows(DRIVES), ranges=rows(RANGES),
                line_steps=list(LINE_STEPS),
                opacity_steps=list(OPACITY_STEPS), defaults=dict(DEFAULTS),
                note=("One scale for every view, from every vacuum node of "
                      "the solved field, so moving a cut never rescales. "
                      "Metal nodes carry no field value."))


def check(quantity, snapshot, range_, lines):
    """Refuse a choice the layer does not have, by name."""
    from ion_gym.physics.waveform import SNAPSHOTS
    if quantity not in QUANTITIES:
        raise ValueError(f"quantity {quantity!r}: one of {list(QUANTITIES)}")
    if snapshot not in SNAPSHOTS:
        raise ValueError(f"drive {snapshot!r}: one of {list(SNAPSHOTS)}")
    if range_ not in RANGES:
        raise ValueError(f"range {range_!r}: one of {list(RANGES)}")
    if not 0 <= int(lines) <= LINES_MAX:
        raise ValueError(f"lines {lines} is outside 0 to {LINES_MAX}")


def node_values(model, quantity, snapshot):
    """(values, note): the quantity at a drive snapshot on the model's
    stored nodes (float64; the r-z half plane r >= 0, a 3-D build's whole
    grid), read from the model's potential_at_drive or efield_at_drive,
    and a note when the model has no such component (a planar solve has
    no axial one: 0 on every node). A model that does not declare them is
    refused by name."""
    for attr in ("AXIAL_AXIS", "potential_at_drive", "efield_at_drive"):
        if not hasattr(model, attr):
            raise ValueError(f"{type(model).__name__} does not declare "
                             f"{attr}, so its field cannot be drawn as a "
                             f"layer")
    if quantity == "potential":
        return np.asarray(model.potential_at_drive(snapshot), float), None
    comps = model.efield_at_drive(snapshot)
    if quantity == "e_mag":
        return np.sqrt(sum(np.square(c) for c in comps.values())), None
    if quantity != "e_axial":
        raise ValueError(f"quantity {quantity!r}: one of {list(QUANTITIES)}")
    axial = comps.get(model.AXIAL_AXIS)
    if axial is None:
        shape = next(iter(comps.values())).shape
        return np.zeros(shape), (
            "the 2-D solve has no axial (z) component: E axial is 0 on "
            "every node")
    return np.asarray(axial, float), None


def drive_statement(spec, snapshot) -> dict:
    """The drive a snapshot draws, as data and text: each drive group's
    voltage at it (amplitude times its snapshot weight, plus its offset),
    in deck order. A table group at RF peak is refused (snapshot_weight's
    words)."""
    from ion_gym.physics.waveform import group_kind, group_om, snapshot_weight
    groups = []
    for g in spec.geometry.rf_groups or []:
        w = snapshot_weight(group_kind(g), group_om(g),
                            math.radians(float(g.phase_deg)),
                            float(getattr(g, "duty", 0.5)), snapshot, g.name)
        v = float(g.amplitude_v) * w + float(getattr(g, "offset_v", 0.0))
        groups.append(dict(name=g.name, volts=v + 0.0))
    d = DRIVES[snapshot]
    parts = ", ".join(f"{x['name']} {x['volts']:+.4g} V" for x in groups)
    text = d["label"] + (f": {parts}, on the DC" if parts else
                         ": no drive group, the DC alone")
    return dict(id=snapshot, label=d["label"], phrase=d["phrase"],
                help=d["help"], groups=groups, text=text)


def field_scale(values, labels, quantity, range_) -> dict:
    """The one scale of every view: over every vacuum node (labels 0) of
    the solved field. lim is the largest |value| (Full) or its
    AUTO_PERCENTILE percentile (Auto, numpy's 'lower': a node's own
    value); a signed quantity reads -lim to +lim with the neutral at 0,
    |E| 0 to lim. clipped counts the vacuum nodes beyond lim; zero says
    every vacuum node reads 0; empty says Auto's limit is 0 while some
    node is not. A non-finite vacuum value is refused."""
    q = QUANTITIES[quantity]
    vac = np.asarray(labels) == 0
    v = np.asarray(values, float)[vac]
    if v.size == 0:
        raise ValueError("the solved field has no vacuum node to scale")
    bad = int((~np.isfinite(v)).sum())
    if bad:
        raise ValueError(f"{bad:,} vacuum node(s) of the solved field are "
                         f"not finite; the field layer draws none of it")
    mags = np.abs(v)
    top = float(mags.max())
    if range_ == "full":
        lim = top
        rule = f"Full: the largest |value| of {v.size:,} vacuum nodes"
    else:
        lim = float(np.percentile(mags, AUTO_PERCENTILE, method="lower"))
        rule = (f"Auto: the {AUTO_PERCENTILE:g}th percentile of |value| "
                f"over {v.size:,} vacuum nodes")
    signed = bool(q["signed"])
    return dict(lo=-lim if signed else 0.0, hi=lim, lim=lim, top=top,
                rule=range_, rule_text=rule, signed=signed,
                clipped=int((mags > lim).sum()), n_nodes=int(v.size),
                zero=top == 0.0, empty=lim == 0.0 < top)


def contour_levels(lo, hi, lines):
    """(step, levels) for `lines` asked over [lo, hi]: the one level rule
    (pe_view.pe_contour_levels) over lines + 1 intervals, so about that
    many levels fall strictly inside; 0 lines asks for none."""
    from ion_gym.viz.pe_view import pe_contour_levels
    if int(lines) <= 0:
        return None, []
    return pe_contour_levels(lo, hi, int(lines) + 1)


def scale_kind(quantity) -> str:
    """The kind of field scale a quantity is drawn on: 'signed' (a
    diverging scale, neutral at 0) for a signed quantity, 'magnitude' for
    |E|. The viewer's choice of that kind (theme scales.choices) colors it;
    view.field names the kind, never the colors."""
    return "signed" if QUANTITIES[quantity]["signed"] else "magnitude"


def _nodes_of(edges):
    e = np.asarray(edges, float)
    return 0.5 * (e[:-1] + e[1:])


def contour_segments(img, h_nodes, v_nodes, levels):
    """Contour lines of a node image (nb, na; rows on the vertical axis)
    at each level, by marching squares: in every cell of four finite nodes
    (a cell touching metal, NaN, is skipped) each edge whose ends straddle
    the level (one below, one at or above) is crossed where the line
    between its nodes reaches it; two crossings make one segment, four (a
    saddle) two, paired in edge order. Returns (segments f4 (S, 2, 2) as
    [[h0, v0], [h1, v1]] in mm, level i2 (S): each segment's level
    index)."""
    z = np.asarray(img, float)
    hn, vn = np.asarray(h_nodes, float), np.asarray(v_nodes, float)
    nb, na = z.shape
    segs, labs = [], []
    if nb < 2 or na < 2:
        return np.zeros((0, 2, 2), np.float32), np.zeros(0, np.int16)
    # corners of each cell, counterclockwise from the lower left; edges
    # e0 bottom (c0-c1), e1 right (c1-c2), e2 top (c2-c3), e3 left (c3-c0)
    c = [z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]]
    H = np.broadcast_to(hn[None, :], z.shape)
    V = np.broadcast_to(vn[:, None], z.shape)
    ph = [H[:-1, :-1], H[:-1, 1:], H[1:, 1:], H[1:, :-1]]
    pv = [V[:-1, :-1], V[:-1, 1:], V[1:, 1:], V[1:, :-1]]
    finite = np.isfinite(c[0]) & np.isfinite(c[1]) & np.isfinite(c[2]) \
        & np.isfinite(c[3])
    for n, L in enumerate(levels):
        above = [ci >= L for ci in c]
        cross = np.zeros(c[0].shape + (4,), bool)
        ch = np.zeros(c[0].shape + (4,))
        cv = np.zeros(c[0].shape + (4,))
        with np.errstate(invalid="ignore", divide="ignore"):
            for e in range(4):
                a, b = e, (e + 1) % 4
                hit = finite & (above[a] != above[b])
                t = np.where(hit, (L - c[a]) / (c[b] - c[a]), 0.0)
                cross[..., e] = hit
                ch[..., e] = ph[a] + t * (ph[b] - ph[a])
                cv[..., e] = pv[a] + t * (pv[b] - pv[a])
        count = cross.sum(-1)
        sel = count >= 2
        if not sel.any():
            continue
        X, CH, CV, K = cross[sel], ch[sel], cv[sel], count[sel]
        order = np.argsort(~X, axis=1, kind="stable")   # crossed edges first
        pts_h = np.take_along_axis(CH, order, 1)
        pts_v = np.take_along_axis(CV, order, 1)
        for first, second, keep in ((0, 1, K >= 2), (2, 3, K == 4)):
            if not keep.any():
                continue
            s = np.stack([np.stack([pts_h[keep, first], pts_v[keep, first]],
                                   1),
                          np.stack([pts_h[keep, second],
                                    pts_v[keep, second]], 1)], 1)
            segs.append(s)
            labs.append(np.full(len(s), n, np.int16))
    if not segs:
        return np.zeros((0, 2, 2), np.float32), np.zeros(0, np.int16)
    return (np.concatenate(segs).astype(np.float32),
            np.concatenate(labs).astype(np.int16))


def _line_crossings(vals, nodes, levels):
    """[(position, level index)] where a line of node values crosses each
    level (between two finite neighbors, linearly)."""
    out = []
    v = np.asarray(vals, float)
    for n, L in enumerate(levels):
        for j in range(len(v) - 1):
            p, q = v[j], v[j + 1]
            if not (np.isfinite(p) and np.isfinite(q)) or (p >= L) == (q >= L):
                continue
            out.append((nodes[j] + (L - p) / (q - p) * (nodes[j + 1]
                                                         - nodes[j]), n))
    return out


def _extruded_segments(img, he, ve, extruded, levels):
    """Contour lines of a planar deck's extruded axial view: where the
    section's line crosses each level, a line across the extruded cell."""
    if extruded == "h":
        line, nodes = img[:, 0], _nodes_of(ve)
        segs = [[[he[0], x], [he[-1], x]]
                for x, _n in _line_crossings(line, nodes, levels)]
    else:
        line, nodes = img[0, :], _nodes_of(he)
        segs = [[[x, ve[0]], [x, ve[-1]]]
                for x, _n in _line_crossings(line, nodes, levels)]
    labs = [n for _x, n in _line_crossings(line, nodes, levels)]
    return (np.asarray(segs, np.float32).reshape(-1, 2, 2),
            np.asarray(labs, np.int16))


def section_nodes(spec, grid, view, values):
    """A 2-D section view's node values on its cut: (vals float64 (nb,
    na), rows on the vertical axis, NaN on metal nodes; h_edges, v_edges,
    extruded), the cut, cells and edges of the view's metal
    (view_scene.section_image). The one selection the layer draws and the
    CSV writes."""
    from ion_gym.viz import view_scene as VS
    img, he, ve, extruded = VS.section_image(spec, grid, view, values)
    lab, _he, _ve, _x = VS.section_image(spec, grid, view)
    vals = np.where(np.asarray(lab) > 0, np.nan, np.asarray(img, float))
    return vals, he, ve, extruded


def section_field(spec, grid, view, values, levels) -> dict:
    """A 2-D section view's field: the node values on its cut as cells
    (values f4 (nb, na), rows on the vertical axis, NaN on metal nodes;
    section_nodes) and the contour lines at each level."""
    vals, he, ve, extruded = section_nodes(spec, grid, view, values)
    if extruded is None:
        segs, seg_level = contour_segments(vals, _nodes_of(he),
                                           _nodes_of(ve), levels)
    else:
        segs, seg_level = _extruded_segments(vals, he, ve, extruded, levels)
    return dict(kind="cells", values=np.ascontiguousarray(vals, np.float32),
                extent_mm=[float(he[0]), float(he[-1]), float(ve[0]),
                           float(ve[-1])],
                cell_mm=[float(he[1] - he[0]), float(ve[1] - ve[0])],
                segments=segs, segment_level=seg_level)


def ring_nodes(grid, values, node):
    """An r-z deck's end-on node values at one axial node: the radial line
    of nodes, float64 (nr), NaN on metal nodes, node j at radius j h. The
    one selection the rings draw and the CSV writes."""
    lab = np.asarray(grid.labels)[int(node)]
    return np.where(lab > 0, np.nan, np.asarray(values, float)[int(node)])


def end_on_rings(grid, values, node, levels, segments) -> dict:
    """An r-z deck's end-on field at one axial node, revolved: each
    vacuum node at radius j h as a ring of cells [(j - 1/2) h, (j + 1/2) h]
    (the axis node [0, h/2]) in its own value: values f4 (nr) (NaN on
    metal nodes), the rings as a 2-D mesh (positions f4 (V, 2), index i4
    (T, 3), vertex_node i2 (V): the node each vertex's ring is), and the
    contour circles where the radial line of nodes crosses each level, as
    segments (S, 2, 2) of `segments` per circle with their level index."""
    h = grid.pitch_mm
    vals = ring_nodes(grid, values, node)
    th = np.linspace(0.0, 2 * np.pi, segments + 1)
    ct, st = np.cos(th), np.sin(th)
    pos, idx, vnode = [], [], []
    nv = 0
    j = np.arange(segments)
    for r in range(len(vals)):
        if not np.isfinite(vals[r]):
            continue
        r_in, r_out = max((r - 0.5) * h, 0.0), (r + 0.5) * h
        pos.append(np.stack([np.r_[r_in * ct, r_out * ct],
                             np.r_[r_in * st, r_out * st]], 1))
        a, b = nv + j, nv + segments + 1 + j
        idx += [np.stack([a, b, b + 1], 1), np.stack([a, b + 1, a + 1], 1)]
        vnode.append(np.full(2 * (segments + 1), r))
        nv += 2 * (segments + 1)
    radii = _line_crossings(vals, np.arange(len(vals)) * h, levels)
    segs, labs = [], []
    for rad, n in radii:
        p = np.stack([rad * ct, rad * st], 1)
        segs.append(np.stack([p[:-1], p[1:]], 1))
        labs.append(np.full(segments, n))
    r_max = (len(vals) - 0.5) * h
    return dict(
        kind="rings", values=vals.astype(np.float32),
        positions=(np.concatenate(pos) if pos else np.zeros((0, 2))
                   ).astype(np.float32),
        index=(np.concatenate(idx) if idx else np.zeros((0, 3))
               ).astype(np.int32),
        vertex_node=(np.concatenate(vnode) if vnode else np.zeros(0)
                     ).astype(np.int16),
        extent_mm=[-r_max, r_max, -r_max, r_max],
        segments=(np.concatenate(segs) if segs else np.zeros((0, 2, 2))
                  ).astype(np.float32),
        segment_level=(np.concatenate(labs) if labs else np.zeros(0)
                       ).astype(np.int16))


def cut_nodes(spec, grid, view, values):
    """(coords, vals, what): one drawn 2-D view's nodes as rows: coords
    {deck axis: float64 (n,)} in mm on each axis the solve has (a 3-D
    section's cut axis at the cut), vals float64 (n,) NaN on metal nodes,
    and what the rows are, in words. The values are section_nodes' or
    ring_nodes', the ones the layer draws: an r-z end-on view gives each
    radial node once, at its radius on the deck's y, which the view
    revolves into a ring; a planar deck's axial view gives the x–y
    section's line at the cut, which the view extrudes over z."""
    cut = view.get("cut")
    if grid.coords == "rz" and view["kind"] == "end-on":
        vals = ring_nodes(grid, values, cut["node"])
        n = len(vals)
        return ({"x": np.full(n, float(cut["at_mm"])),
                 "y": np.arange(n) * grid.pitch_mm}, vals,
                f"{cut['text']}: each radial node once, at its radius (the "
                f"view revolves it into a ring)")
    vals, he, ve, extruded = section_nodes(spec, grid, view, values)
    ha, va = view["h_axis"]["deck_axis"], view["v_axis"]["deck_axis"]
    hn, vn = _nodes_of(he), _nodes_of(ve)
    coords = {}
    if extruded is None:
        V, H = np.meshgrid(vn, hn, indexing="ij")
        coords[ha], coords[va] = H.ravel(), V.ravel()
    elif extruded == "h":
        coords[va] = vn
    else:
        coords[ha] = hn
    vals = vals.ravel()
    if cut is not None and cut["axis"] not in coords:
        coords[cut["axis"]] = np.full(vals.size, float(cut["at_mm"]))
    if grid.coords == "rz":
        what = "the solved half plane mirrored about the axis"
    elif extruded is not None:
        what = (f"the x–y section's line at {cut['text']} (the view "
                f"extrudes it over z)")
    elif cut is not None:
        what = cut["text"]
    else:
        what = "the solved plane"
    return coords, vals, what


def _file_part(text) -> str:
    import re
    return re.sub(r"[^A-Za-z0-9.-]+", "_", str(text)).strip("_")


def csv_head_lines(head) -> list:
    """A CSV's '#' lines: every line of every head text starts with '# ',
    so a line break in a name (a deck's or a run's) cannot start a row a
    CSV reader would take for data. The client's csvOf follows the same
    rule."""
    import re
    return [f"# {part}" for t in head for part in re.split(r"\r\n|\r|\n",
                                                           str(t))]


def cuts_csv(spec, grid, views, values, quantity, snapshot, value_name,
             head) -> dict:
    """Every drawn 2-D view's cut as one CSV: '#' lines (`head`, then one
    per view: what its rows are and how many), one header line (view, the
    deck-frame coordinates in mm named as the views name them, the value
    as the legend names it with its unit), then one row per node of each
    cut (cut_nodes): coordinates to 12 significant figures, the value at
    full float64 precision, empty on a metal node. Returns data (bytes),
    filename (the deck, quantity, drive and each cut's position), n_rows
    and rows per view id."""
    import csv
    import io

    from ion_gym.viz import view_scene as VS
    names = VS.axis_table(grid.kind)["names3d"]
    axes = "xyz"[:np.asarray(grid.labels).ndim]
    parts, per_view, lines = [], {}, csv_head_lines(head)
    cuts = {}
    for v in views:
        coords, vals, what = cut_nodes(spec, grid, v, values)
        missing = [a for a in axes if a not in coords]
        if missing:
            raise ValueError(f"view {v['id']!r}: its rows have no {missing} "
                             f"coordinate")
        parts.append((v["id"], coords, vals))
        per_view[v["id"]] = int(vals.size)
        lines += csv_head_lines([f"view {v['id']} ({v['label']}): {what}; "
                                 f"{vals.size:,} nodes"])
        c = v.get("cut")
        if c is not None:
            cuts[c["axis"]] = f"{c['name']}{c['at_mm'] + 0.0:g}mm"
    buf = io.StringIO()
    buf.write("\n".join(lines) + "\n")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["view", *(f"{names[a]} (mm)" for a in axes), value_name])
    for vid, coords, vals in parts:
        cols = [coords[a] for a in axes]
        for i, val in enumerate(vals):
            w.writerow([vid, *(f"{c[i] + 0.0:.12g}" for c in cols),
                        repr(float(val)) if np.isfinite(val) else ""])
    name = "_".join(p for p in (_file_part(spec.name) or "deck", quantity,
                                snapshot, *(cuts[a] for a in sorted(cuts)))
                    if p)
    data = buf.getvalue().encode("utf-8")
    return dict(data=data, filename=_file_part(name) + ".csv",
                n_rows=sum(per_view.values()), rows=per_view)


def zero_reason(spec, quantity, snapshot, note) -> str:
    """Why a quantity is 0 on every vacuum node, in words: the model's own
    note (no such component), every electrode at 0 V DC (DC only), or the
    plain fact."""
    q, d = QUANTITIES[quantity], DRIVES[snapshot]
    if note is not None:
        return f"{q['legend']}: {note}. Nothing to shade."
    if snapshot == "dc":
        dcs = [float(spec.dc_effective(e)) for e in spec.geometry.electrodes]
        offs = [float(getattr(g, "offset_v", 0.0))
                for g in spec.geometry.rf_groups or []]
        if not any(dcs) and not any(offs):
            return ("Every electrode is at 0 V DC and no drive group has an "
                    "offset, so the DC-only field is zero on every node. "
                    "Nothing to shade; choose RF peak.")
    return (f"{q['legend']} {d['phrase']} is 0 {q['unit']} on every vacuum "
            f"node of the solved field. Nothing to shade.")
