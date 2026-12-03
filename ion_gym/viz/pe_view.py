"""
pe_view.py — node-centred potential-energy landscape ("rubber sheet").

The v51 PE mode drew the effective potential as a flat 60%-opacity heatmap
under the trajectories, which is hard to read. This module renders the
classic PE view instead:

  * a 3-D surface at height z = PE(x, y) with a fine grid-mesh look
    (the green graph-paper sheet),
  * red equipotential contour lines draped ON the surface,
  * ion trajectories draped at the local surface height (the ion "rolls
    on the landscape"), coloured by fate like the 2-D view,
  * electrode plateaus outlined (they are the flat tops — equipotentials
    at the electrode voltage).

Figure-builder and data only (no front end): the engine's
physics.pe_surface computes from it; tests call it headless. Works for any model exposing pe_surface(mz) — the same
DC + RF-Dehmelt reduction validated in validate_pe_surface.py — so the
adiabatic caveat annotation is carried onto the 3-D view too.
"""
from __future__ import annotations
from ion_gym.viz.viz_core import world_off as _world_off
import numpy as np
import plotly.graph_objects as go
from ion_gym.viz import viz_core as V
from ion_gym.viz import viz_core as _VIZ

# Fate colours come from THE single authority, ion_gym.viz.theme.fate_color
# (a local copy once stopped at 3, so station fates drew in a fallback).

# classic palette: pale green sheet, darker green mesh, red contours,
# blue default trajectories.

# trajectory CHANNELS that lie IN each plane, in the same order pe_surface
# returns its (a, b) in-plane coordinate arrays; and the plane's normal
# channel. Name-based — resolved through TrajRecord over the
# guaranteed BASE_CHANNELS prefix (column_names() always puts
# [t,x,y,z,vx,vy,vz] first, so the prefix schema holds for every run).
# "rz": the r-z record frame is x = axial, y = radial (RZModel.PLANES);
# it was reached only through a silent ('x', 'y') fallback. pe_figure_3d
# draws an r-z path's across-axis coordinate at the signed radius
# (view_scene.rz_signed_radius), not the raw y
_PLANE_TRAJ_AXES = {"xy": ("x", "y"), "xz": ("x", "z"), "yz": ("y", "z"),
                    "rz": ("x", "y")}
_PLANE_NORMAL_AXIS = {"xy": "z", "xz": "y", "yz": "x"}

# DRAPE SCOPE: which part of each trajectory is draped on a sliced sheet.
#   "slice" keeps only recorded points within a slab around the slice. The
#           sheet is the PE AT the slice, so this is right wherever the
#           potential changes along the slice normal (a yz cut through a
#           barrier wall lifted far ions onto the wall before the slab).
#   "path"  drapes the whole path, projected onto the sheet. The PE under
#           the path is then the slice's PE, which is exact only where the
#           potential does not change along the normal (an extruded rod
#           set) and an approximation elsewhere. The figure says so.
# A plane the flight CROSSES (its normal is the flight direction, e.g. xy
# for an axial device) leaves "slice" with the few points an ion records
# while passing through the slab: a dot. That is why the tab's "auto"
# resolves to "path" there (resolve_drape_scope).
DRAPE_SCOPES = ("slice", "path")
DRAPE_SCOPE_CHOICES = ("auto",) + DRAPE_SCOPES


def resolve_drape_scope(choice, plane, direction):
    """(scope, reason) for a drape-scope CHOICE on `plane`.

    choice    : "slice" or "path" (returned as given), or "auto".
    plane     : the PE plane ("xy", "xz", "yz", or "rz").
    direction : the source's declared launch direction, a 3-vector
                (spec.source.direction).

    "auto" resolves to "path" when the plane's normal is the single
    largest component of `direction` (the flight crosses the plane), and
    to "slice" otherwise. A direction with no single largest component
    (zero, or a tie such as [1, 1, 0]) cannot name a crossing axis, so
    auto keeps "slice" and the reason says why. A plane with no normal
    (r-z, or a 2-D model) has no slab to apply. Auto keeps "slice", which
    is inert there. The reason is figure text: the figure states which
    scope it used and why.
    """
    if choice not in DRAPE_SCOPE_CHOICES:
        raise ValueError(f"drape scope {choice!r} is not one of "
                         f"{DRAPE_SCOPE_CHOICES}")
    if choice != "auto":
        return choice, f"drape scope: {choice} (chosen)"
    normal = _PLANE_NORMAL_AXIS.get(plane)
    if normal is None:
        return "slice", (f"drape scope: slice (auto, the {plane} plane has "
                         f"no slice normal)")
    d = np.abs(np.asarray(direction, float).reshape(-1))
    if d.size != 3:
        raise ValueError(f"resolve_drape_scope: source direction must be a "
                         f"3-vector, got {list(direction)!r}")
    top = float(d.max())
    if top == 0.0 or int((d == top).sum()) != 1:
        return "slice", (f"drape scope: slice (auto, source direction "
                         f"{list(direction)} has no single dominant axis)")
    flight = "xyz"[int(d.argmax())]
    if flight == normal:
        return "path", (f"drape scope: whole path (auto, the flight runs "
                        f"along {flight}, which crosses the {plane} plane)")
    return "slice", (f"drape scope: near the slice (auto, the flight runs "
                     f"along {flight}, within the {plane} plane)")


def drape_slab_mm(a, b, h_mm):
    """Half-width in mm of the slab a "slice" drape keeps around a sliced
    plane: 10 % of the larger in-plane extent of the sheet (a, b: its
    in-plane coordinates in mm), and at least 3 cells, so a thin confined
    cloud still shows. THE slab rule: pe_figure_3d and the engine's PE
    query both read it here."""
    span = float(max(np.ptp(np.asarray(a, float)),
                     np.ptp(np.asarray(b, float))))
    return max(0.10 * span, 3.0 * float(h_mm))


def pe_masks(ele, trust_cells):
    """(metal, masked) on a PE sheet: metal is every node with an
    electrode label; masked is the metal dilated by `trust_cells` nodes,
    so masked & ~metal is the trust ring, the vacuum where the Dehmelt
    pseudopotential diverges toward the metal and is not trusted."""
    # scipy is a core dependency: imported, never guarded. Without the
    # dilation the trust region changes, which changes the colour/height
    # scale of the whole surface -- a different picture, unannounced (first
    # an `except Exception`, then an `except ImportError`, did exactly that).
    from scipy.ndimage import binary_dilation
    metal = np.asarray(ele) > 0.5
    return metal, binary_dilation(metal, iterations=int(trust_cells))


def electrode_plateaus(PE, ele, masked, metal_mode, trust_cells,
                       electrode_dc=None, charge=1):
    """({electrode label: plateau in eV}, note): where each electrode sits
    on the PE scale under `metal_mode`.

    PE is the sheet (eV); ele its electrode labels; masked the metal and
    trust ring (pe_masks). note is None, or why the 'barrier' plateaus fell
    back to raw DC (the figure and the PE tab state it).

    THE PE SURFACE IS NOT A POTENTIAL: it is an effective energy for the
    SECULAR motion, PSI = q*phi_DC + q*V_pseudo, V_pseudo = q E0^2/(4 m W^2).
    So an RF rod's instantaneous +/-300 V is NOT commensurable with this
    axis, and V_pseudo ~ 1/m makes an RF electrode's effective height
    MASS-DEPENDENT while a DC electrode's is not. The two kinds of
    conductor genuinely do not live on the same footing, and a single
    "drape at the assigned voltage" rule silently pretends they do.

      'mask'    : punch a hole. Promises nothing (no plateau).
      'dc'      : plateau at q*V_DC -- the conductor's TIME-AVERAGED
                  potential (<V sin Wt> = 0). Right for a DC ladder. For an
                  RF rod it reads 0 V, i.e. a VALLEY -- but |E_RF| is
                  LARGEST at the rods, so they are the WALLS of the trap.
                  On an RF device this convention draws the physics upside
                  down.
      'barrier' : plateau at PSI evaluated on the nearest TRUSTWORTHY
                  vacuum cells around that conductor (the median of the
                  trusted nodes within trust_cells + 1 of it) -- the
                  height of the wall the secular ion must actually climb.
                  One rule, no special casing: at a DC surface PSI ->
                  q*phi, so a DC electrode reduces to its own ladder
                  voltage automatically, while an RF rod becomes a wall of
                  the correct (mass-dependent) height.

    THE CATCH, STATED PLAINLY: V_pseudo DIVERGES at the metal surface, and
    that is exactly where the adiabatic approximation has already failed
    (Mathieu q >> 0.4). There is therefore NO well-defined finite wall
    height: the barrier value depends on how far out you stop trusting it
    (trust_cells). That is an arbitrary parameter, not a physical one, so
    it is reported, never hidden. The plateau remains a LANDMARK, not a PE
    value -- but 'barrier' at least puts the landmark on the right side of
    the ion.

    electrode_dc: {label: volts} (the DC each electrode applies); 'dc'
    reads it, and 'barrier' falls back to it, as q*V and SAID so in the
    note, when no trusted ring yields a value."""
    plateau, note = {}, None
    if metal_mode == "barrier":
        trusted = np.isfinite(PE) & ~masked       # vacuum we still believe
        try:
            from scipy.ndimage import binary_dilation as _dil
            for idx in np.unique(np.asarray(ele)):
                idx = int(idx)
                if idx <= 0:
                    continue
                sel = np.asarray(ele) == idx
                ring = _dil(sel, iterations=trust_cells + 1) & trusted
                vals = PE[ring]
                if vals.size:
                    # MEDIAN of the trusted ring: robust to the one cell
                    # nearest a corner, where E0 is largest and the
                    # adiabatic assumption is weakest.
                    plateau[idx] = float(np.median(vals))
        except (ValueError, IndexError, KeyError) as e:
            # Not a silent {}.  Falling back here means the plateau heights
            # shown are the RAW DC, not the measured trusted-ring medians --
            # a different quantity on the same axis, and the reader cannot
            # tell.  Announce the substitution.
            print(f"[pe_view] WARNING: electrode plateau measurement failed "
                  f"({e}); falling back to raw DC for the plateau heights")
            plateau = {}
            note = f"plateau measurement failed ({type(e).__name__}: {e})"
        if not plateau and electrode_dc:          # no ring survived
            if note is None:
                note = "no trusted vacuum ring around any electrode"
            plateau = {int(k): float(v) * float(charge)
                       for k, v in electrode_dc.items()}
    elif metal_mode == "dc" and electrode_dc:
        plateau = {int(k): float(v) * float(charge)
                   for k, v in electrode_dc.items()}
    return plateau, note


def pe_contour_levels(lo, hi, n=13):
    """(step, levels) for contour lines over [lo, hi] eV: the step is the
    smallest of 1, 2, 2.5, 5 times a power of ten that is at least
    (hi - lo) / n, and the levels are its multiples strictly inside
    (lo, hi). A flat range (hi <= lo) has no step and no levels."""
    import math
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return None, []
    x = (hi - lo) / max(int(n), 1)
    p = 10.0 ** math.floor(math.log10(x))
    step = next((m * p for m in (1.0, 2.0, 2.5, 5.0, 10.0)
                 if m * p >= x * 0.999), 10.0 * p)
    k0 = math.ceil(lo / step + 1e-9)
    levels = []
    k = k0
    while k * step < hi - 1e-9 * max(abs(hi), 1.0):
        levels.append(k * step)
        k += 1
    return step, levels


# the PE sheet's components, as compute_component names them, and the words
# a readout uses for each
PE_COMPONENT_LABELS = {"effective": "Effective PE",
                       "dc": "DC part of the PE",
                       "rf": "Pseudopotential"}


def pe_conventions(*, component, metal_mode, trust_cells, h_mm, species,
                   drives, has_pseudo, instant=(), t_us=0.0):
    """The conventions a PE sheet is drawn under, as sentences, in the
    order a front end lists them under the sheet.

    component : 'effective', 'dc' or 'rf' (compute_component's names)
    metal_mode: 'barrier', 'dc' or 'mask'
    species   : the ion's label (ion_envelope.ion_label_both)
    drives    : one phrase per drive group of the deck, as the caller
                shows a drive ("RFA 30 V sin at 2 MHz, phase 0° (pseudo)")
    has_pseudo: True when any drive group composes as a pseudopotential
    instant   : the drive groups evaluated at the lab time t_us"""
    out = []
    if component == "dc":
        out.append("PE = q·φ_DC: the mass-independent part (static, channel "
                   "offsets and 'instant' drives); no pseudopotential.")
    else:
        out.append("PE = q·φ_DC + U, U = q²|E0|²/(4mΩ²) (Dehmelt), per "
                   "drive group by its pe_mode; groups at one frequency "
                   "compose with their phases (sin in quadrature; square in "
                   "or anti-phase, factor π²/6); a table drive is refused."
                   if component == "effective" else
                   "U = q²|E0|²/(4mΩ²) (Dehmelt) alone, per drive group by "
                   "its pe_mode; groups at one frequency compose with their "
                   "phases (sin in quadrature; square in or anti-phase, "
                   "factor π²/6); a table drive is refused.")
    if drives:
        out.append("Drive amplitudes are 0-to-peak (a drive is amplitude "
                   "times its waveform of Ωt + phase): "
                   + "; ".join(drives)
                   + ". E0 is the 0-to-peak field amplitude.")
    if has_pseudo and component != "dc":
        out.append("Valid in the adiabatic regime (Mathieu q ≲ 0.4). The "
                   "tracers always integrate the real time-varying field.")
    elif not has_pseudo:
        out.append("No drive group composes as a pseudopotential, so U is "
                   "zero on this deck.")
    if instant:
        out.append(f"'instant' drive(s) {', '.join(instant)} are drawn as "
                   f"their real potential at lab time t = {float(t_us):g} "
                   f"µs.")
    if metal_mode == "barrier":
        out.append(f"Electrodes: barrier convention (PE on the trusted "
                   f"vacuum, {int(trust_cells)} cells out): a landmark, not "
                   f"a PE value; RF walls scale as 1/m.")
    elif metal_mode == "dc":
        out.append("Electrodes: DC bias (q·V_DC): an RF rod reads 0 V here, "
                   "but |E_RF| is largest at the rods, so on an RF device "
                   "this draws the wall as a valley.")
    else:
        out.append("Electrodes: holes; no plateau is drawn.")
    out.append(f"Trust radius {int(trust_cells)} cells "
               f"({int(trust_cells) * float(h_mm):g} mm at {float(h_mm):g} "
               f"mm): nodes within it are not drawn, because the "
               f"pseudopotential diverges at metal. An arbitrary display "
               f"parameter, not a physical one.")
    out.append(f"Species {species}; one charge per deck.")
    out.append("Values are the solved node values, never resampled; the "
               "color scale and the contours span the trusted vacuum "
               "nodes.")
    return out


# THE default 3-D view every PE figure has always used; camera=None
# resolves to exactly this (the UI's view checkbox off, the API default).
_PE_CAMERA_DEFAULT = dict(eye=dict(x=1.5, y=-1.7, z=0.9))


def camera_eye(azim_deg=-48.6, elev_deg=21.7, dist=2.44, ortho=False):
    """Plotly scene camera from viewing angles: azimuth about +z from +x
    toward +y, elevation above the xy plane, dist = |eye| in plotly's
    normalized units. The DOCUMENTED defaults reproduce the historical
    eye (1.5, -1.7, 0.9) to 3 significant figures; camera=None in
    pe_figure_3d bypasses this and uses that eye exactly."""
    import math as _m
    az, el = _m.radians(float(azim_deg)), _m.radians(float(elev_deg))
    d = float(dist)
    eye = dict(x=d * _m.cos(el) * _m.cos(az),
               y=d * _m.cos(el) * _m.sin(az),
               z=d * _m.sin(el))
    cam = dict(eye=eye)
    if ortho:
        cam["projection"] = dict(type="orthographic")
    return cam


_SHEET =[[0.0, "#d8f3dc"], [0.5, "#b7e4c7"], [1.0, "#74c69d"]]
_MESH = "#2d6a4f"
_CONTOUR = "#c1121f"


def _pe_sampler(x, y, PE):
    """Bilinear PE(x, y) sampler on the model grid (mm in, eV out)."""
    from scipy.interpolate import RegularGridInterpolator
    return RegularGridInterpolator((np.asarray(x), np.asarray(y)), PE,
                                   bounds_error=False, fill_value=None)


def scale_pe(PE, mode="linear", factor=1.0, quantity=("PE", "eV")):
    """Transform PE for the vertical axis.
      linear: PE * factor            (uniform exaggeration)
      asinh : factor*arcsinh(PE/factor)  — ~linear for |PE|<factor,
              logarithmic above, so a deep well stops flattening the
              shallow structure around it. `factor` is the eV knee.
    Returns (PEs, axis_label)."""
    PE = np.asarray(PE, float)
    _q, _u = quantity
    if mode == "asinh":
        s = max(float(factor), 1e-9)
        return s * np.arcsinh(PE / s), f"asinh({_q} / {s:g} {_u})"
    f = float(factor)
    return PE * f, (f"{_q} [{_u}]" if abs(f - 1.0) < 1e-9
                    else f"{_q} x{f:g} [{_u}]")


def slice_index(model, plane, slice_mm):
    """Node index along `plane`'s NORMAL axis for a slice position in mm
    (canonical/world frame, mirror planes at 0 -- the frame the UI's slice
    control and every figure axis use). The ONE mm -> node rule: both PE
    tabs and the API call it.

    Refuses, naming what did not line up, rather than guessing: a plane
    with no normal (a 2-D or r-z model has nothing to slice), a model
    without a grid pitch, and a position outside the solved grid (the
    valid mm range is stated)."""
    ax = {"xy": 2, "xz": 1, "yz": 0}.get(plane)
    A = getattr(model, "A", None)
    if ax is None or A is None or np.ndim(A) != 3:
        raise ValueError(
            f"slice_mm={slice_mm!r}: {type(model).__name__} plane {plane!r} "
            f"has no normal axis to slice (slicing needs a 3-D model and a "
            f"plane in ['xy', 'xz', 'yz'])")
    h = float(getattr(model, "h_mm", 0.0) or 0.0)
    if not h > 0.0:
        raise ValueError(f"{type(model).__name__} has no positive grid "
                         f"pitch h_mm ({h!r}); cannot map mm to a node")
    off = float(_world_off(model)[ax])
    n = int(np.shape(A)[ax])
    k = int(round((float(slice_mm) - off) / h))
    if not (0 <= k < n):
        raise ValueError(
            f"slice {'xyz'[ax]} = {slice_mm!r} mm is outside the solved "
            f"grid [{off:g}, {off + (n - 1) * h:g}] mm ({n} nodes at "
            f"{h:g} mm)")
    return k


def _slice_label(model, plane, index):
    """'z = 1.2 mm (node 12)' for a 3-D slice (auto slices resolved to the
    node the model actually cut), or None where there is no slice."""
    ax = {"xy": 2, "xz": 1, "yz": 0}.get(plane)
    if ax is None or not hasattr(model, "_plane_slice"):
        return None
    _ax, k = model._plane_slice(plane, index)
    pos = float(_world_off(model)[ax]) + k * float(model.h_mm)
    how = "electrode-dense auto" if index is None else "requested"
    return f"slice {'xyz'[ax]} = {pos:.4g} mm (node {k}, {how})"


def model_instant_drives(model):
    """Names of drive groups the PE view evaluates at a LAB TIME (their
    resolved pe_mode is 'instant' — slow waves the ions surf, not
    average). Empty means t_us does not move the surface. Reads the same
    channel-aligned group lists every route's pe_surface reduces:
    planar/r-z `drives`, 3-D `chan_groups`."""
    pairs = getattr(model, "drives", None)
    if pairs is not None:
        groups = [g for _B, g in pairs]
    else:
        groups = list(getattr(model, "chan_groups", []) or [])
    return [g.name for g in groups if g.resolved_pe_mode() == "instant"]


def pe_figure_3d(model=None, mz=None, results=None, *, charge=1,
                 traj_color=None, traj_width=3,
                 n_contours=14, max_traj=60, decimate=1,
                 z_exaggerate=1.0, height=560, stride=1, surface=None,
                 title=None, pe_scale_mode="linear",
                 show_adiabatic_caveat=False, z_aspect=0.55,
                 metal_mode="barrier", electrode_dc=None, plane=None,
                 trust_cells=2, quantity=("PE", "eV"),
                 normal_mm=None, h_mm=0.1, t_us=0.0,
                 component="effective", index=None, slice_mm=None,
                 subtitles=(), camera=None, drape_scope="slice",
                 show_title=True, show_legend=None):
    """node-centred 3-D PE landscape.

    model: planar/r-z model exposing pe_surface(mz, charge)->(x,y,PE,ele).
    surface: optional precomputed (x, y, PE, ele) — lets a caller pick the
        component (DC / RF-pseudo / combined) and reuse a cached reduction.
    stride: decimate the surface grid (>1) for a responsive 3-D render.
    z_exaggerate / pe_scale_mode: vertical scaling (see scale_pe) —
        'linear' uses z_exaggerate as a factor, 'asinh' as an eV knee that
        tames deep wells so they don't obscure shallow detail.
    traj_color / traj_width: appearance of the overlaid ion paths.
        traj_color=None (default) colours each path by its FATE, using the
        same fate colours (viz.theme.fate_color) as every other figure in the toolkit; pass a
        single colour string to draw them all alike, or a {fate: colour}
        dict to override selected fates. Display preference only — it
        changes no value, position or fate.
    title: figure title (be specific: device · component · ion).
    plane: None (default) = the MODEL's own first declared plane ("rz"
        for an r-z model), so a bare call works on every route; an
        explicit plane the model does not declare refuses. With a
        precomputed `surface`, None labels axes as "xy".
    metal_mode: "barrier" (default) draws electrodes AT the barrier
        landmark so the sheet stays INTACT -- no NaN holes or ragged
        tears where metal cuts the slice; "mask" keeps the honest NaN
        holes; "dc" draws q*V_DC.
    camera: None = the default view (eye 1.5,-1.7,0.9, perspective) --
        BYTE-IDENTICAL to every figure before this knob existed. Else a
        dict(azim_deg=, elev_deg=, dist=, ortho=False): azimuth about
        +z from +x toward +y, elevation above the xy plane, dist in
        plotly eye units (~2.4 matches the default), ortho=True for an
        orthographic projection. Built by camera_eye().
    component: 'effective' (DC + RF pseudo), 'dc', 'rf' (pseudo only) or
        'efield' (|E|) -- exactly the PE tab's component selector, via
        compute_component. Ignored when `surface` is given.
    index / slice_mm: the slice on a 3-D model's plane NORMAL, as a node
        index or as a position in mm (the tab's slice control; mapped by
        slice_index, which refuses off-grid positions). Give one, not
        both; neither = the electrode-dense auto slice. The resolved
        slice is stamped on the figure.
    subtitles: extra header lines; placed with every other piece of
        figure text by viz_core.layout_plotly_text, so nothing overlaps.
    t_us: LAB TIME the surface's 'instant' drives are evaluated at (a
        slow travelling wave is drawn where it actually is at t_us, so
        stepping t_us animates the wave). Ignored by surfaces that carry
        no instant drive; the figure is stamped with the time whenever
        the model has one, so a frame lifted into a report says WHEN it
        is.
    show_adiabatic_caveat: only True for RF devices — the adiabatic-
    approximation note is
        meaningless (and misleading) on a purely DC lens.
    normal_mm: the slice position along the plane normal, in the world
        frame. None = derived from the slice that was cut (the usual
        case). It is ONLY a position: whether a slab is applied around it
        is decided by drape_scope, never by passing None.
    drape_scope: "slice" (default) drapes only recorded points within a
        slab around the slice. "path" drapes every point, projected onto
        the sheet, and the footer states that the PE under the path is
        the slice PE. See DRAPE_SCOPES. resolve_drape_scope maps the
        tab's "auto" choice. Every drape is counted in the footer (ions
        passed in, drawn, without a trajectory, beyond max_traj, and for
        "slice" the points inside the slab), so a drape reduced to a dot
        explains itself.
    show_title: True (default) draws the title and the header lines
        under it (slice position, drape scope, lab time). False hides
        them on screen only: they are still recorded in
        fig.layout.meta ("title" and "header"), so an exported figure
        keeps its operating point. Footer lines are not affected.
    show_legend: None (default) draws the legend whenever a trace has an
        entry, True forces it, False hides it.
    """
    if drape_scope not in DRAPE_SCOPES:
        raise ValueError(f"pe_figure_3d: drape_scope {drape_scope!r} is not "
                         f"one of {DRAPE_SCOPES}")
    header = [str(t) for t in subtitles]
    footer = []
    if surface is not None:
        x, y, PE, ele = surface
        if plane is None:
            plane = "xy"                      # display labels only
    else:
        if plane is None:
            plane = V.model_planes(model)[0]
        if index is not None and slice_mm is not None:
            raise ValueError(f"give index OR slice_mm, not both (index="
                             f"{index!r}, slice_mm={slice_mm!r})")
        if slice_mm is not None:
            index = slice_index(model, plane, slice_mm)
        # compute_component owns the plane check and the component split;
        # 'effective' is the very pe_surface call this used to make
        x, y, PE, ele = compute_component(model, mz, charge, component,
                                          plane=plane, index=index,
                                          t_us=t_us)
        if component == "efield" and tuple(quantity) == ("PE", "eV"):
            quantity = ("|E|", "V/mm")   # the label follows the quantity
    _sl = _slice_label(model, plane, index) if model is not None else None
    if _sl is not None:
        header.append(_sl)
        if normal_mm is None:
            _ax = {"xy": 2, "xz": 1, "yz": 0}[plane]
            _k = model._plane_slice(plane, index)[1]
            normal_mm = (float(_world_off(model)[_ax])
                         + _k * float(model.h_mm))
            h_mm = float(model.h_mm)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    PE = np.asarray(PE, float).copy()
    ele = np.asarray(ele)
    if stride and stride > 1:
        x, y = x[::stride], y[::stride]
        PE, ele = PE[::stride, ::stride], ele[::stride, ::stride]

    # The Dehmelt pseudopotential diverges at electrode surfaces (|E|^2 large)
    # where the adiabatic approximation is invalid anyway (Mathieu q >> 0.4).
    # Mask the metal AND a thin adjacent ring (the divergence extends a couple
    # of nodes into vacuum) so the CONFINING WELL sets the colour/height scale.
    metal, _mask = pe_masks(ele, trust_cells)
    from scipy.ndimage import binary_dilation

    # ---- WHERE DOES AN ELECTRODE SIT ON THE PE SCALE? --------------------
    # electrode_plateaus states the three conventions and their catch.
    # why the 'barrier' plateaus fell back to raw DC, if they did: the
    # FIGURE carries it (footer + meta["pe_fallback"]) and the PE tab's
    # status repeats it; a console print alone was missed
    plateau_note = None
    if metal_mode in ("drape", "dc", "barrier"):
        if metal_mode == "drape":
            metal_mode = "dc"                     # legacy alias
        PE[_mask & ~metal] = np.nan               # drop the divergent ring
        plateau, plateau_note = electrode_plateaus(
            PE, ele, _mask, metal_mode, trust_cells,
            electrode_dc=electrode_dc, charge=charge)
        if plateau_note is not None:
            footer.append(f"⚠ electrode heights are RAW DC (q·V), not "
                          f"the measured barrier: {plateau_note}")

        if plateau:
            # the SKIRT (the dropped divergent ring, _mask & ~metal) is
            # part of the same wall landmark: leaving it NaN tore the
            # sheet into stripes wherever rings cut the slice ("holes
            # and rips"). Each electrode's skirt fills at
            # its plateau; where two skirts overlap the WALL is the
            # higher one (max). Metal cells then get their exact
            # plateau, as before.
            wall = np.full(PE.shape, -np.inf)
            for idx, v in plateau.items():
                sel = np.asarray(ele) == idx
                if sel.any():
                    reach = binary_dilation(sel, iterations=int(trust_cells))
                    wall[reach] = np.maximum(wall[reach], v)
            skirt = _mask & ~metal & np.isfinite(wall)
            PE[skirt] = wall[skirt]
            for idx, v in plateau.items():
                sel = np.asarray(ele) == idx
                if sel.any():
                    PE[sel] = v
            left = int(np.isnan(PE[_mask | metal]).sum())
            if left:
                # an electrode whose trusted ring yielded no value (fully
                # enclosed) leaves its cells NaN -- fill at the tallest
                # measured wall and SAY so, never a silent hole
                top = max(plateau.values())
                PE[np.isnan(PE) & (_mask | metal)] = top
                footer.append(f"{left} masked cell(s) had no trusted ring; "
                              f"drawn at the tallest wall ({top:.3g})")
        else:
            PE[metal] = np.nan
    else:
        PE[_mask] = np.nan
    # The cap tames the divergence so the CONFINING WELL sets the scale. It
    # must be computed from the VACUUM only, and applied to the vacuum only:
    # a draped electrode plateau is a landmark at a known voltage, and
    # clipping it would make the landmark report the wrong voltage (a 20 V
    # electrode was rendering at 18.4 V).
    _vac = PE[np.isfinite(PE) & ~metal]
    if _vac.size:
        _cap = float(np.percentile(_vac, 90.0))
        PE = np.where(metal, PE, np.minimum(PE, _cap))

    PEs, z_label = scale_pe(PE, pe_scale_mode, z_exaggerate,
                            quantity=quantity)          # scaled sheet
    Zs = PEs.T                                    # Surface wants (ny, nx)

    lo, hi = float(np.nanmin(PEs)), float(np.nanmax(PEs))
    size = max((hi - lo) / max(n_contours, 1), 1e-9)

    fig = go.Figure()
    fig.add_surface(
        x=np.asarray(x), y=np.asarray(y), z=Zs,
        colorscale=_SHEET, showscale=False, opacity=1.0,
        lighting=dict(ambient=0.85, diffuse=0.4, specular=0.05),
        contours=dict(
            x=dict(show=True, color=_MESH, width=1,
                   start=float(np.min(x)), end=float(np.max(x)),
                   size=max((float(np.max(x)) - float(np.min(x))) / 40, 1e-9)),
            y=dict(show=True, color=_MESH, width=1,
                   start=float(np.min(y)), end=float(np.max(y)),
                   size=max((float(np.max(y)) - float(np.min(y))) / 40, 1e-9)),
            z=dict(show=True, color=_CONTOUR, width=2,
                   start=lo, end=hi, size=size)),
        hovertemplate="x %{x:.2f} mm<br>y %{y:.2f} mm<br>"
                      "PE(scaled) %{z:.3f}<extra></extra>")

    # ---- electrode outlines, PER ELECTRODE, at local (scaled) height
    #
    # This block had three defects stacked, and together they ARE the reported
    # symptom ("electrode numbering and shading is largely absent"):
    #
    #   1. `np.asarray(ele, float) > 0.5` CAST THE int16 LABELS TO A BOOLEAN
    #      MASK.  ele carries the electrode INDEX per node -- that is the
    #      electrode's identity -- and collapsing it to "metal / not metal"
    #      threw the identity away.  This is the same class of defect as the
    #      basis_cache `.astype(bool)` that made every electrode draw at #1's
    #      voltage (doctrine C).
    #   2. `if ii.size < 20000` SILENTLY SKIPPED the whole overlay on a fine
    #      grid.  Not "drew fewer points" -- drew NONE, and said nothing.
    #   3. every electrode was one grey (#333): no shading, no legend.
    #
    # ...and the lot was wrapped in `except Exception: pass`, so if any of it
    # failed the electrodes simply were not there and nobody was told.
    lab = np.asarray(ele)
    if lab.dtype == bool:
        raise ValueError(
            "pe_view got a BOOLEAN ele; it must carry int16 electrode LABELS. "
            "A boolean mask cannot say WHICH electrode a node belongs to, so "
            "the overlay would draw every electrode identically -- the exact "
            "defect this code used to have.")
    ids = [int(v) for v in np.unique(lab) if int(v) > 0]
    dcs = dict(electrode_dc or {})
    vs = [dcs[i] for i in ids if i in dcs]
    lim = max((abs(v) for v in vs), default=0.0)
    spread = (max(vs) - min(vs)) if len(vs) > 1 else 0.0

    import matplotlib.pyplot as _plt
    _cm = _plt.get_cmap(_VIZ.STYLE["cmap"])

    def _col(i):
        if spread > 1e-12 and i in dcs and lim > 0:
            r, g, b, _a = _cm(0.5 + 0.5 * float(dcs[i]) / lim)
            return f"rgb({int(255*r)},{int(255*g)},{int(255*b)})"
        return _VIZ.STYLE["metal"]

    xs, ys = np.asarray(x), np.asarray(y)
    for i in ids:
        m = (lab == i)
        edge = np.zeros_like(m, bool)
        edge[1:, :] |= m[1:, :] ^ m[:-1, :]
        edge[:, 1:] |= m[:, 1:] ^ m[:, :-1]
        ii, jj = np.where(edge)
        if not ii.size:
            continue
        # DECIMATE, never omit.  A cap that silently drops the overlay is a
        # picture that lies by absence; a cap that thins it is a picture that
        # is still true.  The stride is announced in the trace name.
        step = max(1, int(np.ceil(ii.size / 6000)))
        sl = slice(None, None, step)
        v = dcs.get(i)
        nm = f"E{i}" + (f"  {v:+.4g} V" if v is not None else "")
        if step > 1:
            nm += f"  (1/{step})"
        fig.add_scatter3d(
            x=xs[ii[sl]], y=ys[jj[sl]],
            z=PEs[ii[sl], jj[sl]] + 0.01 * (hi - lo + 1e-9),
            mode="markers", marker=dict(size=1.8, color=_col(i)),
            name=nm, hoverinfo="skip", showlegend=True)

    # trajectories draped on the SCALED sheet (sampler on scaled PE).
    # results=None means the caller asked for no drape. An EMPTY sequence
    # means it asked for one and had nothing to give, which is stated.
    if results is not None and len(results) == 0:
        footer.append("drape: the run has no ion results, so nothing is "
                      "draped")
    elif results is not None:
        samp = _pe_sampler(x, y, PEs)
        lift = 0.02 * (hi - lo + 1e-9)
        # NORMAL-axis column + the slice's position. With drape_scope
        # "slice", a SLICED plane only drapes points that live near it.
        # The PE surface is ONE slice at a fixed normal index. An ion far
        # from that slice has a completely different local PE, so draping
        # it on this slice lifted it onto whatever the slice happened to
        # cut (a barrier wall -> an 80 eV spike on a yz cut). "slice"
        # keeps only points within HALF A SLAB of the slice. The slab is
        # generous (10% of the in-plane extent, min a few cells) so a thin
        # confined cloud still shows. "path" keeps every point and states
        # that the PE under the path is the slice PE.
        _norm_ax = _PLANE_NORMAL_AXIS.get(plane)
        _norm_pos = None
        if _norm_ax is not None and normal_mm is not None:
            _norm_pos = float(normal_mm)
            _slab = drape_slab_mm(x, y, h_mm)
        _use_slab = (drape_scope == "slice" and _norm_pos is not None)
        shown = 0
        skipped_far = 0
        no_traj = 0
        over_cap = 0
        pts_total = 0
        pts_drawn = 0
        for r in results:
            if r.traj is None:
                no_traj += 1
                continue
            if shown >= max_traj:
                over_cap += 1
                continue
            pts_total += int(r.traj.shape[0])     # RECORDED, before thinning
            tr = r.traj[::max(int(decimate), 1)]
            # IN-PLANE channels for THIS plane, by NAME. The record
            # wraps the guaranteed BASE prefix [t,x,y,z,vx,vy,vz]; the
            # earlier hard-coded (x, y)-for-every-plane bug drew xz/yz
            # drapes at the wrong coordinate.
            from ion_gym.io.records import TrajRecord
            from ion_gym.io.sim_spec import BASE_CHANNELS
            rec = TrajRecord(tr[:, :len(BASE_CHANNELS)], BASE_CHANNELS)
            if plane not in _PLANE_TRAJ_AXES:
                raise ValueError(
                    f"pe_figure_3d: no trajectory axes for plane {plane!r} "
                    f"(known: {sorted(_PLANE_TRAJ_AXES)})")
            ca, cb = _PLANE_TRAJ_AXES[plane]
            xs, ys = rec[ca], rec[cb]
            cut_at = None
            if plane == "rz":
                # the mirrored r-z sheet: each record at its signed radius
                # sign(y) sqrt(y^2 + z^2), broken where the path goes round
                # the axis (view_scene.rz_signed_radius, the engine's rule)
                from ion_gym.viz.view_scene import rz_signed_radius
                pitch = (float(model.mm_per_gu) if model is not None
                         else float(h_mm))
                ys, cut_at = rz_signed_radius(rec["y"], rec["z"], pitch)
            if _use_slab:
                near = np.abs(rec[_norm_ax] - _norm_pos) <= _slab
                if not near.any():
                    skipped_far += 1
                    continue
                xs, ys = xs[near], ys[near]
            pts_drawn += int(xs.size)
            zs = samp(np.column_stack([xs, ys])) + lift
            if cut_at is not None and cut_at.any():
                # a gap (NaN) before each record where the path changes
                # sides away from the axis, so no chord crosses the sheet
                at = np.flatnonzero(cut_at)
                xs, ys, zs = (np.insert(np.asarray(v, float), at, np.nan)
                              for v in (xs, ys, zs))
            # a summary without a fate is UNKNOWN (grey), never a timeout
            # (this used to default to 2)
            from ion_gym.physics.ion_envelope import summary_fate
            from ion_gym.viz.theme import fate_color
            kind = summary_fate(r.summary)
            # TRAJECTORY COLOUR: fate-coloured by
            # DEFAULT -- the fate is a declared property of the flight and
            # colouring by it costs the reader nothing. But the default is
            # not always the point: on a landscape where every ion shares a
            # fate the palette carries no information, and a figure going
            # into a document may need to match its neighbours. So:
            #   traj_color=None   -> by fate (unchanged)
            #   traj_color="#0ff" -> one colour for every path
            #   traj_color={0: "#d62728", 2: "#00e5ff"} -> per-fate
            #                        override, falling back to fate_color
            if traj_color is None:
                colour = fate_color(kind)       # the one table; unknown grey
            elif isinstance(traj_color, dict):
                colour = traj_color.get(kind, fate_color(kind))
            else:
                colour = traj_color
            fig.add_scatter3d(
                x=xs, y=ys, z=zs, mode="lines",
                line=dict(color=colour, width=traj_width),
                showlegend=False, hoverinfo="skip")
            shown += 1
        # EVERY DRAPE IS COUNTED. A drape the slab cut to a few points
        # (an axial flight on a crossing plane) used to draw dots and say
        # nothing, which read as "no trajectories". The footer now states
        # what was passed in, what was drawn, and why the rest was not.
        _dec = max(int(decimate), 1)
        _cnt = (f"drape: {shown} of {len(results)} ion(s) drawn, "
                f"{pts_drawn} points plotted of {pts_total} recorded"
                + (f" (one plotted per {_dec} recorded)" if _dec > 1 else ""))
        _why = []
        if no_traj:
            _why.append(f"{no_traj} without a recorded trajectory")
        if over_cap:
            _why.append(f"{over_cap} beyond the {max_traj}-path limit")
        if skipped_far:
            # a skipped item is a REPORTED item
            _why.append(f"{skipped_far} with no point inside the slab")
        if _why:
            _cnt += " (" + ", ".join(_why) + ")"
        footer.append(_cnt)
        if _use_slab:
            footer.append(f"draped points lie within ±{_slab:.3g} mm of "
                          f"the {plane} slice at {_norm_ax} = "
                          f"{_norm_pos:.3g} mm")
        elif drape_scope == "path" and _norm_pos is not None:
            footer.append(f"each draped path is projected whole onto the "
                          f"{plane} slice at {_norm_ax} = {_norm_pos:.3g} mm."
                          f" The PE under the path is the slice PE, exact "
                          f"only where the potential does not change along "
                          f"{_norm_ax}")

    _inst = model_instant_drives(model) if model is not None else []
    if _inst:
        header.append(f"instant drive(s) {', '.join(_inst)} at lab time "
                      f"t = {float(t_us):g} µs")
    # the adiabatic caveat describes a pseudopotential: it is attached only
    # when the plotted component contains one
    if show_adiabatic_caveat and component in ("effective", "rf"):
        footer.append("effective RF pseudopotential (adiabatic "
                      "approximation; the full RF tracer is exact)")
    fig.update_layout(
        height=height,
        scene=dict(
            xaxis_title=f"{plane[0]} [mm]" if len(plane) == 2 else "x [mm]",
            yaxis_title=f"{plane[1]} [mm]" if len(plane) == 2 else "y [mm]",
            zaxis_title=z_label,
            aspectmode="manual",
            aspectratio=dict(
                x=(float(np.ptp(x)) / max(float(np.ptp(y)), 1e-9))
                if np.ptp(y) > 0 else 1.6,
                y=1.0, z=max(float(z_aspect), 0.05)),
            camera=camera_eye(**camera) if camera else _PE_CAMERA_DEFAULT))
    if show_title:
        V.layout_plotly_text(fig, title=title, subtitles=header,
                             footers=footer, legend=show_legend)
    else:
        # hidden on screen, kept in the figure's metadata (see docstring)
        V.layout_plotly_text(fig, title=None, subtitles=(),
                             footers=footer, legend=show_legend)
        meta = (dict(fig.layout.meta) if isinstance(fig.layout.meta, dict)
                else {})
        if title:
            meta["title"] = str(title)
        meta["header"] = [str(h) for h in header]
        meta["title_hidden"] = True
        fig.update_layout(meta=meta)
    if plateau_note is not None:
        meta = (dict(fig.layout.meta) if isinstance(fig.layout.meta, dict)
                else {})
        meta["pe_fallback"] = plateau_note
        fig.update_layout(meta=meta)
    return fig


# ------------------------------------------- exported field-window viewer
def field_window_figure(data, meta, t_us, *, component="mag", plane="xy",
                        index=None, slice_mm=None, height=520, title=None):
    """Figure of an EXPORTED field window (field_cycle_io.save_field_window
    npz) at a lab time — the file-side twin of the live PE/|E| views, so a
    window handed to a collaborator can be inspected without the deck.

    data, meta : exactly what field_cycle_io.read_field_window returns.
    t_us       : requested lab time. The view SNAPS to the nearest STORED
                 sample (the file holds frames, not a continuum) and the
                 title states the sample actually shown. A time outside
                 the stored window [t0, t_end] REFUSES with the window
                 named — the file cannot answer for times it does not
                 hold.
    component  : 'mag' (|E|), or 'Ex' / 'Ey' / 'Ez' (a stored component).
    plane/index/slice_mm: for a 3-D window, the principal-plane slice,
                 as a node index or a position in mm on the STORED axis
                 (nearest node; a position outside the stored axis
                 refuses with its range). Default: mid. Give one of
                 index/slice_mm, not both. A 2-D window has only its
                 stored plane and refuses a slice request.

    Returns the plotly figure (saving/showing is the caller's decision).
    """
    times = np.asarray(data["t_us"], float)
    t0, t1 = float(times[0]), float(times[-1])
    t = float(t_us)
    if not np.isfinite(t) or t < t0 or t > t1:
        raise ValueError(
            f"t = {t:g} µs is outside the stored window "
            f"[{t0:g}, {t1:g}] µs ({len(times)} samples); this export "
            f"cannot answer for times it does not hold — re-export with "
            f"save_field_window(t_start_us=..., total_time_us=...) "
            f"covering the time you want")
    i = int(np.argmin(np.abs(times - t)))
    t_shown = float(times[i])
    comps = {"Ex": data["Ex"][i], "Ey": data["Ey"][i], "Ez": data["Ez"][i]}
    if component == "mag":
        F = np.sqrt(sum(np.asarray(c, float) ** 2 for c in comps.values()))
        qlabel = "|E| [V/mm]"
    elif component in comps:
        F = np.asarray(comps[component], float)
        qlabel = f"{component} [V/mm]"
    else:
        raise ValueError(f"component {component!r}: one of "
                         f"['mag', 'Ex', 'Ey', 'Ez']")
    # axes are POSITIONAL (x_mm/y_mm/z_mm are the stored array axes in
    # order); meta["axes"] carries the human names ("x = axial", ...)
    ax_arr = [np.asarray(data["x_mm"], float), np.asarray(data["y_mm"], float),
              np.asarray(data["z_mm"], float)]
    names = list(meta.get("axes", ("x", "y", "z")))
    while len(names) < 3:
        names.append("?")
    if index is not None and slice_mm is not None:
        raise ValueError(f"give index OR slice_mm, not both (index="
                         f"{index!r}, slice_mm={slice_mm!r})")
    if F.ndim == 3:
        _ax = {"xy": 2, "xz": 1, "yz": 0}
        if plane not in _ax:
            raise ValueError(f"plane {plane!r}: a 3-D window slices on "
                             f"['xy', 'xz', 'yz']")
        ax = _ax[plane]
        if slice_mm is not None:
            axv = ax_arr[ax]
            lo_mm, hi_mm = float(axv.min()), float(axv.max())
            if not (lo_mm <= float(slice_mm) <= hi_mm):
                raise ValueError(
                    f"slice {names[ax]} = {slice_mm!r} mm is outside the "
                    f"stored axis [{lo_mm:g}, {hi_mm:g}] mm")
            index = int(np.argmin(np.abs(axv - float(slice_mm))))
        k = F.shape[ax] // 2 if index is None else int(index)
        if not (0 <= k < F.shape[ax]):
            raise ValueError(f"index {index} outside the {names[ax]} axis "
                             f"(0..{F.shape[ax] - 1})")
        sl = [slice(None)] * 3
        sl[ax] = k
        F = F[tuple(sl)]
        in_plane = [j for j in range(3) if j != ax]
        a, b = ax_arr[in_plane[0]], ax_arr[in_plane[1]]
        an, bn = names[in_plane[0]], names[in_plane[1]]
        where = f" · {plane} @ {names[ax]} = {ax_arr[ax][k]:g} mm"
    elif F.ndim == 2:
        if index is not None or slice_mm is not None:
            raise ValueError("this window stores a 2-D plane; it has no "
                             "normal axis to slice")
        a, b = ax_arr[0], ax_arr[1]
        an, bn = names[0], names[1]
        where = ""
    else:
        raise ValueError(f"stored frames have {F.ndim} spatial dims; "
                         f"expected 2 or 3")
    fig = go.Figure(go.Heatmap(x=a, y=b, z=F.T, colorscale="Viridis",
                               colorbar=dict(title=qlabel)))
    dev = meta.get("deck", "exported window")
    held = list(meta.get("held_channels", []))
    fig.update_layout(height=height, xaxis_title=f"{an} [mm]",
                      yaxis_title=f"{bn} [mm]")
    V.layout_plotly_text(
        fig, title=title or f"{dev} · {qlabel}{where}",
        subtitles=[f"sample {i} at t = {t_shown:g} µs"
                   + (f" (requested {t:g})" if abs(t_shown - t) > 1e-12
                      else "")]
        + ([f"HELD over this window: {', '.join(held)}"] if held else []))
    fig.update_yaxes(scaleanchor=None)
    return fig


# ------------------------------------------------- time-series frame export
def save_pe_frames(model, times_us, out_dir, *, mz=None, charge=1,
                   plane=None, index=None, slice_mm=None,
                   component="effective", camera=None,
                   stem="pe", width=900, height=520, gif_path=None,
                   gif_frame_ms=120, fig_kw=None):
    """Render the PE view at each lab time in `times_us` and write one PNG
    per frame (optionally assembling them into an animated GIF).

    THE point of this exporter: a slow 'instant' drive (a travelling
    wave) is drawn where it actually is at each time, so the frame
    series shows the wave marching over the landscape. The vertical
    range and camera are FIXED across the series from the global
    min/max of every frame's surface — per-frame autoscaling makes an
    animation lie about amplitudes.

    model      : a built model (planar / r-z / 3-D) — the same object
                 every other pe_view entry point takes.
    times_us   : iterable of lab times (µs). One frame each, in order.
    out_dir    : directory for the frames (created if absent). Frames
                 are `{stem}_{i:04d}.png`; the time is stamped ON each
                 frame by pe_figure_3d, and the returned manifest pairs
                 every path with its time.
    plane/index/component/mz/charge : exactly compute_component's knobs;
                 slice_mm is the slice as a position in mm (slice_index;
                 give index OR slice_mm). Every frame is stamped with the
                 resolved slice.
    gif_path   : optional path for an animated GIF assembled from the
                 frames via Pillow (`gif_frame_ms` per frame, looping).
    fig_kw     : extra pe_figure_3d keyword arguments (title,
                 z_exaggerate, stride, ...), applied to every frame.

    Returns (frame_paths, gif_path_or_None). PNG rendering is plotly +
    kaleido, which needs a Chrome/Chromium binary; without one this
    RAISES with the remedy rather than writing nothing quietly (set
    BROWSER_PATH to an existing chromium binary — that is the variable
    kaleido honours — or install Chrome / `plotly_get_chrome`).
    """
    import os
    times = [float(t) for t in times_us]
    if not times:
        raise ValueError("times_us is empty — nothing to render")
    if index is not None and slice_mm is not None:
        raise ValueError(f"give index OR slice_mm, not both (index="
                         f"{index!r}, slice_mm={slice_mm!r})")
    if plane is None:
        plane = V.model_planes(model)[0]
    if slice_mm is not None:
        index = slice_index(model, plane, slice_mm)
    os.makedirs(out_dir, exist_ok=True)
    fig_kw = dict(fig_kw or {})
    surfaces = [compute_component(model, mz, charge, component,
                                  plane=plane, index=index, t_us=t)
                for t in times]
    lo = min(float(np.nanmin(PE)) for _x, _y, PE, _e in surfaces)
    hi = max(float(np.nanmax(PE)) for _x, _y, PE, _e in surfaces)
    mode = fig_kw.get("pe_scale_mode", "linear")
    exag = fig_kw.get("z_exaggerate", 1.0)
    zlo, _ = scale_pe(np.array([lo]), mode, exag)
    zhi, _ = scale_pe(np.array([hi]), mode, exag)
    pad = 0.05 * max(float(zhi[0]) - float(zlo[0]), 1e-12)
    paths = []
    for i, (t, surf) in enumerate(zip(times, surfaces)):
        fig = pe_figure_3d(model=model, mz=mz, charge=charge,
                           surface=surf, plane=plane, index=index,
                           component=component, camera=camera,
                           t_us=t, **fig_kw)
        fig.update_scenes(zaxis_range=[float(zlo[0]) - pad,
                                       float(zhi[0]) + pad])
        path = os.path.join(out_dir, f"{stem}_{i:04d}.png")
        try:
            fig.write_image(path, width=int(width), height=int(height))
        except Exception as e:
            raise RuntimeError(
                f"PNG export failed on frame {i} ({path}): plotly image "
                f"export needs kaleido AND a Chrome/Chromium binary. "
                f"Install Chrome (or `plotly_get_chrome`), or point "
                f"BROWSER_PATH at an existing chromium binary (that is "
                f"the variable kaleido honors).") from e
        paths.append(path)
    if gif_path is not None:
        try:
            from PIL import Image
        except ImportError as e:
            raise RuntimeError(
                f"GIF assembly needs Pillow (`pip install pillow`); the "
                f"{len(paths)} PNG frames are already written in "
                f"{out_dir}") from e
        frames = [Image.open(fp).convert("P", palette=Image.ADAPTIVE)
                  for fp in paths]
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                       duration=int(gif_frame_ms), loop=0)
    return paths, gif_path


def compute_component(model, mz, charge, component, plane=None,
                      index=None, t_us=0.0):
    """Return (x, y, PE, ele) for the chosen component:
      'effective' : DC + RF Dehmelt pseudopotential (pe_surface) — the
                    surface the secular motion actually rides.
      'dc'        : the mass-independent potential energy, the model's
                    dc_surface (q*phi_DC with offsets, plus instant drives).
      'rf'        : RF pseudopotential only (effective - dc).
    For a DC-only device (einzel: no RF basis) all three coincide.
    t_us: lab time for 'instant' drives (slow TW) — both terms of the
    split are taken at the SAME time, so 'rf' stays the mass-dependent
    pseudopotential alone and the instant wave sits in the 'dc'
    (mass-independent) term."""
    # ASK the model which planes it has.  This used to CALL pe_surface(plane=)
    # and catch TypeError as a proxy for "2-D" -- a signature probe wearing a
    # capability probe's clothes.  It swallowed every genuine TypeError raised
    # INSIDE pe_surface and re-reported it as "this model has no 'xz' plane",
    # so a solver that threw was diagnosed as a geometry that didn't exist.
    planes = V.model_planes(model)
    if plane is None:
        plane = planes[0]        # not "xy": an r-z model's plane is "rz"
    if plane not in planes:
        raise ValueError(
            f"{type(model).__name__} has no {plane!r} plane; it has {planes}. "
            f"(The UI should not have offered it -- the plane selector is "
            f"driven by the model's declared PLANES.)")
    # only pass `index` when a specific slice was requested; 2-D models
    # (r-z, planar) have no perpendicular axis and their pe_surface takes no
    # index. A kwargs dict keeps the call signature-compatible for both.
    _ikw = {} if index is None else {"index": index}
    if component == "efield":
        # |E| on the SAME plane/slice machinery as PE, so the field can be
        # cut INTO the apparatus (a yz cross-section at a chosen x) rather
        # than only at the fixed mid-plane the transport views show.
        if not hasattr(model, "field_surface"):
            raise ValueError(
                f"{type(model).__name__} exposes no field_surface(); the "
                f"|E| component needs a 3-D model (scene3d/stl3d). Its PE "
                f"components are still available.")
        return model.field_surface(plane=plane, **_ikw)
    x, y, PE_eff, ele = model.pe_surface(mz=mz, charge=charge, plane=plane,
                                         t_us=t_us, **_ikw)
    if component == "effective":
        return x, y, PE_eff, ele
    # THE SPLIT: every model's pe_surface is dc_surface (the mass-independent
    # part: static, offsets, instant drives at t_us) plus the pseudopotential
    # of the given mass, so the dc term is the model's own dc_surface on the
    # same plane and the rf term is the difference. The planar and r-z
    # models once answered pe_surface(mz=None) with the FIRST deck mass's
    # effective surface, so at that mass 'dc' equalled 'effective' and 'rf'
    # read zero on every RF 2-D deck; dc_surface is the one explicit rule.
    # THIRD copy of the sniff, and the most dangerous: it was
    #     try: ... except TypeError: pass   -> fall through to a legacy path.
    # It caught TypeErrors raised by the COMPONENT ARITHMETIC below it, not
    # just by the signature, and then silently answered from a DIFFERENT code
    # path -- so a bug in the subtraction would have returned a plausible
    # surface computed some other way, with no diagnostic at all.  Every model
    # now takes `plane`, so there is nothing to fall back FROM.  It is gone.
    if not hasattr(model, "dc_surface"):
        raise ValueError(
            f"{type(model).__name__} exposes no dc_surface(); the 'dc' and "
            f"'rf' components need the model's mass-independent surface. "
            f"Its 'effective' component is still available.")
    _x, _y, PE_dc, _e = model.dc_surface(charge=charge, plane=plane,
                                         t_us=t_us, **_ikw)
    if PE_dc.shape != PE_eff.shape:
        raise ValueError(
            f"{type(model).__name__}.pe_surface returned {PE_dc.shape} for the "
            f"DC term and {PE_eff.shape} for the effective term on plane "
            f"{plane!r}. These must agree -- the old code silently returned the "
            f"effective surface when they did not, i.e. it showed you 'dc' and "
            f"handed you 'effective'.")
    if component == "dc":
        return x, y, PE_dc, ele
    if component == "rf":
        return x, y, PE_eff - PE_dc, ele
    if component != "effective":
        raise ValueError(f"unknown component {component!r}; use 'effective', "
                         f"'dc' or 'rf'")
    return x, y, PE_eff, ele
