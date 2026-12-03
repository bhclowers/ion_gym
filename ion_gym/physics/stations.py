"""stations -- apply a SimSpec's declared StationSpec planes to recorded
trajectories (bounding planes are absolute and cannot
represent a detector; stations are the deck-carried impact/record planes
with transmission windows).

The kernel is untouched: stations are evaluated on trajectory records
with linear in-step interpolation, which is EXACT when both bracketing
records are field-free.  A "detect" station is ABSORBING: the ion's
first in-window crossing is its detection event and every later record
is nonphysical -- consumers of this module never see them.  A crossing
whose bracketing records may be in-field is flagged, never silently
trusted.
"""
import numpy as np

__all__ = ["station_hits", "first_detection",
           "kernel_stations", "unsupported_stations_notice",
           "station_terminates",
           "station_planes", "bound_planes", "kernel_planes",
           "FATE_APERTURE_PLATE", "FATE_DETECT", "FATE_IMPACT_PLANE",
           "WINDOW_STOPS", "PLATE_FATES"]

_AX = {"x": "x", "y": "y", "z": "z"}

_INF = float("inf")

# fate codes the kernels assign to a terminating station crossing. These
# are the wire contract between this module and every tracer that
# consumes its output; they are named here so no route re-declares them.
# A kernel plane whose fate is in WINDOW_STOPS stops an ion crossing
# INSIDE its window; any other plane stops an ion crossing OUTSIDE it
# (the aperture plate; a bound carries an empty window, so every crossing).
FATE_APERTURE_PLATE = 5
FATE_DETECT = 6
FATE_IMPACT_PLANE = 7
WINDOW_STOPS = (FATE_DETECT, FATE_IMPACT_PLANE)
# the fates of the two physical plates (a stop, never an arrival)
PLATE_FATES = (FATE_APERTURE_PLATE, FATE_IMPACT_PLANE)


def _reaches_kernel(st):
    """THE classification of one station: True when it becomes a kernel
    plane (impact_plane; aperture_plate; detect with on_hit='splat'),
    False when it is post-hoc bookkeeping only (detect with
    on_hit='pass'). Anything else REFUSES by name -- both callers below
    used to `continue` past an unknown kind, or a detect with a missing
    on_hit, as if it were post-hoc, so a station the deck declared could
    do nothing with no word."""
    kind = getattr(st, "kind", "")
    name = getattr(st, "name", "<unnamed>")
    if kind in ("impact_plane", "aperture_plate"):
        return True
    if kind == "detect":
        on_hit = getattr(st, "on_hit", None)
        if on_hit == "splat":
            return True
        if on_hit == "pass":
            return False                  # pass-detect: post-hoc only
        raise ValueError(
            f"station {name!r}: kind='detect' needs on_hit 'pass' or "
            f"'splat', got {on_hit!r}")
    raise ValueError(
        f"station {name!r}: kind {kind!r} is not a station kind "
        f"(detect, impact_plane, aperture_plate; 'record' and 'aperture' "
        f"were retired -- SimSpec.validate names the replacement)")


def station_planes(spec, world_off_mm=(0.0, 0.0, 0.0)):
    """A spec's stations as kernel planes: (axis, value_mm, sign, window4,
    fate).

    THE single implementation of the ruled station contract, shared by
    every route, so a fix cannot land on one builder and drift on the
    others (the defect that left planar/r-z/stl2d silently ignoring
    stations while stl3d honoured them).

    sign is 0.0: a station terminates on a crossing in EITHER direction.
    window4 is (t1_lo, t1_hi, t2_lo, t2_hi) over the two axes transverse
    to the station, in "xyz" order.

    The kinds that reach a kernel, and their window senses:
      impact_plane (fate 7): a plane that STOPS ions — crossings INSIDE
        the window stop, outside pass. Empty window = the whole plane
        stops.
      detect + on_hit="splat" (fate 6): a DETECTOR PATCH — crossings
        INSIDE the window ABSORB (the detection event), outside pass.
        Empty window = full-plane detector.
      aperture_plate (fate 5): a PLATE with an opening, the window — the
        inverse sense: crossings INSIDE the window pass, OUTSIDE stop.
        Empty window = a wall (nothing passes).
    The kernels read the sense from the fate: WINDOW_STOPS stop inside.
    detect + on_hit="pass" never reaches a kernel: it is post-hoc
    trajectory bookkeeping (station_hits), and is skipped here.

    `world_off_mm` converts the CANONICAL frame the deck is authored in
    (and that the display and records use) to the frame the kernel flies:
    field = canonical - offset. Routes that unfold a mirrored axis pass
    their offset; routes that fly the authored frame pass zeros.

    Refuses, rather than silently misreading:
      - a window key naming the station's OWN axis (a plane cannot be
        constrained along its own normal, and treating it as
        "unconstrained" silently turns an aperture_plate wall into a
        full-aperture pass-through)
      - a window pair that is not (lo, hi) with lo <= hi
    """
    off = dict(zip("xyz", [float(v) for v in world_off_mm]))
    out = []
    for st in (getattr(spec, "stations", None) or []):
        if not _reaches_kernel(st):
            continue                      # pass-detect: post-hoc only
        kind = st.kind
        sax = st.axis
        name = getattr(st, "name", "<unnamed>")
        t1, t2 = [a for a in "xyz" if a != sax]
        wd = st.window or {}
        if sax in wd:
            raise ValueError(
                f"station {name!r}: window names its own axis "
                f"{sax!r}. A plane cannot be windowed along its own "
                f"normal — a window constrains the two TRANSVERSE axes "
                f"({t1!r}, {t2!r}). Remove the {sax!r} entry (an empty "
                f"window means the whole plane for detect and "
                f"impact_plane, a solid wall for aperture_plate).")
        for a, w in wd.items():
            if len(w) != 2 or float(w[0]) > float(w[1]):
                raise ValueError(
                    f"station {name!r}: window[{a!r}] = {list(w)!r} is "
                    f"not a (lo, hi) pair with lo <= hi.")

        def _pair(a):
            w = wd.get(a)
            if w is None:
                return (-_INF, _INF)          # unconstrained axis
            return (float(w[0]) - off[a], float(w[1]) - off[a])

        if wd:
            win = (*_pair(t1), *_pair(t2))
        elif kind == "aperture_plate":
            win = (_INF, -_INF, _INF, -_INF)  # wall: nothing inside
        else:   # impact_plane, detect+splat: the whole plane is inside
            win = (-_INF, _INF, -_INF, _INF)
        out.append((sax, float(st.pos_mm) - off[sax], 0.0, win,
                    _KIND_FATE[kind]))
    return out


# the fate each kernel-plane kind assigns (detect here is detect+splat:
# _reaches_kernel admits no other detect)
_KIND_FATE = {"aperture_plate": FATE_APERTURE_PLATE, "detect": FATE_DETECT,
              "impact_plane": FATE_IMPACT_PLANE}


def station_terminates(st, point):
    """The fate a crossing of station `st` at `point` (x, y, z, mm, in the
    frame the station is authored in) assigns: FATE_APERTURE_PLATE,
    FATE_DETECT, FATE_IMPACT_PLANE, or None when the ion passes. The same
    window senses the kernels apply to station_planes' output, for
    callers that meet a station OUTSIDE a kernel -- the analytic drift
    beyond the solved domain, where a plane downstream must still stop
    the ion."""
    if not _reaches_kernel(st):
        return None                       # pass-detect: never terminates
    wd = st.window or {}
    p = dict(zip("xyz", (float(v) for v in point)))
    inside = bool(wd) and all(float(w[0]) <= p[a] <= float(w[1])
                              for a, w in wd.items())
    if st.kind == "aperture_plate":
        # a plate: inside the opening passes; an empty window is a wall
        return None if inside else FATE_APERTURE_PLATE
    # impact_plane, detect + splat: inside stops; empty window = the
    # whole plane
    return _KIND_FATE[st.kind] if (inside or not wd) else None


def kernel_stations(spec):
    """The stations that WOULD become kernel planes — i.e. the ones whose
    effect on a flight is real (detect+splat absorbs, impact_plane and
    aperture_plate stop ions), not the post-hoc bookkeeping ones.

    A route that cannot hand planes to its kernel uses this to report
    what it is unable to honour; detect+on_hit="pass" is deliberately
    NOT listed, because it is fully served post-hoc on every route and
    warning about it would train users to ignore the notice.
    """
    return [st for st in (getattr(spec, "stations", None) or [])
            if _reaches_kernel(st)]


def unsupported_stations_notice(spec, route, fix):
    """A LOUD, specific notice for stations a route cannot honour, or
    None when there is nothing to report.

    Never a silent skip: a station that changes a flight everywhere else
    but does nothing here is exactly the failure that made a working
    splat look broken for a week. The message names each
    station, says what it would have done, and states the fix — it does
    not merely announce that something was ignored.
    """
    affected = kernel_stations(spec)
    if not affected:
        return None
    lines = []
    for st in affected:
        nm = getattr(st, "name", "<unnamed>")
        kind = st.kind      # kernel_stations: a plate or detect+splat
        what = {"detect": "would ABSORB ions crossing inside its window "
                          "(detector patch)",
                "impact_plane": "would STOP ions crossing inside its "
                                "window (impact plane)",
                "aperture_plate": "would STOP ions crossing outside its "
                                  "window (plate with an opening)"}[kind]
        lines.append(f"  - {nm!r} ({kind} at {st.axis}="
                     f"{float(st.pos_mm):g} mm) {what}")
    return (f"[stations] NOT HONORED on the {route} route — "
            f"{len(affected)} station(s) below will have NO effect on "
            f"this flight:\n" + "\n".join(lines) + f"\n  {fix}\n"
            f"  Arrival-time stations (detect with on_hit='pass') are "
            f"unaffected: those are post-hoc and work on every route.")

def bound_planes(bounds, world_off_mm=(0.0, 0.0, 0.0)):
    """Enabled bounding planes as (axis, value_mm, sign) for a kernel.

    sign = -1 terminates on a crossing DOWNWARD through the plane (a min
    plane), +1 upward (a max plane). Bounding planes are absolute
    whole-plane kills and carry no window — a route whose kernel takes
    per-face bound flags does not need this and should not call it.
    """
    off = dict(zip("xyz", [float(v) for v in world_off_mm]))
    out = []
    for ax in ("x", "y", "z"):
        if getattr(bounds, f"{ax}_min_on", False):
            out.append((ax, float(getattr(bounds, f"{ax}_min"))
                        - off[ax], -1.0))
        if getattr(bounds, f"{ax}_max_on", False):
            out.append((ax, float(getattr(bounds, f"{ax}_max"))
                        - off[ax], +1.0))
    return out


def kernel_planes(spec, world_off_mm=(0.0, 0.0, 0.0)):
    """Stations THEN bounds, the order the tracers have always received.

    Station planes are 5-tuples and bounding planes 3-tuples; the tracer
    distinguishes them by length.
    """
    return (station_planes(spec, world_off_mm)
            + bound_planes(spec.bounds, world_off_mm))



def _interp_state(tr, ix, j, f, channels):
    out = {}
    for c in channels:
        a, b = tr[j, ix[c]], tr[j + 1, ix[c]]
        out[c] = float(a + f * (b - a))
    return out


def station_hits(traj, cols, station, *, t_min_us=1.0e-3):
    """All crossings of one station plane, in time order.

    Returns a list of dicts (t_us, x/y/z, vx/vy/vz, k) where k counts
    plane crossings INCLUDING out-of-window ones (so k is the crossing
    ordinal, comparable across stations).  Crossings whose interpolated
    time is <= t_min_us are dropped: an ion born exactly ON a plane
    manufactures a spurious sign flip at index 0 (measured) and t_min
    guards it. The test is on the crossing's own time, not the time its
    interval starts, so a real crossing inside the first recorded
    interval (a decimated or two-row record) is kept.
    """
    ix = {c: i for i, c in enumerate(cols)}
    ax = _AX[station.axis]
    q = traj[:, ix[ax]] - float(station.pos_mm)
    hits = []
    k = 0
    # HALF-OPEN crossing test: between samples j and j+1 when sample j is
    # strictly on one side and j+1 is on the plane or past it. A sample
    # exactly ON the plane belongs to one interval only -- a sign-change
    # test counted -, 0, + as two crossings at the same instant.
    a, b = q[:-1], q[1:]
    crossing = ((a < 0) & (b >= 0)) | ((a > 0) & (b <= 0))
    for j in np.nonzero(crossing)[0]:
        f = q[j] / (q[j] - q[j + 1])
        st = _interp_state(traj, ix, j, f,
                           ("t", "x", "y", "z", "vx", "vy", "vz"))
        if st["t"] <= t_min_us:
            continue
        st["t_us"] = st.pop("t")
        st["k"] = k
        k += 1
        inside = True
        for wax, (lo, hi) in (station.window or {}).items():
            if not (float(lo) <= st[wax] <= float(hi)):
                inside = False
                break
        st["in_window"] = inside
        hits.append(st)
    return hits


def first_station_crossing(traj, cols, spec, *, name=None, kind=None,
                           t_min_us=1.0e-3):
    """First in-window crossing of ONE declared station, of ANY kind
    (detect, impact_plane or aperture_plate -- the crossing scan is the
    same plane geometry either way).  `name`/`kind` filter the declared stations;
    exactly one must match.  Returns the hit dict or None (a MISS).
    Refuses ambiguity and absent stations by name -- a station the deck
    does not declare cannot be silently invented.
    """
    sts = [st for st in spec.stations
           if (kind is None or st.kind == kind)
           and (name is None or st.name == name)]
    want = f"'{kind}' " if kind is not None else ""
    if not sts:
        raise ValueError(
            f"first_station_crossing: the spec declares no matching "
            f"{want}station (name={name!r}); station planes live in the "
            f"DECK, not in analysis kwargs")
    if len(sts) > 1:
        raise ValueError(
            f"first_station_crossing: {len(sts)} {want}stations match "
            f"name={name!r}; pass the station name explicitly: "
            f"{[d.name for d in sts]}")
    for h in station_hits(traj, cols, sts[0], t_min_us=t_min_us):
        if h["in_window"]:
            return h
    return None


def first_detection(traj, cols, spec, *, name=None, t_min_us=1.0e-3):
    """First in-window crossing of the named "detect" station (or the
    only detect station when name is None).  The detect-only contract:
    analyses that mean "the detector" refuse a name that is actually an
    impact plane.  Same scan as first_station_crossing(kind="detect").
    """
    try:
        return first_station_crossing(traj, cols, spec, name=name,
                                      kind="detect", t_min_us=t_min_us)
    except ValueError as e:
        # keep this function's long-standing diagnostic wording (callers
        # and their tests match on it), cause chained
        if "declares no matching" in str(e):
            raise ValueError(
                "first_detection: the spec declares no matching 'detect' "
                f"station (name={name!r}); detection planes live in the "
                "DECK, not in analysis kwargs") from e
        raise



# impact_hits' keys as a table's columns: (key, label, unit); 'mz' is shown
# as the hit's species (an ion label), so it carries no unit here, and
# analysis.impact names it from the label mode (ion_mode_noun)
HIT_COLUMNS = (("station", "Surface", None), ("x", "x", "mm"),
               ("y", "y", "mm"), ("z", "z", "mm"), ("t_us", "t", "us"),
               ("mz", "Mass", None))


def impact_hits(spec, cols, results):
    """Per-ion arrivals on every impact surface of one flight: declared
    stations and enabled boundary faces, as dicts with keys station, x,
    y, z, t_us, and mz. The Impact Analysis tab and the publication run
    figure both read this list, so the two cannot disagree.

    spec : the SimSpec that flew. cols : the record column names of the
    flight's trajectories. results : the flight's per-ion results, each
    with .traj (record array) and .summary (the kernel summary dict).

    Stations use station_hits, the crossing convention the station
    statistics use, with the window senses of station_planes. A 'detect'
    station with on_hit='splat' logs an ion's first in-window crossing
    (where the patch absorbs it); with on_hit='pass', every in-window
    crossing. An 'impact_plane' logs an ion's first in-window crossing
    (where it stops). An 'aperture_plate' is a plate whose window is its
    opening: it logs an ion's first crossing OUTSIDE the window (the
    splat on the plate; crossings through the opening pass and are not
    impacts). Either with an empty window is a wall: every crossing.
    An ion that ended on an enabled bound (fate 1 or 3) is an impact on
    the face its terminal coordinate sits at or beyond (moved here from
    SimApp._impact_from_results, unchanged in behaviour).
    """
    stns = list(getattr(spec, "stations", None) or [])
    if not cols:
        raise ValueError("impact_hits: no record columns; pass the column "
                         "names the flight's record arrays carry")
    # NO early return on "no stations" any more: boundary faces
    # feed this tab too (unified surfaces).
    hits = []
    for r in results:
        traj = getattr(r, "traj", None)
        if traj is None or not len(traj):
            continue
        for st in stns:
            crossings = station_hits(traj, cols, st)
            if st.kind in ("aperture_plate", "impact_plane") \
                    and not st.window:
                hs = crossings                # a wall: every crossing
            elif st.kind == "aperture_plate":
                # a plate: the opening passes, the plate outside it splats
                hs = [h for h in crossings if not h["in_window"]][:1]
            elif st.kind == "impact_plane":
                # stops the ion at its first in-window crossing
                hs = [h for h in crossings if h["in_window"]][:1]
            else:
                hs = [h for h in crossings if h["in_window"]]
                if getattr(st, "on_hit", None) == "splat":
                    hs = hs[:1]               # the patch absorbs
            for h in hs:
                hits.append(dict(station=st.name, x=h.get("x"),
                                 y=h.get("y"), z=h.get("z"),
                                 t_us=h.get("t_us"),
                                 mz=r.summary.get("mz")))
    # BOUNDARY FACES JOIN THE SAME STREAM:
    # an ion that terminated on an enabled bound is an impact on
    # that face, in exactly the shape the plot consumes. The
    # summary carries the EXACT terminal state (x/y/z_end, tof),
    # so no decimation slop; the face an ion belongs to is the
    # enabled plane its pinned coordinate sits on (half-pitch
    # tolerance), labeled by enabled_planes() -- the stats
    # table's own naming authority.
    from ion_gym.physics.stats import enabled_planes
    # SIDE-AWARE face assignment. Termination happens ON
    # CROSSING, so the terminal coordinate sits AT OR PAST the
    # bound by up to a step -- a symmetric half-pitch window
    # dropped most ejected ions (measured: 1 of 6 assigned on the
    # quad deck). A face claims an ion when the pinned coordinate
    # is at-or-beyond it (small inward tolerance for exact
    # landings); with several candidates the LARGEST penetration
    # wins -- that is the face that ended the flight.
    _h = float(getattr(spec.geometry, "mm_per_gu", 0.0) or 0.0)
    _tol = max(_h / 2.0, 1e-6)
    _b = getattr(spec, "bounds", None)
    _axi = {"x": "x_end", "y": "y_end", "z": "z_end"}
    _faces = []
    for lbl, ax, val in enabled_planes(spec):
        side = ("min" if (_b is not None and
                          getattr(_b, f"{ax}_min_on", False) and
                          float(getattr(_b, f"{ax}_min")) ==
                          float(val)) else "max")
        _faces.append((lbl, str(ax), float(val), side))
    for r in results:
        sm = getattr(r, "summary", {}) or {}
        if sm.get("kind") not in (1, 3):
            continue
        best = None   # (penetration, label)
        for lbl, ax, val, side in _faces:
            key = _axi.get(ax)
            if key is None or sm.get(key) is None:
                continue
            c = float(sm[key])
            pen = (c - val) if side == "max" else (val - c)
            if pen >= -_tol and (best is None or pen > best[0]):
                best = (pen, lbl)
        if best is not None:
            hits.append(dict(
                station=best[1], x=sm.get("x_end"),
                y=sm.get("y_end"), z=sm.get("z_end"),
                t_us=sm.get("tof"), mz=sm.get("mz")))
    return hits
