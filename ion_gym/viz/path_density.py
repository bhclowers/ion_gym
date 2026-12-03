"""Where a run's ions spent their time, binned into a view's cells: the
density a viewport draws in place of the paths when there are too many to
draw one by one.

Every record of every ion is binned, none thinned. A cell counts the time
the ions spent in it: each record is weighted by the time it stands for,
half the interval to the record before it plus half the interval to the
one after (the first and last records take only their inner half), so an
ion's weights sum to its flight time and records written at an uneven
pitch count by the time they cover, not by how many there are. On an r-z
deck the section's cells are cells of the z-r plane, not divided by r:
the count is the beam as the section shows it, not a number density per
volume, which would be large and noisy near the axis.

Plain data only; a front end colors each cell's log10 count on a scale
that runs from the surface (the least time next to the surface color).
"""
from __future__ import annotations

import numpy as np

# the record time column, its unit (io.sim_spec.BASE_CHANNEL_UNITS), and
# the unit a cell's count is given in
TIME_CHANNEL = "t"
TIME_UNIT = "us"
COUNT_UNIT = "ion·µs"
# the derived radius a view can bin on: sqrt(y^2 + z^2) of the record
RADIUS = "r"
# the most cells one view's density holds; a default cell size that would
# make more is coarsened to a whole multiple of itself that fits, and says
# so (4 MB of float32 counts)
MAX_CELLS = 1_000_000
# records binned at once (bounds the memory of one pass, not the result)
CHUNK_RECORDS = 1_000_000


def record_weights(t) -> np.ndarray:
    """The time each record of one ion stands for (its record times `t`):
    half the interval to each neighbor, so the weights sum to
    t[-1] - t[0]. One record stands for no time. Refuses times that run
    backward."""
    t = np.asarray(t, float)
    if t.size < 2:
        return np.zeros(t.size)
    d = np.diff(t)
    if np.any(d < 0):
        raise ValueError(f"record times run backward ({int((d < 0).sum())} "
                         f"intervals below zero), so the time a record "
                         f"stands for is not defined")
    w = np.zeros(t.size)
    w[:-1] += 0.5 * d
    w[1:] += 0.5 * d
    return w


def cell_size(spans, pitch_mm: float, cell_mm: float | None) -> tuple:
    """(the cell size in mm, the note): `cell_mm` as given, or by default
    half the solve pitch, coarsened to the smallest whole multiple of it
    that keeps every view under MAX_CELLS (said in the note). spans: each
    view's (horizontal, vertical) extent in mm. Refuses a cell size at or
    below zero, and a given one that makes more than MAX_CELLS cells."""
    def cells(c):
        return max(max(1, int(np.ceil(h / c))) * max(1, int(np.ceil(v / c)))
                   for h, v in spans)
    if cell_mm is not None:
        c = float(cell_mm)
        if not c > 0:
            raise ValueError(f"cell_mm must be above 0, got {cell_mm!r}")
        if cells(c) > MAX_CELLS:
            raise ValueError(f"cells of {c:g} mm make {cells(c):,} cells in "
                             f"one view, past {MAX_CELLS:,}; give larger "
                             f"cells")
        return c, f"{c:g} mm cells"
    base = 0.5 * float(pitch_mm)
    if not base > 0:
        raise ValueError(f"the solve pitch {pitch_mm!r} mm gives no cell size")
    m = 1
    while cells(base * m) > MAX_CELLS:
        m += 1
    c = base * m
    if m == 1:
        return c, f"{c:g} mm cells (half the solve pitch)"
    return c, (f"{c:g} mm cells ({m} times half the solve pitch: "
               f"{base:g} mm would make {cells(base):,} cells, past "
               f"{MAX_CELLS:,})")


def _channel(traj, cols, name):
    """One channel of a record array; RADIUS is sqrt(y^2 + z^2)."""
    if name == RADIUS:
        return np.hypot(traj[:, cols.index("y")], traj[:, cols.index("z")])
    return traj[:, cols.index(name)]


def _edges(lo, hi, c, from_zero):
    """Cell edges at whole multiples of c covering lo..hi (from 0 when
    from_zero: a radius)."""
    a = 0.0 if from_zero else float(np.floor(lo / c) * c)
    n = max(1, int(np.ceil((hi - a) / c - 1e-9)))
    if a + n * c < hi:
        n += 1
    return a + c * np.arange(n + 1)


def density(trajs, cols, views: dict, pitch_mm: float,
            cell_mm: float | None = None) -> dict:
    """Every record of every ion in `trajs` (record arrays with columns
    `cols`, which must hold the time and each channel a view reads) binned
    in each view's cells, each record weighted by the time it stands for
    (record_weights). views: {view id: (horizontal channel, vertical
    channel)}, a channel a record column or RADIUS. Cell edges sit at whole
    multiples of the cell size, from 0 on a radius.

    Returns cell_mm and its note, ions and records binned, and per view:
    counts f4 (nv, nh) in COUNT_UNIT, rows on the vertical axis; level f4,
    log10 of each count, NaN where a cell holds no time (it draws nothing);
    extent_mm; lo and hi of level and count_lo, count_hi over the cells
    that hold time (None when none does); cells_held. Refuses a run with no
    record, a channel the records do not hold, and what record_weights and
    cell_size refuse."""
    cols = list(cols)
    need = {c for hv in views.values() for c in hv} - {RADIUS}
    if any(c == RADIUS for hv in views.values() for c in hv):
        need |= {"y", "z"}
    missing = sorted((need | {TIME_CHANNEL}) - set(cols))
    if missing:
        raise ValueError(f"the records hold no {missing} channel(s); their "
                         f"columns are {cols}")
    trajs = [np.asarray(t, float) for t in trajs if t is not None and len(t)]
    if not trajs:
        raise ValueError("no ion recorded a trajectory, so there is no "
                         "record to bin")
    chans = sorted({c for hv in views.values() for c in hv})
    lo = {c: np.inf for c in chans}
    hi = {c: -np.inf for c in chans}
    for tr in trajs:
        for c in chans:
            v = _channel(tr, cols, c)
            lo[c], hi[c] = min(lo[c], float(v.min())), max(hi[c],
                                                           float(v.max()))
    for c in chans:
        if c == RADIUS:
            lo[c] = 0.0
    spans = [(hi[h] - lo[h], hi[v] - lo[v]) for h, v in views.values()]
    c_mm, note = cell_size(spans, pitch_mm, cell_mm)
    edges = {c: _edges(lo[c], hi[c], c_mm, c == RADIUS) for c in chans}
    counts = {vid: np.zeros((len(edges[v]) - 1, len(edges[h]) - 1))
              for vid, (h, v) in views.items()}
    buf: dict = {c: [] for c in chans}
    wbuf: list = []
    held = 0

    def flush():
        w = np.concatenate(wbuf)
        vals = {c: np.concatenate(buf[c]) for c in chans}
        for vid, (h, v) in views.items():
            counts[vid] += np.histogram2d(vals[v], vals[h],
                                          bins=[edges[v], edges[h]],
                                          weights=w)[0]
        for c in chans:
            buf[c].clear()
        wbuf.clear()

    n_rec = 0
    for tr in trajs:
        wbuf.append(record_weights(tr[:, cols.index(TIME_CHANNEL)]))
        for c in chans:
            buf[c].append(_channel(tr, cols, c))
        held += len(tr)
        n_rec += len(tr)
        if held >= CHUNK_RECORDS:
            flush()
            held = 0
    if wbuf:
        flush()
    out = {}
    for vid, (h, v) in views.items():
        cnt = counts[vid]
        full = cnt > 0
        level = np.full(cnt.shape, np.nan)
        level[full] = np.log10(cnt[full])
        out[vid] = dict(
            counts=cnt.astype(np.float32), level=level.astype(np.float32),
            extent_mm=[float(edges[h][0]), float(edges[h][-1]),
                       float(edges[v][0]), float(edges[v][-1])],
            lo=(float(np.nanmin(level)) if full.any() else None),
            hi=(float(np.nanmax(level)) if full.any() else None),
            count_lo=(float(cnt[full].min()) if full.any() else None),
            count_hi=(float(cnt[full].max()) if full.any() else None),
            cells_held=int(full.sum()))
    return dict(views=out, cell_mm=c_mm, cell_note=note, ions=len(trajs),
                records=n_rec)


def range_text(count_lo, count_hi) -> str:
    """A view's range as the status line reads it."""
    if count_lo is None:
        return "no time spent in any cell"
    return (f"{count_lo:.3g} to {count_hi:.3g} {COUNT_UNIT} per cell (log, "
            f"from the surface)")
