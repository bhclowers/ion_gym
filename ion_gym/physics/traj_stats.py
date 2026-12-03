"""
traj_stats.py — trajectory-ensemble thermal & confinement statistics.

Formalizes the notebook-05 estimators (var_temperature, secular_micro)
into ONE importable implementation so the optimizer, notebooks, and any
gate consume the same math (two writers of the same statistic always
drift apart). Operates on the (results, cols, spec) triple produced by
`sim_build.build_run` + fly and received by `physics.optimize` metrics.

Conventions (all pinned, none assumed):
- Framework units mm / us / Da / V / K / Torr; velocities are converted to
  m/s only inside the temperature estimators.
- STEADY WINDOW: statistics use samples with
  t >= (1 - steady_frac) * t_max_us (default: the last quarter), so the
  launch transient does not pollute steady-state readouts. Every report
  states the window.
- T_var = m * Var(v) / kB per axis — variance of VELOCITY, never of KE
  (Var(KE) maps to no temperature). Drift-robust.
- Secular / micromotion split: per-RF-period window means (secular) vs
  residual (micromotion), period taken from the SLOWEST declared RF group
  (covers every faster drive's cycle). Refused, not guessed, when the
  spec declares no RF group.
- EMITTANCE: pooled-sample RMS emittance over the steady window,
  eps_u = sqrt(<u^2><v_u^2> - <u v_u>^2) about pooled means, in mm*mm/us.
  This pools time samples of a steady-state cloud rather than one time
  slice; reports say "pooled".
- CLEARANCE: distance (mm) from each recorded sample to the nearest metal
  cell, via a Euclidean distance transform of the spec's OWN rasterized
  electrode masks on the anchored grid (`anchored_grid` +
  `electrode_mask` — the identical code path the builder voxelizes with,
  so displayed clearance == solver geometry).
- E2 EXPOSURE: mean over steady samples of e_field^2 [(V/mm)^2]. In the
  collisional regime (nu >> omega) drive power into an ion is
  P ~ q K E^2, so this is the drive-heating surrogate under test. It is
  reported as None (with a stated reason) when the run did not record the
  'e_field' channel; the OBJECTIVE factory, by contrast, refuses.

Fate convention for confinement (stats.py pin): 2 = timeout = still
confined at t_max; 0 = impact. `confined_fate` is a parameter.
"""
from __future__ import annotations

import math
from typing import Callable, Optional, Sequence

import numpy as np

# Universal constants from the one authority (CODATA 2018).
from ion_gym.physics.constants import (K_B as KB_J,      # J/K   # noqa: E402
                                       K_B_EV as KB_EV,  # eV/K
                                       KG_AMU)           # kg per Da
MMUS_TO_MS = 1.0e3             # mm/us -> m/s


# ------------------------------------------------------------ primitives
def var_temperature(v_mmus, m_kg: float) -> float:
    """Drift-subtracted temperature T = m*Var(v)/kB (v in mm/us)."""
    v = np.asarray(v_mmus, float) * MMUS_TO_MS
    return float(m_kg * np.var(v) / KB_J)


def secular_micro(t_us, v_mmus, period_us: float):
    """Split velocity into per-RF-period window means (secular) and the
    residual (micromotion). Returns (secular, micro) arrays or
    (None, None) when the record is too short to window."""
    t = np.asarray(t_us, float)
    v = np.asarray(v_mmus, float)
    if len(t) < 4 or not period_us or period_us <= 0.0:
        return None, None
    win = np.floor((t - t[0]) / period_us).astype(int)
    # Per-window means via bincount, O(N). The loop this replaces
    # (`for w in unique(win): sec[win == w] = ...`) rescanned the whole
    # record once per RF window -- O(N x W), ~1e10 comparisons on a
    # millisecond gas-phase trajectory -- and froze the UI from the
    # thermal-assess button (a hang dump had both stale-pulse
    # stacks parked on the masked assignment). Same numbers, same
    # dtype: sum/count per window, broadcast back by inverse index.
    _uniq, inv = np.unique(win, return_inverse=True)
    sums = np.bincount(inv, weights=v)
    counts = np.bincount(inv)
    sec = (sums / counts)[inv]
    return sec, v - sec


def slowest_rf_period_us(spec) -> float:
    """Longest period among the deck's active RF drives
    (SimSpec.active_rf_frequencies: positive frequency and nonzero
    amplitude), which covers every faster drive's cycle. Refuses when
    there is none -- a confinement thermal split without a drive period
    is a caller error, not a default."""
    freqs = spec.active_rf_frequencies()
    if not freqs:
        raise ValueError(
            "spec declares no active RF drive (a group with a positive "
            "frequency and a nonzero amplitude); secular/micromotion "
            "windowing needs the drive period. Pass period_us explicitly "
            "if this run is DC-only.")
    return 1.0e6 / min(freqs)


def steady_slice(t_us, t_max_us: float, steady_frac: float):
    """Boolean mask selecting the trailing steady window."""
    t = np.asarray(t_us, float)
    return t >= (1.0 - float(steady_frac)) * float(t_max_us)


# ------------------------------------------------------------ clearance
def metal_distance_field(spec):
    """(dist_mm, xs, ys): Euclidean distance to nearest metal on the
    spec's own anchored grid, from the same electrode_mask rasterization
    the builder uses. Planar (2-D) geometries only."""
    from scipy.ndimage import distance_transform_edt
    from ion_gym.physics.raster2d import (anchored_grid, electrode_mask,
                                          plane_grid_views)
    xs, ys, _anchor = anchored_grid(spec)
    # plane_grid_views, not meshgrid: see raster2d. NOTE the
    # indexing -- this site used indexing="xy", so the views are built on
    # the SWAPPED axis order to keep the same (ny, nx) shape.
    Y, X = plane_grid_views(ys, xs, "clearance map")
    metal = np.zeros(X.shape, bool)
    for el in spec.geometry.electrodes:
        metal |= electrode_mask(el, X, Y)
    if not metal.any():
        raise ValueError("spec rasterizes to zero metal cells — clearance "
                         "against nothing is undefined (check shapes/pitch).")
    h = float(spec.geometry.mm_per_gu)
    dist = distance_transform_edt(~metal, sampling=h)
    return dist, xs, ys


def sample_clearance(results, cols: Sequence[str], spec,
                     steady_frac: float = 0.25):
    """Per-sample distance-to-metal (mm) pooled over the ensemble's
    steady window, by nearest-node lookup on the distance field. Samples
    outside the grid clip to the edge node (boundary clearance is then a
    lower-bound estimate; confined ions never leave the grid)."""
    dist, xs, ys = metal_distance_field(spec)
    from ion_gym.io.records import TrajRecord
    t_max = float(spec.integration.t_max_us)
    h = float(spec.geometry.mm_per_gu)
    out = []
    for r in results:
        rec = TrajRecord(r.traj, cols)
        m = steady_slice(rec["t"], t_max, steady_frac)
        if not m.any():
            continue
        jx = np.clip(np.rint((rec["x"][m] - xs[0]) / h).astype(int),
                     0, len(xs) - 1)
        jy = np.clip(np.rint((rec["y"][m] - ys[0]) / h).astype(int),
                     0, len(ys) - 1)
        out.append(dist[jy, jx])
    if not out:
        raise ValueError("no steady-window samples in any trajectory — "
                         "t_max/steady_frac exclude every record "
                         f"(t_max={t_max} us, steady_frac={steady_frac}).")
    return np.concatenate(out)


# ------------------------------------------------------------ report
def _pooled_axis(results, cols, axis: str, steady_frac: float, t_max: float):
    """(u, v_u, t, ion_index) pooled over the steady window; ion_index is
    the index WITHIN the given results list."""
    from ion_gym.io.records import TrajRecord
    us, vs, ts, ks = [], [], [], []
    for k, r in enumerate(results):
        rec = TrajRecord(r.traj, cols)
        t = rec["t"]
        m = steady_slice(t, t_max, steady_frac)
        if m.any():
            us.append(rec[axis][m])
            vs.append(rec["v" + axis][m])
            ts.append(t[m])
            ks.append(np.full(m.sum(), k))
    if not us:
        return None
    return (np.concatenate(us), np.concatenate(vs),
            np.concatenate(ts), np.concatenate(ks))


def rms_emittance(u_mm, v_mmus) -> float:
    """Pooled-sample RMS emittance about pooled means, mm*mm/us."""
    u = np.asarray(u_mm, float) - np.mean(u_mm)
    v = np.asarray(v_mmus, float) - np.mean(v_mmus)
    det = np.mean(u * u) * np.mean(v * v) - np.mean(u * v) ** 2
    return float(math.sqrt(max(det, 0.0)))


def operating_point(spec) -> str:
    """One-line operating point for report labels (doctrine: every
    certified number carries its tune inline)."""
    gs = ", ".join(
        "{n} {a:g}V0-p {f:g}kHz ph{p:g}".format(
            n=g.name, a=g.amplitude_v, f=g.frequency_hz / 1e3,
            p=g.phase_deg)
        for g in (spec.geometry.rf_groups or []))
    # dc_effective, not e.dc: a certified number's operating point must
    # state the voltage the solver RECEIVED, and an add-mode (float) DC
    # group contributes at composition, not in e.dc
    dcs = ", ".join("{0} {1:g}V".format(e.name, spec.dc_effective(e))
                    for e in spec.geometry.electrodes
                    if spec.dc_effective(e) not in (None, 0.0))
    from ion_gym.physics.ion_envelope import charge_str
    mz = "/".join("{0:g}".format(m) for m in (spec.source.mz_list or []))
    mz = f"{mz} Da {charge_str(spec.source.charge)}"
    return ("RF[{gs}] DC[{dcs}] {p:g} Torr {gas} mass {mz} "
            "n={n} t_max {tm:g}us dt {dt:g}ns").format(
        gs=gs, dcs=dcs or "-", p=spec.collisions.P_torr,
        gas=spec.collisions.gas, mz=mz or "-", n=spec.source.n_ions,
        tm=spec.integration.t_max_us, dt=spec.integration.dt_ns)


def _species_block(sub, cols, spec, m_da, steady_frac, t_max, p_us,
                   confined_fate, axes, dist_lookup):
    """All metrics for ONE species (the sub-list of results at mass m_da).
    Thermal fields are None (with 'note') when the species left no
    steady-window samples — an infeasible candidate is REPORTED, not a
    crash and not a silent skip."""
    kinds = [r.summary.get("kind") for r in sub]
    blk = {"mz": float(m_da), "n": len(sub),
           "retention": kinds.count(confined_fate) / max(len(sub), 1),
           "fate_counts": {int(k): kinds.count(k)
                           for k in sorted(set(kinds))}}
    m_kg = float(m_da) * KG_AMU
    excess = []
    for ax in axes:
        pooled = _pooled_axis(sub, cols, ax, steady_frac, t_max)
        if pooled is None:
            blk["T_var_" + ax] = None
            blk["note"] = ("no steady-window samples (species lost before "
                           "the window) — thermal stats undefined")
            continue
        u, v, t, k = pooled
        T_var = var_temperature(v, m_kg)
        sec_all, mic_all = [], []
        for kk in np.unique(k):
            sel = k == kk
            sc, mc = secular_micro(t[sel], v[sel], p_us)
            if sc is not None:
                sec_all.append(sc)
                mic_all.append(mc)
        blk["T_var_" + ax] = T_var
        if sec_all:
            blk["T_sec_" + ax] = var_temperature(
                np.concatenate(sec_all), m_kg)
            blk["T_mic_" + ax] = var_temperature(
                np.concatenate(mic_all), m_kg)
        blk["eps_" + ax] = rms_emittance(u, v)
        blk["sigma_" + ax] = float(np.std(u))
        excess.append(T_var - float(spec.collisions.T_k))
    blk["excess_T_K"] = float(np.mean(excess)) if excess else None

    if "e_field" in cols:
        from ion_gym.io.records import TrajRecord
        vals = []
        for r in sub:
            rec = TrajRecord(r.traj, cols)
            m = steady_slice(rec["t"], t_max, steady_frac)
            if m.any():
                vals.append(rec["e_field"][m] ** 2)
        blk["e2_exposure"] = (float(np.mean(np.concatenate(vals)))
                              if vals else None)
    else:
        blk["e2_exposure"] = None

    clr = dist_lookup(sub)
    if clr is None:
        blk["clearance_p5"] = None
        blk["clearance_p50"] = None
    else:
        blk["clearance_p5"] = float(np.percentile(clr, 5))
        blk["clearance_p50"] = float(np.percentile(clr, 50))
    return blk


def confinement_report(results, cols: Sequence[str], spec, *,
                       steady_frac: float = 0.25,
                       axes: Sequence[str] = ("x", "y"),
                       confined_fate: int = 2,
                       period_us: Optional[float] = None) -> dict:
    """Confinement/thermal metrics, PER SPECIES, for one flown ensemble.

    Structure:
      top level : n, fate_counts, steady_frac, rf_period_us, T_bath_K,
                  operating_point
      species   : {mz: block} — per-species retention, per-axis
                  T_var/T_sec/T_mic [K], eps [mm*mm/us], sigma [mm],
                  e2_exposure [(V/m)^2 planar route], clearance p5/p50
                  [mm], excess_T_K
      aggregates (the MINIMAX objective inputs):
                  retention_worst, clearance_p5_worst,
                  excess_T_worst_K, excess_T_mean_K
    Single-species decks additionally get the species block FLATTENED to
    the top level (back-compatible with earlier callers/renderers).
    A species that died before the steady window reports None thermal
    fields with a note; aggregates then reflect only species with data,
    and retention_worst carries the infeasibility.
    """
    n = len(results)
    if n == 0:
        raise ValueError("empty results — nothing to report on")
    kinds = [r.summary.get("kind") for r in results]
    t_max = float(spec.integration.t_max_us)
    # DC-only specs (no RF group with a positive frequency) are a
    # legitimate configuration: the secular/micromotion SPLIT is
    # undefined for them (no drive period exists), while T_var,
    # emittance, clearance, retention and E2 all remain defined. The
    # report therefore carries rf_period_us=None and omits T_sec/T_mic
    # — a REPORTED absence. Callers that require a period still use
    # slowest_rf_period_us, which refuses by name. A group at zero
    # amplitude drives nothing, so it is DC-only too: the one rule is
    # SimSpec.active_rf_frequencies, the same slowest_rf_period_us reads.
    has_rf = bool(spec.active_rf_frequencies())
    if period_us is not None:
        p_us = period_us
    elif has_rf:
        p_us = slowest_rf_period_us(spec)
    else:
        p_us = None            # split skipped per-species (secular_micro
                               # returns (None, None) on a None period)
    mzs = _mz_per_ion(spec, n)

    # one distance field for the whole spec; per-species lookup closure
    dist, xs, ys = metal_distance_field(spec)
    h = float(spec.geometry.mm_per_gu)
    from ion_gym.io.records import TrajRecord

    def dist_lookup(sub):
        out = []
        for r in sub:
            rec = TrajRecord(r.traj, cols)
            m = steady_slice(rec["t"], t_max, steady_frac)
            if not m.any():
                continue
            jx = np.clip(np.rint((rec["x"][m] - xs[0]) / h).astype(int),
                         0, len(xs) - 1)
            jy = np.clip(np.rint((rec["y"][m] - ys[0]) / h).astype(int),
                         0, len(ys) - 1)
            out.append(dist[jy, jx])
        return np.concatenate(out) if out else None

    rep: dict = {"n": n,
                 "fate_counts": {int(k): kinds.count(k)
                                 for k in sorted(set(kinds))},
                 "steady_frac": steady_frac, "rf_period_us": p_us,
                 "T_bath_K": float(spec.collisions.T_k),
                 "operating_point": operating_point(spec)}

    species = {}
    for m_da in sorted(set(mzs)):
        sub = [r for r, m in zip(results, mzs) if m == m_da]
        species[m_da] = _species_block(sub, cols, spec, m_da, steady_frac,
                                       t_max, p_us, confined_fate, axes,
                                       dist_lookup)
    rep["species"] = species

    rets = [b["retention"] for b in species.values()]
    clrs = [b["clearance_p5"] for b in species.values()
            if b["clearance_p5"] is not None]
    excs = [b["excess_T_K"] for b in species.values()
            if b["excess_T_K"] is not None]
    rep["retention_worst"] = float(min(rets))
    rep["clearance_p5_worst"] = float(min(clrs)) if clrs else None
    rep["excess_T_worst_K"] = float(max(excs)) if excs else None
    rep["excess_T_mean_K"] = float(np.mean(excs)) if excs else None
    # back-compat aliases (single- and multi-species)
    rep["retention"] = rep["retention_worst"]
    rep["clearance_p5"] = rep["clearance_p5_worst"]
    rep["excess_T_K"] = rep["excess_T_worst_K"]
    if len(species) == 1:
        only = next(iter(species.values()))
        for k, v in only.items():
            if k not in ("mz", "n", "fate_counts", "retention"):
                rep.setdefault(k, v)
    return rep


def _mz_per_ion(spec, n: int):
    from ion_gym.physics.stats import mz_of_results
    mzs = mz_of_results(spec, n)
    if any(m is None for m in mzs):
        raise ValueError("spec.source.mz_list is empty — temperatures need "
                         "a mass; declare the ion masses (source.mz_list, Da).")
    return mzs


# ------------------------------------------------------------ objective
def make_confinement_objective(*, retention_min: float = 0.95,
                               d_min_mm: float = 0.5,
                               steady_frac: float = 0.25,
                               axes: Sequence[str] = ("x", "y"),
                               confined_fate: int = 2) -> Callable:
    """Scalar MINIMIZED objective for physics.optimize (callable metric),
    MINIMAX over declared species: the WORST species must clear each
    tier. Lexicographic ladder, magnitude-separated:
      tier 1  worst retention < retention_min : 1e6 * (1 + shortfall)
      tier 2  worst clearance_p5 < d_min_mm   : 1e3 * (1 + deficit/d_min)
      tier 3  feasible                        : excess_T_worst_K
    Refuses when 'e_field' was not recorded (exposure stays reportable
    next to every scored candidate).
    """
    def objective(results, cols, spec) -> float:
        if "e_field" not in cols:
            raise ValueError("confinement objective requires the 'e_field' "
                             "channel; add it to record_channels.")
        rep = confinement_report(results, cols, spec,
                                 steady_frac=steady_frac, axes=axes,
                                 confined_fate=confined_fate)
        short = retention_min - rep["retention_worst"]
        if short > 0.0:
            return 1.0e6 * (1.0 + short)
        clr = rep["clearance_p5_worst"]
        deficit = d_min_mm - (clr if clr is not None else 0.0)
        if deficit > 0.0:
            return 1.0e3 * (1.0 + deficit / d_min_mm)
        return rep["excess_T_worst_K"]
    objective.__name__ = ("confinement_worst_excessT_ret{0:g}_d{1:g}mm"
                          .format(retention_min, d_min_mm))
    return objective


# THE KE display/fit clip: energies above this percentile of the positive
# KE are left out of the T_slope histogram (and drawn beyond the axis by
# viz_core.temperature_estimator_figure, which reads this same constant).
# A declared 0.5% clip -- see slope_temperature for why (it was a
# literal here and retyped, with its "0.5%" label, in the figure).
KE_TAIL_CLIP_PCTL = 99.5
# fewer clipped positive-KE samples than this: no T_slope (NaN)
SLOPE_MIN_SAMPLES = 10


def slope_temperature(ke_ev, *, fit_from_pctl: float = 20.0,
                      n_bins: int = 80,
                      clip_pctl: float = KE_TAIL_CLIP_PCTL,
                      min_samples: int = SLOPE_MIN_SAMPLES) -> float:
    """T_slope: temperature from the SLOPE of the log-count energy tail
    of a 1-D Maxwell-Boltzmann KE distribution. Extracted verbatim from
    the trapping notebook so the notebook and GUI share ONE
    estimator. fit_from_pctl is the tail percentile above which the
    log-linear fit is taken — it is a PARAMETER, not a buried default,
    because for a non-thermal distribution (T_var != T_slope) the fitted
    value depends on where the tail starts, so the operating point must
    be stated. Returns NaN when the tail has < 2 populated bins or the
    fitted slope is non-negative (no thermal tail to read).
    clip_pctl / min_samples: the declared histogram clip and the sample
    floor (named module defaults KE_TAIL_CLIP_PCTL, SLOPE_MIN_SAMPLES)."""
    ke = np.asarray(ke_ev, float)
    ke_pos = ke[ke > 0]
    if ke_pos.size == 0:
        return float("nan")
    # ROBUST BINNING (measured on an 8-rail SLIM run): RF
    # micromotion near electrodes puts a handful of 10-100 eV samples
    # into an otherwise sub-0.1 eV thermal ensemble. Binning the FULL
    # range collapsed the entire thermal bulk into bin 0 and handed the
    # tail fit a scatter of count-1 outlier bins -> T_slope = nan. The
    # histogram now spans [0, p99.5] of the positive energies — a
    # DECLARED 0.5% clip (stated here and annotated on the figure), not
    # a silent one; T_var/T_mean remain moment-based over ALL samples.
    if not (0.0 < float(clip_pctl) <= 100.0):
        raise ValueError(f"slope_temperature: clip_pctl {clip_pctl!r} is "
                         f"not in (0, 100]")
    hi = float(np.percentile(ke_pos, float(clip_pctl)))
    ke_fit = ke_pos[ke_pos <= hi]
    if ke_fit.size < int(min_samples):
        return float("nan")
    counts, edges = np.histogram(ke_fit, bins=n_bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    # The fit start is the fit_from_pctl percentile OF THE POPULATED
    # ENERGY AXIS (bin centers that actually hold ions), not of the raw
    # per-ion energies. The reason: raw-energy percentiles
    # all collapse into the first bin for a peaked KE distribution, so
    # the threshold moved by less than a bin width across 10-55% and the
    # parameter had NO effect (a knob that does not change the answer is
    # a defect). Anchoring to the populated-bin span makes the percentile
    # sweep the tail as intended: 0% fits from the first populated bin,
    # 100% from the last.
    pop = counts > 0
    if pop.sum() < 3:
        return float("nan")
    lo_e = centers[pop].min()
    hi_e = centers[pop].max()
    e_start = lo_e + (hi_e - lo_e) * (float(fit_from_pctl) / 100.0)
    tail = pop & (centers >= e_start)
    if tail.sum() < 2:
        return float("nan")
    # PREFACTOR-CORRECTED FIT. The 1-D Maxwell-
    # Boltzmann energy density is p(E) = (pi kT)^-1/2 * E^-1/2 *
    # exp(-E/kT). The E^-1/2 term CURVES log(count) vs E, so a plain
    # log-linear slope reads T differently depending on where the fit
    # starts (percentile-dependent even for a THERMAL cloud). Fitting
    # log(count * sqrt(E)) removes the prefactor exactly: for a thermal
    # distribution that is a straight line of slope -1/(kT) at EVERY
    # start point, so residual percentile-dependence is now REAL non-
    # thermal structure, not a fit artifact.
    c = counts[tail].astype(float)
    e = centers[tail]
    y = np.log(c * np.sqrt(e))
    # COUNT-WEIGHTED fit. On a log axis, a bin of N
    # counts has variance ~1/N (Poisson), so sparse far-tail bins (N~1)
    # are noisy AND biased low (counts can't go negative). Weighting
    # each bin by its count makes the well-populated bins set the slope
    # and stops the sparse tail from dragging T_slope upward — the
    # residual drift the prefactor correction alone left behind.
    w = np.sqrt(c)                       # sqrt(N): the Poisson weight
    A = np.vstack([e * w, w]).T
    (slope, _icpt), *_ = np.linalg.lstsq(A, y * w, rcond=None)
    if slope >= 0:
        return float("nan")
    return float(-1.0 / (slope * KB_EV))


# Drift flag of two_estimator_report: the axis is reported as drifting
# when the directed-motion term m<v>^2/kB exceeds this fraction of the
# drift-subtracted T_var.
DRIFT_FLAG_FRACTION = 0.05
# Single-species check of two_estimator_report: for ONE mass, the
# identity T_mean = T_var + m<v>^2/kB holds sample for sample. A residual
# above this fraction of T_mean means the energies and the velocities
# imply different masses (a pooled multi-species ensemble, or the wrong
# m_kg), and the report refuses. Clean single-species data sit near 1e-4.
MASS_CONSISTENCY_FRACTION = 0.02

# Seed of the random velocity SIGNS rebuilt from per-axis KE (paired with
# the ion index), so a run assesses identically in every session.
KE_SIGN_SEED = 0x6B65

# Hot-spot threshold: a cell is hot when the most energetic sample it
# hosted reaches this many kT of the bath (the deck's gas temperature).
# The one default for the app's hot-spot map, the notebooks and the
# confinement score.
HOTSPOT_DEFAULT_KT = 10.0


def hot_threshold_ev(temperature_k: float,
                     kt_multiple: float = HOTSPOT_DEFAULT_KT) -> float:
    """The hot-spot threshold in eV: kt_multiple * kT at temperature_k.
    Refuses a temperature that is not positive (no bath, no kT)."""
    if not temperature_k > 0:
        raise ValueError(f"hot_threshold_ev: the bath temperature must be "
                         f"> 0 K, got {temperature_k!r}")
    return float(kt_multiple) * KB_EV * float(temperature_k)


def default_hot_threshold(collisions) -> dict:
    """The default hot-spot threshold for a deck: HOTSPOT_DEFAULT_KT times
    kT at its gas temperature, through the one gas authority
    (collision3d.resolve_collisions). Returns dict(threshold_ev,
    kt_multiple, T_k). A vacuum deck has no gas temperature to measure kT
    against and is refused by name rather than given an assumed one."""
    from ion_gym.physics.collision3d import resolve_collisions
    gas = resolve_collisions(collisions)
    if gas is None:
        raise ValueError(f"vacuum run: there is no gas temperature for the "
                         f"default threshold ({HOTSPOT_DEFAULT_KT:g} kT); "
                         f"give a hot threshold in eV")
    T = float(gas.T_k)
    return dict(threshold_ev=hot_threshold_ev(T),
                kt_multiple=HOTSPOT_DEFAULT_KT, T_k=T)


class ThermalInputError(ValueError):
    """The ions handed to thermal_inputs cannot be assessed as one species.
    `species` lists the distinct masses (Da) found, so a caller can name
    them in its own words."""

    def __init__(self, message, species=()):
        super().__init__(message)
        self.species = tuple(species)


def thermal_inputs(trajs, cols: Sequence[str], masses_da, ion_ids):
    """Per-axis velocity, kinetic-energy and time arrays for
    two_estimator_report, assembled from ONE species' recorded flights.
    The app's temperature assessment and notebook 05 both call this, so
    the numbers they print come from the same inputs.

    trajs: per-ion trajectory arrays; cols: their column names;
    masses_da: per-ion mass (Da); ion_ids: per-ion index, which seeds the
    rebuilt velocity signs below.

    Per ion and axis:
      velocity  the recorded vx, vy, vz. When the record stores per-axis
                KE (ke_x, ke_y, ke_z) but its velocity columns are all
                zero, |v| is rebuilt from that KE with a random sign
                drawn from (KE_SIGN_SEED, ion index): T_var uses v^2 and
                the true distribution is zero-mean symmetric, so the sign
                is immaterial, while an unsigned |v| would bias T_var
                (about 108 K for a true 300 K).
      KE        the recorded ke_x, ke_y, ke_z when they are populated
                (records written before every channel was filled carry
                all-zero slots, which are not trusted while real
                velocities exist); otherwise 1/2 m v_axis^2 / e from the
                one conversion (records.derived_channel).
      time      the recorded t column.
      ion       the position of the sample's ion in `trajs` (0, 1, ...),
                so two_estimator_report windows each ion's own record
                for the secular/micromotion split.

    Refuses, with a ThermalInputError naming what did not line up: no
    vx, vy, vz columns; an ion without a mass; more than one mass (the
    estimators take one); mismatched list lengths. Returns
    dict(V=..., KE=..., T=..., ION=... each {axis: 1-D array},
    mass_da=...)."""
    from ion_gym.io.records import TrajRecord, derived_channel
    from ion_gym.physics.kinematics import speed_mm_us
    trajs = list(trajs)
    masses = list(masses_da)
    ids = list(ion_ids)
    if not (len(trajs) == len(masses) == len(ids)):
        raise ThermalInputError(
            f"thermal_inputs: {len(trajs)} trajectories, {len(masses)} "
            f"masses and {len(ids)} ion ids; one of each per ion")
    if not trajs:
        raise ThermalInputError("no trajectories to assess")
    if not all(c in cols for c in ("vx", "vy", "vz")):
        raise ThermalInputError(
            f"the record has no vx, vy, vz channels (columns: {list(cols)}); "
            f"the temperature estimators need the velocity")
    if any(m is None for m in masses):
        raise ThermalInputError(
            f"{sum(m is None for m in masses)} of {len(masses)} ions carry "
            f"no mass; a temperature needs each ion's mass")
    species = sorted({float(m) for m in masses})
    if len(species) != 1:
        raise ThermalInputError(
            f"{len(species)} species in the assessed ions "
            f"({', '.join(f'{m:g} Da' for m in species)}); the temperature "
            f"estimators take ONE ion mass", species=species)
    mass = species[0]
    V = {"x": [], "y": [], "z": []}
    KE = {"x": [], "y": [], "z": []}
    T = {"x": [], "y": [], "z": []}
    ION = {"x": [], "y": [], "z": []}
    for pos, (traj, ion) in enumerate(zip(trajs, ids)):
        rec = TrajRecord(traj, cols)
        v = {ax: rec[f"v{ax}"] for ax in "xyz"}
        v_present = any(bool(np.any(v[ax])) for ax in "xyz")
        ke_rec = None
        if all(f"ke_{ax}" in rec for ax in "xyz"):
            ke_rec = {ax: rec[f"ke_{ax}"] for ax in "xyz"}
            if v_present and not any(bool(np.any(ke_rec[ax]))
                                     for ax in "xyz"):
                # all-zero KE slots beside real velocities: not trusted
                ke_rec = None
        if ke_rec is not None and not v_present:
            # energies recorded, velocities not: rebuild signed |v|
            rng = np.random.default_rng((KE_SIGN_SEED, int(ion)))
            for ax in "xyz":
                mag = speed_mm_us(mass, np.clip(ke_rec[ax], 0, None))
                V[ax].append(mag * rng.choice((-1.0, 1.0), size=mag.shape))
                KE[ax].append(ke_rec[ax])
        elif ke_rec is not None:
            for ax in "xyz":
                V[ax].append(v[ax])
                KE[ax].append(ke_rec[ax])
        else:
            # no per-axis KE recorded: derived by the one conversion
            for ax in "xyz":
                V[ax].append(v[ax])
                KE[ax].append(derived_channel(f"ke_{ax}", rec, mass))
        for ax in "xyz":
            T[ax].append(rec["t"])
            ION[ax].append(np.full(len(rec["t"]), pos, dtype=np.int64))
    return dict(V={ax: np.concatenate(V[ax]) for ax in V},
                KE={ax: np.concatenate(KE[ax]) for ax in KE},
                T={ax: np.concatenate(T[ax]) for ax in T},
                ION={ax: np.concatenate(ION[ax]) for ax in ION},
                mass_da=mass)


def two_estimator_report(v_by_axis, ke_by_axis, m_kg, *,
                         fit_from_pctl: float = 20.0, n_bins: int = 80,
                         t_by_axis=None, rf_period_us=None,
                         ion_by_axis=None, bath_K=None,
                         drift_fraction: float = DRIFT_FLAG_FRACTION,
                         mass_tolerance: float = MASS_CONSISTENCY_FRACTION):
    """Per-axis two-estimator temperatures for ONE ion species: T_var
    (drift-subtracted velocity variance), T_mean (drift-SENSITIVE mean
    KE), and T_slope (energy-tail fit). v_by_axis/ke_by_axis are dicts
    {'x'|'y'|'z': 1-D arrays sampled together, same length per axis};
    m_kg is that species' mass. Axes with no motion (2-D solve) yield
    None. Returns {axis: {T_var, T_mean, T_drift, T_slope, v_mean, n,
    drift, ...}}, the numbers notebook 05 and the GUI print, from one
    code path.

    Physics: for one mass, T_mean = T_var + T_drift exactly, where
    T_drift = m<v>^2/kB is the directed (bulk-drift) term. So the two
    agree on a drift-free axis and split by exactly the drift term
    otherwise; `drift` is True when T_drift exceeds drift_fraction of
    T_var. T_slope reads the tail shape independently, so T_var !=
    T_slope flags a non-thermal (hot-tailed) distribution.

    A pooled multi-species ensemble breaks the identity (KE carries each
    ion's own mass, m_kg is one mass), so the report REFUSES when the
    residual exceeds mass_tolerance of T_mean. Split the ensemble by
    species and call once per species.

    The secular/micromotion split (T_sec, T_mic) needs t_by_axis,
    rf_period_us and ion_by_axis ({axis: per-sample ion index}, as
    thermal_inputs returns under "ION"): each ion's record is windowed
    on its own, then the per-ion secular means and micromotion residuals
    are pooled. Windowing the pooled samples would average different
    ions together and call their thermal spread micromotion. t_by_axis
    with a period but no ion_by_axis is refused."""
    if t_by_axis is not None and rf_period_us and ion_by_axis is None:
        raise ValueError(
            "two_estimator_report: the secular/micromotion split needs "
            "ion_by_axis (the ion index of every sample) beside t_by_axis, "
            "so each ion's record is windowed on its own")
    out = {}
    for ax in ("x", "y", "z"):
        v = np.asarray(v_by_axis.get(ax, []), float)
        ke = np.asarray(ke_by_axis.get(ax, []), float)
        if v.size == 0 or np.allclose(v, 0.0):
            out[ax] = None                 # no motion on this axis
            continue
        if ke.size != v.size:
            raise ValueError(f"two_estimator_report axis {ax}: {v.size} "
                             f"velocity samples but {ke.size} KE samples; "
                             f"the two must be sampled together")
        if not (ke > 0).any():
            out[ax] = None
            continue
        # mean over ALL samples (a sample at rest is a real sample), the
        # same samples T_var uses, so the identity below is exact
        T_mean = 2.0 * ke.mean() / KB_EV
        v_si = v * MMUS_TO_MS
        T_var = m_kg * np.var(v_si) / KB_J
        T_drift = m_kg * v_si.mean() ** 2 / KB_J
        residual = abs(T_mean - (T_var + T_drift))
        if residual > mass_tolerance * max(T_mean, 1e-12):
            raise ValueError(
                f"two_estimator_report axis {ax}: T_mean {T_mean:.1f} K but "
                f"T_var + T_drift = {T_var + T_drift:.1f} K at m = "
                f"{m_kg / KG_AMU:.2f} Da (residual {residual / T_mean:.1%} > "
                f"{mass_tolerance:.0%}). The energies and velocities imply "
                f"different masses: a multi-species ensemble pooled under one "
                f"mass, or the wrong m_kg. Split by species and call once each.")
        T_slope = slope_temperature(ke, fit_from_pctl=fit_from_pctl,
                                    n_bins=n_bins)
        drift = T_drift > drift_fraction * max(T_var, 1e-12)
        # secular/micromotion split (needs the time axis + RF period):
        # T_var = T_sec + T_mic in energy, so a sub-bath T_var is
        # accounted for by T_mic (driven wiggle), not sub-bath cooling.
        T_sec = T_mic = None
        if t_by_axis is not None and rf_period_us:
            t = np.asarray(t_by_axis.get(ax, []), float)
            ion = np.asarray(ion_by_axis.get(ax, []))
            if t.size == v.size and t.size >= 4:
                if ion.size != t.size:
                    raise ValueError(
                        f"two_estimator_report axis {ax}: {t.size} time "
                        f"samples but {ion.size} ion indices; the two must "
                        f"be sampled together")
                sec_all, mic_all = [], []
                for k in np.unique(ion):
                    sel = ion == k
                    sc, mc = secular_micro(t[sel], v[sel], rf_period_us)
                    if sc is not None:
                        sec_all.append(sc)
                        mic_all.append(mc)
                if sec_all:
                    sc = np.concatenate(sec_all)
                    mc = np.concatenate(mic_all)
                    T_sec = m_kg * np.var(sc * MMUS_TO_MS) / KB_J
                    T_mic = m_kg * np.var(mc * MMUS_TO_MS) / KB_J
        excess = None if bath_K is None else (T_var - float(bath_K))
        out[ax] = dict(T_var=T_var, T_mean=T_mean, T_drift=T_drift,
                       T_slope=T_slope,
                       T_sec=T_sec, T_mic=T_mic, excess_K=excess,
                       v_mean=float(v.mean()), n=int(ke.size),
                       drift=bool(drift))
    return out


def survival_report(results, cols, spec, *, confined_fate=2,
                    n_windows=6, axes=("x", "y")):
    """Time-resolved survival for ms-scale screening.

    The pass/fail retention at one horizon cannot tell a SLOW-impactting
    design (stable to 400 us, gone by 3 ms) from a stable one — that is
    exactly what hid the 3 ms wall losses. This measures HOW ions are
    lost over the flight: it bins each ion's loss TIME (when it hits
    metal) into n_windows across [0, t_max] and returns a per-window
    surviving fraction plus a fitted loss RATE (fractional loss per ms).

    Returns {t_max_us, survival_curve [(t_us, frac_alive)],
             loss_per_ms, final_retention, half_life_ms|None}. loss_per_ms
    is the slope of -ln(frac_alive) vs t (ms): 0 = perfectly stable,
    larger = faster bleed. half_life_ms is when frac hits 0.5 (None if it
    never does). Species are pooled to the WORST (min surviving frac per
    window) so a single leaking species is not averaged away.

    A lost ion's loss time is its termination time, summary["tof"]; a
    lost ion without one is refused. A total loss (final retention 0, in
    whatever window) is the explicit worst score, loss_per_ms = inf, and
    half_life_ms is the last window edge at which at least half were
    alive (0 when that is the start of the flight).
    """
    if n_windows < 2:
        raise ValueError(f"survival_report: n_windows must be at least 2 "
                         f"to fit a loss rate, got {n_windows}")
    t_max = float(spec.integration.t_max_us)
    edges = np.linspace(0.0, t_max, n_windows + 1)
    # per species, get each ion's loss time (None if it survived)
    by_species = {}
    for r in results:
        mz = float(r.summary.get("mz", 0.0))
        fate = r.summary.get("kind")
        t_loss = None
        if fate != confined_fate:
            t_loss = r.summary.get("tof")
            if t_loss is None:
                raise ValueError(
                    f"survival_report: an ion of m/z {mz:g} was lost (fate "
                    f"{fate}) but its summary records no termination time "
                    f"('tof'); its loss cannot be placed in a window")
            t_loss = float(t_loss)
        by_species.setdefault(mz, []).append(
            (fate == confined_fate, t_loss))

    # worst-species surviving fraction in each window
    curve = []
    for j in range(1, n_windows + 1):
        t_hi = edges[j]
        worst = 1.0
        for mz, ions in by_species.items():
            n = len(ions)
            if n == 0:
                continue
            alive = sum(1 for (surv, tl) in ions
                        if surv or (tl is not None and tl > t_hi))
            worst = min(worst, alive / n)
        curve.append((float(t_hi), float(worst)))

    final = curve[-1][1] if curve else 1.0
    # loss rate: slope of -ln(frac) vs t(ms), over windows with frac>0
    ts_ms = np.array([t for t, f in curve]) / 1000.0
    fr = np.array([f for t, f in curve])
    if final <= 1e-6:
        # every ion lost by t_max, in whatever window: the worst score
        half_us = max([0.0] + [t for t, f in curve if f >= 0.5])
        return dict(t_max_us=t_max, survival_curve=curve,
                    loss_per_ms=float("inf"), final_retention=final,
                    half_life_ms=half_us / 1000.0)
    good = fr > 1e-6
    loss_per_ms = 0.0
    if good.sum() >= 2 and (fr[good] < 1.0 - 1e-9).any():
        y = -np.log(np.clip(fr[good], 1e-6, 1.0))
        A = np.vstack([ts_ms[good], np.ones(good.sum())]).T
        slope, _ = np.linalg.lstsq(A, y, rcond=None)[0], None
        loss_per_ms = float(max(0.0, slope[0]))
    half_life_ms = None
    if loss_per_ms > 1e-9:
        hl = np.log(2.0) / loss_per_ms
        half_life_ms = float(hl)
    return dict(t_max_us=t_max, survival_curve=curve,
                loss_per_ms=loss_per_ms, final_retention=final,
                half_life_ms=half_life_ms)


def make_survival_objective(*, target_hold_ms=3.0, d_min_mm=0.5,
                            excess_T_max_K=None, steady_frac=0.25,
                            axes=("x", "y"), confined_fate=2,
                            n_windows=6, w_temp=0.05):
    """Graded ms-scale objective: rewards LONG-TIME
    survival continuously (no hard retention cliff) and keeps TEMPERATURE
    in the score, so slow-impact ranks strictly worse than stable and
    strictly better than fast-leak — the distinction the old pass/fail
    penalty destroyed.

    Minimized score, magnitude-separated tiers:
      tier 1  clearance_p5 < d_min : 1e3 * (1 + deficit/d_min)   [hard]
      tier 2  feasible-clearance   : loss_cost + w_temp * excess_T
        loss_cost = 100 * loss_per_ms * target_hold_ms
          (fraction of the deck lost over the target hold, x100 — a
           design losing 1%/ms over a 3 ms goal scores 3; a stable one 0;
           every ion lost by t_max (survival_report's loss_per_ms = inf)
           scores inf, the worst)
        excess_T = worst-species excess temperature (K), so a cold
          design is preferred among equally-stable ones. w_temp scales
          K into the same range as loss_cost (default: 20 K ~ 1 loss pt).
      excess_T_max_K (optional) adds a hard tier if the cloud runs hotter
      than a stated ceiling (1e2 * over/ceiling), so temperature can be a
      CONSTRAINT, not just a tie-breaker, when you set it.

    Every scored candidate carries loss_per_ms, half_life_ms,
    final_retention and excess_T inline (attached to the objective call's
    last_report) so the audit reads survival AND temperature, never one
    collapsed number.
    """
    def objective(results, cols, spec) -> float:
        if "e_field" not in cols:
            raise ValueError("survival objective requires 'e_field' in "
                             "record_channels.")
        rep = confinement_report(results, cols, spec,
                                 steady_frac=steady_frac, axes=axes,
                                 confined_fate=confined_fate)
        surv = survival_report(results, cols, spec,
                               confined_fate=confined_fate,
                               n_windows=n_windows, axes=axes)
        objective.last_report = {**rep, **surv}   # inline provenance
        clr = rep["clearance_p5_worst"]
        deficit = d_min_mm - (clr if clr is not None else 0.0)
        if deficit > 0.0:
            return 1.0e3 * (1.0 + deficit / d_min_mm)
        excessT = rep["excess_T_worst_K"]
        if excess_T_max_K is not None and excessT is not None \
                and excessT > excess_T_max_K:
            return 1.0e2 * (excessT / excess_T_max_K)
        if surv["loss_per_ms"] == float("inf"):
            return float("inf")          # every ion lost: the worst score
        loss_cost = 100.0 * surv["loss_per_ms"] * target_hold_ms
        temp_cost = w_temp * (excessT if excessT is not None else 0.0)
        return float(loss_cost + temp_cost)
    objective.last_report = None
    objective.__name__ = ("survival_hold{0:g}ms_d{1:g}"
                          .format(target_hold_ms, d_min_mm))
    return objective


def carpet_surfaces(spec):
    """(bottom tops, top bottoms) in mm: the top face (max y) of each rect
    shape of a bottom_* electrode and the bottom face (min y) of each rect
    shape of a top_* electrode, the RF carpets' surfaces as a cell_board
    deck names them. Two empty lists on a deck with no carpets."""
    lo_tops, hi_bots = [], []
    for el in spec.geometry.electrodes:
        nm = getattr(el, "name", "") or ""
        for sh in el.shapes:
            d = sh.to_dict()
            if d.get("type") != "rect":
                continue
            y0, y1 = d["y_mm"], d["y_mm"] + d["height_mm"]
            if nm.startswith("bottom"):
                lo_tops.append(y1)
            elif nm.startswith("top"):
                hi_bots.append(y0)
    return lo_tops, hi_bots


# Said by thermal_assessment when the deck names no carpet electrodes: the
# ride height is a carpet measurement, not a failure on any other geometry.
# Worded as what it looks for, not "no carpets": a SLIM deck whose carpet
# electrodes are named otherwise is not measured either.
RIDE_HEIGHT_NOT_APPLICABLE = (
    "not measured: the ride height is the ions' standoff from RF carpet "
    "surfaces, read from electrodes named bottom_* and top_* (as the "
    "cell-board builder names them), and this deck has none")


def ride_height_report(results, cols, spec, *, axis="y", confined_fate=2):
    """Where does the cloud RIDE relative to the RF carpets?
    T_mic is set by WHERE ions sit in the pseudopotential,
    so this is the observable that discriminates 'mid-channel cold' from
    'surface-riding hot' — the temperature columns only show the symptom.

    Standoff = distance from the nearest carpet surface, per recorded
    sample of surviving ions. Carpet surfaces are read from the spec's
    metal: bottom surface = max y of bottom_* shapes, top surface = min y
    of top_* shapes. If the spec has no such electrodes this REFUSES with
    a diagnostic (no silent default — a wrong surface would make every
    number wrong).

    Returns {surface_lo_mm, surface_hi_mm, gap_mm, standoff_mean_mm,
    standoff_p5_mm, standoff_p50_mm, frac_within_1mm, frac_within_half_mm,
    mid_fraction} where mid_fraction is the fraction of samples in the
    middle half of the gap (the 'cold zone'). Positions are pooled over
    surviving ions' recorded frames.
    """
    lo_tops, hi_bots = carpet_surfaces(spec)
    if not lo_tops or not hi_bots:
        raise ValueError(
            "ride_height_report: cannot locate carpet surfaces — spec has "
            "no bottom_*/top_* rect electrodes (found {0} bottom, {1} top). "
            "Pass a cell_board-style spec or add surface detection for this "
            "geometry.".format(len(lo_tops), len(hi_bots)))
    surf_lo = max(lo_tops)          # top face of the bottom board metal
    surf_hi = min(hi_bots)          # bottom face of the top board metal
    gap = surf_hi - surf_lo
    if gap <= 0:
        raise ValueError("ride_height_report: degenerate gap "
                         "({0:.3f} mm)".format(gap))
    from ion_gym.io.records import TrajRecord
    ys = []
    for r in results:
        if r.summary.get("kind") != confined_fate:
            continue
        if axis in cols:
            ys.append(np.asarray(TrajRecord(r.traj, cols)[axis], float))
        else:
            # legacy planar layout without a schema for this axis:
            # (t, x, y, ...) -> y at column 2. Kept as the ONE documented
            # positional fallback (the layout comment IS the map).
            ys.append(np.asarray(r.traj[:, 2], float))
    if not ys:
        return dict(surface_lo_mm=surf_lo, surface_hi_mm=surf_hi,
                    gap_mm=gap, n_samples=0, standoff_mean_mm=None,
                    standoff_p5_mm=None, standoff_p50_mm=None,
                    frac_within_1mm=None, frac_within_half_mm=None,
                    mid_fraction=None,
                    note="no surviving ions to measure")
    y = np.concatenate(ys)
    y = y[(y > surf_lo) & (y < surf_hi)]        # interior samples only
    if y.size == 0:
        return dict(surface_lo_mm=surf_lo, surface_hi_mm=surf_hi,
                    gap_mm=gap, n_samples=0, standoff_mean_mm=None,
                    standoff_p5_mm=None, standoff_p50_mm=None,
                    frac_within_1mm=None, frac_within_half_mm=None,
                    mid_fraction=None,
                    note="no interior samples (all outside the gap?)")
    standoff = np.minimum(y - surf_lo, surf_hi - y)
    mid_lo, mid_hi = surf_lo + 0.25 * gap, surf_hi - 0.25 * gap
    return dict(
        surface_lo_mm=float(surf_lo), surface_hi_mm=float(surf_hi),
        gap_mm=float(gap), n_samples=int(y.size),
        standoff_mean_mm=float(np.mean(standoff)),
        standoff_p5_mm=float(np.percentile(standoff, 5)),
        standoff_p50_mm=float(np.percentile(standoff, 50)),
        frac_within_1mm=float(np.mean(standoff < 1.0)),
        frac_within_half_mm=float(np.mean(standoff < 0.5)),
        mid_fraction=float(np.mean((y > mid_lo) & (y < mid_hi))))


def thermal_confinement_score(flown, cols: Sequence[str], m_kg: float, *,
                              bath_K: float, extent_mm: dict,
                              hot_cell_mm: float, w_hot: float,
                              survive_min: float,
                              hot_kt: float = HOTSPOT_DEFAULT_KT,
                              temp_axes=("x", "y"), hot_axes=("x", "y"),
                              steady_frac: float = 0.5,
                              confined_fate=2) -> dict:
    """The scalar confinement objective of the SLIM optimization
    notebooks, from ONE code path for every route:

        score = max over temp_axes of T_var  +  w_hot * n_hot

    with any ensemble whose surviving fraction is below survive_min
    EXCLUDED (score = inf, held = False), not penalised: an optimizer
    will otherwise quench the temperature by losing the ions.

    T_var is the drift-subtracted velocity-variance temperature over the
    steady part (the last steady_frac of each record) of the SURVIVORS,
    pooled over the ensemble (two_estimator_report). n_hot counts
    fixed-size spatial cells (hot_cell_mm, laid over extent_mm[axis] =
    (lo, hi) for the two hot_axes so counts compare across candidates)
    whose MAXIMUM recorded kinetic energy, over ALL flights including
    the lost ones, reaches hot_kt times kT at bath_K: where ions died is
    signal. A 3-D device scores its transverse plane by passing hot_axes
    = ("x", "y") with the transport axis collapsed; the transport axis
    carries the drive's drift and is not a temperature.

    flown is the ensemble driver's list of (trajectory, summary); cols
    names the record columns. Returns {survive, n, n_used, T, T_<axis>
    ..., n_hot, score, held}; T is inf and n_hot -1 when no survivor
    has a usable record.
    """
    from scipy.stats import binned_statistic_2d
    from ion_gym.io.records import TrajRecord
    from ion_gym.physics.kinematics import ke_ev
    if not 0 < steady_frac <= 1:
        raise ValueError(f"steady_frac must be in (0, 1], got {steady_frac}")
    if len(hot_axes) != 2:
        raise ValueError(f"hot_axes names the two binning axes, got "
                         f"{hot_axes}")
    for ax in hot_axes:
        if ax not in extent_mm:
            raise ValueError(f"extent_mm lacks the hot axis {ax!r}: "
                             f"{sorted(extent_mm)}")
    # one mass scores the whole ensemble, so the ensemble must be one
    # species: a pooled multi-species run would mis-weight every T_var
    species = sorted({float(s["mz"]) for _, s in flown if "mz" in s})
    if len(species) > 1:
        raise ValueError(f"thermal_confinement_score: the ensemble holds "
                         f"{len(species)} species {species} but is scored "
                         f"at one mass ({m_kg / KG_AMU:.2f} Da); score each "
                         f"species separately")
    kinds = [str(s.get("kind", "")) for _, s in flown]
    confined = str(confined_fate)
    survive = kinds.count(confined) / max(1, len(kinds))
    V = {ax: [] for ax in temp_axes}
    KE = {ax: [] for ax in temp_axes}
    pos = {ax: [] for ax in hot_axes}
    ke_all = []
    n_used = 0
    for (tr, _s), k in zip(flown, kinds):
        if tr is None or len(tr) < 10:
            continue
        rec = TrajRecord(tr, cols)
        for ax in hot_axes:
            pos[ax].append(np.asarray(rec[ax], float))
        ke_all.append(np.asarray(rec["ke_ev"], float))
        if k != confined:
            continue
        n_used += 1
        i0 = int(len(tr) * (1.0 - steady_frac))
        for ax in temp_axes:
            v = np.asarray(rec[f"v{ax}"][i0:], float)
            V[ax].append(v)
            KE[ax].append(ke_ev(m_kg / KG_AMU, v * v))
    row = dict(survive=survive, n=len(kinds), n_used=n_used)
    if n_used == 0:
        row.update(T=float("inf"), n_hot=-1, score=float("inf"), held=False)
        for ax in temp_axes:
            row[f"T_{ax}"] = float("inf")
        return row
    V = {ax: np.concatenate(V[ax]) for ax in V}
    KE = {ax: np.concatenate(KE[ax]) for ax in KE}
    rep = two_estimator_report(V, KE, m_kg, bath_K=bath_K)
    for ax in temp_axes:
        row[f"T_{ax}"] = float(rep[ax]["T_var"])
    T = max(row[f"T_{ax}"] for ax in temp_axes)
    a, b = hot_axes
    bins = []
    rng = []
    for ax in hot_axes:
        lo, hi = (float(v) for v in extent_mm[ax])
        if not hi > lo:
            raise ValueError(f"extent_mm[{ax!r}] = ({lo}, {hi}) is empty")
        bins.append(max(4, int(round((hi - lo) / hot_cell_mm))))
        rng.append((lo, hi))
    st = binned_statistic_2d(np.concatenate(pos[a]), np.concatenate(pos[b]),
                             np.concatenate(ke_all), statistic="max",
                             bins=bins, range=rng)
    thr = hot_threshold_ev(bath_K, hot_kt)
    n_hot = int(np.nansum(st.statistic >= thr))
    held = survive >= survive_min
    row.update(T=float(T), n_hot=n_hot, hot_threshold_ev=float(thr),
               score=(float(T) + w_hot * n_hot) if held else float("inf"),
               held=held)
    return row


def thermal_assessment(spec, flown, cols: Sequence[str], *,
                       fit_from_pctl: float = 20.0, n_bins: int = 80):
    """THE temperature assessment of one species' flights: the inputs
    (thermal_inputs), the two-estimator report with the secular and
    micromotion split (the deck's slowest RF period; none on a DC-only
    deck) and the excess over the gas bath (none in vacuum), the ride
    height, and, when no axis shows motion, why.

    flown: IonResult-like objects (traj, summary, index) with trajectories
    and a recorded mass. Raises ThermalInputError when they are not one
    species or lack the velocity channels.

    Returns dict(report, inputs, mass_da, m_kg, rf_period_us, bath_K,
    ride_height | ride_height_error, no_motion): ride_height is None with
    ride_height_note on a deck with no bottom_* or top_* electrodes (the
    measurement does not apply); ride_height_error is a deck with one side
    only, or a degenerate gap. no_motion is None, or
    dict(axes=[per-axis n, v_rms, KE>0 count, mean KE>0], cause=text).
    """
    from ion_gym.physics.collision3d import resolve_collisions
    from ion_gym.physics.constants import KG_AMU
    from ion_gym.physics.ion_envelope import summary_value
    ins = thermal_inputs([r.traj for r in flown], cols,
                         [summary_value(r.summary, "mz") for r in flown],
                         [int(r.index) for r in flown])
    m_kg = ins["mass_da"] * KG_AMU
    try:
        rf_period = slowest_rf_period_us(spec)
    except ValueError:
        rf_period = None                # DC-only deck: no split
    gas = resolve_collisions(spec.collisions)
    bath = None if gas is None else float(gas.T_k)
    rep = two_estimator_report(ins["V"], ins["KE"], m_kg,
                               fit_from_pctl=fit_from_pctl, n_bins=n_bins,
                               t_by_axis=ins["T"], rf_period_us=rf_period,
                               ion_by_axis=ins["ION"], bath_K=bath)
    no_motion = None
    if all(rep.get(ax) is None for ax in ("x", "y", "z")):
        axes = []
        for ax in ("x", "y", "z"):
            a = np.asarray(ins["V"][ax], float)
            k = np.asarray(ins["KE"][ax], float)
            kpos = int((k > 0).sum())
            axes.append(dict(axis=ax, n=int(a.size),
                             v_rms=(float(np.sqrt(np.mean(a * a)))
                                    if a.size else 0.0),
                             ke_pos=kpos,
                             ke_pos_mean=(float(k[k > 0].mean())
                                          if kpos else 0.0)))
        sds = bool(spec.collisions.enabled) and str(
            spec.collisions.model) == "sds"
        no_motion = dict(axes=axes, cause=(
            "SDS gas model carries NO thermal velocity by design (drift + "
            "positional diffusion); use HS for a temperature read" if sds
            else "velocities recorded are ~zero; check that vx/vy/vz "
                 "recording is on and the run is not endpoint-only"))
    out = dict(report=rep, inputs=ins, mass_da=float(ins["mass_da"]),
               m_kg=float(m_kg), rf_period_us=rf_period, bath_K=bath,
               no_motion=no_motion)
    lo_tops, hi_bots = carpet_surfaces(spec)
    if not lo_tops and not hi_bots:
        # not a carpet deck: the measurement does not apply (not an error)
        out["ride_height"] = None
        out["ride_height_note"] = RIDE_HEIGHT_NOT_APPLICABLE
        return out
    try:
        out["ride_height"] = ride_height_report(flown, cols, spec)
    except ValueError as e:
        # a carpet deck whose surfaces cannot be read (one side missing,
        # a degenerate gap): a real problem, said as such
        out["ride_height_error"] = str(e)
    return out
