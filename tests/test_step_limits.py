"""Gate for physics.step_limits.dt_limits, the one statement of the limits
on dt that the app's dt pane and the spec's advisories read.

What is pinned and why:
- hard-sphere: the limit is tau / HS_DT_PER_COLLISION_TIME for an ion at
  the speed it is born with (the beam when its direction is nonzero and
  the drift as vectors, the source temperature's mean speed and the
  per-axis spread, added in quadrature), never slower than the gas's
  thermal speed, restated here independently,
  over every declared species; the advisory fires exactly when dt passes
  it, so the pane and the advisory cannot disagree.
- SDS: (1/damping) / SDS_DT_PER_DAMPING_TIME over every species, from
  sds.transport_params.
- RF: recommended T / RF_RECOMMENDED_STEPS_PER_PERIOD, flagged above
  T / RF_MIN_STEPS_PER_PERIOD, from the fastest ACTIVE drive.
- active drive: a group counts only with a positive frequency AND a
  nonzero amplitude, for dt, auto-dt and the secular split's RF period.
"""
import copy
import math
from pathlib import Path

import pytest

from ion_gym.io.paths import repo_root
from ion_gym.io.sim_spec import (CollisionSpec, RF_MIN_STEPS_PER_PERIOD,
                                 RF_RECOMMENDED_STEPS_PER_PERIOD, SimSpec)
from ion_gym.physics import ccs, sds
from ion_gym.physics.collision3d import (HS_DT_PER_COLLISION_TIME,
                                         gas_mass, hs_step_note)
from ion_gym.physics.step_limits import dt_limits
from ion_gym.physics.traj_stats import slowest_rf_period_us

KB, AMU, E = 1.380649e-23, 1.66053906660e-27, 1.602176634e-19


def _deck(model="hs", masses=(118.0, 322.0, 622.0), ke_hi=None,
          temperature_k=None, direction=None, drift=None, dv=None):
    spec = SimSpec.from_json(str(Path(repo_root()) / "examples"
                                 / "ion_funnel_rz.json"))
    spec.collisions = CollisionSpec(enabled=True, gas="N2", T_k=273.0,
                                    P_torr=2.5, model=model)
    spec.source.charge = 1
    spec.source.mz_list = list(masses)
    if ke_hi is not None:
        spec.source.ke_hi = ke_hi
        spec.source.ke_lo = min(spec.source.ke_lo, ke_hi)
    if temperature_k is not None:
        spec.source.temperature_k = temperature_k
    if direction is not None:
        spec.source.direction = list(direction)
    if drift is not None:
        spec.source.v_drift_mm_us = list(drift)
    if dv is not None:
        spec.source.dv_fwhm_ms = list(dv)
    return spec


def _moving_ion_tau_ns(spec, mz):
    """Independent restatement of the mean collision time at the birth
    speed, in m/s: the directed term is the beam (when an energy is
    declared and the direction is nonzero) plus the drift as vectors, at
    whichever end of [ke_lo, ke_hi] makes it longer (the drift alone when
    no beam applies); the spread is the source bath at its Maxwell mean
    speed and the per-axis dv_fwhm_ms spread as an isotropic Gaussian of
    the same total variance; all added in quadrature, and never slower
    than the gas's thermal mean speed."""
    col, s = spec.collisions, spec.source
    m_ion, m_gas = mz * AMU, 28.0134 * AMU
    beam = (s.ke_lo > 0 or s.ke_hi > 0) and any(d != 0 for d in s.direction)
    drift = [1e3 * x for x in s.v_drift_mm_us]          # mm/us -> m/s
    if beam:
        norm = math.sqrt(sum(d * d for d in s.direction))
        d_hat = [d / norm for d in s.direction]

        def directed(ke):
            sp = math.sqrt(2 * ke * E / m_ion)
            return math.sqrt(sum((sp * a + b) ** 2
                                 for a, b in zip(d_hat, drift)))
        v_dir = max(directed(s.ke_hi), directed(s.ke_lo))
    else:
        v_dir = math.sqrt(sum(b * b for b in drift))
    v_src = math.sqrt(8 * KB * s.temperature_k / (math.pi * m_ion))
    sig = [w / (2 * math.sqrt(2 * math.log(2))) for w in s.dv_fwhm_ms]
    v_dv = math.sqrt(8 / (3 * math.pi) * sum(x * x for x in sig))
    v = max(math.sqrt(8 * KB * col.T_k / (math.pi * m_ion)),
            math.sqrt(v_dir ** 2 + v_src ** 2 + v_dv ** 2))
    c_star = math.sqrt(2 * KB * col.T_k / m_gas)
    c_bar = math.sqrt(8 * KB * col.T_k / (math.pi * m_gas))
    s = v / c_star
    c_rel = c_bar * ((s + 1 / (2 * s)) * 0.5 * math.sqrt(math.pi)
                     * math.erf(s) + 0.5 * math.exp(-s * s))
    sigma = ccs.ion_sigma_m2(col, mz, spec.source.charge)
    return 1e9 * KB * col.T_k * (v / c_rel) / (col.P_pa * sigma) / v


def _limit(limits, name):
    hit = [lim for lim in limits if lim["name"] == name]
    assert len(hit) == 1, f"expected one {name!r} limit, got {limits}"
    return hit[0]


@pytest.mark.parametrize("ke_hi, temperature_k, direction, drift, dv", [
    (0.0, 0.0, (1.0, 0.0, 0.0), None, None),      # the gas's thermal speed
    (5.0, 0.0, (1.0, 0.0, 0.0), None, None),      # the beam
    (5.0, 3000.0, (1.0, 0.0, 0.0), None, None),   # beam and hot source
    (0.0, 3000.0, (1.0, 0.0, 0.0), None, None),   # a source hotter than gas
    (5.0, 0.0, (0.0, 0.0, 0.0), None, None),      # zero direction: no beam
    (5.0, 0.0, (1.0, 0.0, 0.0), (0.0, 0.0, 2.0), None),   # beam + drift
    (1.0, 0.0, (1.0, 0.0, 0.0), (-3.0, 0.0, 0.0), None),  # drift opposing:
    #                                       the ke_lo end is the faster one
    (5.0, 0.0, (0.0, 0.0, 0.0), (0.0, 0.0, 2.0), None),   # drift, no beam
    (0.0, 0.0, (1.0, 0.0, 0.0), None, (500.0, 500.0, 500.0)),  # spread
    (0.0, 3000.0, (1.0, 0.0, 0.0), None, (2000.0, 0.0, 0.0)),  # bath+spread
])
def test_hard_sphere_limit_is_the_birth_speed_clock(ke_hi, temperature_k,
                                                     direction, drift, dv):
    spec = _deck(ke_hi=ke_hi, temperature_k=temperature_k,
                 direction=direction, drift=drift, dv=dv)
    hs = _limit(dt_limits(spec), "hs")
    taus = {m: _moving_ion_tau_ns(spec, m) for m in spec.source.mz_list}
    worst = min(taus, key=taus.get)
    assert hs["mz"] == worst
    assert hs["tau_ns"] == pytest.approx(taus[worst], rel=1e-12)
    assert hs["recommended_ns"] == pytest.approx(
        taus[worst] / HS_DT_PER_COLLISION_TIME, rel=1e-12)
    assert hs["flag_above_ns"] == hs["recommended_ns"]


def test_pane_limit_and_advisory_agree():
    spec = _deck()
    hs = _limit(dt_limits(spec), "hs")
    assert hs_step_note(spec, 0.999 * hs["flag_above_ns"]) is None
    assert hs_step_note(spec, 1.001 * hs["flag_above_ns"]) is not None


def test_sds_limit_is_the_tightest_relaxation_time():
    spec = _deck(model="sds")
    lim = _limit(dt_limits(spec), "sds")
    col = spec.collisions
    t = {m: 1e3 / sds.transport_params(
            m, 1, gas_mass(col.gas), float(col.gas_diam_nm), col.T_k,
            col.P_torr, gas_name=col.gas,
            species=sds.species_entry(col.sds_species, m))["damping"]
         for m in spec.source.mz_list}
    worst = min(t, key=t.get)
    assert lim["mz"] == worst
    assert lim["recommended_ns"] == pytest.approx(
        t[worst] / sds.SDS_DT_PER_DAMPING_TIME, rel=1e-12)


def test_rf_limit_recommends_250_and_flags_below_100_steps():
    spec = _deck()
    spec.collisions.enabled = False
    lim = _limit(dt_limits(spec), "rf")
    period_ns = 1e9 / max(spec.active_rf_frequencies())
    assert lim["recommended_ns"] == pytest.approx(
        period_ns / RF_RECOMMENDED_STEPS_PER_PERIOD)
    assert lim["flag_above_ns"] == pytest.approx(
        period_ns / RF_MIN_STEPS_PER_PERIOD)
    assert spec.derive_dt_ns() == pytest.approx(lim["recommended_ns"])


def test_a_drive_is_rf_only_with_frequency_and_amplitude():
    spec = _deck()
    groups = spec.geometry.rf_groups
    assert groups, "the funnel deck declares RF groups"
    f0 = float(groups[0].frequency_hz)
    silent = copy.deepcopy(groups[0])
    silent.amplitude_v = 0.0
    silent.frequency_hz = 1000 * f0          # fastest, but drives nothing
    dc = copy.deepcopy(groups[0])
    dc.frequency_hz = 0.0                     # amplitude but no frequency
    spec.geometry.rf_groups = list(groups) + [silent, dc]
    freqs = spec.active_rf_frequencies()
    assert 1000 * f0 not in freqs and 0.0 not in freqs
    assert slowest_rf_period_us(spec) == pytest.approx(1e6 / min(freqs))
    assert spec.derive_dt_ns() == pytest.approx(
        1e9 / (max(freqs) * RF_RECOMMENDED_STEPS_PER_PERIOD))


def test_vacuum_without_rf_has_no_limit():
    spec = _deck()
    spec.collisions.enabled = False
    for g in spec.geometry.rf_groups:
        g.amplitude_v = 0.0
    assert dt_limits(spec) == []
