"""Per-ion hard-sphere cross sections (physics.ccs) and the hard-sphere
step advisory (collision3d.hs_step_note).
The rules pinned here: the CCS fit is the default sigma
model, sigma_model is written on every save, and extrapolation is a
separate WARNING advisory. Outside the fit's gas and charge the flight
falls back, loudly, to the static sigma_m2 (it was once refused).

Fast: no field solve and no flight. Checks read the shipped coefficient
table and SimSpecs loaded from shipped decks (geometry only, nothing
is solved), so the file needs no fixture of its own.
"""
import copy
import math
import warnings
from pathlib import Path

import pytest

from ion_gym.advisories import IonGymAdvisory
from ion_gym.io.paths import repo_root
from ion_gym.io.sim_spec import CollisionSpec, SimSpec
from ion_gym.physics import ccs
from ion_gym.physics.collision3d import (HS_DT_PER_COLLISION_TIME,
                                         gas_kernel_scalars, hs_step_note)


# A minimal gas-filled spec: N2, singly charged, three masses in range.
def _gas_spec(sigma_model="ccs_fit", gas="N2", charge=1, mz_list=None,
              P_torr=2.5, dt_ns=2.0):
    deck = Path(repo_root()) / "examples" / "ion_funnel_rz.json"
    spec = SimSpec.from_json(str(deck))
    spec.collisions = CollisionSpec(enabled=True, gas=gas, T_k=273.0,
                                    P_torr=P_torr, model="hs",
                                    sigma_model=sigma_model)
    spec.source.charge = charge
    spec.source.mz_list = list(mz_list or [118.0, 322.0, 622.0])
    spec.integration.dt_ns = dt_ns
    return spec


# The He decks pinned to sigma_model "fixed" when the CCS fit became the
# default. Paths are relative to the repo root.
PINNED_HE_DECKS = (
    "examples/drift_tube_mason_schamp.json",
    "examples/paul_trap_r-z_he_cooling.json",
    "examples/rf_drift_cell_allen_bush.json",
    "notebooks/data/20_drift_tube_matrix/drift_winner_spec.json",
)


def test_ccs_fit_is_the_default():
    col = CollisionSpec(enabled=True)
    assert col.sigma_model == ccs.SIGMA_MODEL_DEFAULT == "ccs_fit"


def test_fixed_model_returns_sigma_m2_for_every_ion():
    col = CollisionSpec(enabled=True, sigma_m2=3.0e-18, sigma_model="fixed")
    for mz in (50.0, 500.0, 5000.0):
        assert ccs.ion_sigma_m2(col, mz, 1) == 3.0e-18


def test_default_falls_back_outside_the_fit_and_names_the_fix():
    # a He deck that names no model gets the default fit, which does not
    # apply: it validates, and the advisory names the sigma flown and the fix
    spec = _gas_spec()
    spec.collisions = CollisionSpec(enabled=True, gas="He", T_k=273.0,
                                    P_torr=2.5, model="hs")
    assert not [e for e in spec.validate() if "ccs_fit" in e]
    notes = [a for a in spec.advisories() if "does not apply" in a]
    assert len(notes) == 1, spec.advisories()
    assert notes[0].startswith("WARNING")
    assert "'He'" in notes[0] and "fixed" in notes[0]
    assert "legacy default" in notes[0]     # 2.27e-18 was not chosen


@pytest.mark.parametrize("rel", PINNED_HE_DECKS)
def test_pinned_he_decks_state_fixed_and_validate(rel):
    spec = SimSpec.from_json(str(Path(repo_root()) / rel))
    assert spec.collisions.gas == "He"
    assert spec.collisions.sigma_model == "fixed"
    assert not [e for e in spec.validate() if "ccs_fit" in e]


def test_vacuum_returns_zero_like_the_old_scalars():
    assert ccs.ion_sigma_m2(None, 322.0, 1) == 0.0
    col = CollisionSpec(enabled=False, sigma_model="ccs_fit")
    assert ccs.ion_sigma_m2(col, 322.0, 1) == 0.0


def test_ccs_fit_matches_the_table_power_law():
    row = ccs.load_fit_table()["by_label"]["all"]
    col = CollisionSpec(enabled=True, gas="N2", sigma_model="ccs_fit")
    for mz in (118.0, 322.0, 622.0):
        want = row["A_A2"] * mz ** row["B"] * 1.0e-20
        assert ccs.ion_sigma_m2(col, mz, 1) == pytest.approx(want, rel=1e-12)
    # cross section grows with m/z (positive exponent)
    assert (ccs.ion_sigma_m2(col, 622.0, 1)
            > ccs.ion_sigma_m2(col, 118.0, 1))


def test_negative_ions_use_the_fit_too():
    col = CollisionSpec(enabled=True, gas="N2", sigma_model="ccs_fit")
    assert ccs.ion_sigma_m2(col, 322.0, -1) == ccs.ion_sigma_m2(col, 322.0, 1)


def test_fit_class_selects_its_own_row():
    col = CollisionSpec(enabled=True, gas="N2", sigma_model="ccs_fit",
                        ccs_fit_class="Lipids and lipid-like molecules")
    row = ccs.load_fit_table()["by_label"][col.ccs_fit_class]
    want = row["A_A2"] * 700.0 ** row["B"] * 1.0e-20
    assert ccs.ion_sigma_m2(col, 700.0, 1) == pytest.approx(want, rel=1e-12)


def _ccs_advisories(fn):
    """The [CCS] advisories `fn` raises under Python's DEFAULT filter."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        fn()
    return [str(w.message) for w in seen
            if issubclass(w.category, IonGymAdvisory)
            and str(w.message).startswith("[CCS]")]


def test_extrapolation_warns_and_returns_a_value():
    col = CollisionSpec(enabled=True, gas="N2", sigma_model="ccs_fit")
    with pytest.warns(IonGymAdvisory, match="EXTRAPOLATED"):
        assert ccs.ion_sigma_m2(col, 5000.0, 1) > 0.0
    # the identical warning is stated once under the default filter
    seen = _ccs_advisories(lambda: [ccs.ion_sigma_m2(col, 5000.0, 1)
                                    for _ in range(3)])
    assert len(seen) == 1 and "EXTRAPOLATED" in seen[0]


def test_in_range_mz_raises_no_warning():
    col = CollisionSpec(enabled=True, gas="N2", sigma_model="ccs_fit")
    assert _ccs_advisories(lambda: ccs.ion_sigma_m2(col, 322.0, 1)) == []


@pytest.mark.parametrize("charge", [2, -3])
def test_a_multiply_charged_ion_takes_the_fit_at_its_mass(charge):
    """The fit is of singly charged ions; for any charge the cross section
    is the fit at the ion's MASS (mz_list holds mass), stated loudly."""
    spec = _gas_spec(charge=charge)
    col = spec.collisions
    assert ccs.ion_sigma_m2(col, 322.0, charge) == ccs.ion_sigma_m2(col,
                                                                    322.0, 1)
    assert ccs.fallback_note(spec) is None
    note = ccs.charge_note(spec)
    assert note is not None and "upper estimate" in note
    assert any(a == note for a in spec.advisories())
    assert ccs.charge_note(_gas_spec(charge=1)) is None


@pytest.mark.parametrize("gas,charge", [("He", 1), ("He", 2), ("Ar", -1)])
def test_fit_outside_its_data_falls_back_to_sigma_m2(gas, charge):
    spec = _gas_spec(gas=gas, charge=charge)
    spec.collisions.sigma_m2 = 1.25e-18
    assert not [e for e in spec.validate() if "ccs_fit" in e]
    col = spec.collisions
    with pytest.warns(IonGymAdvisory, match="does not apply"):
        assert ccs.ion_sigma_m2(col, 322.0, charge) == 1.25e-18
    # the same case (reason and sigma) is stated once under the default
    # filter, whatever the ion's m/z
    seen = _ccs_advisories(lambda: [ccs.ion_sigma_m2(col, m, charge)
                                    for m in (322.0, 622.0)])
    assert len(seen) == 1 and "does not apply" in seen[0]
    # the advisory says what is flown; the fit's own notes stay silent,
    # so the displayed value is the solver input
    note = ccs.fallback_note(spec)
    assert note is not None and "1.25e-18" in note
    assert "legacy default" not in note
    assert ccs.sigma_note(spec) is None
    assert ccs.extrapolation_note(spec) is None
    assert ccs.stated_sigma_note(spec) is None


def test_no_fallback_inside_the_fit_or_under_fixed_or_sds():
    assert ccs.fallback_note(_gas_spec()) is None
    assert ccs.fallback_note(_gas_spec(gas="He", sigma_model="fixed")) is None
    spec = _gas_spec(gas="He")
    spec.collisions.model = "sds"
    assert ccs.fallback_note(spec) is None


def test_unknown_model_and_class_are_refused_by_name():
    spec = _gas_spec(sigma_model="bogus")
    assert any("bogus" in e for e in spec.validate())
    spec = _gas_spec()
    spec.collisions.ccs_fit_class = "no such class"
    assert any("no such class" in e for e in spec.validate())


def test_shared_scalars_no_longer_carry_a_cross_section():
    g = gas_kernel_scalars(CollisionSpec(enabled=True))
    assert "sigma_m2" not in g


def test_save_always_writes_sigma_model_and_omits_default_class():
    # sigma_model is written on every save, whatever its value
    for model in ("ccs_fit", "fixed"):
        d = CollisionSpec(enabled=True, sigma_model=model).to_dict()
        assert d["sigma_model"] == model
        assert CollisionSpec.from_dict(d).sigma_model == model
    # ccs_fit_class is still omitted at its default and restored on load
    d = CollisionSpec(enabled=True).to_dict()
    assert "ccs_fit_class" not in d
    assert CollisionSpec.from_dict(d).ccs_fit_class == "all"


def test_deck_without_sigma_model_loads_with_the_default():
    d = CollisionSpec(enabled=True).to_dict()
    d.pop("sigma_model")
    assert CollisionSpec.from_dict(d).sigma_model == ccs.SIGMA_MODEL_DEFAULT


def test_advisory_lists_the_flown_cross_sections():
    spec = _gas_spec(mz_list=[322.0, 5000.0])
    notes = [a for a in spec.advisories()
             if a.startswith("collisions: hard-sphere cross sections")]
    assert len(notes) == 1
    assert "m/z 322" in notes[0] and "EXTRAPOLATED" in notes[0]


def test_extrapolation_is_its_own_warning_advisory():
    spec = _gas_spec(mz_list=[322.0, 5000.0])
    warns = [a for a in spec.advisories()
             if a.startswith("WARNING: the CCS fit")]
    assert len(warns) == 1
    assert "m/z 5000" in warns[0] and "m/z 322" not in warns[0]


def test_no_extrapolation_warning_in_range_or_under_fixed():
    spec = _gas_spec(mz_list=[322.0, 622.0])
    assert ccs.extrapolation_note(spec) is None
    spec = _gas_spec(sigma_model="fixed", mz_list=[5000.0])
    assert ccs.extrapolation_note(spec) is None


def _moving_ion_tau_ns(spec, mz):
    """Mean collision time at the birth speed, restated here
    independently: v = max(the gas's Maxwell mean ion speed, the birth
    speed), the birth speed being the beam's at ke_hi (when an energy is
    declared and the direction is nonzero) and the source temperature's
    Maxwell mean speed added in quadrature; mean free path mfp = kT (v /
    c_rel) / (P sigma), with c_rel the exact Maxwell mean relative speed
    against the gas, and tau = mfp / v."""
    kb, amu, e = 1.380649e-23, 1.66053906660e-27, 1.602176634e-19
    col, s = spec.collisions, spec.source
    m_ion = mz * amu
    m_gas = 28.0134 * amu
    v_th = math.sqrt(8 * kb * col.T_k / (math.pi * m_ion))
    beam = (s.ke_lo > 0 or s.ke_hi > 0) and any(d != 0 for d in s.direction)
    v_ke = math.sqrt(2 * max(s.ke_hi, 0.0) * e / m_ion) if beam else 0.0
    v_src = math.sqrt(8 * kb * s.temperature_k / (math.pi * m_ion))
    v = max(v_th, math.sqrt(v_ke ** 2 + v_src ** 2))          # m/s
    c_star = math.sqrt(2 * kb * col.T_k / m_gas)
    c_bar = math.sqrt(8 * kb * col.T_k / (math.pi * m_gas))
    s = v / c_star
    c_rel = c_bar * ((s + 1 / (2 * s)) * 0.5 * math.sqrt(math.pi)
                     * math.erf(s) + 0.5 * math.exp(-s * s))
    sigma = ccs.ion_sigma_m2(col, mz, spec.source.charge)
    mfp_m = kb * col.T_k * (v / c_rel) / (col.P_pa * sigma)
    return 1e9 * mfp_m / v


def test_step_advisory_warns_on_a_coarse_step_and_never_raises():
    spec = _gas_spec(dt_ns=2.0)
    note = hs_step_note(spec, 2.0)
    assert note is not None and note.startswith("WARNING")
    # the advisory times an ion at its birth speed, never slower than the
    # gas's thermal speed: a step just inside tau/20 of the worst ion
    # passes, one just outside warns
    worst_tau = min(_moving_ion_tau_ns(spec, m)
                    for m in spec.source.mz_list)
    dt_ok_ns = worst_tau / HS_DT_PER_COLLISION_TIME
    assert hs_step_note(spec, 0.999 * dt_ok_ns) is None
    assert hs_step_note(spec, 1.001 * dt_ok_ns) is not None


def test_step_advisory_is_silent_for_sds_and_vacuum():
    spec = _gas_spec()
    spec.collisions.model = "sds"
    assert hs_step_note(spec, 2.0) is None
    spec = _gas_spec()
    spec.collisions.enabled = False
    assert hs_step_note(spec, 2.0) is None


def test_fixed_model_step_advisory_uses_the_fixed_sigma():
    spec = _gas_spec(sigma_model="fixed")
    a = hs_step_note(spec, 2.0)
    spec2 = copy.deepcopy(spec)
    spec2.collisions.sigma_m2 = spec.collisions.sigma_m2 / 100.0
    assert a is not None and hs_step_note(spec2, 2.0) is None


def test_mason_schamp_mobility_scalings_and_value():
    col = CollisionSpec(enabled=True, gas="N2", T_k=273.0, P_torr=2.5,
                        sigma_model="ccs_fit")
    k_322 = ccs.low_field_mobility_m2Vs(col, 322.0, 1)
    # hand evaluation of (3/16)(q/N) sqrt(2 pi / (mu k T)) / Omega
    kb = 1.380649e-23
    amu = 1.66053906660e-27
    n_gas = col.P_pa / (kb * col.T_k)
    mu = 322.0 * 28.0134 / (322.0 + 28.0134) * amu
    omega = ccs.ion_sigma_m2(col, 322.0, 1)
    want = (3 / 16) * (1.602176634e-19 / n_gas) * math.sqrt(
        2 * math.pi / (mu * kb * col.T_k)) / omega
    assert k_322 == pytest.approx(want, rel=1e-6)
    # mobility scales as 1/P at fixed T
    col4 = CollisionSpec(enabled=True, gas="N2", T_k=273.0, P_torr=10.0,
                         sigma_model="ccs_fit")
    assert ccs.low_field_mobility_m2Vs(col4, 322.0, 1) == pytest.approx(
        k_322 / 4.0, rel=1e-9)
    # heavier, larger ions are less mobile
    assert ccs.low_field_mobility_m2Vs(col, 3290.0, 1) < k_322
    with pytest.raises(ccs.CCSModelRefused):
        ccs.low_field_mobility_m2Vs(None, 322.0, 1)


@pytest.mark.parametrize("z", [2, -2, 3])
@pytest.mark.parametrize("sigma_model", ["ccs_fit", "fixed"])
def test_mobility_scales_with_charge_at_the_same_mass(z, sigma_model):
    """The argument is the MASS (what mz_list holds and every route flies):
    at one mass the cross section and the reduced mass are the charge's
    own, so K_z = |z| K_1 exactly. It used to multiply the mass by |z|
    (review C-11), giving a heavier reduced mass for z != 1."""
    col = CollisionSpec(enabled=True, gas="N2", T_k=300.0, P_torr=2.0,
                        sigma_model=sigma_model, sigma_m2=1.784e-18)
    k1 = ccs.low_field_mobility_m2Vs(col, 322.0, 1)
    assert ccs.low_field_mobility_m2Vs(col, 322.0, z) == pytest.approx(
        abs(z) * k1, rel=1e-12)
