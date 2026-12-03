"""Equivalence gate for traj_stats.thermal_inputs, the temperature
assessment's input assembly (per-axis velocity, KE and time), which the
app and notebook 05 both call.

The reference below restates the assembly as the app computed it before
it moved into the core: velocities as recorded, per-axis KE as recorded
when populated or else the stored total KE split by each axis's share of
v^2, and signed velocities rebuilt from per-axis KE (seed, ion index)
when the velocity columns are zero. The core must reproduce it: rebuilt
signs exactly, magnitudes and energies to rounding.

Also pinned: the refusals a notebook needs as much as the app (no
velocity columns, an ion without a mass, more than one mass, mismatched
inputs, nothing to assess).
"""
import numpy as np
import pytest

from ion_gym.physics.traj_stats import (KE_SIGN_SEED, ThermalInputError,
                                        thermal_inputs, two_estimator_report)

# independent reference values, typed here rather than imported
AMU_KG = 1.66053906660e-27
E_C = 1.602176634e-19
RTOL = 1e-12
MASS = 322.0


def _ke_axis_si(mass_da, v_mm_us):
    return 0.5 * mass_da * AMU_KG * (np.asarray(v_mm_us) * 1e3) ** 2 / E_C


def _flight(rng, n, cols, *, v_zero=False, ke_axis="populated"):
    """A synthetic record carrying the columns `cols`."""
    v = {ax: rng.normal(0.0, 0.05, n) for ax in "xyz"}
    if v_zero:
        v = {ax: np.zeros(n) for ax in "xyz"}
    true_v = {ax: rng.normal(0.0, 0.05, n) for ax in "xyz"}
    data = {"t": np.linspace(0.0, 10.0, n), "x": rng.random(n),
            "y": rng.random(n), "z": rng.random(n),
            "vx": v["x"], "vy": v["y"], "vz": v["z"]}
    src = v if not v_zero else true_v
    data["ke_ev"] = sum(_ke_axis_si(MASS, src[ax]) for ax in "xyz")
    for ax in "xyz":
        data[f"ke_{ax}"] = (np.zeros(n) if ke_axis == "zero"
                            else _ke_axis_si(MASS, src[ax]))
    return np.column_stack([data[c] for c in cols])


def _reference(trajs, cols, mass_da, ion_ids):
    """The assembly as the app computed it before the move."""
    V = {ax: [] for ax in "xyz"}
    KE = {ax: [] for ax in "xyz"}
    ix = {c: i for i, c in enumerate(cols)}
    for tr, ion in zip(trajs, ion_ids):
        v = {ax: tr[:, ix[f"v{ax}"]] for ax in "xyz"}
        v_present = any(np.any(v[ax]) for ax in "xyz")
        has_keaxis = all(f"ke_{ax}" in ix for ax in "xyz")
        if has_keaxis:
            k = {ax: tr[:, ix[f"ke_{ax}"]] for ax in "xyz"}
            if not any(np.any(k[ax]) for ax in "xyz"):
                has_keaxis = (v_present is False) and has_keaxis
        if has_keaxis:
            for ax in "xyz":
                KE[ax].append(k[ax])
            if v_present:
                for ax in "xyz":
                    V[ax].append(v[ax])
            else:
                inv = 1.0 / (mass_da * AMU_KG)
                rng = np.random.default_rng((KE_SIGN_SEED, int(ion)))
                for ax in "xyz":
                    mag = np.sqrt(np.clip(k[ax], 0, None) * 2 * E_C * inv) / 1e3
                    V[ax].append(mag * rng.choice((-1.0, 1.0),
                                                  size=mag.shape))
        else:
            ke = tr[:, ix["ke_ev"]]
            s2 = v["x"] ** 2 + v["y"] ** 2 + v["z"] ** 2
            for ax in "xyz":
                V[ax].append(v[ax])
                with np.errstate(invalid="ignore", divide="ignore"):
                    KE[ax].append(ke * np.where(s2 > 0, v[ax] ** 2 / s2, 0.0))
    return ({ax: np.concatenate(V[ax]) for ax in V},
            {ax: np.concatenate(KE[ax]) for ax in KE})


BASE = ["t", "x", "y", "z", "vx", "vy", "vz", "ke_ev"]
AXES = BASE + ["ke_x", "ke_y", "ke_z"]


@pytest.mark.parametrize("cols, kw", [
    (BASE, {}),                                     # no per-axis KE
    (AXES, {}),                                     # per-axis KE + velocity
    (AXES, {"ke_axis": "zero"}),                    # all-zero KE slots
    (AXES, {"v_zero": True}),                       # KE only: rebuild v
])
def test_core_reproduces_the_pre_move_assembly(cols, kw):
    rng = np.random.default_rng(11)
    trajs = [_flight(rng, 60, cols, **kw) for _ in range(4)]
    ids = [3, 7, 8, 21]
    got = thermal_inputs(trajs, cols, [MASS] * 4, ids)
    ref_v, ref_ke = _reference(trajs, cols, MASS, ids)
    assert got["mass_da"] == MASS
    for ax in "xyz":
        np.testing.assert_allclose(got["V"][ax], ref_v[ax], rtol=RTOL,
                                   atol=1e-18)
        np.testing.assert_array_equal(np.sign(got["V"][ax]),
                                      np.sign(ref_v[ax]))
        np.testing.assert_allclose(got["KE"][ax], ref_ke[ax], rtol=RTOL,
                                   atol=1e-30)
        np.testing.assert_array_equal(
            got["T"][ax], np.concatenate([t[:, 0] for t in trajs]))


def test_temperatures_from_core_inputs_match_the_reference():
    rng = np.random.default_rng(5)
    trajs = [_flight(rng, 400, BASE) for _ in range(6)]
    ids = list(range(6))
    got = thermal_inputs(trajs, BASE, [MASS] * 6, ids)
    ref_v, ref_ke = _reference(trajs, BASE, MASS, ids)
    a = two_estimator_report(got["V"], got["KE"], MASS * AMU_KG)
    b = two_estimator_report(ref_v, ref_ke, MASS * AMU_KG)
    for ax in "xyz":
        for key in ("T_var", "T_mean", "T_slope"):
            assert a[ax][key] == pytest.approx(b[ax][key], rel=1e-9)


def test_refusals_name_what_did_not_line_up():
    rng = np.random.default_rng(2)
    tr = _flight(rng, 20, BASE)
    with pytest.raises(ThermalInputError) as e:
        thermal_inputs([tr, tr], BASE, [118.0, 322.0], [0, 1])
    assert e.value.species == (118.0, 322.0)
    with pytest.raises(ThermalInputError, match="no mass"):
        thermal_inputs([tr], BASE, [None], [0])
    no_v = [c for c in BASE if c not in ("vx", "vy", "vz")]
    with pytest.raises(ThermalInputError, match="vx, vy, vz"):
        thermal_inputs([tr[:, [BASE.index(c) for c in no_v]]], no_v,
                       [MASS], [0])
    with pytest.raises(ThermalInputError, match="one of each"):
        thermal_inputs([tr], BASE, [MASS, MASS], [0])
    with pytest.raises(ThermalInputError, match="no trajectories"):
        thermal_inputs([], BASE, [], [])
