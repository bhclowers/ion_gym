"""The secular/micromotion split of the temperature assessment windows
each ion's record on its own (traj_stats.two_estimator_report with the
per-sample ion index thermal_inputs returns).

Toy ensemble: thermal ions, each at a constant velocity (no RF
micromotion at all). Windowed per ion, every window mean is the ion's own
velocity, so the secular temperature is the whole drift-subtracted
temperature and the micromotion temperature is zero. Windowing the
pooled samples instead averaged different ions together inside each RF
period and called their thermal spread micromotion (T_sec near 0, T_mic
near T_var).
"""
import numpy as np
import pytest

from ion_gym.physics.traj_stats import thermal_inputs, two_estimator_report

AMU_KG = 1.66053906660e-27
KB_J = 1.380649e-23
MASS = 100.0
T_TRUE = 300.0
COLS = ["t", "x", "y", "z", "vx", "vy", "vz", "ke_ev"]


def _constant_velocity_ions(n_ions, n_rec, seed):
    rng = np.random.default_rng(seed)
    sigma = np.sqrt(KB_J * T_TRUE / (MASS * AMU_KG)) * 1e-3   # mm/us
    trajs = []
    for _ in range(n_ions):
        v = rng.normal(0.0, sigma, 3)
        t = np.linspace(0.0, 10.0, n_rec)
        pos = np.outer(t, v)
        cols = {"t": t, "x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2],
                "vx": np.full(n_rec, v[0]), "vy": np.full(n_rec, v[1]),
                "vz": np.full(n_rec, v[2]),
                "ke_ev": np.zeros(n_rec)}
        trajs.append(np.column_stack([cols[c] for c in COLS]))
    return trajs


def test_secular_split_is_per_ion_without_micromotion():
    trajs = _constant_velocity_ions(50, 400, seed=3)
    ins = thermal_inputs(trajs, COLS, [MASS] * 50, list(range(50)))
    for ax in "xyz":
        np.testing.assert_array_equal(
            ins["ION"][ax], np.repeat(np.arange(50), 400))
    rep = two_estimator_report(ins["V"], ins["KE"], MASS * AMU_KG,
                               t_by_axis=ins["T"], rf_period_us=1.0,
                               ion_by_axis=ins["ION"])
    for ax in "xyz":
        e = rep[ax]
        assert e["T_sec"] == pytest.approx(e["T_var"], rel=1e-9)
        assert e["T_mic"] <= 1e-9 * e["T_var"]
    # the split without the ion index is refused, not pooled
    with pytest.raises(ValueError, match="ion_by_axis"):
        two_estimator_report(ins["V"], ins["KE"], MASS * AMU_KG,
                             t_by_axis=ins["T"], rf_period_us=1.0)
