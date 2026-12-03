"""Survival screening reads each lost ion's loss time from its summary's
termination time ("tof"), and a total loss (final retention 0, in any
window) is the explicit worst score: an infinite loss rate, the
half-life at the last window edge with half alive, and an infinite
objective (traj_stats.survival_report and make_survival_objective).

Toy results on a 3000 us flight, six windows. Before, the loss time was
read from a key no summary carries, every lost ion counted as alive
until t_max, and a total loss scored as perfectly stable (loss_per_ms 0).
"""
from types import SimpleNamespace

import pytest

from ion_gym.physics import traj_stats
from ion_gym.physics.traj_stats import make_survival_objective, survival_report

COLS = ["t", "e_field"]
SPEC = SimpleNamespace(integration=SimpleNamespace(t_max_us=3000.0))


def _lost_at(tofs):
    return [SimpleNamespace(summary={"kind": 0, "tof": t, "mz": 100.0})
            for t in tofs]


def _objective(monkeypatch):
    # a clearance and temperature that pass, so the survival term decides
    monkeypatch.setattr(
        traj_stats, "confinement_report",
        lambda *a, **k: {"clearance_p5_worst": 1.0, "excess_T_worst_K": 0.0})
    return make_survival_objective()


def test_total_loss_in_the_first_window_is_the_worst_score(monkeypatch):
    results = _lost_at([1.0] * 10)
    rep = survival_report(results, COLS, SPEC)
    assert [f for _t, f in rep["survival_curve"]] == [0.0] * 6
    assert rep["final_retention"] == 0.0
    assert rep["loss_per_ms"] == float("inf")
    assert rep["half_life_ms"] == 0.0
    assert _objective(monkeypatch)(results, COLS, SPEC) == float("inf")
    # a lost ion with no termination time is refused, not placed at t_max
    results[0].summary.pop("tof")
    with pytest.raises(ValueError, match="no termination time"):
        survival_report(results, COLS, SPEC)


def test_total_loss_after_a_partial_loss_is_the_worst_score(monkeypatch):
    # curve 1, 0.9, 0, 0, 0, 0: one ion lost at 700 us, nine at 1200 us.
    # A fit over the surviving windows alone reads a mild rate.
    results = _lost_at([700.0] + [1200.0] * 9)
    rep = survival_report(results, COLS, SPEC)
    assert [f for _t, f in rep["survival_curve"]] == pytest.approx(
        [1.0, 0.9, 0.0, 0.0, 0.0, 0.0])
    assert rep["loss_per_ms"] == float("inf")
    assert rep["half_life_ms"] == 1.0              # last edge with half alive
    assert _objective(monkeypatch)(results, COLS, SPEC) == float("inf")
