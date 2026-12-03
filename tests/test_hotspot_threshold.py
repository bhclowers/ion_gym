"""Equivalence gate for the hot-spot threshold, which moved from the app's
hot-spot handler into traj_stats (one default for the app's map, the
notebooks and the confinement score).

What is pinned and why:
- the default is HOTSPOT_DEFAULT_KT (10) kT at the deck's gas
  temperature, restated here with independently typed constants, as the
  app computed it before the move;
- a vacuum deck has no bath and is refused by name, never given an
  assumed temperature;
- the rule hot_threshold_ev, which the confinement score also calls.
"""
from pathlib import Path

import pytest

from ion_gym.io.paths import repo_root
from ion_gym.io.sim_spec import CollisionSpec, SimSpec
from ion_gym.physics.traj_stats import (HOTSPOT_DEFAULT_KT,
                                        default_hot_threshold,
                                        hot_threshold_ev)

KB, E = 1.380649e-23, 1.602176634e-19


def _deck():
    return SimSpec.from_json(str(Path(repo_root()) / "examples"
                                 / "ion_funnel_rz.json"))


def test_default_is_ten_kt_at_the_gas_temperature():
    spec = _deck()
    spec.collisions = CollisionSpec(enabled=True, gas="N2", T_k=273.0,
                                    P_torr=2.5, model="hs")
    d = default_hot_threshold(spec.collisions)
    assert HOTSPOT_DEFAULT_KT == 10.0
    assert d["kt_multiple"] == 10.0 and d["T_k"] == 273.0
    assert d["threshold_ev"] == pytest.approx(10.0 * KB * 273.0 / E,
                                              rel=1e-12)


def test_vacuum_is_refused_by_name():
    spec = _deck()
    spec.collisions.enabled = False
    with pytest.raises(ValueError, match="vacuum"):
        default_hot_threshold(spec.collisions)


def test_threshold_rule_and_refusal():
    assert hot_threshold_ev(300.0, 5.0) == pytest.approx(
        5.0 * KB * 300.0 / E, rel=1e-12)
    assert hot_threshold_ev(300.0) == pytest.approx(
        HOTSPOT_DEFAULT_KT * KB * 300.0 / E, rel=1e-12)
    with pytest.raises(ValueError, match="> 0 K"):
        hot_threshold_ev(0.0)
