"""The on-axis drift time refuses a field that does not push the ion
forward everywhere, for either sign of charge (rz_axis.
drift_time_on_axis_us tests (charge * E_z).min(), not charge * min(E_z)).

Toy model: a hand-built axial potential on a 0.1 mm grid, a barrier
whose E_z changes sign. The deck is only read, for its gas (no solve, no
flight). A negative ion across the barrier used to pass the check (the
sign of the minimum flips with the charge) and get a finite drift time
across an impassable well.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.rz_axis import AxisRefused, drift_time_on_axis_us

DECK = Path(__file__).resolve().parents[1] / "examples" / "ion_funnel_rz.json"
H_MM = 0.1


def _model(phi_axis):
    phi = np.repeat(np.asarray(phi_axis, float)[:, None], 4, axis=1)
    return SimpleNamespace(A=phi, mm_per_gu=H_MM)


def test_negative_ion_across_a_sign_changing_field_is_refused():
    spec = SimSpec.from_json(str(DECK))
    spec.source.charge = -1
    x = np.arange(201) * H_MM                     # 0 to 20 mm
    # a negative ion moves forward (+x) where E_z < 0, i.e. where the
    # potential rises: a linear rise is a clean push for it ...
    rise = 5.0 * x
    t = drift_time_on_axis_us(_model(rise), spec, 100.0, 1.0, 19.0)
    assert np.isfinite(t) and t > 0.0
    # ... and a hump in the middle reverses E_z beyond its top: no drift
    # time exists across it
    hump = 50.0 * np.sin(np.pi * x / 20.0)
    with pytest.raises(AxisRefused, match="charge -1 ion forward"):
        drift_time_on_axis_us(_model(hump), spec, 100.0, 1.0, 19.0)
