"""A square drive of duty other than 0.5 has no pseudopotential the
composition can draw (the pi^2/6 digital-trap factor is duty 0.5's, and
another duty adds a static mean): pe_mode 'pseudo' on one is refused by
the group's name (pseudopotential.compose_pseudo_ev, reached through
every route's pe_surface).

Toy model: a hand-built planar model, a quadratic drive basis on a
20 x 20 grid, no solve. Before, the duty was never read and duty 0.2
drew the same surface as duty 0.5.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from ion_gym.io.sim_spec import RFGroupSpec
from ion_gym.physics.build_planar import PlanarModel

H_MM = 0.1


def _model(duty):
    n = 20
    x = (np.arange(n) - n / 2) * H_MM
    basis = 100.0 * (x[:, None] ** 2 - x[None, :] ** 2)
    g = RFGroupSpec(name="SQ_RF", frequency_hz=1.0e6, amplitude_v=100.0,
                    waveform="square", duty=duty, pe_mode="pseudo")
    spec = SimpleNamespace(geometry=SimpleNamespace(electrodes=[]))
    zeros = np.zeros((n, n))
    return PlanarModel(zeros, [], np.zeros((n, n), np.int16), zeros, zeros,
                       H_MM, spec, drives=[(basis, g)])


def test_pseudo_square_with_duty_other_than_half_is_refused_by_name():
    _x, _y, pe, _e = _model(0.5).pe_surface(mz=100.0)
    assert np.isfinite(pe).all() and pe.max() > 0.0
    with pytest.raises(ValueError, match="'SQ_RF' has duty 0.2"):
        _model(0.2).pe_surface(mz=100.0)
