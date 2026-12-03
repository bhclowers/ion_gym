"""A 0 Hz sin or square drive is the constant it states, so the field
views draw it at that value in both drive snapshots (waveform.
snapshot_weight with the channel's frequency; PlanarModel.
potential_image).

Toy model: a hand-built planar model with a uniform drive basis per
group, no solve. A 0 Hz sin at 30 degrees is flown as sin(30) = 0.5; the
RF-peak snapshot drew cos(30) = 0.866 and the DC snapshot drew 0. A 0 Hz
square at 100 degrees is flown HIGH (+1); the RF-peak snapshot drew it
LOW (-1).
"""
from types import SimpleNamespace

import numpy as np
import pytest

from ion_gym.io.sim_spec import RFGroupSpec
from ion_gym.physics.build_planar import PlanarModel

H_MM = 0.1
N = 8


def test_zero_hz_drives_are_drawn_at_their_static_value():
    sin0 = RFGroupSpec(name="SIN0", frequency_hz=0.0, amplitude_v=1.0,
                       phase_deg=30.0, waveform="sin")
    sq0 = RFGroupSpec(name="SQ0", frequency_hz=0.0, amplitude_v=1.0,
                      phase_deg=100.0, waveform="square")
    b_sin = np.full((N, N), 10.0)
    b_sq = np.full((N, N), 1.0)
    spec = SimpleNamespace(geometry=SimpleNamespace(electrodes=[]))
    zeros = np.zeros((N, N))
    model = PlanarModel(zeros, [], np.zeros((N, N), np.int16), zeros, zeros,
                        H_MM, spec, drives=[(b_sin, sin0), (b_sq, sq0)])
    flown = model.phi_at(0.0)                     # what the kernel flies
    np.testing.assert_allclose(flown, 10.0 * 0.5 + 1.0)
    for snapshot in ("rf_peak", "dc"):
        np.testing.assert_allclose(model.potential_at_drive(snapshot),
                                   flown, rtol=1e-12)
    _x, _y, image, _e = model.potential_image()
    np.testing.assert_allclose(image, flown, rtol=1e-12)
    assert float(model.potential_at_drive("rf_peak")[0, 0]) == pytest.approx(6.0)


def test_zero_hz_drives_set_the_drawn_field_magnitude_at_their_static_value():
    """efield_magnitude (planar and r-z) weights a 0 Hz channel by its
    static value: sin(30) = 0.5 for the sin, -1 for a square at 200
    degrees. It drew the RF-peak convention, cos(30) and +1."""
    from ion_gym.physics.build_rz import RZModel
    from ion_gym.physics.waveform import K_SIN, K_SQUARE
    sin0 = RFGroupSpec(name="SIN0", frequency_hz=0.0, amplitude_v=1.0,
                       phase_deg=30.0, waveform="sin")
    sq0 = RFGroupSpec(name="SQ0", frequency_hz=0.0, amplitude_v=1.0,
                      phase_deg=200.0, waveform="square")
    spec = SimpleNamespace(geometry=SimpleNamespace(electrodes=[]))
    zeros = np.zeros((N, N))
    ramp = np.arange(N, dtype=float)
    # both bases vary along x, so the square's sign shows in |E|:
    # 10 sin(30) - 1 = 4 units of the ramp's gradient (it drew 10 cos(30) + 1)
    b_sin = 10.0 * np.repeat(ramp[:, None], N, axis=1)
    b_sq = np.repeat(ramp[:, None], N, axis=1)
    planar = PlanarModel(zeros, [], np.zeros((N, N), np.int16), zeros,
                         zeros, H_MM, spec,
                         drives=[(b_sin, sin0), (b_sq, sq0)])
    e = planar.efield_at_drive("rf_peak")                # V/mm, static rule
    want = np.hypot(e["x"], e["y"]) * 1e3                 # V/m
    np.testing.assert_allclose(planar.efield_magnitude(), want, rtol=1e-12)
    inner = want[1:-1, 1:-1]
    np.testing.assert_allclose(inner, 4.0 * 1.0 / (H_MM * 1e-3), rtol=1e-9)
    # r-z: per-group axial fields by hand (amplitude baked in)
    ones = np.ones((N, 2 * N - 1))
    rz = RZModel(np.zeros((N, N)), np.zeros((N, N), np.int16),
                 0.0 * ones, 0.0 * ones,
                 np.stack([10.0 * ones, ones]),
                 np.stack([0.0 * ones, 0.0 * ones]),
                 [K_SIN, K_SQUARE], [0.0, 0.0],
                 [np.radians(30.0), np.radians(200.0)], [0.5, 0.5],
                 [(zeros, sin0), (zeros, sq0)], None, H_MM,
                 300.0, 0.0, 0.0, 0.0, spec)
    np.testing.assert_allclose(rz.efield_magnitude(), 4.0, rtol=1e-12)
