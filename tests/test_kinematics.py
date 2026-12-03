"""Tests for the package's one kinetic-energy conversion
(ion_gym.physics.kinematics) and the derived record channels built on it
(ion_gym.io.records.derived_channel).

What is pinned and why:
- the SI definition: ke_ev and speed_mm_us reproduce KE = 1/2 m v^2 / e
  with independently typed constants, so a change to the one function
  that moves a number beyond rounding fails here.
- inverse and refusal: speed_mm_us inverts ke_ev and refuses a negative
  energy by name instead of returning nan.
- derived channels: speed, ke_ev, ke_x/ke_y/ke_z and e_field from a
  trajectory record or an endpoint mapping; the per-axis energies sum to
  the total; a missing input or mass returns None; an unknown name is
  refused.
- one path: the record assembler and every converted caller give the
  same numbers as the one function.
"""
import numpy as np
import pytest

from ion_gym.io.records import (DERIVED_CHANNELS, TrajRecord,
                                assemble_record, derived_channel)
from ion_gym.physics import ballistic, beam_spec, kinematics

# independent reference values, typed here rather than imported
AMU_KG = 1.66053906660e-27
E_C = 1.602176634e-19
RTOL = 1e-13


def _si_ke_ev(mass_da, v_mm_us):
    v_m_s = np.asarray(v_mm_us, float) * 1.0e3
    return 0.5 * mass_da * AMU_KG * v_m_s ** 2 / E_C


def _record():
    cols = ["t", "x", "y", "z", "vx", "vy", "vz", "e_x", "e_y", "e_z"]
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(40, len(cols)))
    return TrajRecord(raw, cols)


def test_ke_ev_matches_the_si_definition():
    v = np.array([0.0, 0.013, 0.5, 7.3])
    for mass in (1.0, 118.0, 2164.0):
        got = kinematics.ke_ev(mass, v * v)
        np.testing.assert_allclose(got, _si_ke_ev(mass, v), rtol=RTOL)


def test_speed_inverts_ke_and_refuses_negative_energy():
    e = np.array([0.0, 0.025, 1.0, 5000.0])
    v = kinematics.speed_mm_us(322.0, e)
    np.testing.assert_allclose(kinematics.ke_ev(322.0, v * v), e, rtol=RTOL)
    with pytest.raises(ValueError, match="-0.5"):
        kinematics.speed_mm_us(322.0, np.array([1.0, -0.5]))


def test_derived_channels_from_a_record():
    rec = _record()
    mass = 622.0
    vx, vy, vz = rec["vx"], rec["vy"], rec["vz"]
    np.testing.assert_allclose(derived_channel("speed", rec),
                               np.sqrt(vx ** 2 + vy ** 2 + vz ** 2),
                               rtol=RTOL)
    total = derived_channel("ke_ev", rec, mass)
    np.testing.assert_allclose(
        total, _si_ke_ev(mass, np.sqrt(vx ** 2 + vy ** 2 + vz ** 2)),
        rtol=RTOL)
    axes = [derived_channel(c, rec, mass) for c in ("ke_x", "ke_y", "ke_z")]
    np.testing.assert_allclose(axes[0], _si_ke_ev(mass, vx), rtol=RTOL)
    np.testing.assert_allclose(sum(axes), total, rtol=RTOL)
    np.testing.assert_allclose(
        derived_channel("e_field", rec),
        np.sqrt(rec["e_x"] ** 2 + rec["e_y"] ** 2 + rec["e_z"] ** 2),
        rtol=RTOL)


def test_derived_channels_from_an_endpoint_mapping():
    p = {"vx": 0.3, "vy": -0.1, "vz": 0.05, "mz": 322.0}
    speed = derived_channel("speed", p)
    assert speed == pytest.approx(np.sqrt(0.3 ** 2 + 0.1 ** 2 + 0.05 ** 2),
                                  rel=RTOL)
    assert derived_channel("ke_ev", p, p["mz"]) == pytest.approx(
        float(_si_ke_ev(322.0, speed)), rel=RTOL)


def test_missing_inputs_return_none_and_unknown_names_refuse():
    rec = _record()
    no_vel = TrajRecord(rec.raw[:, :4], ["t", "x", "y", "z"])
    assert derived_channel("speed", no_vel) is None
    assert derived_channel("e_field", no_vel) is None
    assert derived_channel("ke_ev", rec, None) is None
    assert derived_channel("ke_ev", {"vx": None, "vy": 0.0, "vz": 0.0},
                           100.0) is None
    with pytest.raises(ValueError, match="radius"):
        derived_channel("radius", rec)
    assert set(DERIVED_CHANNELS) == {"speed", "ke_ev", "ke_x", "ke_y",
                                     "ke_z", "e_field"}


def test_assembled_record_uses_the_one_function():
    rng = np.random.default_rng(3)
    n = 25
    o = {k: rng.normal(size=n) for k in ("t_us", "x", "y", "z",
                                         "vx", "vy", "vz", "ex", "ey", "ez")}
    cols = ["t", "x", "y", "z", "vx", "vy", "vz", "speed", "ke_ev",
            "ke_x", "ke_y", "ke_z", "e_field"]
    mass = 118.0
    rec = TrajRecord(assemble_record(o, cols, mz_da=mass), cols)
    src = {"vx": o["vx"], "vy": o["vy"], "vz": o["vz"],
           "e_x": o["ex"], "e_y": o["ey"], "e_z": o["ez"]}
    for c in ("speed", "ke_ev", "ke_x", "ke_y", "ke_z", "e_field"):
        np.testing.assert_array_equal(rec[c], derived_channel(c, src, mass))


def test_converted_callers_agree_with_the_one_function():
    e = np.array([0.01, 2.0, 150.0])
    v = kinematics.speed_mm_us(118.0, e)
    np.testing.assert_array_equal(ballistic.speed_from_energy(e, 118.0), v)
    np.testing.assert_array_equal(beam_spec.speed_from_ke(e, 118.0), v)
    np.testing.assert_allclose(beam_spec.ke_from_speed(v, 118.0), e,
                               rtol=RTOL)
    with pytest.raises(beam_spec.BeamSpecError):
        beam_spec.speed_from_ke(np.array([-1.0]), 118.0)
