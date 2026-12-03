"""Declared beams (physics.beam_spec), on hand-built declarations only.

Pinned here:
  * a beam envelope is stated relative to the direction of travel: a
    positive focus_mm puts the waist that far downstream (the packet
    converges), and the mean angle is an angle against travel, for
    axis_sign +1 and -1 alike; a declaration fitted to the packet
    (derive_declaration) gives the same focus, size, mean angle and
    direction back, and a packet regenerated from it converges to the same
    waist; the phase-space points (viz.beam_phase.plane_points) and the
    declared ellipse (envelope_ellipse) tilt the same way, by the same
    amount;
  * every plane and scalar draws from its own random stream of the one
    seed: no two drawn quantities are correlated, through beam_spec
    directly and through the form's declaration (engine.commands.beam,
    which gives every draw the run seed), and the same seed draws the same
    packet whatever order the declaration lists its planes in.
No solve and no flight.
"""
import copy

import numpy as np
import pytest

from ion_gym.engine.commands.beam import declaration
from ion_gym.physics import beam_spec as BS
from ion_gym.viz.beam_phase import ELLIPSE_SIGMA, plane_points

MZ = 100.0
N = 4000
SIZE, DIV, FOCUS = 2.0, 10.0, 100.0      # mm, mrad, mm: waist 100 mm on
WAIST = np.sqrt(SIZE ** 2 - (FOCUS * DIV * 1.0e-3) ** 2)
MEAN_ANGLE = 5.0                          # mrad, in z


def _envelope(sign, seed=11):
    return {"n": N, "seed": seed, "position_format": "beam_envelope",
            "velocity_format": "beam_envelope", "axis": "x",
            "axis_sign": float(sign),
            "planes": {"y": {"size_mm": SIZE, "divergence_mrad": DIV,
                             "focus_mm": FOCUS, "seed": seed},
                       "z": {"size_mm": 1.0, "divergence_mrad": 5.0,
                             "focus_mm": 0.0, "center_mm": 0.5,
                             "mean_angle_mrad": MEAN_ANGLE, "seed": seed}},
            "scalars": {"ke_ev": {"kind": "single", "value": 100.0}}}


def _sigma_after(rows, s_mm, k=1):
    """The spread of coordinate k after a straight drift of s_mm along the
    direction of travel (+x or -x, whichever the rows travel)."""
    a = np.asarray(rows)
    return float(np.std(a[:, k] + a[:, 3 + k] * s_mm / np.abs(a[:, 3])))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_envelope_is_relative_to_the_direction_of_travel(sign):
    rows = BS.generate_packet(_envelope(sign), mass_amu=MZ)
    a = np.asarray(rows)
    assert np.all(np.sign(a[:, 3]) == sign)
    # positive focus: the waist is FOCUS mm downstream, so the packet
    # narrows to the waist size there and widens again beyond
    assert _sigma_after(rows, 0.0) == pytest.approx(SIZE, rel=0.05)
    assert _sigma_after(rows, FOCUS) == pytest.approx(WAIST, rel=0.05)
    assert _sigma_after(rows, 2 * FOCUS) == pytest.approx(SIZE, rel=0.05)
    # the mean angle is against travel: z moves +5 um per mm travelled
    assert float(np.mean(a[:, 5] / np.abs(a[:, 3]))) * 1.0e3 == \
        pytest.approx(MEAN_ANGLE, abs=0.3)

    # the fit reads the same declaration back, and regenerates the beam
    fit = BS.derive_declaration(rows, mass_amu=MZ, axis="x")
    assert fit["axis_sign"] == sign
    y, z = fit["planes"]["y"], fit["planes"]["z"]
    assert y["focus_mm"] == pytest.approx(FOCUS, rel=0.1)
    assert y["size_mm"] == pytest.approx(SIZE, rel=0.05)
    assert z["mean_angle_mrad"] == pytest.approx(MEAN_ANGLE, abs=0.3)
    again = BS.generate_packet(fit, mass_amu=MZ, n=N)
    assert _sigma_after(again, FOCUS) == pytest.approx(WAIST, rel=0.05)
    assert _sigma_after(again, 0.0) == pytest.approx(SIZE, rel=0.05)

    # the phase plot and the declared ellipse tilt the same way: inward
    # (negative <q q'>) for a converging beam, by the same amount
    q, qp = plane_points(rows, "x", "y")
    cov_points = float(np.mean((q - q.mean()) * (qp - qp.mean())))
    eq, eqp = BS.envelope_ellipse(SIZE, DIV, FOCUS, n_sigma=ELLIPSE_SIGMA)
    eq, eqp = eq[:-1], eqp[:-1]          # the contour closes on itself
    cov_ellipse = float(np.mean(eq * eqp)) / (ELLIPSE_SIGMA ** 2 / 2.0)
    want = -FOCUS * (DIV * 1.0e-3) ** 2 * 1.0e3          # mm * mrad
    assert cov_ellipse == pytest.approx(want, rel=1e-9)
    assert cov_points == pytest.approx(want, rel=0.1)
    zq, zqp = plane_points(rows, "x", "z")
    assert float(np.mean(zqp)) == pytest.approx(MEAN_ANGLE, abs=0.3)


def _max_cross_correlation(rows):
    a = np.asarray(rows, dtype=float)
    a = a[:, np.std(a, axis=0) > 0]
    r = np.corrcoef(a, rowvar=False)
    return float(np.max(np.abs(r - np.diag(np.diag(r)))))


def test_each_plane_and_scalar_draws_its_own_stream():
    # identical upright planes (at their waist, so no declared q-q'
    # correlation) in y and z, and every scalar, on one seed: nothing
    # drawn may be correlated with anything else
    env = _envelope(1.0)
    env["planes"]["y"]["focus_mm"] = 0.0
    env["planes"]["z"] = copy.deepcopy(env["planes"]["y"])
    env["scalars"] = {"ke_ev": {"kind": "gaussian", "mean": 100.0,
                                "sigma": 1.0, "seed": 11},
                      "tob_us": {"kind": "gaussian", "mean": 1.0,
                                 "sigma": 0.1, "seed": 11}}
    rows = BS.generate_packet(env, mass_amu=MZ, n=2000)
    assert _max_cross_correlation(rows) < 0.1
    # the same seed draws the same packet, whatever order the planes are
    # listed in; another seed draws another
    swapped = copy.deepcopy(env)
    swapped["planes"] = {"z": env["planes"]["z"], "y": env["planes"]["y"]}
    assert BS.generate_packet(swapped, mass_amu=MZ, n=2000) == rows
    assert BS.generate_packet(env, mass_amu=MZ, n=2000) == rows
    other = copy.deepcopy(env)
    for d in (*other["planes"].values(), *other["scalars"].values()):
        d["seed"] = 12
    assert BS.generate_packet(other, mass_amu=MZ, n=2000) != rows

    # a form's declaration gives every draw the run seed: positions and a
    # maxwellian velocity, each component declared the same
    g = {"kind": "gaussian", "mean": 0.0, "sigma": 1.0}
    m = {"kind": "maxwellian", "temperature_k": 300.0}
    form = {"n": 2000, "position_format": "xyz",
            "velocity_format": "velocity_vector",
            "scalars": {"x_mm": g, "y_mm": g, "z_mm": g,
                        "vx": m, "vy": m, "vz": m,
                        "tob_us": {"kind": "uniform", "min": 0.0,
                                   "max": 1.0}}}
    decl, refusals = declaration(form, 7, MZ)
    assert refusals.items == []
    rows = BS.generate_packet(decl, mass_amu=MZ)
    assert _max_cross_correlation(rows) < 0.1
    assert BS.generate_packet(declaration(form, 7, MZ)[0],
                              mass_amu=MZ) == rows
