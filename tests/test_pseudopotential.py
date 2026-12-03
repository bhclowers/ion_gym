"""The Dehmelt pseudopotential: one formula and one composition rule
(physics.pseudopotential) on every route.

The r-z and 3-D routes once summed anti-phase square groups per channel
(E1^2 + E2^2 instead of (E1 - E2)^2): on the funnel and the 3-D quad the
square pseudopotential came out at half the coherent value between the
electrodes and up to 3400 times it where the two fields nearly cancel,
and r-z silently left a pseudo-mode table (its gate) out of the surface.
Pinned here:
  * on RF planar, r-z and 3-D toy decks, the two anti-phase groups as squares
    give exactly pi^2/6 times their sin pseudopotential, everywhere;
  * a table group in pseudo mode is refused on every route;
  * the composition rules: sin quadrature, cos = sin 90 degrees ahead,
    square folding by sign, squares neither in- nor anti-phase refused,
    a negative frequency as the positive one with the phase mirrored, a
    0 Hz channel refused as a route defect (a 0 Hz drive is drawn as its
    static potential; tests/test_zero_hz_drive.py); the formula against a
    hand value;
  * every module that draws a pseudopotential takes it from this one.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.constants import E_CHG, KG_AMU
from ion_gym.physics.pseudopotential import (SQUARE_FACTOR, PseudoChannel,
                                             compose_pseudo_ev, dehmelt_ev)
from ion_gym.physics.sim_build import build_run
from ion_gym.viz.pe_view import compute_component
from tests.support import toy_decks

ROOT = Path(__file__).resolve().parent.parent
RF_DECKS = ["planar_rf", "rz_rf", "xyz_stl_rf"]


def _spec(folder, deck, edit=None):
    path = toy_decks.write(deck, folder)
    d = json.loads(path.read_text(encoding="utf-8"))
    if edit is not None:
        edit(d)
    spec = SimSpec.from_json(json.dumps(d))
    spec._loaded_from = str(path)          # STL meshes beside the deck
    return spec


def _rf(spec):
    model = build_run(spec)[0]
    m = float(spec.source.mz_list[0])
    return compute_component(model, m, int(spec.source.charge), "rf")[2]


def _squares(d):
    for g in d["geometry"]["rf_groups"]:
        g.update(waveform="square", pe_mode="pseudo")


def _table(d):
    d["geometry"]["rf_groups"][1].update(
        waveform="table", table_t_us=[0.0, 1.0], table_v=[0.0, 1.0],
        interp="hold", pe_mode="pseudo")


@pytest.mark.parametrize("deck", RF_DECKS)
def test_antiphase_squares_compose_coherently_on_every_route(deck, tmp_path):
    rf_sin = _rf(_spec(tmp_path, deck))
    rf_sq = _rf(_spec(tmp_path, deck, _squares))
    big = np.isfinite(rf_sin) & (np.abs(rf_sin)
                                 > 1e-6 * np.nanmax(np.abs(rf_sin)))
    assert big.sum() > 100
    np.testing.assert_allclose(rf_sq[big] / rf_sin[big], SQUARE_FACTOR,
                               rtol=1e-9)


@pytest.mark.parametrize("deck", RF_DECKS)
def test_a_pseudo_table_is_refused_on_every_route(deck, tmp_path):
    with pytest.raises(ValueError, match="'RFB' is a table"):
        _rf(_spec(tmp_path, deck, _table))


def _ch(waveform, phase_deg, e, omega=2 * math.pi * 1e6, name="g"):
    return PseudoChannel(name=name, waveform=waveform, omega=omega,
                         phase=math.radians(phase_deg), weight=1.0,
                         fields=(np.asarray(e, float),))


def _sq(parts):
    return sum(p[0] ** 2 for p in parts)


def test_formula_against_a_hand_value():
    # 100 Da, charge 2, |E0| = 1e4 V/m, 1 MHz:
    # U = q^2 E0^2 / (4 m Omega^2) in eV = 2 * (2 e) E0^2 / (4 m Omega^2)
    om = 2 * math.pi * 1e6
    want = 2 * (2 * E_CHG) * 1e8 / (4 * 100 * KG_AMU * om ** 2)
    assert dehmelt_ev(1e8, 100.0, 2, om) == pytest.approx(want, rel=1e-15)
    assert dehmelt_ev(1e8, 100.0, 2, om, factor=SQUARE_FACTOR) == \
        pytest.approx(want * math.pi ** 2 / 6, rel=1e-15)


def test_composition_rules():
    e1, e2 = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    one = compose_pseudo_ev([_ch("sin", 0, e1)], _sq, 100.0, 1)
    unit = one / e1 ** 2                       # U per |E|^2
    # sin quadrature: 90 degrees apart add in power, 180 subtract fields
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("sin", 0, e1), _ch("sin", 90, e2)], _sq, 100.0, 1),
        unit * (e1 ** 2 + e2 ** 2), rtol=1e-12)
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("sin", 0, e1), _ch("sin", 180, e2)], _sq, 100.0, 1),
        unit * (e1 - e2) ** 2, rtol=1e-9, atol=1e-30)
    # cos is sin 90 degrees ahead
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("cos", 0, e1), _ch("sin", 0, e2)], _sq, 100.0, 1),
        unit * (e1 ** 2 + e2 ** 2), rtol=1e-12)
    # squares fold by sign and carry pi^2/6
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("square", 0, e1), _ch("square", 180, e2)], _sq, 100.0, 1),
        unit * SQUARE_FACTOR * (e1 - e2) ** 2, rtol=1e-12)
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("square", 30, e1), _ch("square", 30, e2)], _sq, 100.0, 1),
        unit * SQUARE_FACTOR * (e1 + e2) ** 2, rtol=1e-12)
    # different frequencies add their envelopes
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("sin", 0, e1), _ch("sin", 0, e2, omega=2 * math.pi * 2e6)],
        _sq, 100.0, 1), unit * (e1 ** 2 + e2 ** 2 / 4), rtol=1e-12)
    assert compose_pseudo_ev([], _sq, 100.0, 1) is None
    # a negative frequency is the positive one with the phase mirrored, so
    # sin(-w t + 0) = -sin(w t) cancels sin(w t) of the same field
    np.testing.assert_allclose(compose_pseudo_ev(
        [_ch("sin", 0, e1), _ch("sin", 0, e1, omega=-2 * math.pi * 1e6)],
        _sq, 100.0, 1), 0.0, atol=1e-25)


def test_composition_refusals():
    e = np.ones(2)
    with pytest.raises(ValueError, match="neither|only in-phase"):
        compose_pseudo_ev([_ch("square", 0, e, name="A"),
                           _ch("square", 90, e, name="B")], _sq, 100.0, 1)
    # a 0 Hz channel reaching the composition is a route defect (routes
    # draw a 0 Hz drive as its static potential; test_zero_hz_drive.py)
    with pytest.raises(ValueError, match="'Z' runs at 0 Hz"):
        compose_pseudo_ev([_ch("sin", 0, e, omega=0.0, name="Z")], _sq,
                          100.0, 1)
    with pytest.raises(ValueError, match="'T' is a table"):
        compose_pseudo_ev([_ch("table", 0, e, name="T")], _sq, 100.0, 1)


def test_every_pseudopotential_comes_from_the_one_module():
    for rel in ("build_planar.py", "build_rz.py", "build_stl3d.py",
                "rz_axis.py", "mosaic_raster.py"):
        src = (ROOT / "ion_gym" / "physics" / rel).read_text(encoding="utf-8")
        assert "physics.pseudopotential import" in src, rel
