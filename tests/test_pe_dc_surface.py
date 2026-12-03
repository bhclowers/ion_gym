"""The PE tab's split on RF decks of every route: 'dc' is the model's
mass-independent dc_surface, 'rf' the pseudopotential of the chosen mass.

The planar and r-z models used to answer pe_surface(mz=None) with the
first deck mass's EFFECTIVE surface, so on an RF 2-D deck at that mass
'dc' equalled 'effective' and 'rf' read zero. Pinned here, on an RF
planar, an RF r-z and an RF 3-D toy deck:
  * pe_surface(mz=None) is dc_surface, exactly, on every route;
  * 'dc' does not depend on the mass;
  * 'rf' is not zero, and scales as 1/m (the Dehmelt pseudopotential
    q E0^2 / (4 m Omega^2)): rf(m) * m == rf(2m) * 2m;
  * effective = dc + rf exactly.
"""
import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.sim_build import build_run
from ion_gym.viz.pe_view import compute_component
from tests.support import toy_decks

RF_DECKS = ["planar_rf",      # planar
            "rz_rf",          # r-z
            "xyz_stl_rf"]     # 3-D


@pytest.fixture(scope="module", params=RF_DECKS)
def built(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    spec = SimSpec.from_json(str(toy_decks.write(request.param, folder)))
    model = build_run(spec)[0]
    return model, float(spec.source.mz_list[0]), int(spec.source.charge)


def test_mz_none_is_dc_surface(built):
    model, _m, q = built
    a = model.pe_surface(mz=None, charge=q)
    b = model.dc_surface(charge=q)
    for u, v in zip(a, b):
        np.testing.assert_array_equal(u, v)


def test_dc_is_mass_independent_and_rf_is_the_pseudopotential(built):
    model, m, q = built
    dc1 = compute_component(model, m, q, "dc")[2]
    dc2 = compute_component(model, 2 * m, q, "dc")[2]
    np.testing.assert_array_equal(dc1, dc2)
    eff = compute_component(model, m, q, "effective")[2]
    rf1 = compute_component(model, m, q, "rf")[2]
    rf2 = compute_component(model, 2 * m, q, "rf")[2]
    np.testing.assert_array_equal(eff, dc1 + rf1)
    fin = np.isfinite(rf1) & np.isfinite(rf2)
    assert np.max(np.abs(rf1[fin])) > 0, \
        "rf is zero: the dc term carries the pseudopotential"
    # rf is effective - dc: where the DC term is large (thousands of eV on
    # the funnel) and the pseudopotential small, the subtraction keeps
    # only eps * |dc| absolute precision, so the tolerance scales with it
    atol = 16 * np.finfo(float).eps * float(np.nanmax(np.abs(dc1)))
    np.testing.assert_allclose(rf1[fin] * m, rf2[fin] * 2 * m,
                               rtol=1e-9, atol=atol * 2 * m)
