"""
Analytic gates for the dielectric (eps) path of solver2d and for
capacitance_matrix.

1. eps None is the historical operator: eps = 1 everywhere assembles the
   same matrix (bit for bit planar, to round-off cylindrical).
2. Two dielectric layers between parallel plates (planar): the per-length
   capacitance is eps0 W / (d1/e1 + d2/e2), exact on the grid when the
   interface falls between nodes; the matrix is symmetric with zero row sums.
3. Coax with two dielectric annuli (cylindrical): the potential is the
   series log profile, exercising the eps weights on the 1/r stencil.
"""
import _bootstrap  # noqa: F401  -- repo root on sys.path

import numpy as np
import pytest
from ion_gym.physics.solver2d import (EPS0_PF_PER_MM, assemble_laplace,
                                      capacitance_matrix, solve_laplace)


def _plates(h, d1, d2, width):
    """Plates on u = 0 and u = d1 + d2 across a width (z), open z edges."""
    nu = int(round((d1 + d2) / h)) + 1
    nz = int(round(width / h)) + 1
    labels = np.zeros((nz, nu), int)
    labels[:, 0] = 1
    labels[:, -1] = 2
    return labels, nz, nu


@pytest.mark.parametrize("symmetry", ["planar", "cylindrical"])
def test_eps_ones_is_the_historical_operator(symmetry):
    h = 0.1
    fixed = np.zeros((21, 15), bool)
    fixed[0, :] = True
    fixed[-1, 3:9] = True
    edges = ("z1", "u0", "u1") if symmetry == "planar" else ("z1", "u1")
    A0, _ = assemble_laplace(fixed, h, symmetry, edges)
    A1, _ = assemble_laplace(fixed, h, symmetry, edges, eps=np.ones(fixed.shape))
    d = abs(A0 - A1).max()
    if symmetry == "planar":
        assert d == 0.0
    else:
        assert d < 1e-12


def test_parallel_plate_two_layers_capacitance():
    h, d1, d2, width = 0.05, 0.4, 0.6, 2.0
    e1, e2 = 4.3, 1.0
    labels, nz, nu = _plates(h, d1, d2, width)
    u = np.arange(nu) * h
    # interface at u = d1 + h/2 sits between nodes; layer 1 nodes u <= d1
    eps = np.where(u[None, :] <= d1 + 1e-9, e1, e2) * np.ones((nz, 1))
    # the link from the last e1 node to the first e2 node straddles the
    # interface: its harmonic weight is the series value of two half cells,
    # so the exact series capacitance holds for layer thicknesses
    # d1 + h/2 and d2 - h/2
    ids, C = capacitance_matrix(labels, h, eps=eps, neumann_edges=("z0", "z1"))
    t1, t2 = d1 + h / 2, d2 - h / 2
    exact = EPS0_PF_PER_MM * width / (t1 / e1 + t2 / e2)
    # open z edges put the zero-gradient plane on the edge nodes: the plate
    # width seen by the field is (nz - 1) h = width
    assert C[0, 0] == pytest.approx(exact, rel=1e-9)
    assert C[0, 1] == pytest.approx(-exact, rel=1e-9)
    assert np.allclose(C, C.T, rtol=1e-9, atol=0.0)
    assert np.allclose(C.sum(axis=1), 0.0, atol=1e-12 * exact)


def test_coax_two_annuli_potential():
    h, a, c, b, V = 0.02, 1.0, 2.0, 4.0, 100.0
    e_in, e_out = 4.3, 1.0
    nr = int(round(b / h)) + 1
    nz = 31
    R = np.arange(nr) * h
    fixed = np.zeros((nz, nr), bool)
    val = np.zeros((nz, nr))
    ia = int(round(a / h))
    fixed[:, :ia + 1] = True
    fixed[:, -1] = True
    val[:, -1] = V
    # interface between the nodes either side of r = c + h/2
    eps = np.where(R[None, :] <= c + 1e-9, e_in, e_out) * np.ones((nz, 1))
    phi = solve_laplace(fixed, val, h, symmetry="cylindrical",
                        neumann_edges=("z0", "z1"), eps=eps)
    ci = c + h / 2
    g1 = np.log(ci / a) / e_in
    g2 = np.log(b / ci) / e_out
    r = R[ia:]
    exact = np.where(r <= ci, V * (np.log(r / a) / e_in) / (g1 + g2),
                     V * (g1 + np.log(r / ci) / e_out) / (g1 + g2))
    err = np.abs(phi[nz // 2, ia:] - exact).max()
    # second-order stencil: the h = 0.02 mm error is set by the 1/r terms
    assert err < 2e-3 * V


def test_capacitance_refuses_touching_conductors():
    labels = np.zeros((5, 5), int)
    labels[1, 1] = 1
    labels[1, 2] = 2
    with pytest.raises(ValueError, match="touch"):
        capacitance_matrix(labels, 0.1)
