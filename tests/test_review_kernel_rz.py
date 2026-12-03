"""The r-z flight kernel's termination rules (tracer_rz._fly_rec_full).

Every test flies one ion through a hand-built toy r-z model: a 0.5 mm
lattice, 21 axial nodes by 11 radial nodes (r_max = 5 mm), mirror-unfolded
across the axis as build_rz hands it to the kernel, with zero field unless
a test sets a uniform axial one. Nothing is solved and no deck is flown;
the toy r-z deck is read only for its gas, to get the hard-sphere scalars
the route derives.

The rules, shared by every flight kernel:
- the radial exit is at the solved outer radius, not near twice it;
- termination checks run in the order metal, planes (stations and bounds,
  the earliest crossing in the step wins), then the grid-box exit last;
- a step cut short carries no hard-sphere collision;
- the periodic record is written after the termination checks;
- a bound ends the flight on its plane (t, position and velocity
  interpolated to the crossing), as a station does;
- the running integrals (path, axial-field and KE time integrals) are
  trimmed to the fraction of the step flown.
"""
import math

import numpy as np

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.ccs import ion_sigma_m2
from ion_gym.physics.collision3d import (E_CHG, KG_AMU, gas_kernel_scalars,
                                         resolve_collisions)
from ion_gym.physics.kinematics import ke_ev
from ion_gym.physics.tracer_rz import _fly_rec_full
from tests.support import toy_decks

H_MM = 0.5
NX = 21                      # x from 0 to 10 mm
NR = 11                      # r from 0 to 5 mm
NU = 2 * NR - 1              # the mirror-unfolded radial columns
U0 = -(NR - 1) * H_MM
R_MAX_MM = (NR - 1) * H_MM
MZ = 100.0
WIDE = (-100.0, 100.0, -100.0, 100.0)
# the 13 optional channels, in the kernel's flag order; these tests record
# path_mm, e_axial_tint and ke_tint (columns 7, 8 and 9)
FLAGS = (False,) * 10 + (True, True, True)
C_PATH, C_EAT, C_KET = 7, 8, 9


def _wall(x_from_node):
    """A metal wall filling every axial node from x_from_node on, at every
    radius (the nearest-node shell starts half a pitch before it)."""
    ele = np.zeros((NX, NU), np.float64)
    ele[x_from_node:, :] = 1.0
    return ele


def _gas():
    """The toy r-z deck's hard-sphere gas at 760 Torr: dense enough that
    a collision is certain in any step these tests fly."""
    d = toy_decks.deck("rz")
    d["collisions"]["enabled"] = True
    d["collisions"]["P_torr"] = 760.0
    col = SimSpec.from_dict(d).collisions
    g = gas_kernel_scalars(col)
    return dict(T_k=g["T_k"], P_pa=g["P_pa"],
                sigma=ion_sigma_m2(resolve_collisions(col), MZ, 1),
                c_star=g["c_star"], c_bar=g["c_bar"], sig1d=g["sig1d"],
                m_gas=g["m_gas"])


def _fly(x, y, z, vx, vy, vz, *, dt, t_max=5.0, tob=0.0, ele=None,
         ez_vpm=0.0, rec_every=1000, gas=None, bounds=(), planes=()):
    """Fly one ion; returns (rows, kind, ncol, face). `bounds` is a list
    of (face 0-5, value); `planes` a list of (column, value, sign,
    window, kind)."""
    EzA = np.full((NX, NU), float(ez_vpm))
    EuA = np.zeros((NX, NU))
    EzK = np.zeros((0, NX, NU))
    EuK = np.zeros((0, NX, NU))
    if ele is None:
        ele = np.zeros((NX, NU), np.float64)
    g = gas or dict(T_k=300.0, P_pa=0.0, sigma=1e-18, c_star=1.0,
                    c_bar=1.0, sig1d=1.0, m_gas=28.0)
    bnd_on = np.zeros(6, np.bool_)
    bnd_val = np.zeros(6, np.float64)
    for k, v in bounds:
        bnd_on[k] = True
        bnd_val[k] = float(v)
    pl_col = np.array([p[0] for p in planes], np.int64)
    pl_val = np.array([p[1] for p in planes], np.float64)
    pl_sgn = np.array([p[2] for p in planes], np.float64)
    pl_w = (np.array([list(p[3]) for p in planes], np.float64)
            if planes else np.empty((0, 4), np.float64))
    pl_kind = np.array([p[4] for p in planes], np.int64)
    rec = np.empty((int(t_max / dt / rec_every) + 16, 7 + sum(FLAGS)))
    acc = E_CHG / (MZ * KG_AMU)
    n, kind, ncol, face = _fly_rec_full(
        float(x), float(y), float(z), float(vx), float(vy), float(vz),
        float(tob), MZ, EzA, EuA, EzK, EuK,
        np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0),
        np.zeros(0), np.zeros(0), np.zeros(1, np.int64),
        ele, U0, H_MM, acc, float(dt), float(t_max),
        g["T_k"], g["P_pa"], g["sigma"], g["c_star"], g["c_bar"],
        g["sig1d"], g["m_gas"],
        False, 0.0, 0.0, 0.0, 0.0, np.zeros((5, 1002)),
        0.0, 0.0, 0.0,
        rec, int(rec_every), 12345,
        *FLAGS, bnd_on, bnd_val, pl_col, pl_val, pl_sgn, pl_w, pl_kind)
    return rec[:n].copy(), int(kind), int(ncol), int(face)


def test_radial_exit_is_at_the_solved_outer_radius():
    # open radius, no metal: an ion moving straight out from the axis
    # leaves the grid within one step of r_max, not near 2 r_max
    rows, kind, _, _ = _fly(5.0, 0.0, 0.0, 0.0, 10.0, 0.0, dt=0.01)
    r_end = math.hypot(rows[-1, 2], rows[-1, 3])
    assert kind == 1
    assert R_MAX_MM < r_end <= R_MAX_MM + 10.0 * 0.01 + 1e-9


def test_station_and_bound_win_over_the_low_x_box_exit():
    # one step carries the ion from x = 0.3 past x = 0: a detector at
    # x = 0, then (separately) an x_min bound at 0, is crossed in the same
    # step as the box face, and wins over it
    rows, kind, _, _ = _fly(0.3, 0.0, 0.0, -10.0, 0.0, 0.0, dt=0.05,
                            planes=[(0, 0.0, 0.0, WIDE, 6)])
    assert kind == 6
    assert abs(rows[-1, 1]) < 1e-12
    rows, kind, _, face = _fly(0.3, 0.0, 0.0, -10.0, 0.0, 0.0, dt=0.05,
                               bounds=[(0, 0.0)])
    assert (kind, face) == (3, 0)
    assert abs(rows[-1, 1]) < 1e-12


def test_a_step_cut_short_carries_no_collision():
    # dense gas, zero field: the ion meets a wall (or a bound) halfway
    # through its first step. The terminating step must not collide, so
    # the end velocity is the launch velocity and n_col is 0
    gas = _gas()
    rows, kind, ncol, _ = _fly(1.0, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.05,
                               ele=_wall(3), gas=gas)
    assert kind == 0
    assert ncol == 0
    assert tuple(rows[-1, 4:7]) == (10.0, 0.0, 0.0)
    rows, kind, ncol, _ = _fly(1.0, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.05,
                               gas=gas, bounds=[(1, 1.25)])
    assert kind == 3
    assert ncol == 0
    assert tuple(rows[-1, 4:7]) == (10.0, 0.0, 0.0)


def test_no_periodic_row_past_the_impact():
    # recording every step, the ion enters the wall's shell (x = 1.25)
    # partway through step 3: no row may be written at the in-metal end
    # of that step, so time runs forward to the impact row, the last one
    rows, kind, _, _ = _fly(1.005, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.01,
                            ele=_wall(3), rec_every=1)
    assert kind == 0
    assert np.all(np.diff(rows[:, 0]) > 0.0)
    assert rows[:, 1].max() == rows[-1, 1]
    assert abs(rows[-1, 1] - 1.25) < 1e-9


def test_the_earliest_plane_in_a_step_wins():
    # one step from x = 2.0 to 3.5 crosses a detector at 3.0 (listed
    # first) and an impact plate at 2.5 whose aperture the ion misses
    # (listed second): the plate, crossed first, ends the flight
    plate = (0, 2.5, 0.0, (10.0, 11.0, 10.0, 11.0), 5)
    detector = (0, 3.0, 0.0, WIDE, 6)
    rows, kind, _, _ = _fly(2.0, 0.0, 0.0, 15.0, 0.0, 0.0, dt=0.1,
                            planes=[detector, plate])
    assert kind == 5
    assert abs(rows[-1, 1] - 2.5) < 1e-12
    # a bound crossed before a detector in the same step wins too
    rows, kind, _, face = _fly(2.0, 0.0, 0.0, 15.0, 0.0, 0.0, dt=0.1,
                               planes=[detector], bounds=[(1, 2.6)])
    assert (kind, face) == (3, 1)
    assert abs(rows[-1, 1] - 2.6) < 1e-12


def test_a_bound_ends_the_flight_on_its_plane():
    # an x_max bound at 2.3 is crossed 30% into the first step: the end
    # state is on the plane, at that time, with the velocity there
    rows, kind, _, face = _fly(2.0, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.1,
                               tob=1.0, bounds=[(1, 2.3)])
    assert (kind, face) == (3, 1)
    assert abs(rows[-1, 1] - 2.3) < 1e-12
    assert abs(rows[-1, 0] - 1.03) < 1e-12
    assert tuple(rows[-1, 4:7]) == (10.0, 0.0, 0.0)


def test_running_integrals_are_trimmed_to_the_hit():
    # zero field, a detector 30% into the first step: path and the KE
    # time integral cover the 0.03 us flown, not the whole 0.1 us step
    rows, kind, _, _ = _fly(2.0, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.1,
                            planes=[(0, 2.3, 0.0, WIDE, 6)])
    t_flown = rows[-1, 0] - rows[0, 0]
    assert kind == 6
    assert abs(t_flown - 0.03) < 1e-12
    assert abs(rows[-1, C_PATH] - 0.3) < 1e-12
    assert math.isclose(rows[-1, C_KET], ke_ev(MZ, 100.0) * t_flown,
                        rel_tol=1e-12)
    # a uniform 1 V/mm axial field, a wall met inside the first step: the
    # axial-field time integral covers only the time flown
    rows, kind, _, _ = _fly(1.0, 0.0, 0.0, 10.0, 0.0, 0.0, dt=0.05,
                            ele=_wall(3), ez_vpm=1000.0)
    t_flown = rows[-1, 0] - rows[0, 0]
    assert kind == 0
    assert 0.0 < t_flown < 0.05
    assert math.isclose(rows[-1, C_EAT], 1.0 * t_flown, rel_tol=1e-9)
    assert math.isclose(rows[-1, C_PATH], rows[-1, 1] - 1.0, rel_tol=1e-9)
