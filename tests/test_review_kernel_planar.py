"""Planar and tw2d flight kernels: the shared termination rules.

Every flight kernel orders one step the same way: the push, then metal
(with its backtrack), then the planes (stations and bounds, the earliest
crossing in the step wins), then the grid box; the hard-sphere collision
runs only on a step that continues, and the periodic record comes last,
on an integer step counter. A terminated step is interpolated to its
crossing in every coordinate and velocity component the kernel
integrates, bounds included.

Toy models only: hand-built zero-field grids of 21 x 21 nodes at 1 mm,
flown straight through _fly_planar and fly_tw2d. No deck, no solve. Each
test failed before the change it names:
  * M6 planar: a metal hit at mid-step carried the step's collision (n_col
    1, a scattered impact velocity) and kept the full step's z; under SDS
    it kept the full step's z and vz.
  * M6 tw2d: the same collision on the metal step, and vz not restored.
  * M8: the first station in list order won, not the earliest crossing,
    and a station beat an earlier bound.
  * M9: the grid box was tested before the planes, so a detector or a
    bound at the grid edge reported a box exit.
  * M11: rows were recorded at int(t / dt) % rec_every, which drifts.
  * Bounds: the end state was the end of the step, up to a step past;
    an ion born beyond a bound ended at the end of its first step.
"""
import numpy as np

from ion_gym.io.sim_spec import CollisionSpec
from ion_gym.physics import sds as sds_mod
from ion_gym.physics.build_planar import _fly_planar
from ion_gym.physics.ccs import ion_sigma_m2
from ion_gym.physics.collision3d import gas_kernel_scalars, resolve_collisions
from ion_gym.physics.tracer_tw2d import fly_tw2d

N = 21                 # nodes per axis
H = 1.0                # mm per grid unit: the box is [0, 20] mm
MZ = 100.0
ACC = 1.0e7            # inert: the field is zero everywhere
FAR = 1.0e9
# station windows over the two transverse axes: a full-plane detector
# patch, and an impact plate with no aperture (a wall)
FULL_PATCH = (-FAR, FAR, -FAR, FAR)
WALL = (FAR, -FAR, FAR, -FAR)


def _metal_from(i0):
    """Metal nodes at x index >= i0."""
    ele = np.zeros((N, N))
    ele[i0:, :] = 1.0
    return ele


def _gas(model="hs", P_torr=1000.0):
    return CollisionSpec(enabled=True, gas="N2", T_k=300.0, P_torr=P_torr,
                         model=model, sigma_model="fixed")


def _fly(x, y, vx, vy, *, vz=0.0, z0=0.0, ele=None, dt=0.1, t_max=5.0,
         rec_every=1, gas=None, bounds=(), stations=(), seed=7):
    """One ion through _fly_planar on a zero field. bounds: (face, value)
    pairs, face 0..5 = x_min, x_max, y_min, y_max, z_min, z_max.
    stations: (axis, value, window4, fate) tuples."""
    zeros = np.zeros((N, N))
    if ele is None:
        ele = zeros.copy()
    g = gas_kernel_scalars(gas)
    sds_on = sds_mod.sds_active(gas)
    if sds_on:
        p = sds_mod.sds_ion_params(gas, MZ, 1)
        sds_args = (p["damping"], p["mfp_mm"], p["V_mm_us"],
                    p["log_mr_ratio"], sds_mod.jump_statistics())
    else:
        sds_args = (0.0, 0.0, 0.0, 0.0, np.zeros((5, 1002)))
    sigma = (ion_sigma_m2(resolve_collisions(gas), MZ, 1)
             if gas is not None else 1.0e-18)
    bnd_on = np.zeros(6, np.bool_)
    bnd_val = np.zeros(6)
    for face, val in bounds:
        bnd_on[face] = True
        bnd_val[face] = val
    pl_col = np.array([s[0] for s in stations], np.int64)
    pl_val = np.array([s[1] for s in stations], np.float64)
    pl_sgn = np.zeros(len(stations))
    pl_w = (np.array([s[2] for s in stations], np.float64)
            if stations else np.empty((0, 4)))
    pl_kind = np.array([s[3] for s in stations], np.int64)
    n_steps = int(t_max / dt) + 2
    rec = np.empty((n_steps // rec_every + 8, 7))
    nch = (False,) * 13
    n, kind, ncol, face = _fly_planar(
        x, y, vx, vy, 0.0, MZ, zeros, zeros, np.zeros((0, N, N)),
        np.zeros((0, N, N)), np.zeros(0, np.int64), np.zeros(0),
        np.zeros(0), np.zeros(0), np.zeros(1), np.zeros(1),
        np.zeros(1, np.int64), ele, H, ACC, dt, t_max, g["enabled"],
        g["T_k"], g["P_pa"], sigma, g["c_star"], g["c_bar"], g["sig1d"],
        g["m_gas"], rec, rec_every, nch, bnd_on, bnd_val, seed, z0, vz,
        sds_on, *sds_args, pl_col, pl_val, pl_sgn, pl_w, pl_kind,
        0.0, 0.0, 0.0)
    return rec[:n].copy(), int(kind), int(ncol), int(face)


# columns of a planar record row
T, X, Y, Z, VX, VY, VZ = range(7)


def test_m6_planar_metal_step_carries_no_collision_and_restores_z():
    # metal nodes from x = 15 (impact shell at x = 14.5); one 1 mm step
    # from x = 14 hits it at mid-step, in a gas dense enough that a step
    # that continued would certainly collide
    rec, kind, ncol, _ = _fly(14.0, 10.0, 10.0, 0.0, vz=5.0,
                              ele=_metal_from(15), gas=_gas())
    end = rec[-1]
    assert kind == 0
    assert ncol == 0
    assert (end[VX], end[VY], end[VZ]) == (10.0, 0.0, 5.0)
    assert abs(end[X] - 14.5) < 1e-9
    # z is backtracked with the step: z0 + vz * t at the impact time
    assert abs(end[Z] - 5.0 * end[T]) < 1e-12


def test_m6_planar_sds_metal_backtrack_restores_z_and_vz():
    # under SDS the gas moves z and relaxes vz in the step. Reference: the
    # same seeded step flown to the end without metal. The metal flight
    # ends on that step at chord fraction f; z and vz are interpolated with
    # x by the same f.
    gas = _gas("sds", P_torr=0.05)
    ref, _, _, _ = _fly(14.0, 10.0, 10.0, 0.0, vz=5.0, gas=gas, dt=0.1,
                        t_max=0.1)
    hit, kind, _, _ = _fly(14.0, 10.0, 10.0, 0.0, vz=5.0, gas=gas, dt=0.1,
                           t_max=0.1, ele=_metal_from(15))
    full, end = ref[-1], hit[-1]
    assert kind == 0 and full[X] > 14.5   # the step does reach the metal
    f = (end[X] - 14.0) / (full[X] - 14.0)
    assert 0.0 < f < 1.0
    assert abs(end[Z] - f * full[Z]) < 1e-9
    assert abs(end[VZ] - (5.0 + f * (full[VZ] - 5.0))) < 1e-9


def test_m6_tw2d_metal_step_carries_no_collision_and_restores_vz():
    # all-four-corners metal from x = 15; one 1 mm step from x = 14.6
    zeros = np.zeros((N, N))
    fields = dict(EAx=zeros, EAy=zeros, ExK=np.zeros((0, N, N)),
                  EyK=np.zeros((0, N, N)), ch_kind=np.zeros(0, np.int64),
                  ch_om=np.zeros(0), ch_ph=np.zeros(0), ch_amp=np.zeros(0),
                  ch_off=np.zeros(0), ch_duty=np.zeros(0),
                  tab_t=np.zeros(1), tab_v=np.zeros(1),
                  tab_off=np.zeros(1, np.int64),
                  ele=np.ascontiguousarray(_metal_from(15).astype(bool)),
                  h_mm=H)
    o = fly_tw2d(fields, MZ, (14.6, 10.0, 0.0), (10.0, 0.0, 5.0),
                 dt_ns=100.0, t_max_us=5.0, record_every=1,
                 collisions=_gas(), seed=7)
    assert o["kind"] == 0
    assert o["n_col"] == 0
    assert abs(o["x"][-1] - 15.0) < 1e-9
    assert abs(o["vx"][-1] - 10.0) < 1e-12
    assert abs(o["vy"][-1]) < 1e-12
    assert abs(o["vz"][-1] - 5.0) < 1e-12


def test_m8_earliest_plane_crossing_wins():
    # one step from x = 7.0 to 8.5 crosses a detector at x = 8.0 (listed
    # first) and a wall at x = 7.5 (listed second): the wall is hit first
    rec, kind, _, _ = _fly(7.0, 10.0, 15.0, 0.0,
                           stations=[(0, 8.0, FULL_PATCH, 6),
                                     (0, 7.5, WALL, 5)])
    assert kind == 5
    assert abs(rec[-1][X] - 7.5) < 1e-12
    # a bound crossed before a station terminates there, not at the station
    rec, kind, _, face = _fly(7.0, 10.0, 15.0, 0.0, bounds=[(1, 7.6)],
                              stations=[(0, 8.0, FULL_PATCH, 6)])
    assert (kind, face) == (3, 1)
    assert abs(rec[-1][X] - 7.6) < 1e-12


def test_m9_station_and_bound_at_the_grid_edge_win_over_the_box():
    # the high-x grid edge is x = 20; the last step runs 19.5 -> 20.5
    rec, kind, _, _ = _fly(19.5, 10.0, 10.0, 0.0,
                           stations=[(0, 20.0, FULL_PATCH, 6)])
    assert kind == 6
    assert abs(rec[-1][X] - 20.0) < 1e-12
    rec, kind, _, face = _fly(19.5, 10.0, 10.0, 0.0, bounds=[(1, 20.0)])
    assert (kind, face) == (3, 1)
    assert abs(rec[-1][X] - 20.0) < 1e-12


def test_m11_records_on_an_integer_step_cadence():
    # dt = 5 ns, rec_every = 10, 5000 steps: int(t / dt) drifts below the
    # step number, which dropped or shifted recorded steps
    dt, every = 0.005, 10
    rec, kind, _, _ = _fly(5.0, 10.0, 0.1, 0.0, dt=dt, t_max=25.0,
                           rec_every=every)
    assert kind == 2
    steps = rec[:, T] / dt
    assert np.all(np.abs(steps - np.round(steps)) < 1e-6)
    s = np.round(steps).astype(np.int64)
    periodic = s[1:] if s[-1] % every == 0 else s[1:-1]
    assert len(periodic) >= 5000 // every
    assert np.array_equal(periodic,
                          every * np.arange(1, len(periodic) + 1))


def test_bounds_end_state_is_interpolated_to_the_plane():
    # one step from x = 10.0 to 11.0 crosses x_max = 10.25 at f = 0.25
    rec, kind, _, face = _fly(10.0, 10.0, 10.0, 0.0, vz=4.0,
                              bounds=[(1, 10.25)])
    end = rec[-1]
    assert (kind, face) == (3, 1)
    assert abs(end[X] - 10.25) < 1e-12
    assert abs(end[T] - 0.025) < 1e-12
    assert abs(end[Z] - 0.1) < 1e-12
    # an ion born beyond the bound ends where its first step began (the
    # birth state, f = 0), as on the r-z route: not a step further on
    rec, kind, _, face = _fly(10.5, 10.0, 10.0, 0.0, vz=4.0,
                              bounds=[(1, 10.25)])
    end = rec[-1]
    assert (kind, face) == (3, 1)
    assert (end[T], end[X], end[Z], end[VX]) == (0.0, 10.5, 0.0, 10.0)
