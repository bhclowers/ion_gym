"""
The 3-D flight kernels' termination rules (tracer3d._fly3d, _fly3d_sds)
and the 3-D builder's flight side (build_stl3d.build_stl3d_run).

One regression test per defect, on toy models only: hand-built 11-node
cubes at 1 mm pitch for the kernels, and the toy quadrupole in its signed
frame (tests/support/toy_decks.quad_on_axis, every voltage at zero) for
the builder.

  * a step cut short by a plane carries no hard-sphere collision
  * the transporter's pass count is recorded on a plane hit
  * the earliest plane crossed in a step wins, not the first listed
  * under SDS a bound at the grid edge wins over the box exit
  * under SDS a metal hit is bisected back to the surface
  * an ion born on or beyond a bound ends at its birth state (both
    kernels)
  * a station and a bound at the same value: the kernel's fate stands
  * SDS with a transporter is refused by name
  * the transporter's planes are converted to the kernel frame
"""
import copy

import numpy as np
import pytest

from ion_gym.io.sim_spec import CollisionSpec, SimSpec
from ion_gym.physics.tracer3d import fly3d, fly3d_sds
from tests.support import toy_decks

N_NODES = 11               # kernel cube: 0 .. 10 mm on every axis
H_MM = 1.0
MASS = 100.0
_INF = float("inf")
WALL = (_INF, -_INF, _INF, -_INF)        # empty window: nothing inside
WHOLE = (0.0, 10.0, 0.0, 10.0)           # the whole face is inside


def _fields(ex_v_per_mm=0.0, metal_from_x=None):
    """A static field pack: uniform E along x, optional metal on every
    node with x index >= metal_from_x (its surface is the plane x =
    metal_from_x * H_MM under the all-eight-corners rule)."""
    shape = (N_NODES, N_NODES, N_NODES)
    ele = np.zeros(shape, bool)
    if metal_from_x is not None:
        ele[metal_from_x:, :, :] = True
    return dict(EAx=np.full(shape, float(ex_v_per_mm)),
                EAy=np.zeros(shape), EAz=np.zeros(shape),
                ele=ele, h_mm=H_MM)


def _gas(model, p_torr):
    col = CollisionSpec(enabled=True, gas="N2", T_k=300.0, model=model)
    col.set_pressure_torr(p_torr)
    return col


# ---------------------------------------------------------------- fly3d
def test_no_collision_on_a_step_cut_short_by_a_plane():
    """Field-free, gas dense enough that every step collides: the ion
    crosses a bound a quarter of the way through its first step. The
    terminal state is the free flight to the plane, with no collision."""
    out = fly3d(_fields(), MASS, (5.0, 5.0, 5.0), (20.0, 0.0, 0.0), 0.0,
                dt_ns=1.0, t_max_us=1.0, record_every=1,
                collisions=_gas("hs", 760.0), seed=3,
                planes=[("x", 5.005, +1.0)])
    assert out["kind"] == 3
    assert out["final_xyz_mm"][0] == pytest.approx(5.005, abs=1e-12)
    assert out["ncol"] == 0
    np.testing.assert_allclose(out["v_mm_us"], [20.0, 0.0, 0.0],
                               rtol=0, atol=1e-12)


def test_wrap_pass_is_recorded_on_a_plane_hit():
    """A transporter (x: 8 -> 2) wraps the ion several times before it
    crosses a y bound; the terminating record carries the pass count."""
    tp = dict(axis="x", accept_mm=8.0, emit_mm=2.0, direction=1)
    out = fly3d(_fields(), MASS, (1.0, 5.0, 5.0), (20.0, 1.0, 0.0), 0.0,
                dt_ns=1.0, t_max_us=10.0, record_every=10,
                planes=[("y", 7.5, +1.0)], transporter=tp)
    assert out["kind"] == 3
    w = out["wrap_passes"]
    assert w[-1] > 0
    assert w[-1] == w.max()
    assert 2.0 <= out["final_xyz_mm"][0] <= 8.0


def test_earliest_plane_in_a_step_wins():
    """One 1.5 mm step from x = 7.0 crosses an impact plate at 7.5
    (listed second) and a detector at 8.0 (listed first): the plate,
    crossed first, stops the ion."""
    planes = [("x", 8.0, 0.0, WHOLE, 6), ("x", 7.5, 0.0, WALL, 5)]
    out = fly3d(_fields(), MASS, (7.0, 5.0, 5.0), (1.5, 0.0, 0.0), 0.0,
                dt_ns=1000.0, t_max_us=5.0, record_every=1, planes=planes)
    assert out["kind"] == 5
    assert out["plane_hit"] == 1
    assert out["final_xyz_mm"][0] == pytest.approx(7.5, abs=1e-12)


# ------------------------------------------------------------ fly3d_sds
def test_sds_bound_at_the_grid_edge_wins_over_the_box_exit():
    """SDS drift along +x into a bound at the grid's high-x face: the step
    that crosses it also leaves the box, and the bound is the fate."""
    out = fly3d_sds(_fields(ex_v_per_mm=10.0), MASS, 1, (9.0, 5.0, 5.0),
                    (0.0, 0.0, 0.0), 0.0, _gas("sds", 1.0), dt_ns=5.0,
                    t_max_us=50.0, record_every=10, seed=3, diffusion=False,
                    planes=[("x", 10.0, +1.0)])
    assert out["kind"] == 3
    assert out["final_xyz_mm"][0] == pytest.approx(10.0, abs=1e-9)


def test_sds_metal_hit_is_bisected_to_the_surface():
    """SDS drift along +x into metal whose surface is x = 6 mm: the impact
    point is on the surface (not up to a step inside), and the impact time
    is the time at that fraction of the step."""
    out = fly3d_sds(_fields(ex_v_per_mm=10.0, metal_from_x=6), MASS, 1,
                    (4.0, 5.0, 5.0), (0.0, 0.0, 0.0), 0.0, _gas("sds", 1.0),
                    dt_ns=5.0, t_max_us=50.0, record_every=10, seed=3,
                    diffusion=False)
    assert out["kind"] == 0
    x_end = out["final_xyz_mm"][0]
    assert 6.0 <= x_end < 6.0 + 1e-9
    assert out["x"][-1] == x_end
    assert out["t_us"][-1] == out["tof_us"]
    # the impact time is taken at the same fraction of the step, so it
    # falls between two whole steps, not on the step grid
    n_steps = out["tof_us"] / 0.005
    assert abs(n_steps - round(n_steps)) > 1e-6


# --------------------------------------------- birth on or past a bound
@pytest.mark.parametrize("kernel", ["fly3d", "fly3d_sds"])
@pytest.mark.parametrize("x0, sense, stops", [
    (7.0, +1.0, True),       # born beyond x_max = 6, moving out
    (6.0, +1.0, True),       # born on it, moving out
    (6.0, -1.0, False),      # born on it, moving in: flies on
])
def test_birth_on_or_beyond_a_bound_ends_at_the_birth_state(kernel, x0,
                                                            sense, stops):
    """An ion born on or beyond an enabled bound (x_max = 6 mm), moving
    out, ends at once at its birth state with fate 3 and the bound as its
    face; one born on it moving inward flies on (here to the time limit)."""
    birth = (x0, 5.0, 5.0)
    planes = [("x", 6.0, +1.0)]
    if kernel == "fly3d":
        v0 = (sense * 1.0, 0.0, 0.0)
        out = fly3d(_fields(), MASS, birth, v0, 0.0, dt_ns=1.0,
                    t_max_us=0.5, record_every=10, planes=planes)
    else:
        v0 = (0.0, 0.0, 0.0)
        out = fly3d_sds(_fields(ex_v_per_mm=sense * 10.0), MASS, 1, birth,
                        v0, 0.0, _gas("sds", 1.0), dt_ns=5.0, t_max_us=0.5,
                        record_every=10, seed=3, diffusion=False,
                        planes=planes)
    if not stops:
        assert out["kind"] == 2
        return
    assert out["kind"] == 3
    assert out["plane_hit"] == 0
    assert out["final_xyz_mm"] == birth
    assert out["tof_us"] == 0.0
    np.testing.assert_allclose(out["v_mm_us"], v0, rtol=0, atol=1e-12)


# ------------------------------------------------------- the 3-D builder
@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))


def _quiet_quad(direction=(0.0, 0.0, 1.0)):
    """The toy quadrupole in its signed frame (deck x = y = 0 on the axis,
    world offset (-5, -5, 0) mm), every voltage zero, one ion born on the
    axis at z = 0.5 mm."""
    d = copy.deepcopy(toy_decks.quad_on_axis())
    g = d["geometry"]
    g["rf_groups"] = []
    for el in g["electrodes"]:
        el["rf_groups"] = []
    s = d["source"]
    s.update(distribution="point", x0_mm=0.0, y0_mm=0.0, z0_mm=0.5,
             n_ions=1, direction=list(direction), box_mm=[0.0, 0.0, 0.0],
             seed=1)
    return d


def _build(d):
    from ion_gym.physics.build_shapes3d import build_shapes3d_run
    return build_shapes3d_run(SimSpec.from_dict(d))


def test_station_on_a_bound_keeps_the_station_fate():
    """A full-plane detect+splat station at z = 5 and the bound z_max = 5:
    the kernel ends the flight on the station (fate 6, listed first at the
    same crossing), and nothing afterwards rewrites it as a bound."""
    d = _quiet_quad()
    d["bounds"]["z_max"] = 5.0
    d["stations"] = [dict(name="DETECTOR", kind="detect", on_hit="splat",
                          axis="z", pos_mm=5.0, window={})]
    _m, fly, cols, _b = _build(d)
    tr, summ = fly(0)
    assert int(summ["kind"]) == 6
    assert tr[-1, cols.index("z")] == pytest.approx(5.0, abs=1e-12)


def test_sds_with_a_transporter_is_refused():
    d = _quiet_quad()
    d["collisions"].update(enabled=True, model="sds", P_torr=1.0)
    d["transporter"] = dict(axis="x", accept_mm=1.0, emit_mm=-1.0,
                            direction=1)
    with pytest.raises(ValueError, match="transporter.*sds"):
        _build(d)


def test_transporter_planes_are_in_the_deck_frame():
    """A transporter x: 1 -> -1 in the deck frame, in a deck whose kernel
    frame is shifted by 5 mm in x: the ion, moving at 45 degrees in x-z,
    wraps between x = -1 and 1 and leaves through the z bound, never
    reaching the rod at x = 1.75 mm."""
    d = _quiet_quad(direction=(1.0, 0.0, 1.0))
    d["transporter"] = dict(axis="x", accept_mm=1.0, emit_mm=-1.0,
                            direction=1)
    d["integration"]["record_channels"] = (
        list(d["integration"]["record_channels"]) + ["wrap_passes"])
    _m, fly, cols, _b = _build(d)
    tr, summ = fly(0)
    assert int(summ["kind"]) == 3
    assert tr[-1, cols.index("wrap_passes")] >= 2
    x = tr[:, cols.index("x")]
    assert x.min() >= -1.0 - 0.01 and x.max() <= 1.0 + 0.01
