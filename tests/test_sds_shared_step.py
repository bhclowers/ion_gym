"""
One SDS step on every route, against the exact answer.

The planar, r-z and 3-D kernels fly SDS through one shared step
(physics.sds.sds_step): the velocity relaxes exactly toward the drift
velocity for the acceleration read at the step's midpoint, then the ion
jumps. In a uniform field E(t) = E_dc + E0 sin(wt) the velocity along the
field carries no diffusion noise, so on each route it must
  * follow the shared step's own map from the ion's recorded birth velocity,
        v_(n+1) = e^(-g) v_n + (1 - e^(-g)) K E(t_n + dt/2),   g = gamma dt,
    to round-off (the routes agree with each other through it), and
  * stay within the step's second-order error of the exact solution of
    dv/dt = gamma (K E(t) - v): amplitude (w dt)^2 / 24, phase gamma dt
    w dt / 12 rad (with margin).
Toy cells only: two plates across a 7 mm gap at 0.5 mm pitch (the planar
cross-section, r-z discs with the field along the axis, a 3-D box).
"""
import math

import numpy as np
import pytest

from ion_gym.io.sim_spec import (BoundsSpec, CollisionSpec, ElectrodeSpec,
                                 GeometrySpec, IntegrationSpec, RFGroupSpec,
                                 ShapeSpec, SimSpec, SourceSpec, SymmetrySpec)
from ion_gym.physics import sds

W_MM, H_MM, D_MM, PLATE_MM, PITCH_MM = 10.0, 8.0, 6.0, 0.5, 0.5
GAP_MM = H_MM - 2 * PLATE_MM
MASS, P_TORR, T_K = 100.0, 60.0, 300.0
G_DT = 0.5                 # gamma dt
W_DT = 0.1                 # omega dt: 63 steps per drive period
N_STEPS, N_IONS = 200, 4
E_DC, E_AC = 10.0, 20.0    # V/mm along the gap
ROUTES = ("planar", "rz", "3d")
MAP_TOL = 1e-5             # of K E0: the step's own map (field uniform to
                           # about 3e-7 over the ions' region)
EXACT_MARGIN = 1.25        # on the second-order error bound


def _collisions():
    col = CollisionSpec(enabled=True, gas="N2", T_k=T_K, model="sds")
    col.set_pressure_torr(P_TORR)
    return col


def _params():
    return sds.sds_ion_params(_collisions(), MASS, 1)


def _cell(route, dt_ns, omega_rad_us):
    """The plate cell on one route, the top plate at -E_DC * gap volts plus
    a sine drive of amplitude -E_AC * gap (so E points from the bottom
    plate to the top one); ions born at rest-frame thermal velocities at
    t = 0, 2 mm from the grounded plate's outer face."""
    if route == "rz":
        def plate(name, x0, v):
            return ElectrodeSpec(name=name, dc=v, shapes=[ShapeSpec(
                "rect", {"x_mm": x0, "y_mm": 0.0, "width_mm": PLATE_MM,
                         "height_mm": W_MM / 2})])
        geo = GeometrySpec(width_mm=H_MM, height_mm=W_MM / 2, depth_mm=0.0,
                           mm_per_gu=PITCH_MM,
                           symmetry=SymmetrySpec(coords="rz"),
                           electrodes=[plate("bottom", 0.0, 0.0),
                                       plate("top", H_MM - PLATE_MM,
                                             -E_DC * GAP_MM)])
        birth = (2.0, 0.0, 0.0)
    else:
        depth = D_MM if route == "3d" else 0.0

        def plate(name, y0, v):
            p = {"x_mm": 0.0, "y_mm": y0, "width_mm": W_MM,
                 "height_mm": PLATE_MM}
            if depth:
                p["extrude"] = {"axis": "z", "lo_mm": 0.0, "hi_mm": depth}
            return ElectrodeSpec(name=name, dc=v,
                                 shapes=[ShapeSpec("rect", p)])
        geo = GeometrySpec(width_mm=W_MM, height_mm=H_MM, depth_mm=depth,
                           mm_per_gu=PITCH_MM,
                           symmetry=SymmetrySpec(coords="xyz"),
                           electrodes=[plate("bottom", 0.0, 0.0),
                                       plate("top", H_MM - PLATE_MM,
                                             -E_DC * GAP_MM)])
        birth = (W_MM / 2, 2.0, depth / 2)
    geo.rf_groups = [RFGroupSpec(name="drive",
                                 frequency_hz=omega_rad_us / (2 * math.pi)
                                 * 1e6, amplitude_v=-E_AC * GAP_MM,
                                 phase_deg=0.0, waveform="sin")]
    [e for e in geo.electrodes if e.name == "top"][0].rf_groups = ["drive"]
    src = SourceSpec(n_ions=N_IONS, distribution="point", x0_mm=birth[0],
                     y0_mm=birth[1], z0_mm=birth[2], mz_list=[MASS],
                     charge=1, seed=3, temperature_k=T_K, ke_lo=0.0,
                     ke_hi=0.0)
    src.tob_span_us = 0.0
    return SimSpec(name=f"sds step {route}", geometry=geo, source=src,
                   integration=IntegrationSpec(
                       t_max_us=N_STEPS * dt_ns * 1e-3, dt_ns=dt_ns,
                       rec_every=1, record_channels=["speed"]),
                   bounds=BoundsSpec(), collisions=_collisions())


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))


def _fly(route):
    """(t, v along the field) per ion, and the per-ion parameters."""
    from ion_gym.physics.sim_build import build_run
    p = _params()
    gamma = p["damping"]
    dt_us = G_DT / gamma
    omega = W_DT / dt_us
    _m, fly, cols, births = build_run(_cell(route, dt_us * 1e3, omega))
    ch = "vx" if route == "rz" else "vy"
    out = []
    for i in range(len(births)):
        tr, summ = fly(i)
        tr = np.asarray(tr)
        assert summ["kind"] == 2, (route, i, summ["kind"])
        out.append((tr[:, cols.index("t")], tr[:, cols.index(ch)]))
    return out, p, omega


def _map(t, v0, K, gamma, omega, dt):
    """The shared step's map from v0 at the recorded times t."""
    e = math.exp(-gamma * dt)
    v = np.empty(len(t))
    v[0] = v0
    for n in range(len(t) - 1):
        field = E_DC + E_AC * math.sin(omega * (t[n] + 0.5 * dt))
        v[n + 1] = e * v[n] + (1.0 - e) * K * field
    return v


def _exact(t, v0, K, gamma, omega):
    """dv/dt = gamma (K (E_DC + E_AC sin wt) - v), v(0) = v0."""
    r = omega / gamma
    a = K * E_AC / (1.0 + r * r)
    steady = K * E_DC + a * (np.sin(omega * t) - r * np.cos(omega * t))
    return steady + (v0 - (K * E_DC - a * r)) * np.exp(-gamma * t)


def _exact_step(x0, v0, a, vg, g, dt):
    """(x, v) after dt for a constant acceleration, in 40-digit decimal
    arithmetic (the closed form cancels badly in floats at small g dt)."""
    from decimal import Decimal, localcontext
    with localcontext() as ctx:
        ctx.prec = 40
        G, T = Decimal(g), Decimal(dt)
        E = (-G * T).exp()
        vd = Decimal(vg) + Decimal(a) / G
        v1 = vd + (Decimal(v0) - vd) * E
        x1 = Decimal(x0) + vd * T + (Decimal(v0) - vd) * (1 - E) / G
        return float(x1), float(v1)


def _check_coefficients_and_guards():
    """Exact relaxation for a constant acceleration, the free-flight limit
    at damping 0, the series branch continuous with the closed form, no
    jump (and no draw) at mfp 0, and the refusals."""
    dt, a, vg, v0, x0 = 0.004, 3.0, 0.2, -1.0, 0.5
    st = sds.jump_statistics()
    for g in (0.0, 1e-3, 0.2, 250.0, 2e4):
        E, w, s = sds.sds_coefficients(g, dt)
        x1, _y, _z, v1, _vy, _vz = sds.sds_step(
            x0, 0.0, 0.0, v0, 0.0, 0.0, a, 0.0, 0.0, vg, 0.0, 0.0, g,
            E, w, s, False, st, 0.0, 0.0, 0.0, dt)
        if g == 0.0:
            assert (v1, x1) == pytest.approx((v0 + a * dt,
                                              x0 + v0 * dt + a * dt * dt / 2))
            continue
        assert (x1, v1) == pytest.approx(_exact_step(x0, v0, a, vg, g, dt),
                                         rel=1e-12)
    # either side of the series switch (h = 1e-3)
    lo = sds.sds_coefficients(0.999e-3 / dt, dt)
    hi = sds.sds_coefficients(1.001e-3 / dt, dt)
    assert lo == pytest.approx(hi, rel=1e-5)
    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="damping"):
            sds.sds_coefficients(bad, dt)
    E, w, s = sds.sds_coefficients(10.0, dt)
    still = sds.sds_step(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                         0.0, 0.0, 10.0, E, w, s, True, st, 0.5, 1.0, 0.0, dt)
    assert still == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="mfp"):
        sds.sds_step(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                     0.0, 10.0, E, w, s, True, st, 0.5, 1.0, float("nan"), dt)


def test_one_sds_step_on_every_route_against_the_exact_answer():
    _check_coefficients_and_guards()
    flown = {route: _fly(route) for route in ROUTES}
    p = _params()
    K, gamma = p["K_mm2_per_V_us"], p["damping"]
    dt = G_DT / gamma
    scale = K * E_AC
    amp = 1.0 / math.sqrt(1.0 + (W_DT / G_DT) ** 2)
    bound = EXACT_MARGIN * amp * (W_DT ** 2 / 24.0 + G_DT * W_DT / 12.0)
    for route, (ions, _p, omega) in flown.items():
        for t, v in ions:
            # one row a step: no state recorded twice (the final sample)
            assert len(t) >= N_STEPS + 1 and np.all(np.diff(t) > 0), route
            want = _map(t, v[0], K, gamma, omega, dt)
            err_map = np.max(np.abs(v - want)) / scale
            assert err_map < MAP_TOL, (route, "step map", err_map)
            err_x = np.max(np.abs(v - _exact(t, v[0], K, gamma, omega))) / scale
            assert err_x < bound, (route, "exact", err_x, bound)
    # the routes agree with each other once the birth transient is gone
    late = slice(N_STEPS // 2, None)
    ref = np.mean([v for _t, v in flown["planar"][0]], axis=0)[late]
    for route in ("rz", "3d"):
        got = np.mean([v for _t, v in flown[route][0]], axis=0)[late]
        assert np.max(np.abs(got - ref)) / scale < MAP_TOL, route
