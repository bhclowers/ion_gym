"""Every drive waveform (sin, square, hold table, linear table, and 0 Hz)
means the same on every route, through ONE evaluator.

  * the planar, r-z and 3-D kernels, the PE surfaces, drive_voltage and
    the field export all evaluate physics.waveform.wave_unit: the planar
    and r-z kernels call it directly, the 3-D kernel's affine form is
    amp * wave_unit + offset (checked over every kind, before, inside and
    after a table, at 0 Hz and at a non-half duty);
  * on an RF planar, an RF r-z and an RF 3-D toy deck, a constant table drive
    (three breakpoints, hold and linear) of amplitude A on an electrode is
    exactly that electrode's DC raised by A: in the static surface and in
    flight. Before the shared evaluator the r-z route flew only a 2-point
    hold table, as a separate gate channel, and refused every other table.
"""
import json
import math

import numpy as np
import pytest

from ion_gym.io.sim_spec import RFGroupSpec, SimSpec
from ion_gym.physics import waveform as W
from ion_gym.physics.sim_build import build_run
from tests.support import toy_decks

RF_DECKS = ["planar_rf", "rz_rf", "xyz_stl_rf"]
A_V = 10.0


def test_every_kernel_evaluates_through_the_one_function():
    from ion_gym.physics import build_planar, tracer3d, tracer_rz
    assert build_planar._wave_eval is W.wave_unit
    assert tracer_rz.wave_unit is W.wave_unit
    assert tracer3d.wave_unit is W.wave_unit
    tt = np.array([0.0, 1.0, 2.5])
    tv = np.array([0.2, -1.5, 3.0])
    cases = [(W.K_SIN, 0.7, 0.3, 0.5), (W.K_COS, 0.7, 0.3, 0.5),
             (W.K_SQUARE, 0.7, 0.3, 0.5), (W.K_SQUARE, 0.7, 0.3, 0.25),
             (W.K_SIN, 0.0, 1.1, 0.5), (W.K_SQUARE, 0.0, -1.0, 0.5),
             (W.K_TAB_HOLD, 0.0, 0.0, 0.5), (W.K_TAB_LIN, 0.0, 0.0, 0.5)]
    for kind, om, ph, duty in cases:
        for t in (-1.0, 0.0, 0.4, 1.0, 1.7, 2.5, 9.0):
            u = W.wave_unit(kind, om, ph, duty, tt, tv, 0, 3, t)
            a = tracer3d._wave_eval(kind, om, ph, 3.5, -0.25, duty, tt, tv,
                                    0, 3, t)
            assert a == 3.5 * u - 0.25, (kind, om, ph, duty, t)


def test_unit_waveform_values():
    tt, tv = np.array([1.0, 2.0, 4.0]), np.array([0.0, 2.0, -2.0])
    assert W.wave_unit(W.K_SIN, 0.0, math.pi / 2, 0.5, tt, tv, 0, 0, 7.0) \
        == 1.0                                         # 0 Hz: the constant
    assert W.wave_unit(W.K_SQUARE, 0.0, -0.1, 0.5, tt, tv, 0, 0, 7.0) == -1.0
    hold = [W.wave_unit(W.K_TAB_HOLD, 0, 0, 0.5, tt, tv, 0, 3, t)
            for t in (0.0, 1.5, 3.0, 5.0)]
    lin = [W.wave_unit(W.K_TAB_LIN, 0, 0, 0.5, tt, tv, 0, 3, t)
           for t in (0.0, 1.5, 3.0, 5.0)]
    assert hold == [0.0, 0.0, 2.0, -2.0]               # clamps at both ends
    assert lin == [0.0, 1.0, 0.0, -2.0]


def test_group_wave_and_drive_voltage_are_the_evaluator():
    from ion_gym.physics.build_planar import drive_voltage
    g = RFGroupSpec(name="g", waveform="table", amplitude_v=4.0,
                    offset_v=1.0, table_t_us=[0.0, 1.0], table_v=[0.0, 2.0],
                    interp="linear")
    assert W.group_wave(g, 0.5) == 1.0
    np.testing.assert_array_equal(drive_voltage(g, np.array([0.5, 3.0])),
                                  [5.0, 9.0])


def _spec(folder, deck, *, table=None):
    path = toy_decks.write(deck, folder)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["source"].update(n_ions=2, seed=5)
    free = [e for e in d["geometry"]["electrodes"] if not e.get("dc_group")]
    assert free, f"{deck}: every electrode is on a DC ladder"
    el = free[0]
    if table is None:                          # the reference: plain DC
        el["dc"] = float(el.get("dc", 0.0)) + A_V
    else:
        d["geometry"]["rf_groups"].append(dict(
            name="TABLE", waveform="table", amplitude_v=A_V,
            table_t_us=[0.0, 1.0, 2.0], table_v=[1.0, 1.0, 1.0],
            interp=table))
        el["rf_groups"] = list(el.get("rf_groups") or []) + ["TABLE"]
    spec = SimSpec.from_json(json.dumps(d))
    spec._loaded_from = str(path)
    return spec


@pytest.mark.parametrize("interp", ["hold", "linear"])
@pytest.mark.parametrize("deck", RF_DECKS)
def test_a_table_drive_is_the_dc_it_states_on_every_route(deck, interp,
                                                          tmp_path):
    m_ref, fly_ref, _c, _b = build_run(_spec(tmp_path, deck))
    m_tab, fly_tab, _c2, _b2 = build_run(_spec(tmp_path, deck, table=interp))
    a, b = m_ref.dc_surface()[2], m_tab.dc_surface()[2]
    fin = np.isfinite(a) & np.isfinite(b)
    np.testing.assert_allclose(b[fin], a[fin], rtol=0,
                               atol=1e-9 * max(float(np.abs(a[fin]).max()),
                                               1.0))
    for i in range(2):
        s1, s2 = fly_ref(i)[1], fly_tab(i)[1]
        assert s1["kind"] == s2["kind"], f"{deck} {interp} ion {i}: fate"
        for k in ("tof", "x_end", "y_end", "z_end"):
            if s1.get(k) is not None:
                assert s2[k] == pytest.approx(s1[k], rel=1e-6, abs=1e-9), \
                    f"{deck} {interp} ion {i}: {k}"
