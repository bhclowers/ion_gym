"""A 0 Hz drive is the constant it states, on every route.

A sin drive of amplitude A at 0 Hz and phase 90 degrees applies
A * sin(90) = A for all time; a square one applies A * sign(sin(90)) = A.
Either must be exactly an electrode DC raised by A: the same PE surfaces
(dc and effective; a constant has no pseudopotential, so it is drawn as
its static potential whatever pe_mode says) and the same flight. Pinned
on an RF planar, an RF r-z and an RF 3-D (STL) toy deck.
"""
import json

import numpy as np
import pytest

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.sim_build import build_run
from tests.support import toy_decks

RF_DECKS = ["planar_rf", "rz_rf", "xyz_stl_rf"]
A_V = 10.0


def _spec(folder, deck, *, waveform=None):
    path = toy_decks.write(deck, folder)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["source"].update(n_ions=2, seed=5)
    # an electrode whose dc is an input: a DC-ladder member's dc is
    # derived by the build, so raising it would change nothing
    free = [e for e in d["geometry"]["electrodes"] if not e.get("dc_group")]
    assert free, f"{deck}: every electrode is on a DC ladder"
    el = free[0]
    if waveform is None:                       # the reference: plain DC
        el["dc"] = float(el.get("dc", 0.0)) + A_V
    else:
        d["geometry"]["rf_groups"].append(dict(
            name="ZERO_HZ", waveform=waveform, frequency_hz=0.0,
            amplitude_v=A_V, phase_deg=90.0, pe_mode="pseudo"))
        el["rf_groups"] = list(el.get("rf_groups") or []) + ["ZERO_HZ"]
    spec = SimSpec.from_json(json.dumps(d))
    spec._loaded_from = str(path)
    return spec


def _close(a, b, what):
    fin = np.isfinite(a) & np.isfinite(b)
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), what
    scale = max(float(np.max(np.abs(a[fin]))), 1.0)
    np.testing.assert_allclose(a[fin], b[fin], rtol=0,
                               atol=1e-9 * scale, err_msg=what)


@pytest.mark.parametrize("waveform", ["sin", "square"])
@pytest.mark.parametrize("deck", RF_DECKS)
def test_zero_hz_drive_is_the_dc_it_states(deck, waveform, tmp_path):
    ref = _spec(tmp_path, deck)
    drv = _spec(tmp_path, deck, waveform=waveform)
    assert next(g for g in drv.geometry.rf_groups
                if g.name == "ZERO_HZ").resolved_pe_mode() == "instant"
    m_ref, fly_ref, _c, _b = build_run(ref)
    m_drv, fly_drv, _c2, _b2 = build_run(drv)
    mz, q = float(ref.source.mz_list[0]), int(ref.source.charge)
    _close(m_ref.dc_surface(charge=q)[2], m_drv.dc_surface(charge=q)[2],
           f"{deck} {waveform}: dc surface")
    _close(m_ref.pe_surface(mz=mz, charge=q)[2],
           m_drv.pe_surface(mz=mz, charge=q)[2],
           f"{deck} {waveform}: effective surface")
    for i in range(2):
        _t1, s1 = fly_ref(i)
        _t2, s2 = fly_drv(i)
        assert s1["kind"] == s2["kind"], f"{deck} {waveform} ion {i}: fate"
        for k in ("tof", "x_end", "y_end", "z_end"):
            if s1.get(k) is not None:
                assert s2[k] == pytest.approx(s1[k], rel=1e-6, abs=1e-9), \
                    f"{deck} {waveform} ion {i}: {k}"
