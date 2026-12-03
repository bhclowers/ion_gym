"""The units contract: every route takes the same inputs and records every
channel in its declared unit (io.sim_spec.channel_unit).

The kernels store their fields differently inside (planar and r-z keep
drive fields in V/m with the amplitude baked in; 3-D keeps V/mm with the
amplitude separate); what leaves a kernel must not differ. Checked
physically, not by name: in vacuum the recorded kinetic energy (eV) must
change between records by q E . dr, with E the recorded field (V/mm) and
dr the recorded displacement (mm). A field recorded in V/m, or a
position in m, would miss by a factor of 1000; the integrators agree to
about 1e-4 (measured on the toy decks: r-z lens 3.4e-7, r-z RF stack
1.0e-5, planar RF quad 1.3e-4, 3-D STL quad 4.3e-5 of the summed |dKE|,
over 2000 to 3000 records each).
"""
import json

import numpy as np
import pytest

from ion_gym.io.records import TrajRecord
from ion_gym.io.sim_spec import SimSpec, channel_unit
from ion_gym.physics.sim_build import build_run
from tests.support import toy_decks

CASES = {
    "rz": ("ke_ev", "e_axial", "e_radial", "radius"),
    "rz_rf": ("ke_ev", "e_axial", "e_radial", "radius"),
    "planar_rf": ("ke_ev", "e_x", "e_y"),
    "xyz_stl_rf": ("ke_ev", "e_x", "e_y", "e_z"),
}
TOL = 1e-3          # of the summed |dKE|; a units slip is ~1


@pytest.mark.parametrize("deck", list(CASES))
def test_recorded_energy_change_is_the_work_of_the_recorded_field(deck,
                                                                  tmp_path):
    path = toy_decks.write(deck, tmp_path)
    d = json.loads(path.read_text(encoding="utf-8"))
    d["source"].update(n_ions=1, seed=3)
    d["collisions"]["enabled"] = False
    d["integration"].update(
        record_channels=list(CASES[deck]), rec_every=1,
        t_max_us=min(float(d["integration"]["t_max_us"]), 20.0))
    spec = SimSpec.from_json(json.dumps(d))
    spec._loaded_from = str(path)
    _m, fly, cols, _b = build_run(spec)
    assert all(channel_unit(c) for c in cols), \
        f"{deck}: undeclared unit among {cols}"
    traj, _s = fly(0)
    r = TrajRecord(traj, cols)
    q = int(spec.source.charge)
    if "e_axial" in cols:
        pairs = (("x", "e_axial"), ("radius", "e_radial"))
    else:
        pairs = tuple((ax, f"e_{ax}") for ax in "xyz" if f"e_{ax}" in cols)
    work = sum(q * 0.5 * (np.asarray(r[e])[1:] + np.asarray(r[e])[:-1])
               * np.diff(np.asarray(r[p])) for p, e in pairs)
    dke = np.diff(np.asarray(r["ke_ev"]))
    assert len(dke) > 1000
    total = float(np.sum(np.abs(dke)))
    assert total > 1.0, f"{deck}: the ion gained or lost too little energy"
    assert float(np.sum(np.abs(dke - work))) < TOL * total
