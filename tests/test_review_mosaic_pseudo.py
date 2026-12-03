"""The effective potential of a drawn raster takes its RF field from the
cos and sin face solves less the dc one (mosaic_raster.
effective_potential_plane). face_maps puts every net's DC level into
every state, so without the subtraction the static field was squared
into the pseudopotential.

Toy raster: two nets on 0.1 mm pixels, a DC guard at 50 V and an RF net
whose group has zero amplitude. The pseudopotential must be exactly zero
and the DC plane must carry the guard. With RF on, the pseudopotential
must not depend on the DC levels (the solve is linear).
"""
import numpy as np

from ion_gym.physics.mosaic_raster import NetRaster, effective_potential_plane
from ion_gym.physics.slab_field import SlabFieldSpec

PX = 0.1


def _raster(dc_guard, dc_rf):
    sf = SlabFieldSpec(gap_mm=1.0, board_t_mm=0.2, width_mm=3.0,
                       depth_mm=4.0, h_mm=PX, name="toy board")
    nx, nz = 30, 40
    ids = np.zeros((nx, nz), int)
    ids[2:13, :] = 1                  # RF net
    ids[16:28, :] = 2                 # guard net
    nets = {"RF": dict(rf_groups=["RF"], dc=dc_rf, color=(0.5, 0.5, 0.5)),
            "GUARD": dict(rf_groups=[], dc=dc_guard, color=(0.5, 0.5, 0.5))}
    nr = NetRaster(px_mm=PX, width_mm=3.0, depth_mm=4.0,
                   ids={"bottom": ids, "top": ids.copy()},
                   names=["RF", "GUARD"], nets=nets)
    return sf, nr


def _groups(amp):
    return [dict(name="RF", frequency_hz=1.0e6, amplitude_v=amp,
                 phase_deg=0.0, waveform="sin")]


def test_zero_rf_gives_zero_pseudopotential_on_a_dc_guarded_raster():
    sf, nr = _raster(dc_guard=50.0, dc_rf=0.0)
    out = effective_potential_plane(nr, sf, _groups(0.0), fast=["RF"],
                                    mz=100.0, charge=1, y_mm=0.2,
                                    n_parallel=1)
    assert np.max(np.abs(out["pseudo_v"])) == 0.0
    assert np.max(np.abs(out["e1_v_mm"])) == 0.0
    assert np.max(out["dc_v"]) > 1.0              # the guard is there
    # with RF on, the pseudopotential is the RF's alone
    a = effective_potential_plane(nr, sf, _groups(100.0), fast=["RF"],
                                  mz=100.0, charge=1, y_mm=0.2, n_parallel=1)
    sf0, nr0 = _raster(dc_guard=0.0, dc_rf=0.0)
    b = effective_potential_plane(nr0, sf0, _groups(100.0), fast=["RF"],
                                  mz=100.0, charge=1, y_mm=0.2, n_parallel=1)
    np.testing.assert_allclose(a["pseudo_v"], b["pseudo_v"], rtol=1e-9,
                               atol=1e-12 * float(np.max(b["pseudo_v"])))
