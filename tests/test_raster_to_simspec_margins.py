"""
test_raster_to_simspec_margins.py  --  a raster deck redraws its raster
=======================================================================
`mosaic_raster.raster_to_simspec` is the one route from a pixel NetRaster
to a polygon deck. The deck is what the 3-D route flies, so its copper
must be the raster's copper, node for pixel, with or without the empty
x / z margins it can add round the board.

  R1  with margins (whole cells): the deck is the raster widened by
      2 x_margin in x and 2 z_margin in z, and on the node plane through
      the middle of each board's copper every electrode's 3-D mask
      (build_shapes3d.shapes_masks_3d, closed-solid rule) is exactly the
      corner nodes of that net's pixels, shifted by the margins. The
      raster has a diagonal-only touch and different copper on the two
      boards, so outline tracing and the board-to-y mapping are
      exercised.
  R2  no margin given is the same deck as margins of zero (the default
      path is unchanged).
  R3  a margin that is negative or not a whole number of cells is
      refused with a diagnostic naming the axis.
  R4  an island with a hole redraws too: the rim nodes of the hole are
      copper edge, so metal. A cutout removes its closed region, so a
      hole written on its own outline (on node lines) would take the rim
      nodes with it and come out one node larger all round (28 nodes on
      the 4 x 10 pixel hole here); raster_to_simspec writes each hole
      inset by half a cell, which removes exactly the nodes strictly
      inside it.
"""

import json

import numpy as np
import pytest

from ion_gym.physics.mosaic_raster import NetRaster, raster_to_simspec
from ion_gym.physics.slab_field import SlabFieldSpec
from ion_gym.physics.build_shapes3d import shapes_masks_3d
from ion_gym.physics.build_stl3d import _grid_from_spec

H = 0.1
# Every physics key stated (the deck refuses defaults). The values only
# have to make a valid deck: nothing here is flown.
_SOURCE = dict(n_ions=4, distribution="box", x0_mm=1.5, y0_mm=0.8, z0_mm=1.0, r_mm=0.5,
               len_mm=0.0, box_mm=[0.2, 0.2, 0.0], axis="x", direction=[0.0, 0.0, 1.0],
               ke_lo=0.0, ke_hi=0.0, temperature_k=300.0, dv_fwhm_ms=[0.0, 0.0, 0.0],
               fwhm_mm=None, trunc_mm=None, v_drift_mm_us=[0.0, 0.0, 0.0], mz_list=[322.0],
               charge=1, tob_span_us=0.0, births_file=None, seed=7)
_GAS = dict(enabled=False, gas="N2", T_k=300.0, P_torr=2.5, model="hs", gas_diam_nm=0.366,
            flow_mm_us=[0.0, 0.0, 0.0], sigma_model="ccs_fit")
_INTEGRATION = dict(dt_ns=1, t_max_us=10, rec_every=25, max_records=1000,
                    record_channels=["speed"])


def _board(hole=False):
    """A 3.0 x 4.0 mm two-net raster at 0.1 mm pixels (net 1 with a
    4 x 10 pixel hole when hole is True)."""
    sf = SlabFieldSpec(gap_mm=1.0, board_t_mm=0.2, width_mm=3.0, depth_mm=4.0,
                       h_mm=H, clearance_mm=0.2, name="margin test board",
                       source=_SOURCE, collisions=_GAS, integration=_INTEGRATION)
    nx, nz = 30, 40
    bot = np.zeros((nx, nz), int)
    bot[2:14, 3:30] = 1               # net 1, a block ...
    if hole:
        bot[6:10, 10:20] = 0          # ... with a hole
    bot[18:26, 5:12] = 2              # net 2
    bot[26:28, 12:14] = 2             # diagonal-only touch to its own block
    top = np.zeros((nx, nz), int)
    top[4:28, 30:36] = 2              # the top board differs from the bottom
    top[1:8, 2:9] = 1
    nets = {"N1": dict(rf_groups=[], dc=1.5, color=(0.2, 0.2, 0.2)),
            "N2": dict(rf_groups=[], dc=-2.0, color=(0.2, 0.2, 0.2))}
    nr = NetRaster(px_mm=H, width_mm=3.0, depth_mm=4.0,
                   ids={"bottom": bot, "top": top}, names=["N1", "N2"], nets=nets)
    return sf, nr


def _deck(sf, nr, **kw):
    return raster_to_simspec(sf, nr, h_mm=H, rf_group_name="RF", rf_amplitude_v=0.0,
                             rf_frequency_hz=1.0e6, tw_amplitude_v=0.0,
                             tw_frequency_hz=1.0e4, **kw)


def _board_planes(spec):
    """{board: node index in y through the middle of its copper}."""
    spans = sorted({(sh.params["extrude"]["lo_mm"], sh.params["extrude"]["hi_mm"])
                    for el in spec.geometry.electrodes for sh in el.shapes
                    if sh.type == "polygon"})
    assert len(spans) == 2, spans
    return {b: int(round(0.5 * (lo + hi) / H)) for b, (lo, hi) in zip(("bottom", "top"), spans)}


def _check_redraw(xm, zm, hole):
    sf, nr = _board(hole)
    spec = _deck(sf, nr, x_margin_mm=xm, z_margin_mm=zm)
    if hole:
        assert any(sh.type == "cutout" for el in spec.geometry.electrodes
                   for sh in el.shapes), "the hole case wrote no cutout"
    g = spec.geometry
    assert g.width_mm == pytest.approx(nr.width_mm + 2 * xm)
    assert g.depth_mm == pytest.approx(nr.depth_mm + 2 * zm)
    nx, ny, nz, h = _grid_from_spec(spec)
    masks = shapes_masks_3d(spec)
    mx, mz = int(round(xm / H)), int(round(zm / H))
    planes = _board_planes(spec)
    for board, jy in planes.items():
        ids = nr.ids[board]
        px, pz = ids.shape
        for idx, el in enumerate(g.electrodes, start=1):
            P = ids == nr.names.index(el.name) + 1
            E = np.zeros((nx, nz), bool)
            for di in (0, 1):
                for dj in (0, 1):
                    E[mx + di:mx + di + px, mz + dj:mz + dj + pz] |= P
            got = masks[idx][:, jy, :]
            assert np.array_equal(got, E), (
                f"{board} {el.name} margins ({xm}, {zm}): "
                f"{int(np.sum(got != E))} nodes differ from the raster")


@pytest.mark.parametrize("xm, zm", [(0.0, 0.0), (0.5, 0.3)])
def test_r1_deck_redraws_raster(xm, zm):
    _check_redraw(xm, zm, hole=False)


def test_r4_hole_rim_is_metal():
    _check_redraw(0.5, 0.3, hole=True)


def test_r2_default_is_zero_margin():
    sf, nr = _board()
    a = json.dumps(_deck(sf, nr).to_dict(), sort_keys=True)
    b = json.dumps(_deck(sf, nr, x_margin_mm=0.0, z_margin_mm=0.0).to_dict(), sort_keys=True)
    assert a == b


@pytest.mark.parametrize("kw, axis", [(dict(x_margin_mm=0.25), "x"),
                                      (dict(z_margin_mm=0.05), "z"),
                                      (dict(x_margin_mm=-0.1), "x")])
def test_r3_bad_margin_refused(kw, axis):
    sf, nr = _board()
    with pytest.raises(ValueError, match=f"{axis}_margin_mm"):
        _deck(sf, nr, **kw)
