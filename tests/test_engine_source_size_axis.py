"""source.set: the beam's size in the short form and the source axis.

  * The short form (registry "x-simple") shows the beam's size where it is
    read: the radius for a disc or grid, the width (FWHM) for a gaussian,
    the box's sides for a box, each under its applies rule ("x-applies");
    the gaussian's truncation stays in the full form.
  * axis is set by source.set (choices x, y, z; read by disc, grid and
    line only), stored, read back by deck.values, and places a disc's
    births in the plane normal to it. Births need no field: generate_births
    reads the deck alone.

Toy decks only (tests/support/toy_decks.py); nothing is solved or flown.
"""
import numpy as np
import pytest

from ion_gym.engine import REGISTRY, CommandRefused, Session
from ion_gym.physics.sim_build import generate_births
from tests.support import toy_decks


def _props():
    return REGISTRY.json_schema("source.set")["properties"]


def test_the_short_form_shows_the_beams_size_where_it_is_read():
    p = _props()
    assert p["r_mm"]["x-simple"] == {"label": "Radius"}
    assert p["r_mm"]["x-applies"]["when"] == {"distribution": ["disc", "grid"]}
    assert p["fwhm_mm"]["x-simple"] == {"label": "Width (FWHM)"}
    assert p["fwhm_mm"]["x-applies"]["when"] == {"distribution": ["gaussian"]}
    assert p["box_mm"]["x-simple"] == {}
    assert p["box_mm"]["x-applies"]["when"] == {"distribution": ["box"]}
    assert "x-simple" not in p["trunc_mm"]
    # the distribution stays in the full form (the short form's "also in
    # effect" line names it)
    assert "x-simple" not in p["distribution"]


def test_the_axis_is_a_full_form_field_read_by_disc_grid_and_line():
    a = _props()["axis"]
    # a section field may be left out (None: unchanged), as distribution
    assert [x for x in a["enum"] if x is not None] == ["x", "y", "z"]
    assert a["x-label"] == "Axis"
    assert a["x-applies"] == {"when": {"distribution": ["disc", "grid", "line"]},
                              "note": "disc, grid or line only"}
    assert "x-simple" not in a
    assert "r-z" in a["description"]


@pytest.fixture
def lens(tmp_path):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", tmp_path))})
    return s


def test_axis_is_stored_read_back_and_places_a_disc_normal_to_it(lens):
    s = lens
    s.execute("source.set", {"distribution": "disc", "r_mm": 2.0,
                             "axis": "z", "n_ions": 64,
                             "x0_mm": 5.0, "y0_mm": 1.0, "z0_mm": 3.0})
    assert s.spec.source.axis == "z"
    v = s.call("deck.values", {"command": "source.set"})["values"]
    assert v["axis"] == "z"
    pos = generate_births(s.spec)[:, :3]
    # the disc lies in the x-y plane through z0, within r_mm of the center
    assert np.allclose(pos[:, 2], 3.0)
    d = np.hypot(pos[:, 0] - 5.0, pos[:, 1] - 1.0)
    assert d.max() <= 2.0 + 1e-12 and np.ptp(pos[:, 0]) > 0 \
        and np.ptp(pos[:, 1]) > 0
    # the default axis, x: the disc lies in the y-z plane through x0
    s.execute("source.set", {"axis": "x"})
    pos = generate_births(s.spec)[:, :3]
    assert np.allclose(pos[:, 0], 5.0)


def test_an_axis_off_x_y_z_is_refused_by_name(lens):
    with pytest.raises(CommandRefused, match="axis"):
        lens.execute("source.set", {"axis": "r"})
    assert lens.spec.source.axis == "x"
