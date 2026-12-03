"""Ion paths in static figures are coloured by mass, and stay aligned.

viz_core._rays_from_records is the one conversion from kernel records to
scene paths. Its fates and masses must stay aligned with the paths it
keeps (an empty record is skipped with its fate and mass), a list of the
wrong length refuses, and a record that is not (t, x, y, z, ...) refuses.
ray_mass_colors gives each distinct mass one colour, the unknown mass the
theme's grey, and a scene with no masses one series colour.
"""
import numpy as np
import pytest

from ion_gym.viz import theme
from ion_gym.viz import viz_core as V


def _rec(x0, n=5):
    t = np.arange(n, dtype=float)
    return np.c_[t, x0 + t, np.zeros(n), np.zeros(n)]


def test_empty_record_skipped_with_its_fate_and_mass():
    trajs = [_rec(0), np.zeros((0, 4)), _rec(1)]
    rays, skipped = V._rays_from_records(
        trajs, ["a", "b", "c"], [100.0, 200.0, 300.0], z="record")
    assert skipped == 1
    assert len(rays.paths) == 2
    assert rays.fates == ["a", "c"]
    assert rays.masses == [100.0, 300.0]


def test_length_mismatch_refused():
    with pytest.raises(V.VizError, match="masses has 1 entries"):
        V._rays_from_records([_rec(0), _rec(1)], None, [100.0], z="record")


def test_bare_coordinates_refused():
    xyz = np.c_[np.linspace(5, 0, 4), np.zeros(4), np.zeros(4)]
    with pytest.raises(V.VizError, match="not a kernel record"):
        V._rays_from_records([xyz], None, None, z="optional")


def test_3d_needs_z_column():
    t = np.arange(3.0)
    with pytest.raises(V.VizError, match="needs"):
        V._rays_from_records([np.c_[t, t, t]], None, None, z="record")


def test_mass_colours():
    sc = V.Scene(title="t")
    V._add_rays(sc, [_rec(0), _rec(1), _rec(2), _rec(3)], None,
                [300.0, 100.0, None, 100.0], z="record")
    by_mass, no_mass = V.ray_mass_colors(sc)
    pal = theme.tokens(theme.DEFAULT_MODE)["colors"]
    assert list(by_mass) == [100.0, 300.0]
    assert list(by_mass.values()) == pal["categorical"][:2]
    assert no_mass == pal["semantic"]["unknown"]


def test_no_masses_one_series_colour_and_note():
    sc = V.Scene(title="t")
    V._add_rays(sc, [_rec(0), _rec(1)], None, None, z="record")
    by_mass, colour = V.ray_mass_colors(sc)
    assert by_mass == {}
    assert colour == theme.tokens(theme.DEFAULT_MODE)["colors"][
        "categorical"][0]
    assert any("no ion masses given" in n for n in sc.notes)
