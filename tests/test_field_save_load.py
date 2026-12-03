"""
Save, load and open a solved field: one process on every route (planar,
r-z, 3-D), through the engine's field commands.

Saving read only the planar/r-z cache (io.basis_cache). The 3-D routes
keep their solved field in io.fa_cache under a key of their own, so on a
solved 3-D SLIM deck a save said "nothing to save". Every route now saves
the same format, the one notebooks use (io.field_io.save_field): the cache
entry as one file with its deck beside it, listed as matching and loaded
back only by a deck with exactly its cache key (geometry, STL contents,
solver code), written atomically. (Older array-level field files are
listed with the reason and refused: tests/test_field_io.py, F5.)

Fixtures are tiny decks (a few thousand nodes), one per route.
"""
import shutil

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.io import basis_cache, fa_cache, field_io
from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.sim_build import build_route, solved_3d_cache_key

ROUTES = ("planar", "rz", "shapes3d")


def _deck(route, width=4.0):
    if route == "rz":
        coords, depth = "rz", 0.0
        shapes = [[{"type": "rect", "x_mm": 0.0, "y_mm": 1.0,
                    "width_mm": 0.5, "height_mm": 2.0}],
                  [{"type": "rect", "x_mm": width - 0.5, "y_mm": 1.0,
                    "width_mm": 0.5, "height_mm": 2.0}]]
    else:
        coords, depth = "xyz", (3.0 if route == "shapes3d" else 0.0)
        shapes = [[{"type": "rect", "x_mm": 0.0, "y_mm": 0.0,
                    "width_mm": 0.5, "height_mm": 3.0}],
                  [{"type": "rect", "x_mm": width - 0.5, "y_mm": 0.0,
                    "width_mm": 0.5, "height_mm": 3.0}]]
    spec = SimSpec.from_dict({
        "name": f"tiny_field_save_{route}",
        "source": {"seed": 0, "distribution": "point", "n_ions": 2,
                   "x0_mm": 2.0, "y0_mm": 0.5, "z0_mm": 1.5,
                   "ke_lo": 1.0, "ke_hi": 1.0, "mz_list": [300.0],
                   "tob_span_us": 0.0},
        "integration": {"dt_ns": 1.0, "t_max_us": 1.0},
        "geometry": {
            "width_mm": width, "height_mm": 3.0, "depth_mm": depth,
            "mm_per_gu": 0.25, "symmetry": {"coords": coords, "planes": {}},
            "electrodes": [
                {"name": "E1", "dc": 5.0, "shapes": shapes[0]},
                {"name": "E2", "dc": -5.0, "shapes": shapes[1]}]},
    })
    assert build_route(spec).builder == route
    return spec


def _session(route, width=4.0):
    s = Session()
    s.execute("deck.load_json", {"text": _deck(route, width).to_json()})
    return s


def _cached(spec):
    """Is the deck's solved field in the disk cache (its own cache)?"""
    kd = solved_3d_cache_key(spec)
    if kd is None:
        return basis_cache.load(spec)[0] is not None
    return fa_cache.load(kd)[0] is not None


def _entry_dir(cache, spec):
    kd = solved_3d_cache_key(spec)
    return cache / (basis_cache.key(spec) if kd is None
                    else fa_cache.spec_key(kd))


def _forget_in_process(monkeypatch):
    """Planar and r-z also keep bases in process; a load must be judged
    by the disk cache alone."""
    from ion_gym.physics import build_planar, build_rz
    monkeypatch.setattr(build_planar, "_PLANAR_BASIS_CACHE", {})
    monkeypatch.setattr(build_rz, "_RZ_BASIS_CACHE", {})


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    cache, fields = tmp_path / "cache", tmp_path / "fields"
    monkeypatch.setenv("ION_GYM_CACHE", str(cache))
    monkeypatch.setenv("ION_GYM_FIELDS", str(fields))
    _forget_in_process(monkeypatch)
    return cache, fields


@pytest.fixture(params=ROUTES)
def solved(request, dirs):
    """A session with a tiny deck of the route loaded and solved."""
    s = _session(request.param)
    s.execute("field.solve", {})
    assert _cached(s.spec)
    return request.param, s


@pytest.mark.parametrize("route", ROUTES)
def test_an_unsolved_deck_says_to_solve_first(dirs, route):
    with pytest.raises(CommandRefused, match="nothing to save") as e:
        _session(route).execute("field.save", {})
    assert "Solve it first" in str(e.value)


def test_a_solved_field_is_saved_in_one_format_on_every_route(dirs, solved):
    _, fields = dirs
    _route, s = solved
    out = s.execute("field.save", {})
    path = out["path"]
    assert field_io.is_field_bundle(path), "one format on every route"
    assert path.endswith(".field.npz")
    assert out["deck"] and list(fields.glob("*.spec.json")), \
        "the deck is beside it"
    row = next(r for r in s.call("field.list", {})["fields"]
               if r["path"] == path)
    assert row["matches"], row
    bases, labels, _meta = field_io.read_field_arrays(path)
    assert sorted(bases) == [1, 2]            # one basis per electrode
    assert {int(v) for v in set(labels.ravel().tolist())} <= {0, 1, 2}
    assert all(b.shape == labels.shape for b in bases.values())
    # per volt on every route: each basis is 1 on its own electrode's metal
    # (3-D caches float32, so 1 to float32 precision there)
    for k, b in bases.items():
        assert b.dtype == np.float64
        np.testing.assert_allclose(b[labels == k], 1.0, rtol=1e-6)
    # and the deck's DC values superpose to potentials between them
    phi = sum(el.dc * bases[i] for i, el in
              enumerate(s.spec.geometry.electrodes, start=1))
    assert -5.0 - 1e-6 <= phi.min() and phi.max() <= 5.0 + 1e-6


def test_a_saved_field_loads_back_opens_its_deck_and_refuses_another(
        dirs, solved, monkeypatch):
    cache, _fields = dirs
    route, s = solved
    path = s.execute("field.save", {})["path"]
    spec = s.spec
    # load: reinstated into an emptied cache
    shutil.rmtree(_entry_dir(cache, spec))
    _forget_in_process(monkeypatch)
    assert not _cached(spec)
    s.execute("field.load", {"path": path})
    assert _cached(spec)
    # a deck of other geometry refuses it, and is not given a field
    other = _session(route, width=5.0)
    with pytest.raises(CommandRefused):
        other.execute("field.load", {"path": path})
    assert not _cached(other.spec)
    # open: the file's own deck replaces another deck, with its field
    shutil.rmtree(_entry_dir(cache, spec))
    _forget_in_process(monkeypatch)
    other.execute("field.open", {"path": path})
    assert other.spec.geometry.width_mm == 4.0
    assert _cached(other.spec)


def test_a_failed_write_leaves_no_file(dirs, solved, monkeypatch):
    _, fields = dirs
    _route, s = solved

    def disk_full(fh, **members):
        fh.write(b"partial")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(np, "savez_compressed", disk_full)
    with pytest.raises(OSError, match="No space left"):
        s.execute("field.save", {})
    assert not list(fields.glob("*.npz")) and not list(fields.glob(".*"))
