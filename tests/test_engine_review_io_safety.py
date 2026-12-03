"""File-handling defects from the external code review (security and
robustness; no physics number changes). Toy inputs only: nothing here
solves or flies a deck.

Pinned here:
  * B1: a deck's `scene` is the GeomScene itself, inline; a string there
    (a path) is refused by SimSpec.from_dict and by validate(), naming the
    field, and a confined server lists it among the deck's files, so a
    path outside the allowed folders is refused before anything opens it;
  * B2: write_text_atomic never sets the process umask (it was set to 0
    and back, a window in which another thread's new files were created
    world-writable), and a new file still gets the umask's mode;
  * M2: mathieu.compare_to_reference refuses an npz holding an object
    array without unpickling it (unpickling runs code);
  * M3: stage_meshes and staged_path refuse a mesh name with a folder
    part, by name, and write nothing;
  * M24: import_field_bundle keeps an entry another writer published while
    it staged (it used to delete it as a partial leftover); bank_run and
    save_field_window write through a temporary file of their own, never a
    fixed '<path>.tmp' another writer may be using.
"""
import json
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ion_gym.engine import CommandRefused
from ion_gym.engine.confine import Confinement, deck_files
from ion_gym.io.sim_spec import SimSpec, write_text_atomic
from tests.support import toy_decks


# ---------------------------------------------------------------- B1
def test_a_string_scene_is_refused_and_confined(tmp_path):
    secret = tmp_path / "outside" / "secret_scene.json"
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    d = toy_decks.deck("rz")
    d["scene"] = str(secret)
    with pytest.raises(ValueError, match=r"scene"):
        SimSpec.from_dict(d)
    # a spec built in code: validate names the field
    spec = SimSpec.from_dict(toy_decks.deck("rz"))
    assert spec.validate() == []
    spec.scene = str(secret)
    errs = spec.validate()
    assert any(e.startswith("scene") for e in errs), errs
    # and a confined server refuses it before anything reads it
    assert ("scene", secret) in deck_files(spec)
    with pytest.raises(CommandRefused, match=r"scene ->"):
        Confinement([allowed]).check_deck("deck.check", spec)
    # inline JSON text is the scene itself, not a file
    spec.scene = '{"grid": {}}'
    assert not [f for f, _p in deck_files(spec) if f == "scene"]


# ---------------------------------------------------------------- B2
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
def test_write_text_atomic_never_sets_the_umask(tmp_path, monkeypatch):
    real_umask = os.umask
    old = real_umask(0o027)
    try:
        def no_umask(_mask):
            raise AssertionError("write_text_atomic set the process umask")
        monkeypatch.setattr(os, "umask", no_umask)
        new = tmp_path / "new.json"
        write_text_atomic(new, "{}")
        kept = tmp_path / "kept.json"
        kept.write_text("old", encoding="utf-8")
        os.chmod(kept, 0o604)
        write_text_atomic(kept, "{}")
        monkeypatch.undo()
    finally:
        real_umask(old)
    # a new file: the mode open() gives under that umask
    assert stat.S_IMODE(new.stat().st_mode) == 0o640
    # an existing file keeps its own mode
    assert stat.S_IMODE(kept.stat().st_mode) == 0o604
    assert kept.read_text(encoding="utf-8") == "{}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.json",
                                                         "new.json"]


# ---------------------------------------------------------------- M2
class _Planted:
    """Unpickling this makes a folder: the proof that code ran."""

    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return (os.mkdir, (self.marker,))


def test_mathieu_reference_refuses_a_pickled_array(tmp_path):
    from ion_gym.physics import mathieu
    marker = tmp_path / "pickle_ran"
    npz = tmp_path / "crafted.npz"
    np.savez(npz, f_rf_mhz=np.array([_Planted(marker)], dtype=object),
             chart_a=np.zeros(1), chart_q=np.zeros(1),
             chart_stable=np.zeros((1, 1)), fmap_a=np.zeros(1),
             fmap_q=np.zeros(1), fmap_f=np.zeros((1, 1)))
    with pytest.raises(ValueError, match="allow_pickle"):
        mathieu.compare_to_reference(str(npz))
    assert not marker.exists()


# ---------------------------------------------------------------- M3
def test_staging_refuses_a_mesh_name_with_a_folder_part(tmp_path):
    from ion_gym.io.stl_upload import stage_meshes, staged_path
    work = tmp_path / "a" / "work"
    work.mkdir(parents=True)
    stl = toy_decks._box_stl("box", (0, 0, 0), (1, 1, 1)).encode("ascii")
    with pytest.raises(ValueError, match=r"\.\./\.\./escaped\.stl"):
        stage_meshes([("ok.stl", stl), ("../../escaped.stl", stl)], work)
    with pytest.raises(ValueError, match="folder part"):
        staged_path(work, "../x.stl", "0" * 64)
    assert not (tmp_path / "a" / "escaped.stl").exists()
    # refused before anything was written, the good name included
    assert list(work.iterdir()) == []
    rows = stage_meshes([("ok.stl", stl)], work)
    assert rows[0]["staged"] and (staged_path(work, "ok.stl",
                                              rows[0]["sha256"])).is_file()


# ---------------------------------------------------------------- M24
def test_import_keeps_an_entry_published_while_it_staged(tmp_path,
                                                         monkeypatch):
    from ion_gym.io import field_io
    cache = tmp_path / "cache"
    key = "cd" * 8
    npz = tmp_path / "bundle.npz"
    np.savez(npz, __bundle_version=np.array([1]),
             __key=np.frombuffer(key.encode(), np.uint8),
             arr__phi=np.arange(4.0),
             json__meta=np.frombuffer(b'{"theirs": false}', np.uint8))
    dest = cache / key
    real_save = np.save

    def save_and_lose_the_race(path, arr, *a, **k):
        # another writer publishes the same entry while this import stages
        if not dest.exists():
            dest.mkdir(parents=True)
            real_save(dest / "phi.npy", arr)
            (dest / "meta.json").write_text('{"theirs": true}',
                                            encoding="utf-8")
        return real_save(path, arr, *a, **k)
    monkeypatch.setattr(np, "save", save_and_lose_the_race)
    assert field_io.import_field_bundle(str(npz), root=str(cache)) == key
    # theirs is kept, ours (the staged copy) is gone
    assert json.loads((dest / "meta.json").read_text(encoding="utf-8")) == {
        "theirs": True}
    assert [p.name for p in cache.iterdir()] == [key]


def test_bank_run_uses_a_temporary_file_of_its_own(tmp_path):
    from ion_gym.io.results_bank import bank_run, load_bank
    p = tmp_path / "bank.npz"
    other = tmp_path / "bank.npz.tmp"            # another writer's temp file
    other.write_bytes(b"another writer")
    bank_run(p, meta={"operating_point": {"v": 1}, "seed": 1},
             arrays={"tofs": np.arange(3.0)})
    assert other.read_bytes() == b"another writer"
    meta, arrays = load_bank(p)
    assert meta["operating_point"] == {"v": 1}
    assert np.array_equal(arrays["tofs"], np.arange(3.0))
    assert sorted(q.name for q in tmp_path.iterdir()) == ["bank.npz",
                                                         "bank.npz.tmp"]


def test_field_window_uses_a_temporary_file_of_its_own(tmp_path,
                                                       monkeypatch):
    from ion_gym.io import field_cycle_io as F
    # a toy field: no deck is built, the route's helpers stand in
    ax = np.arange(3.0)
    monkeypatch.setattr(F, "_builder", lambda spec: "planar")
    monkeypatch.setattr(F, "_refuse_unsupported", lambda spec, b: None)
    monkeypatch.setattr(F, "field_axes_mm",
                        lambda spec, model: (ax, ax, ax, ["x", "y"]))
    monkeypatch.setattr(F, "field_at", lambda spec, model, t: (
        np.full((3, 3), t), np.zeros((3, 3)), np.zeros((3, 3))))
    monkeypatch.setattr(F, "channel_table", lambda *a: [])
    spec = SimpleNamespace(name="toy", geometry=SimpleNamespace(
        field_method="electrode_aware"))
    out = tmp_path / "window.npz"
    other = Path(str(out) + ".tmp")              # another writer's temp file
    other.write_bytes(b"another writer")
    F.save_field_window(spec, None, str(out), t_start_us=0.0,
                        total_time_us=1.0, n_samples=2)
    assert other.read_bytes() == b"another writer"
    data, meta = F.read_field_window(str(out))
    assert np.array_equal(data["t_us"], [0.0, 0.5])
    assert sorted(q.name for q in tmp_path.iterdir()) == ["window.npz",
                                                         "window.npz.tmp"]
