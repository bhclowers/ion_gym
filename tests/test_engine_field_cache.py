"""field.save/list/load/relabel and cache.list/export/remove/clear.

Every test runs on a temporary cache (ION_GYM_CACHE) and fields folder
(ION_GYM_FIELDS), so the user's cache is never touched.

Pinned here:
  * field.save refuses an unsolved deck; after a solve it writes the field
    with its deck JSON; field.list lists it as matching the deck;
    field.relabel changes its label; field.load reinstates it into an
    emptied cache so the next build is a hit (no re-solve), and refuses a
    field for another geometry; build_needs_solve says a solve is due
    before field.solve and not after (the r-z field is cached);
  * cache.list inventories the solved entry; cache.export writes the
    bundle; cache.remove and cache.clear empty the cache;
  * the writing commands are effects (a replay skips them) and field.load
    is recorded;
  * a cache key names an entry, never a path: cache.remove and
    cache.export refuse an absolute, '../', malformed or linked key by
    name and touch nothing outside the cache; a field file's key and
    member names, and a deck's name in an exported file name, cannot
    reach outside the cache or the export folder (probes only in
    scratch folders under tmp_path).
The deck is the toy r-z lens (tests/support/toy_decks.py): the caches are
emptied for every test, so each one pays a full solve.
"""
import json
from pathlib import Path

import pytest

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ION_GYM_FIELDS", str(tmp_path / "fields"))
    from ion_gym.physics import build_planar, build_rz, build_stl, \
        build_stl3d
    for m in (build_planar, build_rz, build_stl, build_stl3d):
        m.clear_memory_cache()
    return tmp_path


def _session(**source):
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=2, seed=4, **source)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    return s


def test_effect_flags():
    from ion_gym.engine.registry import REGISTRY
    effects = {n for n in ("field.save", "field.relabel", "cache.export",
                           "cache.remove", "cache.clear")
               if REGISTRY.get(n).effect}
    assert len(effects) == 5
    assert not REGISTRY.get("field.load").effect
    assert not REGISTRY.get("field.list").effect


def test_save_list_relabel_load(isolated):
    s = _session()
    with pytest.raises(CommandRefused, match="nothing to save"):
        s.execute("field.save", {})
    s.execute("field.solve")
    out = s.execute("field.save", {"label": "first"})
    assert Path(out["path"]).exists()
    # the size: the field file and the deck JSON beside it, on disk
    files = [Path(out["path"]), Path(out["deck"])]
    assert out["written"] == [dict(path=str(p), n_bytes=p.stat().st_size)
                              for p in files]
    assert out["n_bytes"] == sum(p.stat().st_size for p in files)
    assert out["notes"] == []
    rows = s.call("field.list", {})["fields"]
    row = next(r for r in rows if r["path"] == out["path"])
    assert row["matches"] and row["label"] == "first"
    s.execute("field.relabel", {"path": out["path"], "label": "second"})
    row = next(r for r in s.call("field.list", {})["fields"]
               if r["path"] == out["path"])
    assert row["label"] == "second"
    # empty the cache, reinstate from the saved file: the next build hits
    s.execute("cache.clear")
    assert s.call("cache.list", {})["entries"] == []
    s.execute("field.load", {"path": out["path"]})
    assert len(s.call("cache.list", {})["entries"]) == 1
    from ion_gym.io import field_io
    assert field_io.is_solved(s.spec)


def test_save_says_when_no_deck_is_written_beside_the_field(isolated):
    """A cache entry that records no deck (here: solved from a deck with an
    empty name, which the cache's provenance record skips) saves the field
    alone, and the result's note says so instead of a console print."""
    from ion_gym.engine.commands.field import NO_DECK_NOTE
    d = toy_decks.deck("rz")
    d["name"] = ""
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("field.solve")
    out = s.execute("field.save", {})
    assert out["deck"] is None and out["notes"] == [NO_DECK_NOTE]
    p = Path(out["path"])
    assert out["written"] == [dict(path=str(p), n_bytes=p.stat().st_size)]


def test_load_refuses_another_geometry(isolated):
    s = _session()
    s.execute("field.solve")
    path = s.execute("field.save", {})["path"]
    d = toy_decks.deck("rz")
    # a coarser lattice (the domain stays a whole number of cells)
    d["geometry"]["mm_per_gu"] = float(d["geometry"]["mm_per_gu"]) * 2
    other = Session()
    other.execute("deck.load_json", {"text": json.dumps(d)})
    with pytest.raises(CommandRefused):
        other.execute("field.load", {"path": path})


def test_solve_says_where_the_field_came_from(isolated):
    from ion_gym.io import fa_cache
    assert not fa_cache.has("0" * 16)
    s = _session()
    assert s.execute("field.solve")["field_source"] == "solved"
    assert s.execute("field.solve")["field_source"] == "session"
    assert _session().execute("field.solve")["field_source"] == "cache"
    # the disk entry gone, this process's memory cache still serves it
    fa_cache.clear_all()
    assert _session().execute("field.solve")["field_source"] == "built"


def test_a_cached_rz_field_needs_no_solve(isolated):
    # build_needs_solve predicts the Laplace solve: True on a cache miss,
    # False once the r-z field is cached (a cached deck builds inline)
    from ion_gym.physics.sim_build import build_needs_solve
    s = _session()
    assert build_needs_solve(s.spec)
    s.execute("field.solve")
    assert not build_needs_solve(s.spec)


def test_cache_list_export_remove(isolated):
    s = _session()
    s.execute("field.solve")
    inv = s.call("cache.list", {})
    assert len(inv["entries"]) == 1 and inv["total_bytes"] > 0
    # what the field-cache dialog shows, computed by the engine
    e = inv["entries"][0]
    g = s.spec.geometry
    assert e["deck"] == s.spec.name
    assert e["pitch_mm"] == g.mm_per_gu
    assert e["n_electrodes"] == len(g.electrodes)
    assert e["shape"] and all(isinstance(n, int) for n in e["shape"])
    assert e["bytes"] > 0 and len(e["key"]) == 16
    from datetime import datetime
    assert datetime.fromisoformat(e["modified"]).timestamp() == \
        pytest.approx(e["mtime"], abs=1.0)
    key = inv["entries"][0]["key"]
    # a folder that does not exist is refused, never made (every save)
    with pytest.raises(CommandRefused, match="no folder .*; choose an "
                                             "existing folder"):
        s.execute("cache.export", {"key": key,
                                   "out_dir": str(isolated / "export")})
    (isolated / "export").mkdir()
    out = s.execute("cache.export", {"key": key,
                                     "out_dir": str(isolated / "export")})
    assert Path(out["path"]).exists()
    gone = s.execute("cache.remove", {"keys": [key]})
    assert gone["disk_entries"] == 1 and gone["bytes_freed"] > 0
    assert s.call("cache.list", {})["entries"] == []


def _victim(folder):
    """A scratch folder standing in for anything outside the cache, holding
    the files a cache entry holds (so an unchecked export would copy
    them and an unchecked remove would delete them)."""
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text("{}", encoding="utf-8")
    (folder / "provenance.json").write_text("[]", encoding="utf-8")
    return folder


def test_a_cache_key_names_an_entry_never_a_path(isolated):
    cache = isolated / "cache"
    cache.mkdir()
    victim = _victim(isolated / "victim")
    out = isolated / "export"
    s = Session()
    for key in (str(victim), "../victim", "..", "", ".web",
                "ABCDEF0123456789", "0" * 15, "0" * 17):
        for cmd, args in (("cache.remove", {"keys": [key]}),
                          ("cache.export", {"key": key,
                                            "out_dir": str(out)})):
            with pytest.raises(CommandRefused,
                               match="is not a cache entry key"):
                s.execute(cmd, args)
    # a well-formed key whose entry folder is a link to elsewhere
    linked = "ab" * 8
    (cache / linked).symlink_to(victim, target_is_directory=True)
    for cmd, args in (("cache.remove", {"keys": [linked]}),
                      ("cache.export", {"key": linked,
                                        "out_dir": str(out)})):
        with pytest.raises(CommandRefused, match="is a link"):
            s.execute(cmd, args)
    assert sorted(p.name for p in victim.iterdir()) == [
        "meta.json", "provenance.json"]
    assert not out.exists()
    # a well-formed key with no entry is reported as missing, not removed
    gone = s.execute("cache.remove", {"keys": ["0" * 16]})
    assert (gone["disk_entries"], gone["missing"], gone["bytes_freed"]) == (
        0, 1, 0)


def test_field_files_and_deck_names_stay_inside_their_folders(isolated):
    import numpy as np

    from ion_gym.io import field_io
    cache = isolated / "cache"
    victim = _victim(isolated / "victim")

    def bundle(path, key, **members):
        np.savez(path, __bundle_version=np.array([1]),
                 __key=np.frombuffer(key.encode(), np.uint8),
                 json__meta=np.frombuffer(b"{}", np.uint8), **members)
        return str(path)

    # a field file whose key is a path
    with pytest.raises(ValueError, match="is not a cache entry key"):
        field_io.import_field_bundle(bundle(isolated / "k.npz", "../victim"))
    # a field file whose member names carry a folder part
    key = "cd" * 8
    with pytest.raises(ValueError, match="folder part"):
        field_io.import_field_bundle(bundle(
            isolated / "m.npz", key, **{"arr__../../escaped": np.zeros(2)}))
    assert not (isolated / "escaped.npy").exists()
    assert not (cache / key).exists()
    assert sorted(p.name for p in victim.iterdir()) == [
        "meta.json", "provenance.json"]
    # a deck whose name has a folder part exports inside the export folder
    entry = cache / ("ef" * 8)
    entry.mkdir(parents=True)
    np.save(entry / "phi.npy", np.zeros(2))
    (entry / "meta.json").write_text("{}", encoding="utf-8")
    (entry / "provenance.json").write_text(json.dumps([dict(
        name="x", label="solved", spec_json=dict(name="../escaped deck"))]),
        encoding="utf-8")
    export = isolated / "export"
    npz, deck = field_io.export_field_bundle("ef" * 8, str(export))
    assert Path(npz).parent == export and Path(deck).parent == export
    assert not list(isolated.glob("*escaped*"))
