"""
The cache inventory (fa_cache.entries, the Cache tab's rows) says when an
entry's sidecar files cannot be read.

An unreadable provenance.json or meta.json was skipped with `pass`, so
the row looked exactly like an entry that predates descriptors, and the
Cache tab told the user it predated descriptors ("re-solve to describe")
about a corrupt file. A meta.json that parsed to a list crashed the inventory.
Each row now carries `problems`, naming the file and the error.
"""
import json

from ion_gym.io.fa_cache import entries


def test_unreadable_sidecars_are_named(tmp_path):
    bad = tmp_path / "badentry"
    bad.mkdir()
    (bad / "provenance.json").write_text("{not json", encoding="utf-8")
    (bad / "meta.json").write_text("[1, 2]", encoding="utf-8")
    good = tmp_path / "goodentry"
    good.mkdir()
    (good / "provenance.json").write_text(
        json.dumps([{"name": "deck", "label": "lbl"}]), encoding="utf-8")
    (good / "meta.json").write_text(
        json.dumps({"spec": {"name": "deck"},
                    "arrays": {"phi": {"shape": [3, 4]}}}), encoding="utf-8")
    rows = {r["key"]: r for r in entries(root=str(tmp_path))}
    probs = rows["badentry"]["problems"]
    assert any(p.startswith("provenance.json unreadable") for p in probs)
    assert any(p.startswith("meta.json unreadable") for p in probs)
    assert rows["goodentry"]["problems"] == []
    assert rows["goodentry"]["descriptor"] == "lbl"
    assert rows["goodentry"]["shape"] == [3, 4]


def test_dialog_columns_from_the_key_or_the_solving_deck(tmp_path):
    """deck, pitch_mm, n_electrodes and modified, as the field-cache
    dialog shows them: the pitch and electrode count from the key's own
    description of the solve when it has them (2-D and r-z), else from the
    deck JSON the solving deck recorded (3-D keys are a hash); the deck is
    the one that solved the entry (the record with a descriptor), not a
    later deck that only reused it."""
    from datetime import datetime
    two = tmp_path / "twod"
    two.mkdir()
    (two / "meta.json").write_text(json.dumps(
        {"spec": {"mm_per_gu": 0.25, "electrodes": [{}, {}, {}]},
         "arrays": {"b1": {"shape": [5, 7]}}}), encoding="utf-8")
    (two / "provenance.json").write_text(json.dumps(
        [{"name": "solver deck", "label": "lbl"},
         {"name": "reuser", "label": None}]),
        encoding="utf-8")
    three = tmp_path / "threed"
    three.mkdir()
    (three / "meta.json").write_text(json.dumps(
        {"spec": {"stl3d-v1_bases": "ab"},
         "arrays": {"basis_1": {"shape": [4, 5, 6]}}}), encoding="utf-8")
    (three / "provenance.json").write_text(json.dumps(
        [{"name": "rods", "label": "lbl",
          "spec_json": {"geometry": {"mm_per_gu": 0.5,
                                     "electrodes": [{}, {}]}}}]),
        encoding="utf-8")
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / "meta.json").write_text(json.dumps(
        {"spec": {"stl3d-v1_bases": "cd"}, "arrays": {}}), encoding="utf-8")
    rows = {r["key"]: r for r in entries(root=str(tmp_path))}
    assert (rows["twod"]["deck"], rows["twod"]["pitch_mm"],
            rows["twod"]["n_electrodes"]) == ("solver deck", 0.25, 3)
    assert (rows["threed"]["deck"], rows["threed"]["pitch_mm"],
            rows["threed"]["n_electrodes"]) == ("rods", 0.5, 2)
    assert (rows["bare"]["deck"], rows["bare"]["pitch_mm"],
            rows["bare"]["n_electrodes"]) == (None, None, None)
    for r in rows.values():        # ISO 8601, seconds, with the UTC offset
        when = datetime.fromisoformat(r["modified"])
        assert when.tzinfo is not None
        assert abs(when.timestamp() - r["mtime"]) < 1.0
        # created: when meta.json (written once, at the solve) was written
        made = datetime.fromisoformat(r["created"])
        assert abs(made.timestamp() - (tmp_path / r["key"] / "meta.json")
                   .stat().st_mtime) < 1.0
    nometa = tmp_path / "nometa"
    nometa.mkdir()
    rows = entries(root=str(tmp_path))
    row = [r for r in rows if r["key"] == "nometa"][0]
    assert row["created"] is None and row["deck"] is None
    # every row has every column, so a listing never meets a missing key
    assert len({frozenset(r) for r in rows}) == 1
