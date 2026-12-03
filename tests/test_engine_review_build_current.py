"""A build is reused only for the deck it was made for: the same JSON,
the same births file contents and the same solved field.

build_signature hashed the deck's JSON alone, so the same deck text in
another folder, beside another births file, reused the first folder's
build and births; build_is_current never compared the solved field's key.
Now the births file's bytes are in the build signature and in the
pipeline's Fly signature, and the build's field key must match the deck's.
Toy r-z lens only (tests/support/toy_decks.py), solved on a temporary
cache.
"""
import json

import pytest

from ion_gym.engine import Session
from ion_gym.engine.pipeline import Stage, signatures
from ion_gym.engine.runs import build_is_current
from ion_gym.io.births import write_births
from tests.support import toy_decks

V_MM_US = 4.39        # about 10 eV at m/z 100


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _deck_with_births(folder, r_mm):
    """The toy lens reading births.csv beside it, two ions at radius
    r_mm; the deck text is the same whatever r_mm is."""
    d = toy_decks.deck("rz")
    d["source"].update(distribution="file", births_file="births.csv",
                       n_ions=2, seed=3)
    folder.mkdir()
    write_births(folder / "births.csv",
                 [[1.0, 0.0, 0.0, V_MM_US, 0.0, 0.0, 0.0],
                  [1.0, r_mm, 0.0, V_MM_US, 0.0, 0.0, 0.0]])
    path = folder / "deck.json"
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def test_the_same_deck_beside_other_births_is_another_build(iso):
    a = _deck_with_births(iso / "a", 0.5)
    b = _deck_with_births(iso / "b", 1.0)
    assert a.read_text() == b.read_text()
    s = Session()
    s.execute("deck.load", {"path": str(a)})
    s.execute("field.solve", {})
    assert build_is_current(s)
    fly_a = signatures(s.spec)[Stage.FLY]
    s.execute("deck.load", {"path": str(b)})
    assert not build_is_current(s)
    assert signatures(s.spec)[Stage.FLY] != fly_a
    # the births file edited on disk moves both too
    s.execute("field.solve", {})
    assert build_is_current(s)
    write_births(b.parent / "births.csv",
                 [[1.0, 0.0, 0.0, V_MM_US, 0.0, 0.0, 0.0],
                  [1.0, 1.5, 0.0, V_MM_US, 0.0, 0.0, 0.0]], overwrite=True)
    assert not build_is_current(s)


def test_a_build_of_another_field_is_not_current(iso):
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(toy_decks.deck("rz"))})
    s.execute("field.solve", {})
    assert build_is_current(s)
    # the same deck JSON over another solved field (another folder's STL
    # meshes give the same text another key): the build is not reused
    s.build.field_key = "another field"
    assert not build_is_current(s)
