"""T11, the viewport's all-examples check (slow): every shipped deck
(deck.examples) loads and goes through view.scene with source 'preview':
it draws, stamped PREVIEW, with every disabled view stating its reason, or
it refuses by name. Reads and preview rasters only: no deck is solved or
flown (the session holds no build afterwards). The session is confined as
a server's is by default (engine.confine.Confinement.default), so every
shipped deck, and every file it names, loads through the web and MCP
routes.
"""
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.confine import Confinement

pytestmark = pytest.mark.slow


def _examples():
    """Every shipped deck: the ones deck.examples offers, and the ones it
    holds back (_ui_hidden: shipped for notebooks and tests, so they must
    draw too)."""
    out = Session().call("deck.examples", {})
    root = out["root"]
    return ([d for d in out["decks"] if "problem" not in d]
            + [dict(rel=rel, path=f"{root}/{rel}") for rel in out["hidden"]])


@pytest.mark.parametrize("deck", _examples(), ids=lambda d: d["rel"])
def test_T11_every_shipped_deck_draws_or_refuses_by_name(deck):
    s = Session()
    s.allowed = Confinement.default()
    s.execute("deck.load", {"path": deck["path"]})
    try:
        r = s.call("view.scene", {"source": "preview"})
    except CommandRefused as e:
        # a refusal is an answer when it says what did not line up
        assert str(e).startswith("view.scene: ") and len(str(e)) > 30
        assert s.build is None
        return
    assert s.build is None
    assert r["source"] == "preview" and r["stamp"] == "PREVIEW"
    assert r["pitch_mm"] >= r["solve_pitch_mm"]
    assert (r["banner"] is None) == (r["pitch_mm"] == r["solve_pitch_mm"])
    drawn = [v for v in r["views"] if v["enabled"]]
    assert drawn, "no view draws"
    for v in r["views"]:
        assert v["enabled"] or v["reason"], v["id"]
        if v["enabled"] and v["kind"] != "3d":
            assert v["id"] in r["sections"]
    if any(v["kind"] == "3d" for v in drawn):
        m = r["mesh3d"]
        n = len(m["index"])
        assert n <= 400_000 or (r["pooled"] and "over" in r["pooled"]["note"])
