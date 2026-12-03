"""A new deck closes the open assembly and starts every stage pending.

A single deck loaded over an open assembly (deck.load, deck.load_json,
field.open, ...) left the assembly open with the new deck as its live
stage, so assembly.save would have written that deck over the stage; and
a stage that had failed for the deck replaced stayed failed for the new
one. Now a deck that replaces the live one without an assembly of its own
closes the assembly (Undo reopens it), and PipelineState.new_deck resets
every stage that is not running to pending. Toy decks only; nothing is
solved.
"""
import json

from ion_gym.engine import Session
from ion_gym.engine.pipeline import Stage
from tests.support import toy_decks


def test_a_single_deck_closes_the_open_assembly_and_undo_reopens_it(
        tmp_path):
    s = Session()
    s.execute("assembly.load",
              {"path": str(toy_decks.write_assembly(tmp_path))})
    assert s.state()["assembly"]["editing"] == "stack"
    s.execute("deck.load_json",
              {"text": json.dumps(toy_decks.deck("planar_rf"))})
    assert s.assembly is None and s.state()["assembly"] is None
    assert s.spec.name == "toy planar RF quadrupole"
    s.undo()
    assert s.state()["assembly"]["editing"] == "stack"
    # an assembly loaded over an assembly stays open (it is the new one)
    s.execute("assembly.load",
              {"path": str(toy_decks.write_assembly(tmp_path, name="b.json"))})
    assert s.assembly is not None and s.assembly.path.endswith("b.json")


def test_a_failed_stage_does_not_survive_a_new_deck():
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(toy_decks.deck("rz"))})
    s.pipeline.mark_failed(Stage.RASTER, "the old deck's raster failure")
    s.pipeline.refresh(s.spec)
    assert s.state()["pipeline"]["raster"]["status"] == "failed"
    s.execute("deck.load_json",
              {"text": json.dumps(toy_decks.deck("planar_rf"))})
    raster = s.state()["pipeline"]["raster"]
    assert raster == dict(status="pending", reason="not yet computed")
