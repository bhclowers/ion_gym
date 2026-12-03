"""Naming species by mass or m/z (the label_mode choice), on the toy r-z
lens of tests/support/toy_decks.py flown once at charge 2+ with two
masses, so the two modes read differently.

  L1  every command that names a species takes label_mode with the
      engine's default (DEFAULT_ION_LABEL) and each mode's name
      (ion_mode_noun) as its choice label;
  L2  analysis.stats names each per_mz row (ion_label with the deck's
      charge) and the column (ion_mode_noun), as stats_markdown does; the
      numbers do not change with the mode; a mode not offered refuses;
  L3  view.ion names the picked ion's species in label_mode;
  L4  deck.choices masses carries each mass's label in every mode,
      parallel to values, and empty lists with no run;
  L5  view.capture's legend names each mass in label_mode with the
      charge the run flew;
  L6  analysis.impact's table names its species column from the mode
      (ion_mode_noun), as Stats does.
"""
import json

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.registry import REGISTRY
from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL, ION_LABEL_MODES,
                                          ion_label, ion_mode_noun)
from tests.support import toy_decks

MASSES = (100.0, 200.0)
CHARGE = 2
NAMING = ("view.paths", "view.density", "view.ion", "view.capture",
          "analysis.plot", "analysis.impact", "analysis.thermal",
          "analysis.hotspots", "analysis.stats")


@pytest.fixture(scope="module")
def flown():
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=4, seed=4, mz_list=list(MASSES), charge=CHARGE)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    s.execute("fly.run", {"workers": 1, "name": "r"})
    return s


def test_L1_label_mode_default_and_choice_labels():
    for name in NAMING:
        p = REGISTRY.json_schema(name)["properties"]["label_mode"]
        assert p["default"] == DEFAULT_ION_LABEL, name
        assert p["x-choice-labels"] == {m: ion_mode_noun(m)
                                        for m in ION_LABEL_MODES}, name


def test_L2_stats_name_each_species_in_the_mode(flown):
    by_mass = flown.call("analysis.stats", {})
    by_mz = flown.call("analysis.stats", {"label_mode": "m/z"})
    assert by_mass["species_heading"] == "mass (Da)"
    assert by_mz["species_heading"] == "m/z"
    rows = by_mz["all"]["per_mz"]
    assert rows, "the toy flight transmitted no ion"
    for mode, out in (("mass", by_mass), ("m/z", by_mz)):
        for row in out["all"]["per_mz"]:
            assert row["label"] == ion_label(row["mz"], CHARGE, mode)
        for stats in out["by_mass"].values():
            for row in stats["per_mz"]:
                assert row["label"] == ion_label(row["mz"], CHARGE, mode)
    # text only: every number is the same in both modes
    strip = [{k: v for k, v in r.items() if k != "label"} for r in rows]
    assert strip == [{k: v for k, v in r.items() if k != "label"}
                     for r in by_mass["all"]["per_mz"]]
    with pytest.raises(CommandRefused, match="must be one of"):
        flown.call("analysis.stats", {"label_mode": "charge"})


def test_L3_the_ion_card_names_its_species_in_the_mode(flown):
    res = flown.runs[flown.active].results[0]
    mass = float(res.summary["mz"])
    card = flown.call("view.ion", {"ion": res.index})
    assert card["species"] == ion_label(mass, CHARGE, "mass")
    card = flown.call("view.ion", {"ion": res.index, "label_mode": "m/z"})
    assert card["species"] == ion_label(mass, CHARGE, "m/z")
    assert card["species"] in card["status"]


def test_L4_the_masses_choices_carry_both_modes_labels(flown):
    src = flown.call("deck.choices", {})["sources"]["masses"]
    assert set(src["mode_labels"]) == set(ION_LABEL_MODES)
    for mode in ION_LABEL_MODES:
        assert src["mode_labels"][mode] == [
            ion_label(float(k), CHARGE, mode) for k in src["values"]]
    empty = Session().call("deck.choices", {})["sources"]["masses"]
    assert empty["values"] == [] and empty["mode_labels"] == {
        m: [] for m in ION_LABEL_MODES}


def test_L5_the_capture_legend_names_masses_in_the_mode(flown, tmp_path,
                                                        monkeypatch):
    from ion_gym.viz import viz_core
    drawn = []
    real = viz_core.render_mpl

    def spy(*a, **k):
        fig = real(*a, **k)
        drawn.append([t.get_text() for leg in fig.legends
                      for t in leg.get_texts()])
        return fig
    monkeypatch.setattr(viz_core, "render_mpl", spy)
    for mode in ION_LABEL_MODES:
        flown.call("view.capture", {"label_mode": mode, "path": str(
            tmp_path / f"capture_{mode.replace('/', '')}.png")})
        want = [ion_label(m, CHARGE, mode) for m in MASSES]
        assert [t for t in drawn[-1] if t in want] == want, drawn[-1]


def test_L6_the_impact_table_names_its_species_column_in_the_mode(flown):
    """Impact's species column is named as Stats names its own
    (ion_mode_noun), so m/z labels never sit under 'Mass'."""
    for mode in ION_LABEL_MODES:
        out = flown.call("analysis.impact", {"label_mode": mode})
        assert out["hits"], "the toy flight reached no surface"
        (table,) = out["tables"]
        (col,) = [c for c in table["columns"] if c["key"] == "mz"]
        assert col["label"] == ion_mode_noun(mode)
        assert col["unit"] is None
        assert set(table["data"]["mz"]) <= {ion_label(m, CHARGE, mode)
                                            for m in MASSES}
