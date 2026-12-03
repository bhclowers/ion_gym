"""set_flight_conditions changes nothing when it refuses, and the
confinement report takes a deck whose RF is at zero amplitude as DC-only.

set_flight_conditions applied each condition as it went, so a refusal
part way through (an unknown source field after a voltage) left the
voltage changed. Now every condition is applied and checked on a copy
first, then applied to the spec in place. confinement_report decided
'has RF' from a positive frequency alone, so a group at zero amplitude
asked slowest_rf_period_us for a period it refuses to give; it now uses
SimSpec.active_rf_frequencies, the one rule. Toy decks only, flown on a
temporary cache.
"""
import json

import pytest

from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics.flight_conditions import (FlightConditionError,
                                               set_flight_conditions)
from tests.support import toy_decks


def _lens():
    return SimSpec.from_json(json.dumps(toy_decks.deck("rz")))


def test_a_refused_condition_leaves_the_spec_unchanged():
    spec = _lens()
    before = spec.to_json()
    with pytest.raises(FlightConditionError, match="no_such_key"):
        set_flight_conditions(spec, voltages={"entrance": 123.0},
                              ion={"no_such_key": 1}, show=False)
    assert spec.to_json() == before
    # accepted conditions still land on the spec passed, in place
    lines = set_flight_conditions(spec, voltages={"entrance": 123.0},
                                  show=False)
    entrance = next(e for e in spec.geometry.electrodes
                    if e.name == "entrance")
    assert entrance.dc == 123.0 and lines == ["V[entrance]: 0 -> 123 V"]


def test_confinement_report_on_rf_at_zero_amplitude(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.engine import Session
    from ion_gym.physics.traj_stats import confinement_report
    d = toy_decks.deck("planar_rf")
    for g in d["geometry"]["rf_groups"]:
        g["amplitude_v"] = 0.0
    d["source"]["seed"] = 2
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    assert s.spec.geometry.rf_groups[0].frequency_hz > 0
    s.execute("fly.run", {"workers": 1})
    rep = confinement_report(s.results, s.build.cols, s.spec)
    assert rep["rf_period_us"] is None and rep["n"] == 2
