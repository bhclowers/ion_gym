"""A replayed run seed on a random-mode deck (engine.runs.ensure_build over
physics.sim_build.build_run), on the toy r-z lens (tests/support/toy_decks).

Pinned here: the replayed seed reaches the build as build_run's seed, and
the live deck's source.seed stays null throughout, even while the build
runs (it was set in place for the build, where any reader of the session
saw a seeded deck); the build's births and per-ion seeds are those of the
same deck built at that seed; build_run refuses a seed other than a seeded
deck's own.
One toy solve; no flight.
"""
import json

import numpy as np
import pytest

from ion_gym.engine import Session
from ion_gym.io.sim_spec import SimSpec
from ion_gym.physics import sim_build
from ion_gym.physics.ion_envelope import per_ion
from tests.support import toy_decks


def _deck_text(seed):
    d = toy_decks.deck("rz")
    d["source"]["n_ions"] = 4
    d["source"]["seed"] = seed
    return json.dumps(d)


def test_a_replayed_seed_never_sets_the_decks_seed(monkeypatch):
    real = sim_build.build_run
    seen = []

    def spy(spec, **kw):
        seen.append((spec.source.seed, kw.get("seed")))
        return real(spec, **kw)

    monkeypatch.setattr(sim_build, "build_run", spy)
    s = Session()
    s.execute("deck.load_json", {"text": _deck_text(None)})
    s.execute("field.solve", {"seed": 1234})
    assert seen == [(None, 1234)]
    assert s.spec.source.seed is None and s.spec.source._drawn_seed == 1234
    assert s.build.seed == 1234

    seeded = SimSpec.from_json(_deck_text(1234))
    _model, _fly, _cols, births = real(seeded)
    assert np.array_equal(s.build.births, births)
    assert [per_ion(s.spec, i).seed for i in range(4)] == \
        [per_ion(seeded, i).seed for i in range(4)] == [1234, 1235, 1236, 1237]
    with pytest.raises(ValueError, match="states source.seed 1234"):
        real(SimSpec.from_json(_deck_text(1234)), seed=5)
