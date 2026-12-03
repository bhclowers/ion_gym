"""A job's stop reaches the field solver only while the job is building.

The solver's stop event (physics.multigrid3d) is process-wide. A flight
job arms it during its build so a stop can end the solve; a stop that
arrives after the build (during the flight) must stop the flight alone
and leave the event clear. Left set, the next solve anywhere in the
process (a notebook, a script, another route) stopped before its first
electrode, with SolveInterrupted.
The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import time

from ion_gym.engine import Session
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.physics import multigrid3d
from tests.support import toy_decks


def test_stopping_a_flight_leaves_the_solver_stop_clear(tmp_path):
    s = Session()
    d = Dispatcher(s)
    d.run("deck.load", {"path": str(toy_decks.write("rz", tmp_path))})
    d.run("source.set", {"n_ions": 200000})
    # a sparse record keeps the planned trajectory store small (the engine
    # refuses a record over its memory budget)
    d.run("integration.set", {"rec_every": 4000})
    job = d.submit("fly.run", {})
    deadline = time.monotonic() + 120
    # wait until the build is over and ions are flying
    while not (job.latest is not None and getattr(job.latest, "done", 0)):
        assert not job.done, f"the flight ended early: {job.status}"
        assert time.monotonic() < deadline, "the flight did not start"
        time.sleep(0.02)
    assert d.stop("test")
    job.join(120)
    assert job.status == "stopped", (job.status, job.error)
    assert 0 < job.result["flown"] < 200000
    assert not multigrid3d.stop_event().is_set(), \
        "a stop during the flight left the solver's stop event set"
