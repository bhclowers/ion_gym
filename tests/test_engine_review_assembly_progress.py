"""assembly.fly's progress reaches the dispatcher, and a stop while a
stage solves is a stop, not a failure.

The assembly command had its own Progress class whose words were in
.what, which Dispatcher.progress (reading .note) dropped; and only
JobStopped counted as a stop, so stopping a stage's solve (the core's
SolveInterrupted) set the assembly's fly_error and showed Fly failed. Now
it uses the engine's jobs.Progress, and every interrupt jobs.run_job calls
a stop is one here too. The stage build is replaced by a stand-in that
reads the progress, stops the job and raises the solver's interrupt, so
nothing is solved. Toy one-stage assembly (tests/support/toy_decks.py).
"""
from ion_gym.engine import Session
from ion_gym.engine import assembly as A
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.physics.multigrid3d import SolveInterrupted
from tests.support import toy_decks


def test_progress_note_and_a_stopped_stage_solve(tmp_path, monkeypatch):
    s = Session()
    s.execute("assembly.load",
              {"path": str(toy_decks.write_assembly(tmp_path))})
    d = Dispatcher(s)
    seen = {}

    def stand_in(session, name, command):
        seen["progress"] = d.progress(session.job)
        session.job.stop("stopped by the test")
        raise SolveInterrupted(f"{name}: solve stopped")

    monkeypatch.setattr(A, "ensure_stage_build", stand_in)
    job = d.submit("assembly.fly", {})
    job.join(120)
    assert seen["progress"]["note"] == "building stack"
    assert (seen["progress"]["done"], seen["progress"]["total"]) == (0, 1)
    assert job.status == "stopped", (job.status, job.error)
    assert s.assembly.held.fly_error is None
    assert s.state()["assembly"]["pipeline"]["fly"]["status"] != "failed"
