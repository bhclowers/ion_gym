"""Engine jobs: field.solve and fly.run off the caller's thread, with
progress and stop.

Pinned here:
  * a submitted flight reports progress (with partial results), ends
    'done', and gives exactly the numbers the same command gives run
    synchronously;
  * a stopped flight ends 'stopped' and keeps the ions that flew, which
    analysis.stats accepts (the dashboard has always kept stopped runs);
  * a stopped solve ends 'stopped' through the core's own interrupt, keeps
    no build, and shows the failure on the raster stage;
  * one job at a time, and the deck cannot change under a running job;
  * a job's arguments refuse at submit (workers below 0 or above the
    machine's cores), and a worker thread that cannot start leaves no job.
The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import json
import threading

import pytest

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks


def _session(n_ions, seed=9):
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=n_ions, seed=seed)
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    return s


def test_submitted_flight_matches_the_synchronous_one():
    sync = _session(6)
    want = sync.execute("fly.run", {"workers": 2})
    s = _session(6)
    job = s.submit("fly.run", {"workers": 2, "check_every": 2})
    job.join(timeout=300)
    assert job.status == "done", job.error_tb
    assert job.latest is not None and job.latest.done == job.latest.total
    assert job.result["fate_counts"] == want["fate_counts"]
    assert s.job is None


def test_stopped_flight_keeps_the_ions_that_flew():
    # enough ions that the stop lands mid-flight on a fast machine
    s = _session(1000)
    s.execute("field.solve")                 # build first: the job only flies
    job = s.submit("fly.run", {"workers": 1, "check_every": 5})
    # stop after the first batch has reported (a stop before it flies
    # nothing at all, correctly)
    for _ in range(3000):
        if job.latest is not None or job.done:
            break
        threading.Event().wait(0.01)
    assert s.stop("test stop")
    job.join(timeout=300)
    assert job.status == "stopped", job.error_tb
    assert s.flight["stopped"] and s.flight["stop_reason"] == "test stop"
    assert 0 < s.flight["flown"] < s.flight["total"]
    stats = s.execute("analysis.stats")
    assert stats["all"]["n_total"] == s.flight["flown"]


def test_stopped_flight_replays_exactly_the_ions_that_flew():
    from ion_gym.engine.script import export_script, replay
    s = _session(1000)
    s.execute("field.solve")
    job = s.submit("fly.run", {"workers": 3, "check_every": 5})
    for _ in range(3000):
        if job.latest is not None or job.done:
            break
        threading.Event().wait(0.01)
    s.stop("test stop")
    job.join(timeout=300)
    assert job.status == "stopped", job.error_tb
    recorded = s.history[-1]["args"]["ions"]
    assert recorded and recorded[0][0] == 0
    flown = sorted(r.index for r in s.results)
    assert sum(b - a + 1 for a, b in recorded) == len(flown)
    stats = s.execute("analysis.stats")
    r, outs = replay(export_script(s))
    assert sorted(x.index for x in r.results) == flown
    assert outs[-2]["fate_counts"] == job.result["fate_counts"]
    assert json.dumps(outs[-1], sort_keys=True, default=str) == \
        json.dumps(stats, sort_keys=True, default=str)


def test_subset_flight_keeps_each_ions_own_mass():
    d = toy_decks.deck("rz")
    d["source"].update(n_ions=4, seed=3, mz_list=[100.0, 322.0])
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    out = s.execute("fly.run", {"ions": [[4, 7]], "workers": 2})
    assert [r.index for r in s.results] == [4, 5, 6, 7]
    assert out["flown"] == 4 and out["ions"] == [[4, 7]]
    st = s.execute("analysis.stats")
    assert st["by_mass"] == {}                # one mass among the flown
    masses = {round(m["mz"], 6) for m in st["all"]["per_mz"]}
    assert masses <= {322.0}


@pytest.mark.parametrize("ions,match", [
    ([[3, 2]], "runs backward"), ([[0, 9]], "goes past the last ion"),
    ([[0, 2], [2, 3]], "overlaps"), ([[0, "1"]], "integers"), ([], "no ion")])
def test_bad_ion_ranges_refused(ions, match):
    s = _session(4)
    with pytest.raises(CommandRefused, match=match):
        s.execute("fly.run", {"ions": ions, "workers": 1})


def test_job_arguments_refuse_at_submit_and_a_failed_start_leaves_no_job(
        monkeypatch):
    from ion_gym.engine import session as session_mod
    from ion_gym.physics.ensemble_driver import max_workers
    s = _session(4)
    # refused before the job is accepted, by name, with the range
    with pytest.raises(CommandRefused, match="'workers'.*at least 0"):
        s.submit("fly.run", {"workers": -1})
    with pytest.raises(CommandRefused, match=f"at most {max_workers()}, "
                                             f"this machine's logical cores"):
        s.submit("fly.run", {"workers": max_workers() + 1})
    assert s.job is None
    # a worker thread that cannot start leaves no job running

    class NoStart(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(session_mod.threading, "Thread", NoStart)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        s.submit("fly.run", {"workers": 1})
    assert s.job is None


def test_stopped_solve_ends_through_the_core_interrupt(monkeypatch):
    from ion_gym.physics import multigrid3d, sim_build
    entered = threading.Event()

    def slow_build(spec, **kw):
        entered.set()
        multigrid3d.stop_event().wait(timeout=60)
        raise multigrid3d.SolveInterrupted("stopped at a cycle boundary")

    monkeypatch.setattr(sim_build, "build_run", slow_build)
    s = _session(4)
    job = s.submit("field.solve", {"force": True})
    assert entered.wait(timeout=60)
    s.stop("test stop")
    job.join(timeout=60)
    assert job.status == "stopped"
    assert isinstance(job.error, multigrid3d.SolveInterrupted)
    assert s.build is None
    assert s.state()["pipeline"]["raster"]["status"] == "failed"


def test_one_job_at_a_time_and_no_deck_edits_under_it(monkeypatch):
    from ion_gym.physics import multigrid3d, sim_build
    entered = threading.Event()

    def slow_build(spec, **kw):
        entered.set()
        multigrid3d.stop_event().wait(timeout=60)
        raise multigrid3d.SolveInterrupted("stopped")

    monkeypatch.setattr(sim_build, "build_run", slow_build)
    s = _session(4)
    job = s.submit("field.solve", {"force": True})
    assert entered.wait(timeout=60)
    try:
        with pytest.raises(CommandRefused, match="already running"):
            s.submit("fly.run")
        with pytest.raises(CommandRefused, match="cannot change under it"):
            s.execute("drive.set_dc", {"electrode": "centre", "volts": 1.0})
    finally:
        s.stop("cleanup")
        job.join(timeout=60)
