"""engine.dispatch: how every front end runs a command.

  * a query runs with Session.call (not recorded), anything else with
    Session.execute (recorded);
  * a job command is refused by run() and a plain command by submit();
  * submit checks the arguments before a job starts, so a mistake
    refuses at once and no job is left behind;
  * a flight's progress reports ions done of the total and the elapsed
    time; stop() answers whether a job was running.
The deck is the toy r-z lens (tests/support/toy_decks.py), loaded from a
file as a front end loads one.
"""
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.dispatch import Dispatcher
from tests.support import toy_decks


@pytest.fixture(scope="module")
def lens(tmp_path_factory):
    return str(toy_decks.write("rz", tmp_path_factory.mktemp("deck")))


def _dispatcher(lens):
    d = Dispatcher(Session())
    d.run("deck.load", {"path": lens})
    d.run("source.set", {"n_ions": 3})
    return d


def test_queries_are_not_recorded_and_edits_are(lens):
    d = _dispatcher(lens)
    n = len(d.session.history)
    assert d.run("deck.show", {"section": "source"})["value"]["n_ions"] == 3
    assert len(d.session.history) == n
    d.run("drive.set_dc", {"electrode": "centre", "volts": 50.0})
    assert d.session.history[-1]["cmd"] == "drive.set_dc"


def test_run_and_submit_refuse_the_other_kind(lens):
    d = _dispatcher(lens)
    with pytest.raises(CommandRefused, match="runs as a job"):
        d.run("fly.run", {})
    with pytest.raises(CommandRefused, match="is not a job"):
        d.submit("deck.show", {})


def test_submit_checks_arguments_before_a_job_starts(lens):
    d = _dispatcher(lens)
    with pytest.raises(CommandRefused, match="unknown argument"):
        d.submit("fly.run", {"nope": 1})
    assert d.session.job is None and d.current_job() is None
    assert d.stop() is False


def test_a_flight_reports_progress_and_ends(lens):
    d = _dispatcher(lens)
    job = d.submit("fly.run", {"workers": 1})
    job.join(120)
    assert job.done and job.status == "done", job.as_dict()
    assert d.current_job() is job
    p = d.progress()
    assert p["done"] == p["total"] == 3 and p["elapsed_s"] >= 0
