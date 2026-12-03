"""Undo and redo refuse while a job runs, as a deck edit does.

session.undo and session.redo were not deck edits to the job guard, so
either could swap the deck under a running solve or flight, which then
stamped the swapped deck with its own build. Both refuse now, from a
command or called directly, naming the job; the job's own thread may
still change the deck. No build: the job is a stand-in whose thread is
the one named. The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import json
import threading

import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.jobs import Job
from tests.support import toy_decks


def _edited():
    """A session with the toy lens loaded and one edit to undo, and one
    undone edit to redo."""
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(toy_decks.deck("rz"))})
    s.execute("source.set", {"n_ions": 3})
    s.execute("source.set", {"n_ions": 4})
    s.undo()
    assert s.spec.source.n_ions == 3 and s.can_undo and s.can_redo
    return s


@pytest.mark.parametrize("cmd", ["session.undo", "session.redo"])
def test_undo_and_redo_refuse_while_a_job_runs(cmd):
    s = _edited()
    s.job = Job("field.solve", {})          # running; its thread is not this
    try:
        with pytest.raises(CommandRefused,
                           match="field.solve is running; the deck cannot "
                                 "change under it"):
            s.execute(cmd, {})
        step = s.undo if cmd == "session.undo" else s.redo
        with pytest.raises(CommandRefused, match="field.solve is running"):
            step()
    finally:
        s.job = None
    # nothing moved: the deck, the stacks and the history are as they were
    assert s.spec.source.n_ions == 3 and s.can_undo and s.can_redo
    assert [h["cmd"] for h in s.history] == ["deck.load_json", "source.set",
                                             "source.set"]


def test_the_jobs_own_thread_may_undo():
    s = _edited()
    job = Job("fly.run", {})
    done = {}

    def body():
        done["out"] = s.execute("session.undo", {})

    job._thread = threading.Thread(target=body)
    s.job = job
    try:
        job._thread.start()
        job._thread.join(60)
    finally:
        s.job = None
    assert done["out"]["n_changes"] >= 1
    assert s.spec.source.n_ions == toy_decks.deck("rz")["source"]["n_ions"]
