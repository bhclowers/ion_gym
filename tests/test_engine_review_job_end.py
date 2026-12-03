"""A job reads done only once the session is free.

run_job set the job's final status before it cleared session.job, so a
client that saw job.done and submitted its next command at once could be
refused with "... is already running". Now session.job is cleared first:
at the moment the status leaves 'running', the session holds no job, and
the next submit is accepted with no join. Toy r-z lens, solved on a
temporary cache.
"""
import json

import pytest

from ion_gym.engine import Session
from ion_gym.engine import jobs as J
from tests.support import toy_decks


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def test_the_session_is_free_when_the_job_reads_done(iso, monkeypatch):
    seen = []

    class Watched(J.Job):
        """A job that notes, as its status is set, whether the session
        still holds a job."""

        @property
        def status(self):
            return self._status

        @status.setter
        def status(self, value):
            if value != J.RUNNING:
                seen.append((value, session.job))
            self._status = value

    monkeypatch.setattr(J, "Job", Watched)
    session = Session()
    session.execute("deck.load_json",
                    {"text": json.dumps(toy_decks.deck("rz"))})
    job = session.submit("field.solve", {})
    job.join(300)
    assert seen == [(J.DONE, None)]
    # the next command is accepted at once, with no wait on the thread
    nxt = session.submit("field.solve", {})
    nxt.join(300)
    assert nxt.status == J.DONE, (nxt.status, nxt.error)
