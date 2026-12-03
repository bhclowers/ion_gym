"""The MCP server's life belongs to its client: when the client goes away
(its end of stdin closes), the server exits, at once and cleanly, even
with a flight running. A job runs on a daemon thread, so it cannot hold
the process open; its unsaved results are lost with the process, as they
are when any front end is closed. The server closes its session as it
stops, so the memory log's thread has ended by then.
The deck is the toy r-z lens (tests/support/toy_decks.py).
"""
import subprocess
import sys
import time

import pytest

pytest.importorskip("mcp")

from tests.support import toy_decks  # noqa: E402

# a server process with a long flight running, serving MCP over stdio; it
# prints FLYING once ions are in flight (on stderr: stdout is the protocol)
SERVER = """
import sys, time
from ion_gym.mcp.server import Backend, serve_stdio
b = Backend(deck={deck!r})
b.dispatch.run("source.set", {{"n_ions": 200000}})
# a 0.1 ns step makes the toy flight minutes long, far past the 30 s the
# test allows for the exit, so a job that held the process open would fail
b.dispatch.run("integration.set", {{"rec_every": 4000, "dt_ns": 0.1}})
job = b.dispatch.submit("fly.run", {{"workers": 1, "keep_traj": False,
                                     "check_every": 5}})
b.dispatch.run("session.set_options", {{"memory_log": "on"}})
while not (job.latest is not None and getattr(job.latest, "done", 0)):
    if job.done:
        sys.exit(f"the flight ended early: {{job.status}} {{job.error}}")
    time.sleep(0.02)
print("FLYING", file=sys.stderr, flush=True)
serve_stdio(b)
print(f"SERVED memory log running: {{b.session.diag.memory_log_on}}",
      file=sys.stderr, flush=True)
"""


def test_closing_stdin_ends_the_server_mid_flight(tmp_path):
    code = SERVER.format(deck=str(toy_decks.write("rz", tmp_path)))
    p = subprocess.Popen([sys.executable, "-c", code],
                         stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 300
        for line in p.stderr:
            if line.strip() == "FLYING":
                break
            assert time.monotonic() < deadline, "the flight did not start"
        else:
            pytest.fail(f"the server ended before flying (exit "
                        f"{p.wait(10)})")
        t0 = time.monotonic()
        p.stdin.close()                 # the client goes away
        assert p.wait(30) == 0
        assert time.monotonic() - t0 < 30
        assert "SERVED memory log running: False" in p.stderr.read()
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(10)
