"""The startup prewarm (engine.prewarm) on the servers.

Pinned here:
  * `ion-gym ui` and `ion-gym mcp` start the prewarm on a daemon thread
    as they begin to serve and do not wait for it: the server is serving
    while the prewarm still runs; the MCP server starts it only once the
    protocol holds stdout; --no-prewarm leaves it out;
  * the prewarm says when it starts and how long it took, tagged as the
    output source "prewarm"; a failing prewarm returns False and reports
    itself on stderr (a WARNING line naming the exception, then the
    traceback) instead of raising into its thread.
Nothing is compiled: the prewarm is a stub in the server tests, and its
build is a stub in the last one. No server opens a real port or stdio.
"""
import contextlib
import threading

import pytest

from ion_gym import cli
from ion_gym.engine import prewarm as P

# how long a test waits for a prewarm it expects (s); one it does not
# expect is given NOT_EXPECTED_S to show up before the test says it did not
EXPECTED_S = 10.0
NOT_EXPECTED_S = 0.5


class StubPrewarm:
    """Stands in for engine.prewarm.prewarm: records the thread it ran on
    (and what `probe` says at that moment) and holds that thread until
    released, so a test can see the server serving while it runs."""

    def __init__(self, probe=lambda: None):
        self.probe = probe
        self.calls = []
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, verbose=True):
        t = threading.current_thread()
        self.calls.append((t.name, t.daemon, self.probe()))
        self.started.set()
        self.release.wait(EXPECTED_S)
        return True

    def serving(self, expected: bool) -> bool:
        """Called where the server begins to serve: True when the prewarm
        has started and is still running. Releases it."""
        ran = self.started.wait(EXPECTED_S if expected else NOT_EXPECTED_S)
        running = ran and not self.release.is_set()
        self.release.set()
        return running


@pytest.fixture
def own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    return tmp_path


@pytest.mark.parametrize("flags,expected", [([], True),
                                            (["--no-prewarm"], False)])
def test_ui_starts_the_prewarm_in_the_background(flags, expected, own_cache,
                                                 monkeypatch):
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    stub = StubPrewarm()
    monkeypatch.setattr(P, "prewarm", stub)
    served = []
    # uvicorn's serve loop, replaced: it records what it found and returns,
    # which ends serve() as an interrupt would
    monkeypatch.setattr(uvicorn.Server, "run",
                        lambda self, sockets=None:
                        served.append(stub.serving(expected)))
    assert cli.main(["ui", "--no-browser", "--port", "0", *flags]) == 0
    assert served == [expected]
    assert stub.calls == ([(P.THREAD_NAME, True, None)] if expected else [])


@pytest.mark.parametrize("flags,expected", [([], True),
                                            (["--no-prewarm"], False)])
def test_mcp_starts_the_prewarm_once_it_holds_stdout(flags, expected,
                                                     own_cache, monkeypatch):
    pytest.importorskip("mcp")
    import anyio
    import mcp.server.stdio as stdio

    from ion_gym.mcp import server as S
    holding = []
    stub = StubPrewarm(probe=lambda: holding[-1] if holding else None)
    monkeypatch.setattr(P, "prewarm", stub)
    served = []

    @contextlib.asynccontextmanager
    async def fake_stdio_server():
        # the SDK's stdio_server, which points fd 1 at stderr while it is
        # held; here it only records that it is held
        holding.append("holding stdout")
        try:
            yield None, None
        finally:
            holding.append("released stdout")

    class FakeServer:
        def create_initialization_options(self):
            return None

        async def run(self, read, write, options):
            served.append(await anyio.to_thread.run_sync(stub.serving,
                                                         expected))

    monkeypatch.setattr(stdio, "stdio_server", fake_stdio_server)
    monkeypatch.setattr(S, "build_server", lambda backend: FakeServer())
    assert cli.main(["mcp", "--figure-dir", str(own_cache / "figs"),
                     *flags]) == 0
    assert served == [expected]
    assert stub.calls == ([(P.THREAD_NAME, True, "holding stdout")]
                          if expected else [])


def test_prewarm_says_when_it_starts_and_ends_and_reports_a_failure(
        monkeypatch, capsys):
    from ion_gym.io.telemetry import current_output_source
    from ion_gym.physics import sim_build
    sources = []

    def built(spec, verbose=False):
        sources.append(current_output_source())
        return None, (lambda i: None), [], []

    monkeypatch.setattr(sim_build, "build_run", built)
    assert P.prewarm() is True
    err = capsys.readouterr().err
    assert "[prewarm] compiling the r-z flight kernels" in err
    assert "[prewarm] r-z kernels compiled + plotly loaded in " in err
    assert sources == [P.SOURCE]

    def broken(spec, verbose=False):
        raise RuntimeError("no compiler today")

    monkeypatch.setattr(sim_build, "build_run", broken)
    assert P.prewarm() is False
    err = capsys.readouterr().err
    assert ("WARNING [prewarm] FAILED after " in err
            and "(RuntimeError: no compiler today)" in err)
    assert "Traceback (most recent call last)" in err
