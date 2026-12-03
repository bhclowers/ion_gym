"""The record RAM budget: a session setting (session.set_options
record_budget_gb, which the MCP server exposes as session_set_options) and
a start option of both servers (--record-budget-gb).

Pinned here:
  * session.set_options takes a positive, finite budget in GB and reports
    it, with the ceiling in force, in its result and in the session
    state; it refuses zero, a negative, NaN, infinity and a non-number in
    the engine's words and then changes no setting;
  * a flight whose trajectory record is past the budget is refused before
    anything is built, the refusal naming the budget in force, also when
    the deck was built under a larger budget (a build is not reused
    across a budget change), and naming the session's way to take it
    deliberately (build_run itself names its own argument);
  * `ion-gym ui` and `ion-gym mcp` start their session with the budget
    given, and refuse a bad one with exit status 2 and the engine's
    reason, before serving.
Toy decks only (tests/support/toy_decks.py): one toy solve; nothing flies
(the refusal comes first). No server opens a real port or stdio.
"""
import pytest

from ion_gym import cli
from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.dispatch import Dispatcher
from tests.support import toy_decks

# a budget the toy r-z deck's record (about 2e-4 GB) is past
TINY_GB = 0.0001


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("ION_GYM_FIELDS", str(tmp_path / "fields"))
    monkeypatch.setenv("ION_GYM_TRAJECTORIES", str(tmp_path / "traj"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def _loaded(iso):
    s = Session()
    d = Dispatcher(s)
    d.run("deck.load", {"path": str(toy_decks.write("rz", iso))})
    return s, d


def test_set_options_sets_reports_and_refuses_the_budget(iso):
    s, d = _loaded(iso)
    r = d.run("session.set_options", {"record_budget_gb": 0.5})
    assert r["changed"] == ["record_budget_gb"]
    assert s.build_options["record_budget_gb"] == 0.5
    opts = s.state()["options"]
    ceiling = opts["record_ceiling"]
    assert opts["record_budget_gb"] == 0.5 == r["options"]["record_budget_gb"]
    assert (ceiling["refuse_gb"], ceiling["warn_gb"]) == (0.5, 0.25)
    assert ceiling["text"].startswith("budget: 0.5 GB declared for this "
                                      "session")
    assert "Record RAM ceiling — budget: 0.5 GB declared" in r["note"]
    for bad in (0, -1.0):
        with pytest.raises(CommandRefused, match="the record budget must be "
                                                 "a positive, finite number"):
            d.run("session.set_options", {"record_budget_gb": bad,
                                          "build_log": "verbose"})
    # not a finite number: the registry refuses it first, by name
    for bad in (float("nan"), float("inf")):
        with pytest.raises(CommandRefused, match="'record_budget_gb' .Record "
                                                 "RAM budget. must be finite"):
            d.run("session.set_options", {"record_budget_gb": bad,
                                          "build_log": "verbose"})
    with pytest.raises(CommandRefused, match="must be a number"):
        d.run("session.set_options", {"record_budget_gb": "lots"})
    # a refused call set nothing
    assert s.build_options == dict(verbose=False, record_budget_gb=0.5)


def test_a_flight_past_the_budget_is_refused_naming_it(iso):
    s, d = _loaded(iso)
    d.run("source.set_seed", {"seed": 7})
    s.execute("field.solve", {})            # built under the machine's budget
    d.run("session.set_options", {"record_budget_gb": TINY_GB})
    with pytest.raises(MemoryError) as refused:
        s.execute("fly.run", {"workers": 1})
    text = str(refused.value)
    assert text.startswith("trajectory record too large")
    assert f"budget: {TINY_GB:g} GB declared" in text
    assert "Nothing was built" in text and not s.runs
    # the lever named is the session's own, not build_run's argument; a
    # script calling build_run itself is told its argument
    from ion_gym.physics.sim_build import RecordTooLarge, build_run
    assert text.endswith("raise the session's Record RAM budget: "
                         "session.set_options record_budget_gb=<GB>, or "
                         "start the server with --record-budget-gb <GB>.")
    assert "build_run" not in text
    with pytest.raises(RecordTooLarge) as direct:
        build_run(s.spec, record_budget_gb=TINY_GB)
    assert direct.value.reason == refused.value.reason
    assert str(direct.value).endswith(
        "pass build_run(..., record_budget_gb=<GB>).")


def test_servers_start_with_the_budget_and_refuse_a_bad_one(iso, monkeypatch,
                                                            capsys):
    pytest.importorskip("starlette")
    uvicorn = pytest.importorskip("uvicorn")
    budgets = []
    # uvicorn's serve loop, replaced: it records the session's budget and
    # returns, which ends serve() as an interrupt would
    monkeypatch.setattr(
        uvicorn.Server, "run", lambda self, sockets=None: budgets.append(
            self.config.app.state.backend.session.build_options[
                "record_budget_gb"]))
    assert cli.main(["ui", "--no-browser", "--no-prewarm",
                     "--record-budget-gb", "2.5"]) == 0
    assert budgets == [2.5]
    assert cli.main(["ui", "--no-browser", "--no-prewarm",
                     "--record-budget-gb", "-1"]) == cli.USAGE_ERROR
    err = capsys.readouterr().err
    assert ("cannot start the web server: session.set_options: the record "
            "budget must be a positive, finite number" in err)

    pytest.importorskip("mcp")
    from ion_gym.mcp import server as S
    monkeypatch.setattr(
        S, "serve_stdio", lambda backend, prewarm: budgets.append(
            backend.session_state()["options"]["record_budget_gb"]))
    figs = str(iso / "figs")
    assert cli.main(["mcp", "--figure-dir", figs, "--record-budget-gb",
                     "3"]) == 0
    assert budgets == [2.5, 3.0]
    assert cli.main(["mcp", "--figure-dir", figs, "--record-budget-gb",
                     "0"]) == cli.USAGE_ERROR
    assert ("cannot start the MCP server: session.set_options: the record "
            "budget must be a positive, finite number"
            in capsys.readouterr().err)
