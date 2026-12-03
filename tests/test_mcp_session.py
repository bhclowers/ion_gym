"""The MCP server end to end, through the SDK's in-process client.

  * a session driven by tool calls: load, edit, undo, solve, fly (a job,
    with a bounded wait and job_status), statistics, a figure (an HTML
    file and a summary), the field's cuts written as a CSV file,
    resources;
  * a refusal is a tool error carrying the refusal; a path outside the
    allowed folders, or a write into the shipped examples, is refused by
    name; a read-only server has no effect tools;
  * acceptance (design note section 1, items 2 and 3) on the four W0
    routes, as toy decks: the session's exported script, replayed by
    `ion-gym run`, gives the same flight and the same statistics as the
    MCP session.
Sessions solve and fly toy decks (tests/support/toy_decks.py) written to
the test's own folder, which the backend allows; the shipped einzel is
only read (the examples listing, and a deck loaded at server start).
"""
import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402

from ion_gym.mcp import tools as T  # noqa: E402
from ion_gym.mcp.server import Backend, build_server  # noqa: E402
from tests.support import toy_decks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
EINZEL = str(EX / "einzel_round_r-z.json")
DECKS = ["rz", "rz_rf", "planar_rf", "xyz_stl_rf"]
# a bound on any wait for a job; the toy decks solve and fly in seconds
SOLVE_WAIT_S = 300


def _session(backend, body):
    """Run `body(client)` against `backend` through the in-process
    client; returns what body returns."""
    from mcp import Client

    async def main():
        async with Client(build_server(backend)) as client:
            return await body(client)

    return anyio.run(main)


async def _call(client, name, args=None, **kw):
    """(ok, data): the tool's JSON result, or its error text."""
    r = await client.call_tool(name, args or {}, **kw)
    text = r.content[0].text
    return (False, text) if r.is_error else (True, json.loads(text))


async def _ok(client, name, args=None, **kw):
    ok, out = await _call(client, name, args, **kw)
    assert ok, f"{name} failed: {out}"
    return out


async def _until_done(client, out, timeout=SOLVE_WAIT_S):
    """A job tool's result once its job ended (polling job_status)."""
    with anyio.fail_after(timeout):
        while out["status"] == "running":
            await anyio.sleep(0.2)
            out = await _ok(client, "job_status")
    return out


@pytest.fixture
def backend(tmp_path):
    return Backend(figure_dir=tmp_path / "figs", allow_dirs=(tmp_path,))


def test_a_session_through_tool_calls(backend, tmp_path):
    progress = []
    lens = str(toy_decks.write("rz", tmp_path / "decks"))

    async def body(c):
        listed = await c.list_tools()
        assert len(listed.tools) == len(backend.tools) == \
            len(backend.registry.names()) + len(T.SESSION_TOOLS)
        ok, err = await _call(c, "deck_validate")
        assert not ok and err.startswith("refused: deck.validate: no deck")

        assert (await _ok(c, "deck_load", {"path": lens}))["name"]
        await _ok(c, "source_set", {"n_ions": 4})
        state = await _ok(c, "session_state")
        assert state["can_undo"] and state["history_length"] == 2
        # an edit, undone

        async def deck_text():
            return (await c.read_resource(
                "ion-gym://session/deck")).contents[0].text

        before = await deck_text()
        await _ok(c, "drive_set_dc", {"electrode": "centre", "volts": 60.0})
        assert await deck_text() != before
        undo = await _ok(c, "session_undo")        # says what it changed
        assert undo["n_changes"] == 1 and undo["changes"][0]["before"] == 60.0
        assert await deck_text() == before
        shown = await _ok(c, "deck_show", {"section": "source"})
        assert shown["value"]["n_ions"] == 4

        solved = await _until_done(c, await _ok(
            c, "field_solve", {"wait_s": SOLVE_WAIT_S}))
        assert solved["status"] == "done" and solved["result"]["n_ions"] == 4
        assert solved["result"]["field_source"] in ("session", "cache",
                                                    "solved", "built")

        async def on_progress(p, total, message):
            progress.append((p, total, message))

        flown = await _until_done(c, await _ok(
            c, "fly_run", {"wait_s": 0}, progress_callback=on_progress))
        assert flown["status"] == "done"
        r = flown["result"]
        assert r["flown"] == r["total"] == 4 and sum(
            r["fate_counts"].values()) == 4

        assert set(r["fate_names"]) == set(r["fate_counts"])
        stats = await _ok(c, "analysis_stats")
        assert stats["all"] and stats["units"]["tof_mean"] == "us"
        assert "by_mass_note" in stats            # the lens has one mass
        plot = await _ok(c, "analysis_plot", {"x": "x", "y": "y"})
        page = Path(plot["figure_file"])
        assert page.is_file() and page.parent == backend.figure_dir
        assert "y vs x" in plot["figure_summary"]["title"]
        # the hot-spot map leaves a PNG to open (the static renderer, at its
        # opening frame, light), with the engine's summary and note; a
        # capture asked for is written the same way, never "<n bytes>"
        hot = await _ok(c, "analysis_hotspots", {"threshold_ev": 0.0})
        png = Path(hot["figure_file"])
        assert png.is_file() and png.parent == backend.figure_dir
        assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert "light theme" in " ".join(hot["figure_drawn"])
        assert hot["summary"].startswith(f"{hot['n_hot']:,} hot cells of ")
        assert hot["note"].startswith("Each cell: the highest kinetic energy")
        assert not {"picture", "picture_args"} & set(hot)
        cap = await _ok(c, "analysis_hotspots", {"threshold_ev": 0.0,
                                                 "capture": {
                                                     "frame": hot["map"]["open_frame"],
                                                     "theme": "dark"}})
        shot = Path(cap["figure_file"])
        assert shot.is_file() and shot != png and "data" not in cap
        assert "dark theme" in " ".join(cap["figure_drawn"])
        # queries are not recorded; the solve and the flight are
        script = (await _ok(c, "session_export_script"))["script"]
        assert [s["cmd"] for s in script] == [
            "deck.load", "source.set", "drive.set_dc", "session.undo",
            "field.solve", "fly.run"]
        # view.field's CSV over MCP: written to the figure folder under its
        # own name and ending, its path and size returned, never "<n
        # bytes>"; view_field_export writes it where asked, inside the
        # allowed folders
        got = await _ok(c, "view_field", {"csv": True})
        assert "data" not in got
        csv = Path(got["file"])
        assert csv.is_file() and csv.suffix == ".csv"
        assert csv.parent == png.parent
        assert csv.stat().st_size == got["file_bytes"] == got["n_bytes"]
        assert csv.read_text().splitlines()[0]
        out = tmp_path / "cuts.csv"
        wrote = await _ok(c, "view_field_export", {"path": str(out)})
        assert wrote["path"] == str(out.resolve())
        assert out.stat().st_size == wrote["n_bytes"] == got["n_bytes"]
        ok, err = await _call(c, "view_field_export",
                              {"path": str(EX / "cuts.csv")})
        assert not ok and "read-only" in err
        ok, err = await _call(c, "view_field_export", {"path": "/cuts.csv"})
        assert not ok and "outside the allowed folders" in err

        # refusals arrive as tool errors carrying the refusal
        ok, err = await _call(c, "drive_set_dc", {"electrode": "nope",
                                                  "volts": 1.0})
        assert not ok and err.startswith("refused: drive.set_dc")
        ok, err = await _call(c, "deck_load", {"path": "/etc/hosts"})
        assert not ok and "outside the allowed folders" in err
        # a file the deck names inside its own JSON is confined too (this
        # repository's pyproject.toml lies outside the allowed folders)
        named = toy_decks.deck("rz")
        named["source"]["births_file"] = str(ROOT / "pyproject.toml")
        ok, err = await _call(c, "deck_load_json",
                              {"text": json.dumps(named)})
        assert not ok and err.startswith("refused: deck.load_json") and \
            "source.births_file" in err and "outside the allowed" in err
        ok, err = await _call(c, "run_save",
                              {"path": str(EX / "x.traj.npz")})
        assert not ok and "read-only" in err
        # a cache key names an entry, never a path (a scratch folder here)
        victim = tmp_path / "victim"
        victim.mkdir()
        (victim / "kept.txt").write_text("x", encoding="utf-8")
        for key in (str(victim), "../victim"):
            ok, err = await _call(c, "cache_remove", {"keys": [key]})
            assert not ok and "is not a cache entry key" in err
        assert (victim / "kept.txt").exists()
        ok, err = await _call(c, "fly_run", {"wait_s": -1})
        assert not ok and "wait_s" in err
        ok, err = await _call(c, "no_such_tool")
        assert not ok and "no such tool" in err

        ex = json.loads((await c.read_resource(
            "ion-gym://examples")).contents[0].text)
        assert any(e["path"] == EINZEL for e in ex)
        return True

    assert _session(backend, body)
    for p, total, _msg in progress:
        assert total is None or p <= total


def test_read_only_server_has_no_effect_tools(tmp_path):
    b = Backend(read_only=True, figure_dir=tmp_path)

    async def body(c):
        names = {t.name for t in (await c.list_tools()).tools}
        assert "cache_clear" not in names and "run_save" not in names
        assert "fly_run" in names and "deck_load" in names
        ok, err = await _call(c, "cache_clear")
        assert not ok and "--read-only" in err
        return True

    assert _session(b, body)


def test_ion_gym_mcp_serves_over_stdio(tmp_path):
    # the command a client launches: a subprocess speaking JSON-RPC on
    # its stdin and stdout, with a deck loaded at start
    import sys

    from mcp import Client, StdioServerParameters
    params = StdioServerParameters(
        command=sys.executable, cwd=str(ROOT),
        args=["-m", "ion_gym", "mcp", "--deck", EINZEL, "--read-only",
              "--figure-dir", str(tmp_path),
              # no prewarm: it would compile kernels in this test
              # (test_engine_prewarm covers the start)
              "--no-prewarm"])

    async def main():
        async with Client(params) as c:
            names = {t.name for t in (await c.list_tools()).tools}
            state = await _ok(c, "session_state")
            return names, state

    names, state = anyio.run(main)
    assert "fly_run" in names and "run_save" not in names
    assert state["deck"] and state["read_only"] is True
    assert state["history_length"] == 1          # the deck.load at start


def _stats_text(d):
    """Statistics compared as sorted JSON after the same shaping."""
    return json.dumps(T.plain(d), sort_keys=True)


@pytest.mark.parametrize("deck", DECKS)
def test_acceptance_mcp_session_replays_with_ion_gym_run(deck, backend,
                                                         tmp_path):
    from ion_gym.cli import main

    path = str(toy_decks.write(deck, tmp_path / "decks"))

    async def body(c):
        await _ok(c, "deck_load", {"path": path})
        await _ok(c, "source_set", {"n_ions": 3})
        await _until_done(c, await _ok(c, "field_solve",
                                       {"wait_s": SOLVE_WAIT_S}))
        flown = await _until_done(c, await _ok(c, "fly_run",
                                               {"wait_s": SOLVE_WAIT_S}))
        stats = await _ok(c, "analysis_stats")
        script = (await _ok(c, "session_export_script"))["script"]
        return flown["result"], stats, script

    flight, stats, script = _session(backend, body)
    # n_ions is per declared species: every ion flew, none was stopped
    assert flight["flown"] == flight["total"] >= 3 and not flight["stopped"]

    # the same script, replayed headless by the CLI, plus the same query
    path, out = tmp_path / "script.json", tmp_path / "out.json"
    path.write_text(json.dumps(script + [{"cmd": "analysis.stats",
                                          "args": {}}]), encoding="utf-8")
    assert main(["run", str(path), "--out", str(out)]) == 0
    results = json.loads(out.read_text(encoding="utf-8"))
    by_cmd = {r["cmd"]: r["result"] for r in results}
    replayed = by_cmd["fly.run"]
    for k in ("seed", "total", "flown", "stopped", "fate_counts", "ions",
              "name"):
        assert T.plain(replayed[k]) == flight[k], k
    assert _stats_text(by_cmd["analysis.stats"]) == _stats_text(stats)
