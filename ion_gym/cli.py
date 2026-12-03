"""
ion_gym command line.

Two equivalent spellings after `pip install -e .`:

    ion-gym ui                         # console script
    python -m ion_gym ui               # module form

Options:
    ion-gym --version                  # the installed ion_gym version
    ion-gym validate path/to/spec.json # check a deck, no GUI (exit 0/1/2)
    ion-gym run script.json --deck d.json  # replay engine commands headless
    ion-gym mcp --deck path/to/spec.json   # MCP server for an AI client
    ion-gym ui --no-browser            # web client; print its URL only
    ion-gym ui --record-budget-gb 16   # cap a flight's record at 16 GB
    ion-gym ui --no-prewarm            # skip the background kernel compile
                                       # (ui and mcp take the last two)

A mistake on the command line (a deck that cannot be opened, a server
that cannot start) is reported in one line on stderr with exit status 2,
the status argparse uses for usage errors; a traceback and status 1 mean
a fault in ion_gym itself.
"""
import argparse
import sys

# exit status of a command-line mistake (argparse's own usage-error status)
USAGE_ERROR = 2


class UsageError(Exception):
    """A command-line mistake: reported in one line, exit USAGE_ERROR."""


def _load_deck(path):
    """The deck at `path`, or a UsageError naming why it cannot be opened.
    Missing file (OSError), malformed JSON or a refused deck (ValueError,
    which MissingPhysicsKey is), a missing required block (KeyError)."""
    from ion_gym.io.sim_spec import SimSpec
    try:
        return SimSpec.from_json(path)
    except (OSError, ValueError, KeyError) as e:
        raise UsageError(f"cannot open deck {path!r}: "
                         f"{type(e).__name__}: {e}") from e


def _validate(args):
    """Check a deck without the GUI: the refusals build_run would make
    before building, and the advisories. Exit 0 valid, 1 refused, 2 a
    deck that cannot be opened."""
    spec = _load_deck(args.spec)
    from ion_gym.physics.sim_build import preflight
    rec_err, errs = preflight(spec)
    refusals = ([rec_err] if rec_err else []) + errs
    for note in spec.advisories():
        print(f"advisory: {note}")
    for r in refusals:
        print(f"REFUSED: {r}")
    if refusals:
        print(f"{args.spec}: INVALID ({len(refusals)} refusal(s))")
        return 1
    print(f"{args.spec}: VALID (checks made before a build; a birth in "
          f"metal or an empty electrode is found only by building)")
    return 0


def _run(args):
    """Replay a script (a JSON list of engine commands) headless. With
    --deck, a deck.load of that file runs first. Prints one line per
    command; --out writes every command's result as JSON. Exit 0 when
    every command ran, 1 when one was refused (the replay stops there).

    A save that sends its file to this computer (send, or no path: a
    deckfile.SentFile) has no browser to send it to here. Its temporary
    file goes to a folder of the replay's own, removed when the replay
    ends, so nothing is left in the download folder; the line printed
    says the file was not kept."""
    import tempfile
    from pathlib import Path

    from ion_gym.engine import CommandRefused, Session
    from ion_gym.engine.deckfile import SentFile
    from ion_gym.engine.script import load_script, to_json
    try:
        script = load_script(args.script)
    except (OSError, ValueError) as e:
        raise UsageError(f"cannot read script {args.script}: {e}") from e
    if args.deck:
        script = [{"cmd": "deck.load", "args": {"path": args.deck}}] + script
    s = Session()
    results = []
    with tempfile.TemporaryDirectory(prefix="ion_gym_run_sends_") as sends:
        s.sends = sends
        for i, step in enumerate(script):
            try:
                if not args.effects and s.registry.get(step["cmd"]).effect:
                    # writes a file or the cache: skipped unless --effects,
                    # so a replay does not overwrite what the session wrote
                    print(f"[{i}] {step['cmd']}: skipped (writes files; "
                          f"--effects to run it)")
                    continue
                out = s.execute(step["cmd"], step.get("args") or {})
            except CommandRefused as e:
                # an unknown command refuses here too, by name
                print(f"REFUSED at step {i} ({step['cmd']}): {e}")
                return 1
            results.append(dict(cmd=step["cmd"], args=s.history[-1]["args"],
                                result=out))
            sent = out.get("data") if isinstance(out, dict) else None
            if isinstance(sent, SentFile):
                print(f"[{i}] {step['cmd']}: done ({sent.filename} is sent "
                      f"to a browser, and a replay has none: the file was "
                      f"not kept; give the save a path to write it)")
            else:
                print(f"[{i}] {step['cmd']}: done")
    if args.out:
        Path(args.out).write_text(to_json(results), encoding="utf-8")
        print(f"results: {args.out}")
    return 0


def _mcp(args):
    """Serve the engine as an MCP server over stdio (the client launches
    this command). Needs the `[mcp]` extra."""
    import importlib.util
    if importlib.util.find_spec("mcp") is None:
        raise UsageError("the MCP server needs the MCP SDK: install the "
                         "`mcp` extra (pip install -e .[mcp])")
    from ion_gym.engine import CommandRefused
    from ion_gym.mcp.server import Backend, serve_stdio
    try:
        backend = Backend(deck=args.deck, allow_dirs=args.allow_dir,
                          read_only=args.read_only,
                          figure_dir=args.figure_dir,
                          record_budget_gb=args.record_budget_gb)
    except CommandRefused as e:
        raise UsageError(f"cannot start the MCP server: {e}") from e
    serve_stdio(backend, prewarm=not args.no_prewarm)
    return 0


def _ui(args):
    """Serve the web client on 127.0.0.1 until interrupted. Needs the
    `[web]` extra."""
    import importlib.util
    for mod in ("starlette", "uvicorn", "python_multipart"):
        if importlib.util.find_spec(mod) is None:
            raise UsageError(f"the web client needs {mod}: install the "
                             f"`web` extra (pip install -e .[web])")
    from ion_gym.engine import CommandRefused
    from ion_gym.web.launch import run
    try:
        run(deck=args.deck, port=args.port,
            open_browser=not args.no_browser, allow_dirs=args.allow_dir,
            prewarm=not args.no_prewarm,
            record_budget_gb=args.record_budget_gb)
    except CommandRefused as e:
        raise UsageError(f"cannot start the web server: {e}") from e
    return 0


def _server_options(p):
    """The start options the web and MCP servers share."""
    p.add_argument("--no-prewarm", action="store_true",
                   help="don't compile the flight kernels in the background "
                        "at start (by default they are, so the first flight "
                        "does not wait 15-60 s for the compile on a cold "
                        "cache)")
    p.add_argument("--record-budget-gb", type=float, default=None,
                   metavar="GB",
                   help="the memory a flight's trajectory record may use, in "
                        "GB: a larger record is refused before anything is "
                        "built (default: derived from this machine's RAM; "
                        "session.set_options record_budget_gb changes it "
                        "while the server runs)")


def main(argv=None):
    # Silence OpenMP's informational "omp_set_nested deprecated" notice
    # (numba/MKL threading; not an error, no effect on results). Set HERE,
    # at the process entry point and before anything imports numba, never
    # at a module's import time: importing the package from a notebook
    # must not change that kernel's environment.
    import os
    os.environ.setdefault("KMP_WARNINGS", "0")
    import ion_gym
    ap = argparse.ArgumentParser(
        prog="ion-gym",
        description="ion_gym — ion-optics simulation toolkit")
    ap.add_argument("--version", action="version",
                    version=f"ion-gym {ion_gym.__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate",
                       help="check a deck without the GUI (exit 0 valid, "
                            "1 refused, 2 unreadable)")
    v.add_argument("spec", help="the deck JSON to check")
    v.set_defaults(fn=_validate)

    r = sub.add_parser("run",
                       help="replay a script of engine commands headless "
                            "(exit 0 done, 1 a command refused)")
    r.add_argument("script", help="the script JSON: a list of "
                                  '{"cmd": name, "args": {...}}')
    r.add_argument("--deck", default=None,
                   help="a deck JSON to load before the script runs")
    r.add_argument("--out", default=None,
                   help="write every command's result here as JSON")
    r.add_argument("--effects", action="store_true",
                   help="also run the commands that write files (saves, "
                        "exports, cache actions); skipped by default")
    r.set_defaults(fn=_run)

    m = sub.add_parser("mcp",
                       help="serve the engine to an AI client over the "
                            "Model Context Protocol (stdio; needs the "
                            "[mcp] extra)")
    m.add_argument("--deck", default=None,
                   help="a deck JSON to load at start (its folder is "
                        "allowed for paths)")
    m.add_argument("--allow-dir", action="append", default=[],
                   metavar="DIR",
                   help="a folder that path arguments may name, beyond "
                        "the examples, fields, trajectories and outputs "
                        "folders (repeatable)")
    m.add_argument("--read-only", action="store_true",
                   help="leave out the commands that write files or the "
                        "cache (save, export, relabel, cache remove and "
                        "clear); a solve still fills the field cache, and "
                        "figures and file answers (HTML, PNG, CSV) are "
                        "still written to the figure folder")
    m.add_argument("--figure-dir", default=None, metavar="DIR",
                   help="where analysis figures are written as HTML "
                        "(default: outputs/mcp_figures)")
    _server_options(m)
    m.set_defaults(fn=_mcp)

    w = sub.add_parser("ui",
                       help="serve the web client on 127.0.0.1 and open it "
                            "in the browser (needs the [web] extra)")
    w.add_argument("--deck", default=None,
                   help="a deck JSON to load at start (its folder is "
                        "allowed for paths)")
    w.add_argument("--port", type=int, default=0,
                   help="the port (default 0: any free port)")
    w.add_argument("--no-browser", action="store_true",
                   help="print the URL with its token; don't open a browser")
    w.add_argument("--allow-dir", action="append", default=[],
                   metavar="DIR",
                   help="a folder that path arguments may name, beyond "
                        "the examples, fields, trajectories, outputs and "
                        "uploads folders (repeatable)")
    _server_options(w)
    w.set_defaults(fn=_ui)

    args = ap.parse_args(argv)
    try:
        return args.fn(args)
    except UsageError as e:
        print(f"ion-gym: error: {e}", file=sys.stderr)
        return USAGE_ERROR


if __name__ == "__main__":
    sys.exit(main())
