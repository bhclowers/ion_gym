"""The MCP server: one headless engine Session behind the Model Context
Protocol, over stdio (the client launches `ion-gym mcp`; no port is
opened).

Backend holds the session and does the work synchronously (plain data
in, plain data out), so it is testable without the MCP library.
build_server wraps it in the SDK's low-level server: tools (one per
registered command, plus the session tools), resources, and progress
notifications while a job runs. The SDK is imported only inside the
functions that need it: it is the optional `[mcp]` extra.

Every call goes through the engine: a query through Session.call (not
recorded), anything else through Session.execute (recorded), a job
command through Session.submit. A refusal (CommandRefused) comes back as
a tool error whose text is the refusal; any other exception as a tool
error naming its type, with the traceback logged to stderr.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.confine import Confinement, path_args
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.engine.jobs import FAILED
from ion_gym.mcp import tools as T

log = logging.getLogger("ion_gym.mcp")

# how often a waiting job tool looks at its job (s)
POLL_S = 0.2
# the longest gap between progress notifications while a job runs (s)
PROGRESS_EVERY_S = 2.0

RESOURCES = {
    "ion-gym://session/deck": ("deck", "The loaded deck as JSON (null "
                                       "before deck_load)."),
    "ion-gym://session/state": ("state", "As the session_state tool."),
    "ion-gym://session/script": ("script", "The session's history as a "
                                           "script that `ion-gym run` "
                                           "replays."),
    "ion-gym://examples": ("examples", "The shipped example decks: path, "
                                       "name and the first sentence of "
                                       "their notes."),
}

INSTRUCTIONS = (
    "ion_gym: ion-optics simulation. Start with deck_load (a deck JSON; "
    "the ion-gym://examples resource lists the shipped ones), edit the "
    "deck with the section tools (source_set, drive_set_dc, ...; each is "
    "undoable with session_undo), then field_solve and fly_run (jobs: "
    "they wait up to wait_s seconds, then report progress; poll "
    "job_status), then the analysis_* tools. command_list shows every "
    "tool by namespace. Paths must lie under the allowed folders that "
    "session_state names. Figures are written as HTML files under the "
    "figure folder; the tool returns the file and a summary of the "
    "figure. Everything recorded is in session_export_script.")


def default_figure_dir() -> Path:
    """Where analysis figures are written: <outputs>/mcp_figures."""
    from ion_gym.io.paths import outputs_dir
    return outputs_dir("mcp_figures")


class Backend:
    """The session and everything a tool does, synchronously.

    deck        a deck loaded at start (recorded, as deck_load)
    allow_dirs  folders allowed beyond the defaults (paths.default_folders)
    read_only   leave out the effect commands (save, export, relabel,
                remove or clear); a solve still fills the field cache, and
                figures and file answers (HTML, PNG and CSV) are still
                written to the figure folder
    figure_dir  where analysis figures are written (default
                <outputs>/mcp_figures)
    record_budget_gb  the session's record RAM budget in GB, set through
                session.set_options (so a bad value refuses in its words
                and the server does not start); None derives it from the
                machine's RAM
    """

    def __init__(self, *, deck=None, allow_dirs=(), read_only=False,
                 figure_dir=None, registry=None, confinement=None,
                 record_budget_gb=None):
        # the MCP wire protocol's version is negotiated by the SDK with
        # each client, out of this session's sight: the front end is
        # named by its kind
        self.session = Session(registry=registry, front_end="MCP server")
        self.registry = self.session.registry
        self.read_only = bool(read_only)
        self.paths = path_args(self.registry)
        self.tools = {**T.command_tools(self.registry, read_only=read_only),
                      **T.session_tools()}
        self.confine = confinement or Confinement.default(deck=deck,
                                                          extra=allow_dirs)
        # files.list lists exactly the folders this server confines to
        self.session.allowed = self.confine
        self.figure_dir = (Path(figure_dir) if figure_dir is not None
                           else default_figure_dir())
        # commands that write a figure file (view.capture) write it here too
        self.session.figure_dir = self.figure_dir
        # how a command runs (query, recorded, job) and job progress: the
        # engine's one dispatcher, shared with the web server
        self.dispatch = Dispatcher(self.session)
        if record_budget_gb is not None:
            self.run_command("session.set_options",
                             {"record_budget_gb": record_budget_gb})
        if deck is not None:
            self.run_command("deck.load", {"path": str(deck)})
            # session.revert_launch goes back to this deck as it is now
            self.session.mark_launch()

    # -------------------------------------------------------- commands
    def _prepare(self, cmd, args):
        spec = self.registry.get(cmd)
        if self.read_only and spec.effect:
            raise CommandRefused(cmd, "writes outside the session; the "
                                      "server runs --read-only")
        args = dict(args or {})
        wait = None
        if spec.job:
            wait = args.pop(T.WAIT_ARG, T.WAIT_DEFAULT_S)
            if (isinstance(wait, bool) or not isinstance(wait, (int, float))
                    or not 0 <= wait <= T.WAIT_MAX_S):
                raise CommandRefused(cmd, f"{T.WAIT_ARG} must be seconds in "
                                          f"[0, {T.WAIT_MAX_S:g}], got "
                                          f"{wait!r}")
        args = self.confine.check(cmd, args, self.paths.get(cmd, ()),
                                  writes=spec.effect)
        return spec, args, wait

    def close(self) -> None:
        """End what the session runs on its own threads (the memory log),
        waiting for each; serve_stdio calls it as the server stops."""
        self.session.close()

    def run_command(self, cmd: str, args: dict | None) -> dict:
        """Run a command that is not a job, to completion; its shaped
        result."""
        _spec, args, _ = self._prepare(cmd, args)
        result = self.dispatch.run(cmd, args)
        # a result that states how to ask for a picture of it is asked
        # again for that picture, so the tool leaves a figure to open
        more = T.picture_args(result)
        if more is not None and self.figure_dir is not None:
            result = dict(result, **{T.PICTURE: self.dispatch.run(
                cmd, {**args, **more})})
        return T.shape_result(cmd, result, self.figure_dir)

    def submit(self, cmd: str, args: dict | None):
        """Start a job command; (job, seconds to wait for it). Arguments
        are checked before the job starts, so a mistake refuses here."""
        _spec, args, wait = self._prepare(cmd, args)
        return self.dispatch.submit(cmd, args), float(wait)

    def job_report(self, job) -> dict:
        """A job as plain data: name, status, why it stopped or failed;
        its progress while it runs, its shaped result once it is done."""
        out = job.as_dict()
        if not job.done:
            out["progress"] = self.dispatch.progress(job)
            out["note"] = ("still running: poll job_status for the result, "
                           "or job_stop")
        elif job.result is not None:
            out["result"] = T.shape_result(job.name, job.result,
                                           self.figure_dir)
        return out

    def finished(self, job) -> dict:
        """The report of a job that ended; a failed job raises its error
        (a refusal stays a refusal), with the traceback logged."""
        if job.status == FAILED:
            log.error("%s failed:\n%s", job.name, job.error_tb)
            raise job.error
        return self.job_report(job)

    # --------------------------------------------------- session tools
    def session_state(self) -> dict:
        s = self.session
        d = s.state()
        d.update(job=(s.job.as_dict() if s.job is not None else None),
                 history_length=len(s.history), read_only=self.read_only,
                 allowed_folders=[str(p) for p in self.confine.allowed],
                 read_only_folders=[str(p) for p in self.confine.read_only],
                 figure_folder=str(self.figure_dir))
        return T.plain(d)

    def session_export_script(self) -> dict:
        from ion_gym.engine.script import export_script
        return dict(script=export_script(self.session))

    def job_status(self) -> dict:
        job = self.dispatch.current_job()
        if job is None:
            return dict(job=None, note="no job has run in this session")
        return self.job_report(job)

    def job_stop(self) -> dict:
        return dict(stopped=self.dispatch.stop("stopped by the MCP client"))

    def command_list(self) -> dict:
        return T.command_list(self.registry, self.tools)

    def session_tool(self, name: str) -> dict:
        return getattr(self, name)()

    # -------------------------------------------------------- resources
    def resource(self, uri: str) -> str:
        """A resource's text (JSON). KeyError for an unknown URI."""
        what = RESOURCES[uri][0]
        if what == "deck":
            spec = self.session.spec
            return spec.to_json() if spec is not None else "null"
        if what == "state":
            return json.dumps(self.session_state(), indent=1)
        if what == "script":
            return json.dumps(self.session_export_script()["script"],
                              indent=1)
        # the engine's deck.examples, the list every front end shows
        return json.dumps(self.dispatch.run("deck.examples", {})["decks"],
                          indent=1)


# --------------------------------------------------------------- the SDK
def build_server(backend: Backend):
    """The SDK's low-level Server over `backend`."""
    import anyio
    import mcp_types as types

    import ion_gym
    from mcp.server import Server
    from mcp.shared.exceptions import MCPError

    def _result(text: str, error: bool = False):
        return types.CallToolResult(
            content=[types.TextContent(type="text", text=text)],
            is_error=error)

    async def list_tools(ctx, params):
        return types.ListToolsResult(tools=[
            types.Tool(name=n, description=t["description"],
                       input_schema=t["input_schema"],
                       annotations=types.ToolAnnotations(**t["annotations"]))
            for n, t in backend.tools.items()])

    async def wait_job(ctx, job, wait):
        deadline = time.monotonic() + wait
        last, sent = None, 0.0
        while not job.done and time.monotonic() < deadline:
            await anyio.sleep(POLL_S)
            p = backend.dispatch.progress(job)
            key = (p.get("done"), p.get("total"))
            now = time.monotonic()
            # a flight reports each change of the ion count; a solve,
            # which has no count, its elapsed time every PROGRESS_EVERY_S;
            # a job that words its own step (a cache purge) says it so
            if key != last or now - sent >= PROGRESS_EVERY_S:
                last, sent = key, now
                await ctx.session.report_progress(
                    float(p.get("done", p.get("elapsed_s", 0.0))),
                    float(p["total"]) if "total" in p else None,
                    f"{job.name}: " + (p["note"] if "note" in p else
                                       f"{p['done']} of {p['total']} ions"
                                       if "done" in p else
                                       f"{p.get('elapsed_s', 0):g} s"))
        # the engine's job.done means the session is free (jobs.run_job
        # clears it first); the report runs off the event loop, as every
        # backend call that can wait on the dispatcher or shape a result does
        if job.done:
            return await anyio.to_thread.run_sync(backend.finished, job)
        return await anyio.to_thread.run_sync(backend.job_report, job)

    async def dispatch(ctx, name, args):
        tool = backend.tools.get(name)
        if tool is None:
            why = " (the server runs --read-only)" if backend.read_only else ""
            raise CommandRefused(name, f"no such tool{why}")
        if tool["command"] is None:
            if args:
                raise CommandRefused(name, f"takes no arguments, got "
                                           f"{sorted(args)}")
            return await anyio.to_thread.run_sync(backend.session_tool, name)
        cmd = tool["command"]
        if backend.registry.get(cmd).job:
            job, wait = await anyio.to_thread.run_sync(backend.submit, cmd,
                                                       args)
            return await wait_job(ctx, job, wait)
        return await anyio.to_thread.run_sync(backend.run_command, cmd, args)

    async def call_tool(ctx, params):
        name, args = params.name, dict(params.arguments or {})
        try:
            out = await dispatch(ctx, name, args)
        except CommandRefused as e:
            return _result(f"refused: {e}", error=True)
        except Exception as e:  # noqa: BLE001 -- reported to the client
            # The protocol has one place to put a failure: the tool's
            # error result. The type and message go to the client, the
            # traceback to stderr; nothing is swallowed or substituted.
            log.exception("tool %s failed", name)
            return _result(f"failed: {type(e).__name__}: {e}", error=True)
        return _result(json.dumps(out, indent=1, sort_keys=True))

    async def list_resources(ctx, params):
        return types.ListResourcesResult(resources=[
            types.Resource(uri=uri, name=what, description=desc,
                           mime_type="application/json")
            for uri, (what, desc) in RESOURCES.items()])

    async def read_resource(ctx, params):
        uri = str(params.uri)
        if uri not in RESOURCES:
            raise MCPError(-32602, f"no resource {uri!r}; resources: "
                                   f"{sorted(RESOURCES)}")
        text = await anyio.to_thread.run_sync(backend.resource, uri)
        return types.ReadResourceResult(contents=[types.TextResourceContents(
            uri=uri, mime_type="application/json", text=text)])

    return Server("ion-gym", version=ion_gym.__version__,
                  instructions=INSTRUCTIONS,
                  on_list_tools=list_tools, on_call_tool=call_tool,
                  on_list_resources=list_resources,
                  on_read_resource=read_resource)


def serve_stdio(backend: Backend, *, prewarm: bool = False) -> None:
    """Serve `backend` over stdin and stdout until the client closes it,
    then close the backend's session (its memory log's thread stops and is
    waited for). While serving, the SDK points fd 1 at stderr, so anything
    the engine prints cannot corrupt the protocol. prewarm: start the
    kernel prewarm (engine.prewarm) on a daemon thread once the protocol
    holds stdout; its lines, with the time taken, go to stderr."""
    import anyio

    from mcp.server.stdio import stdio_server
    server = build_server(backend)

    async def main():
        async with stdio_server() as (read, write):
            if prewarm:
                # here, not before: what the prewarm's build prints must
                # land on the diverted fd 1, never on the protocol's stdout
                from ion_gym.engine.prewarm import start_prewarm_thread
                start_prewarm_thread()
            await server.run(read, write,
                             server.create_initialization_options())

    try:
        anyio.run(main)
    finally:
        backend.close()
