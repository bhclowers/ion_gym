"""The web server: one engine Session behind HTTP on 127.0.0.1, for the
browser client (ion_gym/web/static) and its API under /api/.

Backend holds the session and does the work synchronously (plain data in,
an HTTP status and a wire-ready envelope out), so the engine side is
testable without a server. create_app wraps it in a Starlette app: the
routes, the token and Host/Origin guard, the event stream and the static
client. Starlette is imported only inside functions: it is an optional
extra, and importing ion_gym must not require it.

How a command runs follows from its registration (engine.dispatch, shared
with the MCP server): a query through Session.call (not recorded),
anything else through Session.execute (recorded), a job command only
through POST /api/job. Every path argument is confined (engine.confine)
before the engine sees it.

Envelopes (protocol): ok (HTTP 200), refused (a CommandRefused, or a
request that does not line up; HTTP 422), failed (any other exception;
HTTP 500, traceback in the server log). Nothing is swallowed.

Auth: every /api/ request carries `Authorization: Bearer <token>`,
compared in constant time; a refusal never contains the token. Every
request (static files too) must name this server in its Host header
(127.0.0.1:<port> or localhost:<port>), which defeats DNS rebinding, and an
Origin header, when present, must be this server's own. The static client
files need no token: they hold no data. A download link (GET
/api/download/<token>) is followed by the browser, which cannot add the
header: it carries its own token instead, made only in answer to an
authorized request, scoped to one result, single use and short lived
(ion_gym.web.downloads); its file is confined again when it is served.
"""
from __future__ import annotations

import hmac
import json
import logging
import re
import threading
import time
import uuid
from pathlib import Path

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.confine import Confinement, path_args
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.engine.jobs import DONE, FAILED
from ion_gym.web import protocol as P
from ion_gym.web.downloads import (ROUTE as DOWNLOAD_ROUTE, DownloadRefused,
                                   Downloads, content_disposition)
from ion_gym.web.events import EventHub, StreamCapReached, sse

log = logging.getLogger("ion_gym.web")

STATIC_DIR = Path(__file__).resolve().parent / "static"

# open event streams allowed at once (a few tabs and one tool, not more)
MAX_EVENT_STREAMS = 4
# the shortest gap between two progress events of a running job (s)
JOB_EVENT_EVERY_S = 0.2
# a comment line on an idle event stream this often (s): a write is how a
# server notices that the client went away
HEARTBEAT_S = 15.0
# files one upload may carry (a deck and its meshes)
UPLOAD_MAX_FILES = 64
# bytes one upload may carry (a deck and its meshes), refused as the body
# arrives: the shipped decks' meshes are under 60 kB each, and a finely
# tessellated CAD electrode (about a million triangles in binary STL) is
# about 50 MB, so a deck of several such electrodes fits
UPLOAD_MAX_BYTES = 256 * 2 ** 20

# the routes, for the refusal of a path that is not one
ROUTES = ("GET /api/hello", "GET /api/registry", "GET /api/state",
          "POST /api/command", "POST /api/job", "POST /api/job/stop",
          "GET /api/script", "GET /api/events", "GET /api/array/{id}",
          "POST /api/upload", "POST /api/download",
          "GET /api/download/{token}", "POST /api/shutdown")
# how long a forced shutdown waits for the stopped job to end (s)
SHUTDOWN_JOB_WAIT_S = 30.0


def default_uploads_dir() -> Path:
    """Where uploaded decks' meshes are installed: the uploads folder's
    'decks'."""
    from ion_gym.io.paths import uploads_dir
    return Path(uploads_dir("decks"))


class Backend:
    """The session and everything a route does, synchronously.

    deck        a deck loaded at start (recorded, as deck.load)
    uploads     where /api/upload installs meshes (default: the uploads
                folder's 'decks')
    allow_dirs  folders allowed beyond the engine's defaults
    max_streams open event streams allowed at once
    on_shutdown what POST /api/shutdown calls to end the server; given by
                the launcher (ion_gym.web.launch). Without one the server
                has no process of its own to end, and the route refuses.
    record_budget_gb  the session's record RAM budget in GB, set through
                session.set_options (so a bad value refuses in its words
                and the server does not start); None derives it from the
                machine's RAM
    """

    def __init__(self, *, deck=None, uploads=None, allow_dirs=(),
                 max_streams=MAX_EVENT_STREAMS, registry=None,
                 store: P.ArrayStore | None = None, on_shutdown=None,
                 downloads: Downloads | None = None, record_budget_gb=None):
        self.on_shutdown = on_shutdown
        self.session = Session(registry=registry,
                               front_end=f"web protocol {P.PROTOCOL}")
        self.registry = self.session.registry
        # one session per server; the id fills the protocol's session slot
        # so a later server with several sessions can address them
        self.session_id = uuid.uuid4().hex
        self.dispatch = Dispatcher(self.session)
        self.store = store if store is not None else P.ArrayStore()
        self.downloads = downloads if downloads is not None else Downloads()
        # a save sent to this computer writes its temporary file where the
        # downloads are served from (deckfile.SentFile)
        self.session.sends = self.downloads.folder
        self.hub = EventHub(max_streams=max_streams)
        self.uploads = (Path(uploads) if uploads is not None
                        else default_uploads_dir())
        # the engine reads staged meshes and decides which decks' meshes
        # are in the mesh cache from the same folder
        self.session.uploads = self.uploads
        self._upload_lock = threading.Lock()
        self.confine = Confinement.default(
            deck=deck, extra=[self.uploads, *allow_dirs])
        # files.list lists exactly the folders this server confines to
        self.session.allowed = self.confine
        self.paths = path_args(self.registry)
        self._registry_listing = None
        self._seen_lock = threading.Lock()
        self._history_seen = 0
        self._evicted_seen = 0
        self.tee = None
        # each memory log reading changes the state (its memory), so the
        # clients get the new state as it is read
        self.session.diag.on_memory_reading = (
            lambda: self.hub.publish("state", self.state_wire()))
        if record_budget_gb is not None:
            self.dispatch.run("session.set_options",
                              {"record_budget_gb": record_budget_gb})
        if deck is not None:
            # a start deck that cannot load stops the server: it raises
            args = self._confined("deck.load", {"path": str(deck)})
            self.dispatch.run("deck.load", args)
            # session.revert_launch goes back to this deck as it is now
            self.session.mark_launch()
            self._history_seen = len(self.session.history)

    # -------------------------------------------------------------- log
    def log_event(self, text: str, level: str = "info") -> None:
        """A server message as a `log` event (source 'server')."""
        self.publish_log({"text": text, "level": level, "source": "server"})

    def publish_log(self, ev: dict) -> None:
        """One `log` event to every stream, also kept in the session's
        log tail for its diagnostics report (session.diagnostics)."""
        self.session.diag.note_log(ev)
        self.hub.publish("log", ev)

    def close(self) -> None:
        """End what the session runs on its own threads (the memory log),
        waiting for each, and delete the downloads' temporary files; the
        launcher calls it as the server stops."""
        self.session.close()
        self.downloads.close()

    def install_output_tee(self, **kw):
        """Tee the engine's stdout, stderr and warnings into `log` events
        (ion_gym.web.tee; the terminal still gets everything). The
        launcher installs it for the server's life; keywords go to
        OutputTee.install (stdout, stderr) and OutputTee (the rest)."""
        from ion_gym.web.tee import OutputTee
        if self.tee is not None:
            raise RuntimeError("the output tee is already installed")
        streams = {k: kw.pop(k) for k in ("stdout", "stderr") if k in kw}
        tee = OutputTee(self.publish_log, **kw)
        self.tee = tee.install(**streams)
        return self.tee

    def remove_output_tee(self) -> None:
        if self.tee is None:
            raise RuntimeError("no output tee is installed")
        tee, self.tee = self.tee, None
        tee.remove()

    # ------------------------------------------------------------- state
    def state(self) -> dict:
        """Session.state() plus the job and the history length (plain
        data; the routes encode it)."""
        s = self.session
        d = dict(s.state())
        d.update(job=(s.job.as_dict() if s.job is not None else None),
                 history_length=len(s.history))
        return d

    def state_wire(self) -> dict:
        return P.encode(self.state(), self.store)

    def hello(self) -> dict:
        import ion_gym
        return {"protocol": P.PROTOCOL, "ion_gym": ion_gym.__version__,
                "server_time": time.time(), "session": self.session_id}

    def registry_listing(self) -> dict:
        """Every command with its kind flags, table texts and JSON schema
        (built once: the registry does not change while the server
        runs)."""
        if self._registry_listing is None:
            reg = self.registry
            cmds = []
            for n in reg.names():
                c = reg.get(n)
                cmds.append(dict(name=n, summary=c.summary, doc=c.doc,
                                 query=c.query, effect=c.effect,
                                 destructive=c.destructive, job=c.job,
                                 edits_deck=c.edits_deck,
                                 # a session setting: run, not recorded
                                 setting=c.setting,
                                 # the earliest pipeline stage it makes
                                 # stale (raster, solve, weights, fly),
                                 # so a client can say what a change costs
                                 invalidates=(c.invalidates.name.lower()
                                              if c.invalidates is not None
                                              else None),
                                 # the short texts of the table a client
                                 # sets the command from (or None)
                                 texts=(None if c.texts is None
                                        else dict(c.texts)),
                                 schema=reg.json_schema(n)))
            self._registry_listing = P.encode({"commands": cmds}, self.store)
        return self._registry_listing

    def script(self) -> dict:
        """GET /api/script, for the History panel: the session's script with
        each path argument in an allowed folder also named from that folder
        (engine.script.shown_script, an entry's `shown`), for the line on
        screen. The args stay exact (the line's tooltip and copy use them);
        MCP and an exported script read export_script, without `shown`."""
        from ion_gym.engine.script import shown_script
        return {"script": P.encode(shown_script(self.session, self.paths),
                                   self.store)}

    # ---------------------------------------------------------- commands
    def _confined(self, name: str, args: dict) -> dict:
        spec = self.registry.get(name)
        return self.confine.check(name, args, self.paths.get(name, ()),
                                  writes=spec.effect)

    @staticmethod
    def _check_request(name, args):
        if not isinstance(name, str) or not name:
            raise CommandRefused(str(name), "the request needs a command "
                                            "name (a non-empty string)")
        if args is None:
            return {}
        if not isinstance(args, dict):
            raise CommandRefused(name, f"args must be an object of argument "
                                       f"values, got {type(args).__name__}")
        return dict(args)

    def command(self, name, args) -> tuple[int, dict]:
        """Run a command that is not a job, to completion: (HTTP status,
        envelope)."""
        cmd = name if isinstance(name, str) else str(name)
        try:
            args = self._check_request(name, args)
            if self.registry.get(name).job:
                raise CommandRefused(name, "runs as a job; POST it to "
                                           "/api/job, which returns at once "
                                           "and reports progress as events")
            args = self._confined(name, args)
            result = self.dispatch.run(name, args)
        except CommandRefused as e:
            return 422, P.refused_of(cmd, e)
        except Exception as e:  # noqa: BLE001 -- the failed envelope
            # Any exception that is not a refusal is a failure: the client
            # gets its type and message, the log its traceback; the session
            # restored the deck itself (Session.execute), and the new state
            # is published.
            log.exception("command %s failed", cmd)
            self._after(cmd, note=f"{cmd} failed: {type(e).__name__}: {e}",
                        level="warning")
            return 500, P.failed(cmd, e)
        try:
            result = self._offer_downloads(cmd, result)
            self._note_sent(cmd, result)
            env = P.ok(cmd, result, self.store, state=self.state(),
                       history_length=len(self.session.history))
        except Exception as e:  # noqa: BLE001 -- the failed envelope
            # The command ran (and is recorded) but its result has no wire
            # form, or it returned nothing: a defect, reported as a failure.
            log.exception("command %s ran, but its result cannot be sent",
                          cmd)
            self._after(cmd, note=f"{cmd}: result not sent: "
                                  f"{type(e).__name__}: {e}",
                        level="warning")
            return 500, P.failed(cmd, e)
        self._after(cmd)
        return 200, env

    # --------------------------------------------------------- downloads
    def _offer_downloads(self, cmd: str, result):
        """A result with its file offered for download: each bytes value
        and each engine.deckfile.SentFile (a temporary file a save made to
        send) at the top of a result becomes {"$bytes": n, "$download": url,
        "filename", "expires_s"} (protocol), served once under a one-use
        token from a temporary file deleted once served. The file name is
        the result's own 'filename' (a SentFile carries it); bytes without
        one are a defect in the command, refused loudly."""
        from ion_gym.engine.deckfile import SentFile
        if not isinstance(result, dict):
            return result
        out = dict(result)
        for k, v in result.items():
            if isinstance(v, SentFile):
                offer = self.downloads.offer_sent(v)
            elif isinstance(v, (bytes, bytearray)):
                name = result.get("filename")
                if not isinstance(name, str):
                    raise TypeError(f"{cmd} returned bytes under {k!r} with "
                                    f"no 'filename' beside them; a command "
                                    f"that returns bytes names the file they "
                                    f"are")
                offer = self.downloads.offer_bytes(v, name)
            else:
                continue    # not a file: sent as it is
            out[k] = {"$bytes": offer["n_bytes"], "$download": offer["url"],
                      "filename": offer["filename"],
                      "expires_s": offer["expires_s"]}
        return out

    def _note_sent(self, cmd: str, result) -> None:
        """History's word on a recorded command whose file was offered to
        the browser (_offer_downloads): "to this computer: name (size)",
        never a folder, which the engine does not learn
        (deckfile.sent_words). A query or a setting is not recorded, so it
        gets none."""
        from ion_gym.engine.deckfile import sent_words
        spec = self.registry.get(cmd)
        if spec.query or spec.setting or not isinstance(result, dict):
            return          # nothing recorded, or nothing offered
        offers = [v for v in result.values()
                  if isinstance(v, dict) and "$download" in v]
        if not offers:
            return          # the command wrote its file into a folder
        self.session.note_history(cmd, "; ".join(
            sent_words(o["filename"], o["$bytes"]) for o in offers))

    def offer_file(self, path) -> tuple[int, dict]:
        """POST /api/download {path}: one download of a file in the allowed
        folders (the shipped examples included: reading them is allowed).
        (HTTP status, envelope); the envelope carries the link, the file
        name, its size and how long the link lasts. Refuses, by name, a
        path outside the allowed folders and one that is not a file."""
        C = "download"
        try:
            if not isinstance(path, str):
                raise CommandRefused(C, f"the body is {{\"path\": text}}, "
                                        f"got path {path!r}")
            p = Path(self.confine.check(C, {"path": path}, ("path",),
                                        writes=False)["path"])
            if not p.is_file():
                raise CommandRefused(C, f"{p} is not a file")
            offer = self.downloads.offer_file(str(p), p.stat().st_size,
                                              p.name)
        except CommandRefused as e:
            return 422, P.refused(C, str(e))
        return 200, {"ok": True, "command": C, **offer}

    def take_download(self, token: str):
        """The download a token names, taken (single use). A file from the
        allowed folders is confined again before it is served; a temporary
        file is the server's own copy in its download folder (deleted once
        served: Downloads.served_done). DownloadRefused (404 or 410) for a
        token that names none; CommandRefused for a file now outside the
        allowed folders or gone."""
        entry = self.downloads.take(token)
        C = "download"
        if entry.temporary:
            if not Path(entry.path).is_file():
                raise CommandRefused(C, f"the file sent as {entry.filename} "
                                        f"is no longer in the download "
                                        f"folder; ask for it again")
            return entry
        p = Path(self.confine.check(C, {"path": entry.path}, ("path",),
                                    writes=False)["path"])
        if not p.is_file():
            raise CommandRefused(C, f"{p} is no longer a file")
        entry.path = str(p)
        return entry

    # -------------------------------------------------------------- jobs
    def submit_job(self, name, args) -> tuple[int, dict]:
        """Start a job command: (HTTP status, envelope). Its progress and
        its end arrive as events."""
        cmd = name if isinstance(name, str) else str(name)
        try:
            args = self._check_request(name, args)
            if not self.registry.get(name).job:
                raise CommandRefused(name, "is not a job; POST it to "
                                           "/api/command")
            args = self._confined(name, args)
            job = self.dispatch.submit(name, args)
        except CommandRefused as e:
            return 422, P.refused_of(cmd, e)
        except Exception as e:  # noqa: BLE001 -- the failed envelope
            log.exception("job %s did not start", cmd)
            return 500, P.failed(cmd, e)
        threading.Thread(target=self._watch, args=(job,), daemon=True,
                         name=f"web-watch-{cmd}").start()
        return 200, {"ok": True, "command": cmd, "job": job.as_dict()}

    def stop_job(self) -> dict:
        return {"stopped": bool(self.dispatch.stop("stopped by the web "
                                                    "client"))}

    def _watch(self, job) -> None:
        """A job's watcher thread: a `job` event (name, status, progress)
        at most every JOB_EVENT_EVERY_S while it runs; when it ends, one
        `job_end` event carrying the job's envelope (job_final), then the
        new state and history. Two event names, so a client never has to
        tell progress from the end by the shape of the data."""
        try:
            self.hub.publish("state", self.state_wire())
            while not job.done:
                self.hub.publish("job", {
                    "name": job.name, "status": job.status,
                    "progress": self.dispatch.progress(job)})
                job.join(JOB_EVENT_EVERY_S)
            # job.done implies the session is already free: run_job clears
            # session.job before it sets the final status, so the state
            # sent next shows no job running
            self.hub.publish("job_end", self.job_final(job))
            self._after(job.name, note=f"{job.name}: {job.status}",
                        level=("warning" if job.status == FAILED
                               else "info"))
        except Exception as e:  # noqa: BLE001 -- logged and published
            # The watcher has no caller to raise to. The traceback goes to
            # the log and a log event tells the client, which can read the
            # job's end from /api/state.
            log.exception("watching job %s failed", job.name)
            self.log_event(f"watching {job.name} failed: "
                           f"{type(e).__name__}: {e}", "warning")

    def job_final(self, job) -> dict:
        """The envelope of a job that ended: ok with the job (its status,
        progress and encoded result) and the state; or the refused or
        failed envelope with the same job and state."""
        report = dict(job.as_dict(), progress=self.dispatch.progress(job))
        if job.status == FAILED:
            if isinstance(job.error, CommandRefused):
                env = P.refused_of(job.name, job.error)
            else:
                log.error("job %s failed:\n%s", job.name, job.error_tb)
                env = P.failed(job.name, job.error)
        elif job.result is None and job.status == DONE:
            err = RuntimeError(f"{job.name} returned nothing: every command "
                               f"must return what it did; this is a defect "
                               f"in the command")
            log.error("%s", err)
            env = P.failed(job.name, err)
        else:
            # done with a result, or stopped (a flight keeps the ions that
            # flew and returns them; a stopped solve has no result)
            env = {"ok": True, "command": job.name}
            if job.result is not None:
                try:
                    offered = self._offer_downloads(job.name, job.result)
                    if job.status == DONE:
                        # a job is recorded when it ends done
                        self._note_sent(job.name, offered)
                    report["result"] = P.encode(offered, self.store)
                except Exception as e:  # noqa: BLE001 -- the failed envelope
                    log.exception("job %s ended, but its result cannot be "
                                  "sent", job.name)
                    env = P.failed(job.name, e)
        env.update(job=report, state=self.state_wire())
        return env

    # ------------------------------------------------------------ events
    def _after(self, cmd: str, note: str | None = None,
               level: str = "info") -> None:
        """After a command or job: publish the state, each new history
        entry, and any arrays the store evicted to stay in its budget."""
        self.hub.publish("state", self.state_wire())
        with self._seen_lock:
            hist = self.session.history
            new = hist[self._history_seen:]
            self._history_seen = len(hist)
            evicted = self.store.evicted[self._evicted_seen:]
            self._evicted_seen = len(self.store.evicted)
        for entry in new:
            self.hub.publish("history", P.encode(entry, self.store))
        if evicted:
            text = (f"{len(evicted)} array(s) evicted to stay within the "
                    f"array budget ({self.store.max_bytes} bytes): "
                    f"{', '.join(evicted)}")
            log.info("%s", text)
            self.log_event(text, "info")
        if note is not None:
            self.log_event(note, level)

    # ---------------------------------------------------------- shutdown
    def shutdown(self, force) -> tuple[int, dict]:
        """End the server (the client's Quit): (HTTP status, envelope).

        Refused by name when no launcher armed it, and while a job runs
        unless `force` (the client asks the user first); with force the
        job is stopped, and the shutdown waits for it to end. Every open
        event stream gets a `shutdown` event, then the launcher's
        on_shutdown ends the server, which removes its token file."""
        C = "shutdown"
        if self.on_shutdown is None:
            return 501, P.refused(C, f"{C}: this server was not started by "
                                     f"`ion-gym ui`, so it has no process "
                                     f"of its own to end; stop whatever "
                                     f"runs it")
        if not isinstance(force, bool):
            return 422, P.refused(C, f"{C}: force must be true or false, "
                                     f"got {force!r}")
        job = self.session.job
        stopped = None
        if job is not None:
            if not force:
                return 409, P.refused(C, f"{C}: {job.name} is running; "
                                         f"quitting stops it (send force: "
                                         f"true), or wait for it to end")
            self.dispatch.stop("the server is shutting down")
            job.join(SHUTDOWN_JOB_WAIT_S)
            if not job.done:
                return 500, P.failed(C, RuntimeError(
                    f"{job.name} did not stop within {SHUTDOWN_JOB_WAIT_S:g}"
                    f" s; the server is still running"))
            stopped = job.name
        text = ("the ion_gym server is shutting down"
                + (f" (stopped {stopped})" if stopped else ""))
        log.info("%s", text)
        self.hub.publish("shutdown", {"text": text})
        self.on_shutdown()
        return 200, {"ok": True, "command": C, "stopped_job": stopped}

    # ------------------------------------------------------------ arrays
    def array_frame(self, aid: str) -> bytes:
        """KeyError naming whether the array was evicted or never
        existed."""
        return self.store.frame(aid)

    # ------------------------------------------------------------ upload
    def upload(self, files) -> tuple[int, dict]:
        """Load an uploaded deck: `files` is [(filename, bytes)], exactly
        one deck .json and the .stl files it names. The meshes are
        installed (io.stl_upload.install_stl_payload, content-addressed
        under `uploads`), then deck.load_json runs as an ordinary,
        recorded command; its envelope is the answer, with the install's
        notes. An assembly document (ion_gym.assembly/1, sent alone) runs
        assembly.load instead. Refuses by name: several .json, a file
        that is
        neither, a document that is not a deck, a mesh the deck names that
        did not arrive, mesh bytes that do not match the deck's
        manifest, a file or mesh name that is not a bare file name (a
        folder part or a control character), a mesh name sent twice. A
        deck that is
        refused leaves no installed meshes behind (an install that was
        already there, of the same meshes, is kept).

        The mesh form: .stl files with no .json, the meshes of a deck yet
        to be made (deck.from_meshes). Each is staged by its content in
        `uploads` (io.stl_upload.stage_meshes), and nothing is loaded. A
        file that does not read as an STL is not written and refuses
        nothing else: its row says why. The answer (command 'upload') is
        {meshes: one row per file {file, sha256, staged, faces, reason},
        manifest: {file name: sha256} of the staged ones, which
        deck.mesh_sizing, view.mesh_preview and deck.from_meshes take as
        their meshes, notes}. Staged meshes stay in the uploads folder,
        as installs do."""
        from ion_gym.io.stl_upload import bare_name_problems
        C = "upload"
        names = [n for n, _b in files]
        if not files:
            return 422, P.refused(C, f"{C}: no files arrived; send one deck "
                                     f".json and the .stl files it names, or "
                                     f".stl files alone (a new deck from "
                                     f"meshes)")
        if any(not n for n in names):
            return 422, P.refused(C, f"{C}: a file part has no file name")
        folders = bare_name_problems(names)
        if folders:
            return 422, P.refused(C, f"{C}: file name(s) that are not bare "
                                     f"file names: {', '.join(folders)}; "
                                     f"send each file under its bare name, "
                                     f"with no folder part and no control "
                                     f"character (the deck's meshes are "
                                     f"installed side by side)")
        jsons = [(n, b) for n, b in files if n.lower().endswith(".json")]
        stl_list = [(n, b) for n, b in files if n.lower().endswith(".stl")]
        other = [n for n in names
                 if not n.lower().endswith((".json", ".stl"))]
        if other:
            return 422, P.refused(C, f"{C}: not part of a deck: {other}; "
                                     f"send one deck .json and the .stl "
                                     f"files it names, or .stl files alone "
                                     f"(a new deck from meshes), nothing "
                                     f"else")
        stls = dict(stl_list)
        if len(stls) != len(stl_list):
            dup = sorted({n for n, _b in stl_list
                          if [m for m, _c in stl_list].count(n) > 1})
            return 422, P.refused(C, f"{C}: the same mesh name arrived more "
                                     f"than once: {dup}")
        if not jsons:
            return self._stage(C, stl_list)
        if len(jsons) != 1:
            return 422, P.refused(C, f"{C}: send exactly one deck .json "
                                     f"(plus its .stl files); got "
                                     f"{len(jsons)}: "
                                     f"{[n for n, _b in jsons]}")
        jname, raw = jsons[0]
        try:
            text = raw.decode("utf-8")
            doc = json.loads(text)
        except ValueError as e:      # UnicodeDecodeError is a ValueError
            return 422, P.refused(C, f"{C}: {jname} is not UTF-8 JSON: {e}")
        from ion_gym.engine.commands.files import ASSEMBLY_SCHEMA
        if isinstance(doc, dict) and doc.get("schema") == ASSEMBLY_SCHEMA:
            # an assembly opens as one (its stages are inline decks)
            if stls:
                return 422, P.refused(C, f"{C}: {jname} is an assembly; its "
                                         f"stages are inline decks, so send "
                                         f"it alone, without "
                                         f"{sorted(stls)}")
            return self.command("assembly.load", {"text": text})
        if not (isinstance(doc, dict) and isinstance(doc.get("geometry"),
                                                     dict)):
            return 422, P.refused(C, f"{C}: {jname} is not a deck: it has no "
                                     f"'geometry' section")
        # one upload at a time: what this upload installed is told apart
        # from what was there by the folders before and after it
        with self._upload_lock:
            before = self._installs()
            try:
                return self._install_and_load(C, doc, stls, text)
            finally:
                self._discard_unread(before)

    def _stage(self, C, stl_list) -> tuple[int, dict]:
        """The mesh form of upload: stage each mesh (io.stl_upload.
        stage_meshes) and answer with the rows and the manifest."""
        from ion_gym.io.stl_upload import stage_meshes
        with self._upload_lock:
            rows = stage_meshes(stl_list, self.uploads)
        manifest = {r["file"]: r["sha256"] for r in rows if r["staged"]}
        bad = [r["file"] for r in rows if not r["staged"]]
        # the folder is named, not its path: this line is on screen and in
        # Activity, and a screenshot of it must not carry a home folder
        note = (f"{len(manifest)} of {len(rows)} mesh(es) staged by their "
                f"content in the uploads folder; nothing is loaded until a "
                f"deck is made from them (deck.from_meshes)")
        if bad:
            note += (f"; {len(bad)} not read as an STL, each row says why: "
                     f"{', '.join(bad)}")
        self.log_event(note, "warning" if bad else "info")
        return 200, {"ok": True, "command": C, "result": dict(
            meshes=rows, manifest=manifest, notes=[note])}

    def _install_and_load(self, C, doc, stls, text) -> tuple[int, dict]:
        from ion_gym.io.stl_upload import install_stl_payload
        try:
            where, notes = install_stl_payload(doc, stls, self.uploads)
        except (FileNotFoundError, ValueError) as e:
            # the install's own refusals: a named mesh missing, bytes
            # that are not the meshes the deck's manifest names, a mesh
            # name with a folder part
            return 422, P.refused(C, f"{C}: {e}")
        if where is not None:
            # the document now points at the installed meshes
            text = json.dumps(doc, indent=1)
        status, env = self.command("deck.load_json", {"text": text})
        if env["ok"]:
            env["notes"] = list(notes)
            for n in notes:
                self.log_event(n, "info")
        return status, env

    def _installs(self) -> set:
        """The names in the uploads folder now."""
        return ({p.name for p in self.uploads.iterdir()}
                if self.uploads.is_dir() else set())

    def _discard_unread(self, before: set) -> None:
        """Remove what an upload added to the uploads folder that the
        loaded deck does not read: a refused deck leaves no meshes behind.
        A folder that cannot be fully removed is reported in the log,
        naming each path."""
        from ion_gym.io.fa_cache import remove_tree
        spec = self.session.spec
        reads = (Path(spec.geometry.stl_dir).resolve()
                 if spec is not None and spec.geometry.stl_dir else None)
        for name in sorted(self._installs() - before):
            p = self.uploads / name
            if reads is not None and p.resolve() == reads:
                continue
            fail = remove_tree(p)
            if fail:
                self.log_event(f"upload: the meshes installed at {p} for a "
                               f"deck that did not load could not all be "
                               f"removed: {fail}", "warning")


# ------------------------------------------------------------ Starlette
class _UploadTooLarge(Exception):
    """An upload body passed UPLOAD_MAX_BYTES as it arrived."""


def _counted(receive, limit: int):
    """`receive` (ASGI) with the request body counted as it arrives:
    _UploadTooLarge once more than `limit` bytes have come, so the rest is
    never read (the form parser closes what it had spooled)."""
    seen = 0

    async def inner():
        nonlocal seen
        message = await receive()
        if message.get("type") == "http.request":
            seen += len(message.get("body", b""))
            if seen > limit:
                raise _UploadTooLarge(seen)
        return message

    return inner


def _too_large(limit: int, declared: int | None = None) -> str:
    """The refusal of an upload over the size limit."""
    if declared is None:
        size, when = "passed", "as it arrived"
    else:
        size, when = f"declares {declared:,} bytes, over", "before it was read"
    return (f"upload: the upload {size} the limit of {limit:,} bytes "
            f"({limit / 2 ** 20:g} MiB) for a deck and its meshes; refused "
            f"{when}")


def _refusal(command: str, message: str, status: int, headers=None):
    return _json_response(P.refused(command, message), status, headers)


def _json_response(obj, status: int = 200, headers=None):
    from starlette.responses import Response
    h = {"Cache-Control": "no-store"}
    h.update(headers or {})
    return Response(P.dumps(obj), status_code=status,
                    media_type="application/json", headers=h)


# the one path served without the Authorization header: a download link,
# GET /api/download/<token> (a token is URL-safe base64)
_DOWNLOAD_PATH = re.compile(re.escape(DOWNLOAD_ROUTE) + r"/[A-Za-z0-9_-]+")


class Guard:
    """ASGI middleware: the Host and Origin guard on every request and the
    token on every /api/ request but a download link (which carries its
    own one-use token). Refusals name what failed and never contain the
    token."""

    def __init__(self, app, *, token: str, port: int):
        if not token:
            raise ValueError("the server needs a token")
        self.app = app
        self._token = token.encode("utf-8")
        self.hosts = {f"127.0.0.1:{int(port)}", f"localhost:{int(port)}"}
        self.origins = {f"http://{h}" for h in self.hosts}

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            await self.app(scope, receive, send)
            return
        if scope["type"] != "http":
            raise RuntimeError(f"this server speaks HTTP only; a "
                               f"{scope['type']!r} connection is not served")
        from starlette.datastructures import Headers
        h = Headers(scope=scope)
        where = f"{scope['method']} {scope['path']}"
        refusal = self._refuse(h, scope["method"], scope["path"], where)
        if refusal is not None:
            await refusal(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _refuse(self, h, method: str, path: str, where: str):
        hosts = h.getlist("host")
        if len(hosts) != 1 or hosts[0].lower() not in self.hosts:
            return _refusal(where, f"{where}: the Host header must be one "
                                   f"of {sorted(self.hosts)}, got "
                                   f"{hosts[:2]!r}", 403)
        origins = h.getlist("origin")
        if origins and (len(origins) != 1
                        or origins[0].lower() not in self.origins):
            return _refusal(where, f"{where}: requests from another origin "
                                   f"are refused; got Origin "
                                   f"{origins[:2]!r}, this server is "
                                   f"{sorted(self.origins)}", 403)
        if (path == "/api" or path.startswith("/api/")) and not (
                method == "GET" and _DOWNLOAD_PATH.fullmatch(path)):
            # a download link is followed by the browser itself, which
            # cannot add the header: its own one-use token is its
            # authorization (web.downloads), checked by the route. GET
            # only: any other method on that path needs the token too
            auth = h.getlist("authorization")
            given = (auth[0].encode("utf-8") if len(auth) == 1 else b"")
            ok = (given.startswith(b"Bearer ")
                  and hmac.compare_digest(given[len(b"Bearer "):],
                                          self._token))
            if not ok:
                why = ("no Authorization header" if not auth else
                       "several Authorization headers" if len(auth) > 1 else
                       "the Authorization header is not 'Bearer' and this "
                       "server's token")
                return _refusal(where, f"{where}: unauthorized ({why}); "
                                       f"every /api/ request needs "
                                       f"'Authorization: Bearer' with the "
                                       f"token from the launch URL", 401,
                                {"WWW-Authenticate": "Bearer"})
        return None


class _EventStream:
    """An ASGI response that streams one subscriber's events and frees
    its stream slot however the stream ends (closed by the client,
    cancelled at shutdown, or overflowed)."""

    def __init__(self, hub, sub, body):
        self.hub, self.sub, self.body = hub, sub, body

    async def __call__(self, scope, receive, send):
        from starlette.responses import StreamingResponse
        try:
            await StreamingResponse(
                self.body, media_type="text/event-stream",
                headers={"Cache-Control": "no-store",
                         "X-Accel-Buffering": "no"})(scope, receive, send)
        finally:
            self.hub.unsubscribe(self.sub)


async def _events_body(sub, first_state, heartbeat_s: float):
    import asyncio
    yield sse("state", P.dumps(first_state))
    while True:
        if sub.overflowed:
            yield sse("log", P.dumps({"text": (
                "event stream closed: it fell too far behind; reconnect, "
                "then read /api/state and /api/script"),
                "level": "warning", "source": "server"}))
            return
        try:
            event, text = await asyncio.wait_for(sub.queue.get(),
                                                 heartbeat_s)
        except TimeoutError:
            yield ": keep-alive\n\n"
            continue
        yield sse(event, text)


NOT_BUILT_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>ion_gym</title></head>
<body style="font-family: sans-serif; margin: 2rem; max-width: 40rem">
<h1>ion_gym: the web client is not built</h1>
<p>The server and its API (under <code>/api/</code>) are running, but this
install has no built client: {why}</p>
<p>Build the client and copy its bundle into <code>{where}</code>, then
reload this page.</p>
</body></html>
"""


def create_app(*, token: str, port: int, deck=None, uploads=None,
               allow_dirs=(), static_dir=None, max_streams=MAX_EVENT_STREAMS,
               heartbeat_s=HEARTBEAT_S, registry=None, backend=None,
               on_shutdown=None, record_budget_gb=None):
    """The Starlette app over one Backend (one Session). `port` is the
    port the server listens on: the Host and Origin guard accepts only
    this server's own address. `on_shutdown` (from the launcher) is what
    POST /api/shutdown calls; `record_budget_gb` as Backend. The Backend
    is app.state.backend."""
    from starlette.applications import Starlette
    from starlette.concurrency import run_in_threadpool
    from starlette.datastructures import UploadFile
    from starlette.exceptions import HTTPException
    from starlette.middleware import Middleware
    from starlette.requests import Request
    from starlette.responses import HTMLResponse, Response
    from starlette.routing import Mount, Route

    b = backend if backend is not None else Backend(
        deck=deck, uploads=uploads, allow_dirs=allow_dirs,
        max_streams=max_streams, registry=registry, on_shutdown=on_shutdown,
        record_budget_gb=record_budget_gb)

    async def body_of(request, route: str):
        """(name, args) of a command request, or a refusal response."""
        try:
            body = await request.json()
        except ValueError as e:
            return None, _refusal(route, f"{route}: the body must be JSON "
                                         f"{{name, args}}: {e}", 422)
        if not isinstance(body, dict):
            return None, _refusal(route, f"{route}: the body must be a JSON "
                                         f"object {{name, args}}, got "
                                         f"{type(body).__name__}", 422)
        extra = sorted(set(body) - {"name", "args"})
        name = body.get("name")
        if extra:
            return None, _refusal(str(name), f"{route}: unknown key(s) "
                                             f"{extra}; the body is "
                                             f"{{name, args}}", 422)
        return (name, body.get("args")), None

    async def hello(request):
        return _json_response(b.hello())

    async def registry_(request):
        return _json_response(await run_in_threadpool(b.registry_listing))

    async def state(request):
        return _json_response(await run_in_threadpool(b.state_wire))

    async def command(request):
        req, refusal = await body_of(request, "/api/command")
        if refusal is not None:
            return refusal
        status, env = await run_in_threadpool(b.command, *req)
        return _json_response(env, status)

    async def job(request):
        req, refusal = await body_of(request, "/api/job")
        if refusal is not None:
            return refusal
        status, env = await run_in_threadpool(b.submit_job, *req)
        return _json_response(env, status)

    async def job_stop(request):
        return _json_response(await run_in_threadpool(b.stop_job))

    async def script(request):
        return _json_response(await run_in_threadpool(b.script))

    async def events(request):
        try:
            sub = b.hub.subscribe()
        except StreamCapReached as e:
            return _refusal("/api/events", f"/api/events: {e}", 429)
        # subscribed before the first state is read, so no event published
        # in between is lost (at worst the client sees a state twice)
        try:
            first = await run_in_threadpool(b.state_wire)
        except BaseException:
            b.hub.unsubscribe(sub)
            raise
        return _EventStream(b.hub, sub, _events_body(sub, first,
                                                      heartbeat_s))

    async def array(request):
        aid = request.path_params["aid"]
        try:
            data = await run_in_threadpool(b.array_frame, aid)
        except KeyError as e:
            return _refusal("/api/array", f"/api/array: {e.args[0]}", 404)
        return Response(data, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store"})

    async def upload(request):
        ctype = request.headers.get("content-type", "")
        if not ctype.startswith("multipart/form-data"):
            return _refusal("upload", f"upload: the body must be "
                                      f"multipart/form-data, got "
                                      f"{ctype!r}", 422)
        # the size limit, read now (a test lowers it): a declared length
        # over it is refused before the body is read; a body that declares
        # none, or understates it, is counted as it arrives
        limit = UPLOAD_MAX_BYTES
        declared = request.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            return _refusal("upload", _too_large(limit, int(declared)), 413)
        counted = Request(request.scope, _counted(request.receive, limit))
        files, fields = [], []
        try:
            async with counted.form(max_files=UPLOAD_MAX_FILES) as form:
                for key, value in form.multi_items():
                    if isinstance(value, UploadFile):
                        files.append((value.filename or "",
                                      await value.read()))
                    else:
                        fields.append(key)
        except _UploadTooLarge:
            return _refusal("upload", _too_large(limit), 413)
        except HTTPException as e:
            # Starlette's refusal of a malformed or oversized form
            return _refusal("upload", f"upload: the form cannot be read: "
                                      f"{e.detail}", 422)
        if fields:
            return _refusal("upload", f"upload: only files are accepted; "
                                      f"got form field(s) {fields}", 422)
        status, env = await run_in_threadpool(b.upload, files)
        return _json_response(env, status)

    async def shutdown(request):
        raw = await request.body()
        force = False
        if raw.strip():
            try:
                body = json.loads(raw)
            except ValueError as e:
                return _refusal("shutdown", f"shutdown: the body must be "
                                            f"JSON {{force}}: {e}", 422)
            if not isinstance(body, dict) or set(body) - {"force"}:
                return _refusal("shutdown", f"shutdown: the body is "
                                            f"{{\"force\": bool}}, got "
                                            f"{body!r}", 422)
            force = body.get("force", False)
        status, env = await run_in_threadpool(b.shutdown, force)
        return _json_response(env, status)

    async def download(request):
        """GET /api/download/<token>: the download the token names, once,
        as an attachment streamed from disk with its length (so the client
        can count its progress); a temporary file is deleted once sent.
        HEAD (which the GET route also answers) is refused before the
        token is looked at: it would spend the one use and send nothing."""
        from starlette.background import BackgroundTask
        from starlette.responses import FileResponse
        if request.method != "GET":
            return _refusal(DOWNLOAD_ROUTE,
                            f"{DOWNLOAD_ROUTE}: {request.method} is not "
                            f"served on a download link (it would spend its "
                            f"one use); follow the link with GET", 405,
                            {"Allow": "GET"})
        try:
            entry = await run_in_threadpool(b.take_download,
                                            request.path_params["did"])
        except DownloadRefused as e:
            return _refusal(DOWNLOAD_ROUTE, str(e), e.status)
        except CommandRefused as e:
            return _refusal(DOWNLOAD_ROUTE, f"{DOWNLOAD_ROUTE}: {e}", 403)
        headers = {"Cache-Control": "no-store",
                   "Content-Disposition": content_disposition(entry.filename),
                   "X-Content-Type-Options": "nosniff"}
        return FileResponse(entry.path, headers=headers,
                            media_type="application/octet-stream",
                            background=BackgroundTask(b.downloads.served_done,
                                                      entry))

    async def offer_download(request):
        try:
            body = await request.json()
        except ValueError as e:
            return _refusal("download", f"download: the body must be JSON "
                                        f"{{path}}: {e}", 422)
        if not isinstance(body, dict) or set(body) != {"path"}:
            return _refusal("download", f"download: the body is "
                                        f"{{\"path\": text}}, got {body!r}",
                            422)
        status, env = await run_in_threadpool(b.offer_file, body["path"])
        return _json_response(env, status)

    async def no_route(request):
        where = f"{request.method} {request.url.path}"
        # (this also answers a known path asked with the wrong method)
        return _refusal(where, f"{where}: no such route; the routes are "
                               f"{list(ROUTES)}", 404)

    routes = [
        Route("/api/hello", hello, methods=["GET"]),
        Route("/api/registry", registry_, methods=["GET"]),
        Route("/api/state", state, methods=["GET"]),
        Route("/api/command", command, methods=["POST"]),
        Route("/api/job", job, methods=["POST"]),
        Route("/api/job/stop", job_stop, methods=["POST"]),
        Route("/api/script", script, methods=["GET"]),
        Route("/api/events", events, methods=["GET"]),
        Route("/api/array/{aid}", array, methods=["GET"]),
        Route("/api/upload", upload, methods=["POST"]),
        Route("/api/shutdown", shutdown, methods=["POST"]),
        Route("/api/download", offer_download, methods=["POST"]),
        Route("/api/download/{did}", download, methods=["GET"]),
        Route("/api/{rest:path}", no_route,
              methods=["GET", "POST", "PUT", "PATCH", "DELETE"]),
    ]
    static = Path(static_dir) if static_dir is not None else STATIC_DIR
    if (static / "index.html").is_file():
        from starlette.staticfiles import StaticFiles
        routes.append(Mount("/", app=StaticFiles(directory=static,
                                                 html=True)))
    else:
        why = (f"{static} has no index.html" if static.is_dir()
               else f"{static} does not exist")
        page = NOT_BUILT_PAGE.format(why=why, where=static)

        async def not_built(request):
            return HTMLResponse(page)

        routes.append(Route("/", not_built, methods=["GET"]))

    app = Starlette(routes=routes, middleware=[
        Middleware(Guard, token=token, port=port)])
    app.state.backend = b
    return app
