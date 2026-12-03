"""Launching the web server (`ion-gym ui`): bind 127.0.0.1, make the
launch token, write it to a user-only file, print the URL, open it in the
browser, serve until interrupted.

The token travels in the URL's fragment (http://127.0.0.1:N/#t=...): a
fragment is never sent to a server or in a Referer header, and the client
removes it from the address bar after reading it. The token file
(<cache>/.web/<port>.token, mode 0600, removed at exit) lets a second local
client attach to a running server without the token passing through a
command line. Its folder is a reserved name of the field cache
(io.fa_cache.RESERVED_DIRS): not listed as a cache entry, and kept when
the cache is cleared.

The socket is bound here, before the app is made, so a request for port 0
(any free port) knows its port in time for the Host/Origin guard and the
URL; uvicorn then serves on that socket. Only 127.0.0.1 is ever bound.
"""
from __future__ import annotations

import logging
import os
import secrets
import socket
from pathlib import Path

from ion_gym.web.app import create_app

log = logging.getLogger("ion_gym.web")

HOST = "127.0.0.1"
# seconds open connections (event streams) get to finish at shutdown
SHUTDOWN_GRACE_S = 3


def token_file(port: int) -> Path:
    """Where the token of the server on `port` is written."""
    from ion_gym.io.fa_cache import RESERVED_DIRS
    from ion_gym.io.paths import cache_root
    return Path(cache_root()) / RESERVED_DIRS[0] / f"{int(port)}.token"


def write_token_file(port: int, token: str) -> Path:
    """Write the token to a file only this user can read (0600, in a 0700
    folder). A file left by a server that died on this port is replaced,
    and the replacement is logged: this process holds the port now, so
    that server is gone. So is a link left at that name, dangling or not
    (exists() is False for a dangling one, and O_EXCL refused it, so the
    server did not start); the link is removed, never followed."""
    path = token_file(port)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists() or path.is_symlink():
        log.warning("replacing a stale token file %s (left by a server "
                    "that did not exit cleanly)", path)
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if hasattr(os, "fchmod"):
            # the umask can only narrow 0600; this states the mode outright
            os.fchmod(fd, 0o600)
        # else Windows, where os has no fchmod (Python 3.12) and a mode
        # sets only the read-only flag: the file is private because the
        # default cache folder (~/.ion_gym_cache) lies in the user's
        # profile, whose access list admits only this user (and
        # administrators); an ION_GYM_CACHE set elsewhere has that
        # folder's own access list
        os.write(fd, token.encode("ascii"))
    finally:
        os.close(fd)
    return path


def remove_token_file(path: Path) -> None:
    """Remove the token file at exit. A file already gone is reported, not
    ignored: something else removed this server's file."""
    if path.exists():
        path.unlink()
    else:
        log.warning("token file %s was already gone at exit", path)


class Launch:
    """A bound, ready-to-serve server: socket, port, token, URL, app.
    serve() runs it until interrupted (or until server.should_exit is
    set) and removes the token file however it ends.

    prewarm: serve() starts the kernel prewarm (engine.prewarm) on a
    daemon thread as it begins to serve; record_budget_gb: the session's
    record RAM budget (session.set_options; None derives it from the
    machine's RAM)."""

    def __init__(self, deck=None, port: int = 0, *, static_dir=None,
                 uploads=None, allow_dirs=(), prewarm: bool = False,
                 record_budget_gb=None):
        import uvicorn
        self.prewarm = bool(prewarm)
        port = int(port)
        if not 0 <= port <= 65535:
            raise ValueError(f"port must be 0 (any free port) or 1..65535, "
                             f"got {port}")
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            try:
                self.sock.bind((HOST, port))
            except OSError as e:
                raise OSError(e.errno, f"cannot listen on {HOST}:{port}: "
                                       f"{e.strerror}; choose another "
                                       f"--port, or 0 for any free "
                                       f"port") from e
            # listening now, so a browser opened before uvicorn starts
            # waits in the backlog instead of being refused
            self.sock.listen(128)
            self.port = self.sock.getsockname()[1]
            self.token = secrets.token_urlsafe(32)
            self.app = create_app(token=self.token, port=self.port,
                                  deck=deck, static_dir=static_dir,
                                  uploads=uploads, allow_dirs=allow_dirs,
                                  on_shutdown=self.request_exit,
                                  record_budget_gb=record_budget_gb)
            self.url = f"http://{HOST}:{self.port}/#t={self.token}"
            self.server = uvicorn.Server(uvicorn.Config(
                self.app, log_level="info", lifespan="off", ws="none",
                proxy_headers=False, server_header=False,
                timeout_graceful_shutdown=SHUTDOWN_GRACE_S))
            self.token_path = write_token_file(self.port, self.token)
        except BaseException:
            self.sock.close()
            raise

    def request_exit(self) -> None:
        """End serve() as a clean exit (the client's Quit): uvicorn
        finishes the requests in flight, then serve() removes the token
        file and returns."""
        self.server.should_exit = True

    def serve(self) -> None:
        restore = _exit_on_terminate()
        backend = self.app.state.backend
        # the engine's output, also as `log` events, for the server's life.
        # Installed after uvicorn's logging is configured (Config, in
        # __init__), so the server's own log lines keep writing to the
        # terminal directly and are not sent as engine output.
        backend.install_output_tee()
        try:
            if self.prewarm:
                # after the tee, so its start and finish lines (with the
                # time taken) also reach the clients as `log` events; on
                # its own daemon thread, so neither the ready line nor any
                # request waits for it
                from ion_gym.engine.prewarm import start_prewarm_thread
                start_prewarm_thread()
            self.server.run(sockets=[self.sock])
        finally:
            try:
                # the memory log stops (and its last line is teed) before
                # the tee is removed
                backend.close()
            finally:
                try:
                    backend.remove_output_tee()
                finally:
                    remove_token_file(self.token_path)
                    self.sock.close()
                    restore()


def _exit_on_terminate():
    """Make SIGTERM and SIGHUP an ordinary exit (SystemExit) while the
    server runs, so serve()'s cleanup, the token file's removal, runs.

    uvicorn catches SIGTERM, shuts down, restores the handlers it found and
    raises the signal again. Under the default handler that second SIGTERM
    ends the process at once, skipping every finally block, which left the
    token file behind whenever a terminal closed or a process manager
    stopped the server. A handler that raises SystemExit is what uvicorn
    restores and re-raises into instead. Signal handlers can be set only on
    the main thread (uvicorn captures none elsewhere either), so off it
    nothing changes. Returns the function that puts the old handlers
    back."""
    import signal
    import threading
    if threading.current_thread() is not threading.main_thread():
        return lambda: None

    def _exit(signum, _frame):
        raise SystemExit(128 + signum)

    sigs = [signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        sigs.append(signal.SIGHUP)
    old = {s: signal.signal(s, _exit) for s in sigs}

    def restore():
        for s, h in old.items():
            signal.signal(s, h)
    return restore


def run(deck=None, port: int = 0, open_browser: bool = True, *,
        static_dir=None, allow_dirs=(), prewarm: bool = False,
        record_budget_gb=None) -> None:
    """`ion-gym ui`: serve the web client on 127.0.0.1:<port> (0: any free
    port) until interrupted; print the URL with its token and, when
    open_browser, open it in the default browser. prewarm and
    record_budget_gb as Launch."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO,
                            format="%(levelname)s %(name)s: %(message)s")
    launch = Launch(deck=deck, port=port, static_dir=static_dir,
                    allow_dirs=allow_dirs, prewarm=prewarm,
                    record_budget_gb=record_budget_gb)
    print(f"ion_gym web client: {launch.url}", flush=True)
    print(f"token file: {launch.token_path}", flush=True)
    if open_browser:
        import webbrowser
        if not webbrowser.open(launch.url):
            log.warning("no browser could be opened; open the URL above "
                        "by hand")
    launch.serve()
