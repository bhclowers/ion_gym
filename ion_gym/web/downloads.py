"""Downloads: a file sent to the browser once through GET
/api/download/<token>: bytes a command returned, a temporary file a save
made to send (engine.deckfile.SentFile), or a file in the allowed folders.

A browser saves a download by following a link (or the client fetches it
and writes it where the person chose), and a link cannot carry the
Authorization header every other /api/ request needs. So each download
gets its own token, made and checked like the server's launch token
(secrets.token_urlsafe(32), compared in constant time, never echoed in a
refusal), that is:
  * scoped to one result: it names exactly one file, and nothing else;
  * single use: taking it removes it, so a second request for the same
    token is refused;
  * short lived: it expires TTL_S seconds after it was made.
A token is only ever made in answer to an authorized request (a command,
or POST /api/download naming a file), so holding one proves the holder
was given it by this server.

Every download is streamed from disk with its length. Bytes a command
returned are written once to a temporary file in this server's download
folder (`folder`, the engine's io.paths.downloads_dir by default), so
nothing waits in memory for the browser and a large save is limited by the
disk, not by a memory budget. A temporary file is deleted once it has been
served (served_done), when its link expires unused, or when the server
closes; files a server left behind (one that crashed) are deleted by the
next server to start, once they are older than STALE_S. A file from the
allowed folders is the user's own: it is served as it is and never
deleted; its path was confined when the token was made, and the route
confines it again when it serves it (a file replaced by a link to
somewhere else in between is refused).
"""
from __future__ import annotations

import hmac
import logging
import os
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("ion_gym.web")

# seconds a download token stays valid after it was made
TTL_S = 300.0
# a temporary file this old in the download folder belongs to no live
# server (every link lasts TTL_S), so a server starting deletes it
STALE_S = 24 * 3600.0
# URL path of the route that serves a token
ROUTE = "/api/download"


@dataclass
class Entry:
    """One download: the file served (path), the name the browser saves it
    under, its size, when its token expires, and whether the file is this
    server's temporary copy (deleted once served) or a file in the allowed
    folders (the user's own, never deleted)."""
    filename: str
    n_bytes: int
    expires: float
    path: str
    temporary: bool = False


class DownloadRefused(LookupError):
    """A token that names no download: unknown, already used or expired.
    The message says which, never the token."""

    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


class Downloads:
    """The downloads waiting to be taken, by token. `clock` gives the time
    in seconds (time.monotonic; a test passes its own); `folder` is where
    temporary files are written (default: io.paths.downloads_dir())."""

    def __init__(self, *, ttl_s: float = TTL_S, clock=time.monotonic,
                 folder=None):
        if ttl_s <= 0:
            raise ValueError(f"ttl_s must be more than 0, got {ttl_s!r}")
        self.ttl_s = float(ttl_s)
        self.clock = clock
        if folder is None:
            from ion_gym.io.paths import downloads_dir
            folder = downloads_dir()
        self.folder = Path(folder)
        self._items: dict = {}           # token -> Entry, oldest first
        self._served: dict = {}          # temporary path -> time taken
        self._expired = 0                # tokens that ran out, counted
        self._lock = threading.Lock()
        self._sweep_stale()

    # ----------------------------------------------------------- offer
    def offer_bytes(self, data: bytes, filename: str) -> dict:
        """Write `data` once to a temporary file and offer it for one
        download as `filename`; its offer."""
        from ion_gym.engine.deckfile import SEND_PREFIX
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError(f"offer_bytes takes bytes, got "
                            f"{type(data).__name__}")
        name = _check_name(filename)
        self.folder.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=SEND_PREFIX,
                                   suffix=Path(name).suffix, dir=self.folder)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        except OSError:
            Path(tmp).unlink(missing_ok=True)
            raise
        return self._add(Entry(filename=name, n_bytes=len(data), path=tmp,
                               temporary=True,
                               expires=self.clock() + self.ttl_s))

    def offer_sent(self, sent) -> dict:
        """One download of a temporary file a save made to send (an
        engine.deckfile.SentFile), deleted once served; its offer. The file
        must lie in this server's download folder, where the session writes
        them (Session.sends): a file anywhere else is not this server's to
        delete, and is refused."""
        p = Path(sent.path).resolve()
        if p.parent != self.folder.resolve():
            raise ValueError(f"{sent.path} is not in the download folder "
                             f"{self.folder}; a file sent is written there "
                             f"(Session.sends)")
        return self._add(Entry(filename=_check_name(sent.filename),
                               n_bytes=int(sent.n_bytes), path=str(p),
                               temporary=True,
                               expires=self.clock() + self.ttl_s))

    def offer_file(self, path: str, n_bytes: int, filename: str) -> dict:
        """One download of the file at `path` (in the allowed folders,
        already confined by the caller; never deleted) as `filename`; its
        offer."""
        return self._add(Entry(filename=_check_name(filename),
                               n_bytes=int(n_bytes), path=str(path),
                               expires=self.clock() + self.ttl_s))

    def _add(self, entry: Entry) -> dict:
        token = secrets.token_urlsafe(32)
        with self._lock:
            self._purge()
            self._items[token] = entry
        return dict(url=f"{ROUTE}/{token}", filename=entry.filename,
                    n_bytes=entry.n_bytes, expires_s=self.ttl_s)

    def _purge(self) -> None:
        """Drop the expired tokens, deleting their temporary files, and
        delete served files whose serving never reported its end (a
        transfer the browser broke off) once TTL_S has passed since they
        were taken."""
        now = self.clock()
        for t in [t for t, e in self._items.items() if e.expires <= now]:
            e = self._items.pop(t)
            self._expired += 1
            if e.temporary:
                self._delete(e.path)
        for p in [p for p, at in self._served.items()
                  if at + self.ttl_s <= now]:
            if self._delete(p):
                del self._served[p]

    @staticmethod
    def _delete(path) -> bool:
        """Delete a temporary file; True once it is gone. A file still open
        elsewhere (a transfer still reading it, on a system that refuses to
        delete an open file) stays listed and is tried again at the next
        purge; the reason is logged."""
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as e:
            log.info("download file %s not deleted yet (%s); tried again "
                     "later", path, e)
            return False
        return True

    # ------------------------------------------------------------ take
    def take(self, token: str) -> Entry:
        """The download a token names, removed so it cannot be taken
        again; DownloadRefused (404, or 410 once expired) otherwise. A
        temporary file is then served once and deleted by served_done."""
        given = str(token).encode("utf-8")
        with self._lock:
            now = self.clock()
            found = None
            # every held token is compared, each in constant time
            for t in list(self._items):
                if hmac.compare_digest(given, t.encode("utf-8")):
                    found = t
            if found is None:
                raise DownloadRefused(
                    f"{ROUTE}: no such download: the link is unknown or was "
                    f"used already (each link works once; ask for the "
                    f"download again)", 404)
            entry = self._items.pop(found)
            if entry.expires <= now:
                self._expired += 1
                if entry.temporary:
                    self._delete(entry.path)
                raise DownloadRefused(
                    f"{ROUTE}: this download link expired "
                    f"{self.ttl_s:g} s after it was made; ask for the "
                    f"download again", 410)
            if entry.temporary:
                self._served[entry.path] = now
            return entry

    def served_done(self, entry: Entry) -> None:
        """The route has sent (or stopped sending) `entry`: its temporary
        file is deleted. A file from the allowed folders is left alone."""
        if not entry.temporary:
            return          # the user's own file, served as it is
        with self._lock:
            if self._delete(entry.path):
                self._served.pop(entry.path, None)

    def close(self) -> None:
        """Delete every temporary file this server still holds or is
        serving (the server is stopping)."""
        with self._lock:
            paths = [e.path for e in self._items.values() if e.temporary]
            paths += list(self._served)
            self._items.clear()
            self._served.clear()
        for p in paths:
            self._delete(p)

    def _sweep_stale(self) -> None:
        """Delete what a server that did not close left in the folder: the
        temporary files and folders (SEND_PREFIX) older than STALE_S. A
        younger one may be another running server's, so it is kept."""
        from ion_gym.engine.deckfile import SEND_PREFIX
        if not self.folder.is_dir():
            return          # nothing was ever written there
        cutoff = time.time() - STALE_S
        for p in self.folder.iterdir():
            if not p.name.startswith(SEND_PREFIX):
                continue    # not a file a server wrote
            try:
                if p.lstat().st_mtime >= cutoff:
                    continue    # may be a running server's
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            except OSError as e:
                log.warning("a stale download file %s was not deleted: %s",
                            p, e)

    @property
    def held(self) -> int:
        with self._lock:
            return len(self._items)


def _check_name(filename: str) -> str:
    """A file name a browser can be told to save under: a plain name with
    no folder part and no control character."""
    name = str(filename)
    if (not name or name in (".", "..") or "/" in name or "\\" in name
            or any(ord(c) < 32 or ord(c) == 127 for c in name)):
        raise ValueError(f"download file name {name!r} is not a plain file "
                         f"name")
    return name


def content_disposition(filename: str) -> str:
    """The attachment header for `filename`: an ASCII fallback in quotes
    and the exact name in RFC 5987 form."""
    from urllib.parse import quote
    ascii_name = "".join(c if 32 <= ord(c) < 127 and c not in '"\\'
                         else "_" for c in filename)
    return (f'attachment; filename="{ascii_name}"; '
            f"filename*=UTF-8''{quote(filename, safe='')}")
