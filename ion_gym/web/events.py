"""The server's event fan-out: every open event stream (GET /api/events)
is one subscriber with its own queue; the server publishes each event once
and every subscriber gets it.

Events are published from several threads (a command's worker thread, a
job's watcher thread), while each stream is read on an event loop. A
publish therefore hands the event to the subscriber's own loop with
call_soon_threadsafe, the one asyncio call that is safe from another
thread. The event's JSON is written once, at publish time, in strict form
(protocol.dumps), so a value a browser cannot parse fails in the publisher,
loudly, not in the client.

The number of open streams is capped: past the cap, subscribe() refuses
by name. A subscriber that falls too far behind (its queue full) is marked
overflowed; its stream sends a log event saying so and ends, so the client
reconnects and catches up from /api/state and /api/script rather than
silently missing events.
"""
from __future__ import annotations

import asyncio
import logging
import threading

from ion_gym.web import protocol as P

log = logging.getLogger("ion_gym.web")

# events a stream may hold unread before it is dropped as too slow
QUEUE_SIZE = 1000


class StreamCapReached(Exception):
    """Every event-stream slot is taken."""


class Subscriber:
    """One open event stream: the loop it is read on and its queue."""

    def __init__(self, loop, maxsize: int):
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue(maxsize)
        self.overflowed = False

    def offer(self, item) -> None:
        """Runs on the subscriber's loop (call_soon_threadsafe)."""
        if self.queue.full():
            # the stream is not being read fast enough; it ends with a
            # message rather than skipping events without saying so
            self.overflowed = True
            return
        self.queue.put_nowait(item)


class EventHub:
    def __init__(self, max_streams: int = 4, queue_size: int = QUEUE_SIZE):
        if int(max_streams) < 1:
            raise ValueError(f"max_streams must be at least 1, got "
                             f"{max_streams!r}")
        self.max_streams = int(max_streams)
        self.queue_size = int(queue_size)
        self._subs: list = []
        self._lock = threading.Lock()

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._subs)

    def subscribe(self) -> Subscriber:
        """A new subscriber on the running loop; StreamCapReached when
        max_streams are already open. Call it on the loop that will read
        the stream."""
        loop = asyncio.get_running_loop()
        with self._lock:
            if len(self._subs) >= self.max_streams:
                raise StreamCapReached(
                    f"{len(self._subs)} event streams are open, the most "
                    f"this server allows ({self.max_streams}); close one "
                    f"(another tab or client) and connect again")
            sub = Subscriber(loop, self.queue_size)
            self._subs.append(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    def publish(self, event: str, data) -> None:
        """Send one event to every open stream. `data` is wire-ready
        (already encoded by protocol.encode where it needs to be)."""
        text = P.dumps(data)
        with self._lock:
            subs = list(self._subs)
        for sub in subs:
            try:
                sub.loop.call_soon_threadsafe(sub.offer, (event, text))
            except RuntimeError as e:
                # The stream's loop has closed (its server or test client
                # went away without the stream's own cleanup running). The
                # stream cannot receive anything again; it is removed and
                # the removal is logged.
                log.warning("event stream removed: its event loop is gone "
                            "(%s)", e)
                self.unsubscribe(sub)


def sse(event: str, text: str) -> str:
    """One server-sent event. `text` is a single line of JSON (dumps
    escapes newlines inside strings), so one data line carries it."""
    return f"event: {event}\ndata: {text}\n\n"
