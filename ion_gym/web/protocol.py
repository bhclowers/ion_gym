"""The web protocol's encoding: what goes over the wire between the
ion_gym server and the browser client, as plain functions (no server).

Version PROTOCOL. The client refuses another version by name.

Result envelope (JSON, every command):
    {"ok": true,  "command": name, "result": ..., "state": ...,
     "history_length": n}
    {"ok": false, "kind": "refused", "command": name, "message": text}
    (a refusal of one argument adds "arg": its name and "reason": the
    words without the command's name, shown under that argument's field)
    {"ok": false, "kind": "failed",  "command": name, "type": exception
     type name, "message": text, "traceback": the last frames}

Inside a result:
  * a numpy array of ARRAY_MIN_BYTES or more is replaced by a reference
    {"$array": id, "shape": [...], "dtype": "f8", "unit": u} and kept in an
    ArrayStore for GET /api/array/{id}; a smaller one becomes a JSON list
    (its numbers are few and the round trip is not worth it);
  * a number JSON cannot carry (NaN, +inf, -inf) is {"$num": "NaN" |
    "Infinity" | "-Infinity"}: browsers' JSON.parse rejects the bare
    tokens Python's json writes;
  * a dataclass becomes its fields, an enum its name, a set a sorted list,
    a tuple a list, bytes {"$bytes": n} (their size; the bytes travel by
    download), a Path its text. The server offers the bytes at the top of
    a command's result for download first ({"$bytes": n, "$download":
    url, "filename", "expires_s"}: a one-use link, web.downloads);
  * a Plotly figure dict is left as it is: Plotly already writes its
    arrays as base64 typed arrays ({"dtype": "f8", "bdata": ...}).
  * a unit for an array comes from the result's own "units" map (by the
    array's key) or from io.sim_spec.channel_unit for a channel-named key;
    otherwise null. The client converts nothing.

Binary array (GET /api/array/{id}, application/octet-stream):
    4-byte little-endian unsigned header length L, then L bytes of UTF-8
    JSON {"id", "shape", "dtype", "unit", "order": "C", "provenance"},
    then the raw little-endian C-order element bytes. The header is padded
    with trailing spaces (still valid JSON) so the elements start at a
    multiple of 8 bytes: a browser typed array (Float64Array) can then view
    the received buffer in place instead of copying it.
"""
from __future__ import annotations

import dataclasses
import enum
import itertools
import json
import math
import struct
import threading
from pathlib import Path

PROTOCOL = 1

# arrays this size or larger travel binary; smaller ones inline as lists
ARRAY_MIN_BYTES = 1024

# the dtypes the client maps onto typed arrays (numpy str -> wire code)
WIRE_DTYPES = {"float64": "f8", "float32": "f4", "int64": "i8",
               "int32": "i4", "int16": "i2", "uint8": "u1", "bool": "u1"}
_NP_FROM_WIRE = {"f8": "<f8", "f4": "<f4", "i8": "<i8", "i4": "<i4",
                 "i2": "<i2", "u1": "u1"}


class ArrayStore:
    """Arrays referenced by results, by id, within a byte budget. The
    oldest are evicted first when the budget is exceeded, and each
    eviction is recorded (`evicted`), so a client asking for an evicted id
    gets a refusal that says so, not a silent miss."""

    def __init__(self, max_bytes: int = 512 * 1024 * 1024):
        self.max_bytes = int(max_bytes)
        self._items: dict = {}           # id -> (header, bytes), in order
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.evicted: list = []

    def put(self, arr, unit=None, provenance=None) -> dict:
        import numpy as np
        a = np.ascontiguousarray(arr)
        if a.dtype == np.bool_:
            a = a.astype(np.uint8)
        code = WIRE_DTYPES.get(a.dtype.name)
        if code is None:
            raise TypeError(f"no wire dtype for {a.dtype}; known: "
                            f"{sorted(WIRE_DTYPES)}")
        a = a.astype(_NP_FROM_WIRE[code], copy=False)
        with self._lock:
            aid = f"a{next(self._ids)}"
            header = dict(id=aid, shape=list(a.shape), dtype=code, unit=unit,
                          order="C", provenance=provenance)
            self._items[aid] = (header, a.tobytes())
            self._evict()
        return {"$array": aid, "shape": list(a.shape), "dtype": code,
                "unit": unit}

    def _evict(self):
        total = sum(len(b) for _h, b in self._items.values())
        while total > self.max_bytes and len(self._items) > 1:
            old = next(iter(self._items))
            total -= len(self._items.pop(old)[1])
            self.evicted.append(old)

    def frame(self, aid: str) -> bytes:
        """The binary frame of array `aid`; KeyError naming whether it was
        evicted or never existed."""
        with self._lock:
            item = self._items.get(aid)
        if item is None:
            why = ("evicted to stay within the array budget; run the "
                   "command again" if aid in self.evicted else "unknown")
            raise KeyError(f"array {aid!r}: {why}")
        return frame(*item)


def frame(header: dict, raw: bytes) -> bytes:
    """One binary array frame (see the module docstring)."""
    h = json.dumps(header, separators=(",", ":")).encode("utf-8")
    h += b" " * (-(4 + len(h)) % 8)     # elements start 8-byte aligned
    return struct.pack("<I", len(h)) + h + raw


def parse_frame(data: bytes):
    """(header, ndarray) from a binary frame: the reader the tests and the
    fixtures use; the client implements the same in TypeScript."""
    import numpy as np
    (n,) = struct.unpack_from("<I", data, 0)
    header = json.loads(data[4:4 + n].decode("utf-8"))
    arr = np.frombuffer(data[4 + n:], dtype=_NP_FROM_WIRE[header["dtype"]])
    return header, arr.reshape(header["shape"])


def _num(x: float):
    if math.isfinite(x):
        return x
    return {"$num": "NaN" if math.isnan(x) else
            ("Infinity" if x > 0 else "-Infinity")}


def _is_plotly_array(o) -> bool:
    return isinstance(o, dict) and set(o) == {"dtype", "bdata"}


def encode(o, store: ArrayStore, *, key=None, units=None):
    """A command result in wire form (see the module docstring). `key` is
    the dict key the value sits under (for its unit); `units` the
    result's own units map."""
    import numpy as np
    if o is None or isinstance(o, (bool, str)):
        return o
    if isinstance(o, int):
        return o
    if isinstance(o, float):
        return _num(o)
    if isinstance(o, np.generic):
        return encode(o.item(), store, key=key, units=units)
    if isinstance(o, np.ndarray):
        if o.ndim == 0:
            # a 0-D array is one value (its tolist() is a scalar, not a
            # list to iterate)
            return encode(o.item(), store, key=key, units=units)
        if o.nbytes >= ARRAY_MIN_BYTES:
            return store.put(o, unit=_unit_for(key, units))
        return [encode(v, store, key=key, units=units) for v in o.tolist()]
    if isinstance(o, enum.Enum):
        return o.name
    if isinstance(o, (bytes, bytearray)):
        return {"$bytes": len(o)}
    if isinstance(o, Path):
        return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: encode(getattr(o, f.name), store, key=f.name,
                               units=units)
                for f in dataclasses.fields(o)}
    if isinstance(o, dict):
        if _is_plotly_array(o):
            return o
        sub_units = o.get("units") if isinstance(o.get("units"), dict) \
            else units
        return {str(k): encode(v, store, key=str(k), units=sub_units)
                for k, v in o.items()}
    if isinstance(o, (set, frozenset)):
        return [encode(v, store, key=key, units=units)
                for v in sorted(o, key=repr)]
    if isinstance(o, (list, tuple)):
        return [encode(v, store, key=key, units=units) for v in o]
    raise TypeError(f"no wire form for {type(o).__name__} (under key "
                    f"{key!r}); give it one in ion_gym.web.protocol")


def _unit_for(key, units):
    if key is None:
        return None
    if units and key in units:
        return units[key]
    from ion_gym.io.sim_spec import channel_unit
    return channel_unit(key)


def ok(command: str, result, store: ArrayStore, state=None,
       history_length=None) -> dict:
    """The envelope of a command that ran. A command that returns nothing
    is a defect, and is refused here loudly, as on every front end."""
    if result is None:
        raise RuntimeError(f"{command} returned nothing: every command must "
                           f"return what it did; this is a defect in the "
                           f"command")
    out = {"ok": True, "command": command,
           "result": encode(result, store)}
    if state is not None:
        out["state"] = encode(state, store)
    if history_length is not None:
        out["history_length"] = int(history_length)
    return out


def refused(command: str, message: str, arg: str | None = None,
            reason: str | None = None) -> dict:
    """The envelope of a refusal. With `arg`, the refusal concerns that one
    argument, and `reason` is its words without the command's name, for a
    front end to show under that argument's field."""
    out = {"ok": False, "kind": "refused", "command": command,
           "message": str(message)}
    if arg is not None:
        if reason is None:
            raise ValueError(f"a refusal of {command}'s argument {arg!r} "
                             f"needs its reason")
        out.update(arg=arg, reason=str(reason))
    return out


def refused_of(command: str, exc) -> dict:
    """The envelope of a CommandRefused: its message, and its argument and
    reason when it concerns one argument."""
    return refused(command, str(exc), arg=exc.arg,
                   reason=exc.reason if exc.arg is not None else None)


def failed(command: str, exc: BaseException) -> dict:
    """The envelope of a failure, with the engine's short traceback (the
    last frames, engine.diagnostics.short_traceback; "" for an exception
    that was never raised)."""
    from ion_gym.engine.diagnostics import short_traceback
    return {"ok": False, "kind": "failed", "command": command,
            "type": type(exc).__name__, "message": str(exc),
            "traceback": short_traceback(exc)}


def dumps(obj) -> str:
    """Strict JSON (no NaN tokens: encode() already replaced them; a stray
    one raises here rather than reaching a browser that cannot read it)."""
    return json.dumps(obj, allow_nan=False, separators=(",", ":"))
