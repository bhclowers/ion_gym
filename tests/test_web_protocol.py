"""The web protocol's encoding (ion_gym.web.protocol): the contract the
server and the browser client share.

  * numbers JSON cannot carry (NaN, +-inf) travel as {"$num": ...}, and
    dumps() refuses any that slipped through, since browsers cannot parse
    them;
  * a small array inlines as a list, a large one becomes a reference whose
    binary frame round-trips bit for bit, every wire dtype included;
  * an array's unit comes from the result's units map or the channel
    table, never guessed;
  * dataclasses, enums, bytes, paths, sets and Plotly typed arrays take
    their stated forms; anything else is refused by type and key;
  * a command that returns nothing fails loudly; refusals and failures
    have their envelopes;
  * an evicted array is refused saying so.
"""
import dataclasses
import enum
import json
from pathlib import Path

import numpy as np
import pytest

from ion_gym.web import protocol as P


def test_non_finite_numbers_are_tagged_and_strict_json_refuses_them():
    s = P.ArrayStore()
    out = P.encode({"a": float("nan"), "b": float("inf"),
                    "c": -float("inf"), "d": 1.5}, s)
    assert out == {"a": {"$num": "NaN"}, "b": {"$num": "Infinity"},
                   "c": {"$num": "-Infinity"}, "d": 1.5}
    P.dumps(out)
    with pytest.raises(ValueError):
        P.dumps({"x": float("nan")})


def test_small_arrays_inline_and_large_arrays_round_trip_binary():
    s = P.ArrayStore()
    assert P.encode(np.arange(3.0), s) == [0.0, 1.0, 2.0]
    for dt, code in (("float64", "f8"), ("float32", "f4"), ("int64", "i8"),
                     ("int32", "i4"), ("int16", "i2"), ("uint8", "u1")):
        # 2000 elements: over ARRAY_MIN_BYTES for every dtype, u1 included
        a = (np.arange(2000) % 97).astype(dt).reshape(40, 50)
        ref = P.encode(a, s)
        assert ref["dtype"] == code and ref["shape"] == [40, 50]
        raw = s.frame(ref["$array"])
        # the elements start 8-byte aligned (a browser views them in place)
        assert (4 + int.from_bytes(raw[:4], "little")) % 8 == 0
        header, back = P.parse_frame(raw)
        assert header["id"] == ref["$array"] and header["order"] == "C"
        assert back.dtype.str.endswith(code[1:]) or code == "u1"
        np.testing.assert_array_equal(back, a)
    flags = np.zeros(2000, bool)
    flags[::3] = True
    _h, back = P.parse_frame(s.frame(P.encode(flags, s)["$array"]))
    np.testing.assert_array_equal(back.astype(bool), flags)


def test_units_come_from_the_result_or_the_channel_table():
    s = P.ArrayStore()
    big = np.zeros(500)
    out = P.encode({"units": {"tof_mean": "us"}, "tof_mean": big,
                    "x": big, "mystery": big}, s)
    assert out["tof_mean"]["unit"] == "us"
    assert out["x"]["unit"] == "mm"            # channel table
    assert out["mystery"]["unit"] is None      # not guessed


class _Fate(enum.Enum):
    LOST = 1


@dataclasses.dataclass
class _Row:
    name: str
    fate: _Fate
    data: bytes


def test_stated_forms_and_a_refusal_for_anything_else():
    s = P.ArrayStore()
    out = P.encode({"row": _Row("ion 0", _Fate.LOST, b"abc"),
                    "where": Path("/tmp/x"), "tags": {"b", "a"},
                    "pair": (1, 2), "fig": {"dtype": "f8", "bdata": "AA=="},
                    "n": np.float32(2.5)}, s)
    assert out == {"row": {"name": "ion 0", "fate": "LOST",
                           "data": {"$bytes": 3}},
                   "where": "/tmp/x", "tags": ["a", "b"], "pair": [1, 2],
                   "fig": {"dtype": "f8", "bdata": "AA=="}, "n": 2.5}
    with pytest.raises(TypeError, match="under key 'odd'"):
        P.encode({"odd": object()}, s)


def test_envelopes():
    s = P.ArrayStore()
    e = P.ok("deck.show", {"name": "x"}, s, state={"deck": "x"},
             history_length=2)
    assert e == {"ok": True, "command": "deck.show",
                 "result": {"name": "x"}, "state": {"deck": "x"},
                 "history_length": 2}
    with pytest.raises(RuntimeError, match="returned nothing"):
        P.ok("session.undo", None, s)
    assert P.refused("a.b", "no") == {"ok": False, "kind": "refused",
                                      "command": "a.b", "message": "no"}
    f = P.failed("a.b", OSError("disk"))
    assert f["kind"] == "failed" and f["type"] == "OSError"
    json.loads(P.dumps(e))


def test_an_evicted_array_is_refused_saying_so():
    s = P.ArrayStore(max_bytes=10_000)
    first = P.encode(np.zeros(1000), s)["$array"]       # 8000 bytes
    P.encode(np.zeros(1000), s)                         # evicts the first
    assert first in s.evicted
    with pytest.raises(KeyError, match="evicted"):
        s.frame(first)
    with pytest.raises(KeyError, match="unknown"):
        s.frame("a999")
