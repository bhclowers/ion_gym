"""The committed web protocol fixtures (web_client/fixtures) are a valid
contract for both the server and the client.

  * every fixture is strict JSON (no NaN tokens) with no per-machine path;
  * every {"$array": id} reference has its binary frame, which parses to
    the shape and dtype the reference states, its elements 8-byte aligned;
  * every command response is a well-formed envelope (ok with a result;
    refused or failed with a message, and a type for failed);
  * the recorded protocol version is the server's, and the recorded
    registry lists exactly the engine's commands, so a command added or
    removed without re-recording the fixtures fails here.
"""
import json
from pathlib import Path

import pytest

from ion_gym.engine import REGISTRY
from ion_gym.web import protocol as P

FX = Path(__file__).resolve().parent.parent / "web_client" / "fixtures"
FILES = sorted(FX.glob("*.json"))


def _refs(o):
    if isinstance(o, dict):
        if "$array" in o:
            yield o
        for v in o.values():
            yield from _refs(v)
    elif isinstance(o, list):
        for v in o:
            yield from _refs(v)


def test_there_are_fixtures():
    assert len(FILES) >= 15


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_fixture_is_a_valid_contract(path):
    text = path.read_text(encoding="utf-8")
    assert "/Users/" not in text and "/home/" not in text
    fx = json.loads(text, parse_constant=lambda c: pytest.fail(
        f"{path.name}: non-strict JSON constant {c}"))
    assert {"request", "response"} <= set(fx)
    assert fx["request"]["path"].startswith("/api/")
    for ref in _refs(fx):
        frame = (FX / "arrays" / f"{ref['$array']}.bin").read_bytes()
        assert (4 + int.from_bytes(frame[:4], "little")) % 8 == 0
        header, arr = P.parse_frame(frame)
        assert header["shape"] == ref["shape"] == list(arr.shape)
        assert header["dtype"] == ref["dtype"]
    resp = fx["response"]
    if fx["request"]["path"] == "/api/command":
        assert resp["command"] == fx["request"]["body"]["name"]
        if resp["ok"]:
            assert "result" in resp and "state" in resp
        else:
            assert resp["kind"] in ("refused", "failed") and resp["message"]
            if resp["kind"] == "failed":
                assert resp["type"]


def test_protocol_version_and_registry_are_current():
    hello = json.loads((FX / "hello.json").read_text(encoding="utf-8"))
    assert hello["response"]["protocol"] == P.PROTOCOL
    reg = json.loads((FX / "registry.json").read_text(encoding="utf-8"))
    names = [c["name"] for c in reg["response"]["commands"]]
    assert names == REGISTRY.names(), \
        "commands changed: re-record the fixtures (the fixture recorder)"
