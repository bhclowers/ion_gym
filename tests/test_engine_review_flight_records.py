"""A stage-born beam reads its relative births file beside the assembly,
and a flight stopped before any ion finished records nothing.

staged_flight.stage_births rebuilt the birth stage from the document
alone, without the assembly's file, so a relative births_file was looked
for in the working folder. And fly.run stopped before its first ion
recorded ions=[], which names no ion: the exported script could not be
replayed. Now stage_births is given the assembly's file, and a flight
stopped with no ion finished ends as a stop with nothing stored or
recorded. Toy decks only, on a temporary cache.
"""
import json

import pytest

from ion_gym.engine import Session
from ion_gym.engine.commands import fly as fly_cmd
from ion_gym.engine.script import export_script, replay
from ion_gym.io.births import write_births
from tests.support import toy_decks

V_MM_US = 4.39        # about 10 eV at m/z 100


@pytest.fixture
def iso(tmp_path, monkeypatch):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path / "cache"))
    from ion_gym.physics import build_rz
    build_rz.clear_memory_cache()
    return tmp_path


def test_a_stage_born_beam_reads_its_births_file_beside_the_assembly(
        iso, monkeypatch):
    rows = [[1.0, 0.0, 0.0, V_MM_US, 0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0, V_MM_US, 0.0, 0.0, 0.0]]
    folder = iso / "instrument"
    folder.mkdir()
    write_births(folder / "births.csv", rows)
    doc = toy_decks.gas_assembly()
    doc["stages"][0]["spec"]["source"].update(
        distribution="file", births_file="births.csv", n_ions=2)
    doc["stages"][0]["gas"] = "vacuum"
    path = toy_decks.write_assembly(folder, doc)
    # the working folder holds no births.csv: only the assembly's does
    elsewhere = iso / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    s = Session()
    s.execute("assembly.load", {"path": str(path)})
    job = s.submit("assembly.fly", {})
    job.join(300)
    assert job.status == "done", (job.status, job.error)
    assert s.assembly.held.flight is not None
    # the packet is the file's rows (identity pose)
    from ion_gym.physics.staged_flight import stage_births
    beam = stage_births(doc, loaded_from=path)
    got = [v for r in beam["ions"] for v in r[:6]]
    assert got == pytest.approx([v for r in rows for v in r[:6]])


def test_a_flight_stopped_before_any_ion_is_not_recorded(iso, monkeypatch):
    d = toy_decks.deck("rz")
    d["source"]["seed"] = 5
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    real = fly_cmd.LiveFlight

    def stop_first(**kw):
        # the flight's stop hook is armed by now: stopping here ends the
        # flight before its first ion
        s.job.stop("stopped by the test")
        return real(**kw)

    monkeypatch.setattr(fly_cmd, "LiveFlight", stop_first)
    job = s.submit("fly.run", {"workers": 1})
    job.join(300)
    assert job.status == "stopped", (job.status, job.error)
    assert "before any ion finished" in str(job.error)
    assert [h["cmd"] for h in s.history] == ["deck.load_json"]
    assert s.runs == {}
    assert s.state()["pipeline"]["fly"]["status"] != "running"
    # the script replays
    r, _out = replay(export_script(s))
    assert r.spec.name == s.spec.name
