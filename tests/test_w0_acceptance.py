"""W0 acceptance (web-shell plan, section 10): every action that changes
the deck, builds or flies is a registered engine command, and a script
exported from the session replays headless to the same results.

Exercised on four routes, as toy decks (r-z lens, r-z RF ring stack in
gas, planar RF quadrupole, 3-D STL RF quadrupole), each in random mode
(seed null), as a user would: load the deck, edit the ion count, the beam
energy, an electrode's DC and an RF drive's amplitude, solve, fly.
Checked:
  * every history entry is a registered command;
  * the edits are recorded as section commands naming what changed;
  * solving and flying are field.solve and fly.run;
  * the exported script, replayed in a fresh session, rebuilds the live
    deck exactly and flies the same ions to the same fates and the same
    statistics.
"""
import json

import pytest

from tests.support import toy_decks

DECKS = ["rz", "rz_rf", "planar_rf",
         # 3-D: an STL build (meshes resolved against the deck's own
         # folder, which a replayed script must carry) on the 3-D kernel
         "xyz_stl_rf"]


def _plain(o):
    return json.loads(json.dumps(o, sort_keys=True, default=str))


@pytest.mark.parametrize("deck", DECKS)
def test_a_session_is_engine_commands_and_replays(deck, tmp_path):
    from ion_gym.engine import REGISTRY, Session
    from ion_gym.engine.script import export_script, replay
    from ion_gym.physics.ion_envelope import summary_fate

    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(deck, tmp_path))})
    g = s.spec.geometry

    # edits, as a user makes them
    s.execute("source.set", {"n_ions": 3,
                             "ke_hi": float(s.spec.source.ke_hi) + 1.0})
    set_groups = {d.name for d in g.dc_groups if d.mode == "set"}
    free = [e for e in g.electrodes if e.dc_group not in set_groups]
    if free:
        s.execute("drive.set_dc", {"electrode": free[0].name,
                                   "volts": float(free[0].dc) + 1.5})
    if g.rf_groups:
        grp = g.rf_groups[0]
        s.execute("drive.set_group", {"name": grp.name,
                                      "amplitude_v": float(grp.amplitude_v)
                                      + 1.0})
    edits = {h["cmd"] for h in s.history}
    assert "source.set" in edits
    if free:
        assert "drive.set_dc" in edits
    if g.rf_groups:
        assert "drive.set_group" in edits

    s.execute("field.solve", {})                                    # solve
    s.execute("fly.run", {"workers": 2})                            # fly
    fin = s.runs[s.active]
    assert not fin.stopped_early and fin.done == fin.total
    stats = s.execute("analysis.stats")

    cmds = [h["cmd"] for h in s.history]
    unknown = sorted(set(cmds) - set(REGISTRY.names()))
    assert not unknown, f"not registered commands: {unknown}"
    assert "field.solve" in cmds and cmds[-2:] == ["fly.run",
                                                   "analysis.stats"]

    r, outs = replay(export_script(s))
    again = r.runs[r.active]
    assert r.spec.to_json() == s.spec.to_json()
    assert [x.index for x in again.results] == [x.index for x in fin.results]
    assert [summary_fate(x.summary) for x in again.results] == \
        [summary_fate(x.summary) for x in fin.results]
    assert _plain(outs[-1]) == _plain(stats)
