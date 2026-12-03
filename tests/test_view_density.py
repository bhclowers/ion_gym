"""Live paths and the path density, on one toy flight: the r-z RF ring
stack of tests/support/toy_decks.py with six ions of each of its two
masses, flown once per module.

  L1  a running flight's finished ions are read as batches (view.paths
      live, since): each batch is the ions finished since, colored by the
      flight's masses, thinned as the stored run will be; the refusals;
  L2  fly.run as a job feeds the snapshot, and its progress counts the
      fates in the engine's words;
  L3  what live paths cannot offer (a recorded channel; a density while
      no run is stored), and why no run is on display, in the engine's
      words;
  D1  view.density bins every record of every ion, each weighted by the
      time it stands for, per cell of the z-r section (not divided by r);
      one species; the end of every ion; the refusals.
"""
import json

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.engine.dispatch import Dispatcher
from ion_gym.engine.jobs import Job
from ion_gym.engine.runs import LiveFlight
from tests.support import toy_decks

N_PER_MASS = 6


def _session():
    d = toy_decks.deck("rz_rf")
    d["source"]["n_ions"] = N_PER_MASS
    s = Session()
    s.execute("deck.load_json", {"text": json.dumps(d)})
    return s


@pytest.fixture(scope="module")
def flown():
    s = _session()
    s.execute("fly.run", {"workers": 1})
    return s


def _live(session, order):
    """A fake running fly.run whose live snapshot holds the stored run's
    ions, finished in `order` (places in the flight)."""
    run = session.runs[session.active]
    masses = sorted({float(r.summary["mz"]) for r in run.results})
    live = LiveFlight(name="live run", order=range(len(run.results)),
                      keep_traj=True, cols=run.cols,
                      provenance=run.provenance, masses=masses)
    job = Job("fly.run", {})
    job.live = live
    session.job = job
    return run, live


def test_L1_live_batches_are_the_ions_finished_since(flown):
    order = [5, 0, 11, 3, 7, 1, 9, 2, 10, 4, 8, 6]
    run, live = _live(flown, order)
    try:
        live.take([run.results[p] for p in order[:5]])
        a = flown.call("view.paths", {"live": True})
        assert a["live"]["done"] == 5 and a["live"]["batch"] == 5
        assert a["live"]["stored"] is False
        assert list(a["ion"]) == order[:5]
        mass_keys = [s["key"] for s in a["series_info"]]
        assert mass_keys == ["100", "200"]     # the flight's, not the batch's
        assert sum(a["live"]["fates"].values()) == 5
        live.take([run.results[p] for p in order])
        b = flown.call("view.paths", {"live": True, "since": 5})
        assert list(b["ion"]) == order[5:] and b["live"]["done"] == 12
        empty = flown.call("view.paths", {"live": True, "since": 12})
        assert empty["live"]["batch"] == 0 and len(empty["positions"]) == 0
        assert [s["key"] for s in empty["series_info"]] == ["100", "200"]
        # thinned as the stored run will be: every 4th ion past 3 paths,
        # over two batches
        run, live = _live(flown, order)
        thin = []
        for k in (0, 6):
            live.take([run.results[p] for p in order[:k + 6]])
            thin.append(flown.call("view.paths", {"live": True, "since": k,
                                                  "max_paths": 3}))
        stored = flown.call("view.paths", {"max_paths": 3})
        live_ions = sorted(int(i) for t in thin for i in t["ion"])
        assert live_ions == sorted(int(i) for i in stored["ion"])
        assert thin[0]["live"]["j"] == stored["decimation"]["path_stride"]
        with pytest.raises(CommandRefused, match="known only when the run "
                                                 "lands"):
            flown.call("view.paths", {"live": True, "color_by": "channel",
                                      "channel": "t"})
        with pytest.raises(CommandRefused, match="outside 0 to 12"):
            flown.call("view.paths", {"live": True, "since": 13})
        live.keep_traj = False
        with pytest.raises(CommandRefused, match="keeps no trajectories"):
            flown.call("view.paths", {"live": True})
    finally:
        flown.job = None
    with pytest.raises(CommandRefused, match="no job is running"):
        flown.call("view.paths", {"live": True})
    with pytest.raises(CommandRefused, match="since applies to live"):
        flown.call("view.paths", {"since": 2})


def test_L3_what_a_first_flight_cannot_offer_its_live_paths(flown):
    """The live statement names, in the engine's words, why live paths
    take no recorded channel and, while no run is stored, why there is no
    density; the state says why no run is on display."""
    from ion_gym.engine.commands.view import LIVE_CHANNEL_WHY
    order = list(range(2 * N_PER_MASS))
    run, live = _live(flown, order)
    runs, active = dict(flown.runs), flown.active
    try:
        live.take([run.results[p] for p in order[:3]])
        a = flown.call("view.paths", {"live": True})["live"]
        assert a["disabled"] == dict(channel=LIVE_CHANNEL_WHY, density=None)
        assert flown.state()["active_why"] is None
        # a first flight: nothing stored yet
        flown.runs.clear()
        flown.active = None
        b = flown.call("view.paths", {"live": True})["live"]
        assert b["disabled"] == dict(channel=LIVE_CHANNEL_WHY,
                                     density="no run is stored")
        assert flown.state()["active_why"] == "no run is stored"
    finally:
        flown.job = None
        flown.runs.update(runs)
        flown.active = active


def test_L2_a_flight_job_feeds_the_snapshot_and_counts_fates():
    s = _session()
    disp = Dispatcher(s)
    job = disp.submit("fly.run", {"workers": 1, "check_every": 2})
    job.join()
    assert job.status == "done", job.error_tb
    rows, done, fates = job.live.snapshot()
    assert done == 2 * N_PER_MASS == len(rows)
    assert job.live.name == job.result["name"] == s.active
    want = {job.result["fate_names"][k]: n
            for k, n in job.result["fate_counts"].items()}
    assert fates == want
    p = disp.progress(job)
    assert p["fates"] == want
    assert p["live"] == dict(run=s.active, done=done, total=done,
                             keep_traj=True, note=None)


def test_D1_density_is_time_spent_per_section_cell(flown):
    run = flown.runs[flown.active]
    cols = list(run.cols)
    flight_time = sum(float(r.traj[-1, 0] - r.traj[0, 0])
                      for r in run.results)
    xi, yi, zi = (cols.index(c) for c in ("x", "y", "z"))
    # in each radial choice, the same binning by hand: x against r, or
    # against the signed y, each record weighted by the time it stands
    # for, no 1/r
    across = {"r": lambda tr: np.hypot(tr[:, yi], tr[:, zi]),
              "signed": lambda tr: tr[:, yi]}
    for radial, of in across.items():
        d = flown.call("view.density", {"radial": radial})
        zr = d["views"]["zr"]
        assert zr["counts"].sum() == pytest.approx(flight_time, rel=1e-5)
        h0, h1, v0, v1 = zr["extent_mm"]
        c = d["cell_mm"]
        he, ve = np.arange(h0, h1 + c / 2, c), np.arange(v0, v1 + c / 2, c)
        want = np.zeros((len(ve) - 1, len(he) - 1))
        for r in run.results:
            t = r.traj[:, 0]
            w = np.zeros(len(t))
            w[:-1] += np.diff(t) / 2
            w[1:] += np.diff(t) / 2
            want += np.histogram2d(of(r.traj), r.traj[:, xi], bins=[ve, he],
                                   weights=w)[0]
        assert np.allclose(zr["counts"], want, rtol=1e-5, atol=1e-6)
    held = zr["counts"] > 0
    assert np.all(np.isnan(zr["level"][~held]))
    assert np.allclose(zr["level"][held], np.log10(zr["counts"][held]),
                       rtol=1e-5)
    assert "not divided by r" in d["status"] and d["scale"]["kind"] == \
        "density"
    assert c == pytest.approx(0.5 * toy_decks.PITCH_MM)
    ends = d["ends"]
    assert ends["n_paths"] == 2 * N_PER_MASS == len(ends["positions"])
    one = flown.call("view.density", {"species": "200"})
    assert one["ions"] == N_PER_MASS
    assert {s["key"] for s in one["ends"]["series_info"]} == {"100", "200"}
    assert set(one["ends"]["mass"]) == {200.0}


def test_D1_density_refusals(flown, tmp_path):
    with pytest.raises(CommandRefused, match="holds no species '300'"):
        flown.call("view.density", {"species": "300"})
    with pytest.raises(CommandRefused, match="cell_mm must be above 0"):
        flown.call("view.density", {"cell_mm": 0.0})
    # in the engine's words, not Python's ("cannot convert float NaN")
    with pytest.raises(CommandRefused, match="'cell_mm' .Cell size. must be "
                                             "finite, got inf"):
        flown.call("view.density", {"cell_mm": float("inf")})
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", tmp_path))})
    with pytest.raises(CommandRefused, match="view.density: no run is "
                                             "stored"):
        s.call("view.density", {})
    s.execute("fly.run", {"workers": 1, "keep_traj": False})
    with pytest.raises(CommandRefused, match="kept no trajectories"):
        s.call("view.density", {})
