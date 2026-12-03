"""The viewport's ion paths (the view.paths query), on one toy flight: the
r-z lens of tests/support/toy_decks.py, two ions, flown once per module.

  T6  the decimation is the stated one (every record when they fit; else
      every k-th record with the first and last kept, within max_points;
      every j-th ion past max_paths); the r-z radius is hypot(y, z) of the
      record; the colors follow the scheme; no run refuses by name;
  T7  after a geometry edit the run is not drawn (drawable false, the
      reason, no arrays); undone, or after a voltage edit, it is.
"""
import json

import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from tests.support import toy_decks


@pytest.fixture(scope="module")
def flown(tmp_path_factory):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        "rz", tmp_path_factory.mktemp("toys")))})
    s.execute("fly.run", {"workers": 1})
    return s


def _xyz(session):
    run = session.runs[session.active]
    ci = [list(run.cols).index(c) for c in ("x", "y", "z")]
    return [np.asarray(res.traj)[:, ci] for res in run.results]


def _path(r, p):
    return r["positions"][r["offsets"][p]:r["offsets"][p + 1]]


def test_T6_every_record_when_they_fit_and_r_is_hypot_y_z(flown):
    r = flown.call("view.paths", {"radial": "r"})
    trajs = _xyz(flown)
    dec = r["decimation"]
    assert r["drawable"] and dec["stride"] == 1 and dec["path_stride"] == 1
    assert dec["points_sent"] == dec["points_total"] == sum(map(len, trajs))
    for p, t in enumerate(trajs):
        assert np.allclose(_path(r, p), t, atol=1e-5)
    pos = r["positions"].astype(float)
    assert np.allclose(r["derived"]["r"], np.hypot(pos[:, 1], pos[:, 2]),
                       rtol=1e-6)
    assert r["views"]["zr"] == {"h": "x", "v": "r"}
    assert r["views"]["xy"] == {"h": "y", "v": "z"}


def test_T6_the_stated_decimation_holds(flown):
    trajs = _xyz(flown)
    budget = len(trajs[0]) // 5
    r = flown.call("view.paths", {"max_points": budget, "max_paths": 1})
    dec = r["decimation"]
    assert dec["path_stride"] == 2 and dec["paths_sent"] == 1
    assert list(r["ion"]) == [0]                    # every 2nd, ion order
    assert dec["points_sent"] == len(r["positions"]) <= budget
    k = dec["stride"]
    assert k > 1 and dec["first_and_last_kept"]
    t = trajs[0]
    want = list(range(0, len(t), k))
    if want[-1] != len(t) - 1:
        want.append(len(t) - 1)
    assert np.allclose(_path(r, 0), t[want], atol=1e-5)
    assert np.allclose(_path(r, 0)[-1], t[-1], atol=1e-5)
    assert f"every {k}" in dec["note"] and "first and last kept" in dec["note"]
    with pytest.raises(CommandRefused, match="cannot hold the first and "
                                             "last record of the 2 paths"):
        flown.call("view.paths", {"max_points": 3})


def test_T6_colors_follow_the_scheme_and_no_run_refuses(flown, tmp_path):
    from ion_gym.viz import theme
    r = flown.call("view.paths", {"scheme": "okabe_ito"})
    (info,) = r["series_info"]
    assert info["label"] == "100 Da, 1+"
    for mode in theme.MODES:
        assert info["color"][mode] == theme.scheme_colors("okabe_ito",
                                                          mode)[0]
    by_fate = flown.call("view.paths", {"color_by": "fate"})
    for row in by_fate["series_info"]:
        assert row["color"]["light"] == theme.fate_color(int(row["key"]))
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write("rz", tmp_path))})
    with pytest.raises(CommandRefused, match="view.paths: no run is stored"):
        s.call("view.paths", {})


def test_T7_a_geometry_edit_hides_the_paths_and_says_why(flown):
    # an edit (here the pitch) keeps the run on display: its paths are
    # hidden and the reason names both keys
    pitch = flown.spec.geometry.mm_per_gu
    flown.execute("geometry.set_pitch", {"pitch_mm": pitch / 2})
    try:
        r = flown.call("view.paths", {})
        assert r["drawable"] is False and "positions" not in r
        assert "flew in another geometry" in r["reason"]
        assert r["geometry_key"] in r["reason"] and \
            r["field_key"] in r["reason"]
    finally:
        flown.undo()
    assert flown.call("view.paths", {})["drawable"]
    # a deck given whole (deck.load_json, the JSON tab's Apply) is a new
    # deck: a run of another geometry is no longer on display, and the
    # undo brings it back with the deck it flew
    d = json.loads(flown.spec.to_json())
    d["geometry"]["electrodes"][1]["shapes"][0]["x_mm"] += 1.0
    flown.execute("deck.load_json", {"text": json.dumps(d)})
    try:
        assert flown.active is None
        with pytest.raises(CommandRefused, match=r"no run is on display"):
            flown.call("view.paths", {})
    finally:
        flown.undo()
    assert flown.call("view.paths", {})["drawable"]
    flown.execute("drive.set_dc", {"electrode": "centre", "volts": 1.0})
    try:
        assert flown.call("view.paths", {})["drawable"]
    finally:
        flown.undo()
