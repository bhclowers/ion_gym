"""The viewport's path colors and the metal's outlines (the Paths and
Metal menus), on one toy flight: the r-z lens of tests/support/toy_decks.py,
two ions recording speed, ke_ev and e_field, flown once per module.

  V1  color_by 'channel': one value per record sent, in the positions'
      order (decimated with them); the channels offered are the time and
      the record channels; the scale kind follows the values' sign and the
      range is stated; a channel the run did not record is refused naming
      its columns, a position component is refused, and the arguments that
      do not apply are refused;
  V2  color_by 'one': a custom color is drawn as given in every theme, a
      slot takes the scheme's light and dark values; the contrast is
      against each theme's surface, with the warning under 3:1; a bad
      color or slot is refused;
  V3  view.scene states each 3-D body's feature edges (the surface's edges
      and the cut faces'), and the stops of each channel scale kind.
"""
import numpy as np
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import path_color as PC
from ion_gym.viz import theme
from tests.support import toy_decks


@pytest.fixture(scope="module")
def flown(tmp_path_factory):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(
        "rz", tmp_path_factory.mktemp("toys")))})
    s.execute("fly.run", {"workers": 1})
    return s


def _column(session, name):
    run = session.runs[session.active]
    k = list(run.cols).index(name)
    return [np.asarray(res.traj)[:, k] for res in run.results]


def test_V1_channel_values_follow_the_records_sent(flown):
    r = flown.call("view.paths", {"color_by": "channel", "channel": "ke_ev"})
    assert [c["id"] for c in r["color_channels"]] == ["speed", "ke_ev",
                                                      "e_field", "t"]
    assert len(r["values"]) == len(r["positions"])
    for p, ke in enumerate(_column(flown, "ke_ev")):
        got = r["values"][r["offsets"][p]:r["offsets"][p + 1]]
        assert np.allclose(got, ke, rtol=1e-6)
    sc = r["color_scale"]
    every = np.concatenate(_column(flown, "ke_ev"))
    assert sc["kind"] == "magnitude" and not sc["signed"]
    assert sc["lo"] == pytest.approx(every.min()) and \
        sc["hi"] == pytest.approx(every.max())
    assert sc["text"].startswith("Paths by kinetic energy: ") and "eV" in \
        sc["text"]
    assert r["units"]["values"] == "eV"
    assert r["legend_title"] == "Paths by kinetic energy"
    assert r["series_info"] == []
    # decimated with the positions: every k-th record, first and last kept
    budget = len(r["positions"]) // 3
    d = flown.call("view.paths", {"color_by": "channel", "channel": "ke_ev",
                                  "max_points": budget})
    k = d["decimation"]["stride"]
    ke = _column(flown, "ke_ev")[0]
    want = list(range(0, len(ke), k))
    if want[-1] != len(ke) - 1:
        want.append(len(ke) - 1)
    assert k > 1 and np.allclose(d["values"][:d["offsets"][1]], ke[want],
                                 rtol=1e-6)


def test_V1_the_scale_kind_follows_the_sign():
    signed = PC.channel_scale([-2.0, 0.5, 1.0], "E axial", "V/mm")
    assert signed["kind"] == "signed" and signed["lo"] == -2.0 and \
        signed["hi"] == 2.0
    assert "neutral at 0" in signed["text"]
    one_sided = PC.channel_scale([-2.0, -0.5, np.nan], "E axial", "V/mm")
    assert one_sided["kind"] == "magnitude"
    assert (one_sided["lo"], one_sided["hi"]) == (-2.0, -0.5)
    assert one_sided["n_missing"] == 1 and "unknown gray" in one_sided["text"]
    with pytest.raises(ValueError, match="no recorded E axial value"):
        PC.channel_scale([np.nan], "E axial", "V/mm")


def test_V1_refusals_name_what_did_not_line_up(flown):
    with pytest.raises(CommandRefused, match=r"records no 'e_axial' channel; "
                                             r"its columns are t, x, y, z, "
                                             r"vx, vy, vz, speed, ke_ev, "
                                             r"e_field"):
        flown.call("view.paths", {"color_by": "channel", "channel": "e_axial"})
    with pytest.raises(CommandRefused, match="'x' is a position or velocity"):
        flown.call("view.paths", {"color_by": "channel", "channel": "x"})
    with pytest.raises(CommandRefused, match="color_by 'channel' needs "
                                             "channel"):
        flown.call("view.paths", {"color_by": "channel"})
    with pytest.raises(CommandRefused, match="channel applies to color_by "
                                             "'channel', not 'mass'"):
        flown.call("view.paths", {"channel": "ke_ev"})
    with pytest.raises(CommandRefused, match="color applies to color_by "
                                             "'one', not 'fate'"):
        flown.call("view.paths", {"color_by": "fate", "color": "#000000"})


def test_V2_one_color_states_its_contrast_on_each_surface(flown):
    surface = {m: theme.tokens(m)["colors"]["surface"] for m in theme.MODES}
    r = flown.call("view.paths", {"color_by": "one", "color": "#FFFF00"})
    (info,) = r["series_info"]
    assert info["label"] == "All ions"
    assert info["color"]["light"] == info["color"]["dark"] == "#ffff00"
    one = r["one_color"]
    for m in theme.MODES:
        assert one["contrast"][m] == round(
            PC.contrast_ratio("#ffff00", surface[m]), 2)
    assert one["contrast"]["light"] < 3 < one["contrast"]["dark"]
    assert one["warning"] == ("under 3:1 on the light, Paper, GitHub Light "
                              "Colorblind and Gruvbox Light Hard surfaces: "
                              "thin paths will be hard to see")
    assert one["note"].startswith("Custom, drawn as given in every theme.")
    assert r["legend_title"] == "Paths, one color"
    # Deep clears 3:1 on both surfaces (its tokens say so)
    s = flown.call("view.paths", {"color_by": "one", "slot": 2,
                                  "scheme": "deep"})["one_color"]
    for m in theme.MODES:
        assert s["color"][m] == theme.scheme_colors("deep", m)[1]
    assert s["warning"] is None and s["source"] == "slot"
    assert PC.contrast_ratio("#ffffff", "#000000") == pytest.approx(21.0)


def test_V2_bad_colors_and_slots_are_refused(flown):
    for args, why in (({"color": "red"}, "color 'red' is not #rrggbb"),
                      ({"slot": 9}, "slot 9 is outside 1 to 8"),
                      ({}, "takes color .* or slot"),
                      ({"color": "#000000", "slot": 1}, "takes color")):
        with pytest.raises(CommandRefused, match=why):
            flown.call("view.paths", {"color_by": "one", **args})


def test_V3_feature_edges_per_body_and_the_channel_scales(flown):
    sc = flown.call("view.scene", {})
    mesh = sc["mesh3d"]
    fe = mesh["feature_edges"]
    bodies = {b["label"]: b for b in fe["bodies"]}
    assert sorted(bodies) == sorted(set(mesh["tri_label"].tolist()))
    for i, b in bodies.items():
        assert b["n_edges"] == int((mesh["edge_label"] == i).sum()) > 0
        assert b["n_cap_edges"] == int(
            (mesh["caps"]["edge_label"] == i).sum()) > 0
    assert fe["n_edges"] == len(mesh["edge_label"]) + \
        len(mesh["caps"]["edge_label"])
    assert fe["bare"] == [] and "cut faces" in fe["note"]
    for kind in ("magnitude", "signed"):
        stops = sc["path_scales"][kind]
        choice = theme.default_scale(kind)
        assert stops["choice"] == choice
        for m in theme.MODES:
            assert stops[m] == theme.scale_stops(kind, choice, m)
            assert len(stops[m]) > 2
