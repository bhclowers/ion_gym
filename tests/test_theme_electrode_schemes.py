"""The electrodes' DC voltage scale and fill set a viewer chooses
(Preferences › Appearance › Electrode colors; the color-map files in
ion_gym/viz/colormaps/ that the dc and fills menus offer).

Pinned here:
  * a DC scale's stops are re-centered on the viewer's neutral by one rule
    (stop i moves in OKLab by (neutral − middle) × (1 − |i − 5| / 5)): the
    poles stay, the middle is the neutral, a scale straight from pole to
    middle becomes the OKLab mix to the neutral; Teal–orange, the default,
    reproduces the shipped stops exactly for every offered neutral;
  * a scheme with a pole in the ions' blue is warned (⚠ on its chip, the
    ΔE in its note), never refused;
  * a fill set with fewer than eight colors gives the neutral past its last
    color (drive groups and a slot pick alike), named, never a generated
    color;
  * view.scene and view.capture take electrode_scheme {dc, fills} and draw
    and name it; an unknown scheme is refused naming the choices;
  * Electric Bugaloo offers no scheme: the rows are disabled with the
    engine's reason and its own colors stay under any scheme.
Toy decks only (tests/support/toy_decks.py): the r-z lens and the r-z RF
stack read without a solve, the r-z lens solved once for the capture.
"""
import pytest

from ion_gym.engine import CommandRefused, Session
from ion_gym.viz import theme
from tests.support import toy_decks

# The shipped Teal–orange DC stops at each mode's default neutral (light
# Graphite, dark Pale gray): what every view drew before the schemes.
SHIPPED_DC = {
    "light": ["#02948c", "#2b847d", "#3a756e", "#426660", "#465752", "#484844",
              "#644e43", "#805341", "#9b583e", "#b75b39", "#d35d31"],
    "dark": ["#06a89f", "#4eaea5", "#72b3ab", "#8fb8b0", "#aabdb6", "#c3c2bc",
             "#cfb5a3", "#d9a889", "#e1996e", "#e98a50", "#ef7926"],
}
# Teal–orange's poles (the anchors the shipped stops are mixed from)
TEAL_POLES = {"light": ("#02948c", "#d35d31"), "dark": ("#06a89f", "#ef7926")}
# coolwarm as the electrode schemes board set it (sampled from 0.05 to 0.95
# so its warm pole reads red), light, at the default neutral
COOLWARM_LIGHT = ["#4961d2", "#4a69cb", "#4c6bb8", "#4d689b", "#4d5d74",
                  "#484844", "#745641", "#95593c", "#af5435", "#bf4832",
                  "#c53334"]
# Plotly's seven fills (its two blues left out), the same in every mode
PLOTLY = {m: ["#ef553b", "#00cc96", "#ab63fa", "#ffa15a", "#ff6692",
              "#b6e880", "#ff97ff"] for m in ("light", "dark")}


def _load(deck_name, folder):
    s = Session()
    s.execute("deck.load", {"path": str(toy_decks.write(deck_name, folder))})
    return s


def _rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def _near(a, b):
    """Two hex lists equal to one 8-bit step per channel (the rounding of a
    re-encoded color)."""
    return len(a) == len(b) and all(
        max(abs(p - q) for p, q in zip(_rgb(x), _rgb(y))) <= 1
        for x, y in zip(a, b))


def test_dc_stops_recenter_on_the_neutral_and_teal_orange_reproduces_todays():
    for mode in ("light", "dark"):
        lo, hi = TEAL_POLES[mode]
        # the default: today's stops, at the default neutral and through
        # every offered neutral (R22's mix), with or without naming it
        assert theme.dc_voltage_stops(mode) == SHIPPED_DC[mode]
        assert theme.dc_voltage_stops(mode, None, "teal") == SHIPPED_DC[mode]
        for nid in theme.neutral_choice_ids(mode):
            n = theme.neutral_hex(mode, nid)
            mixed = ([theme.mix_oklab(lo, n, i / 5) for i in range(6)]
                     + [theme.mix_oklab(n, hi, i / 5) for i in range(1, 6)])
            assert theme.dc_voltage_stops(mode, nid, "teal") == mixed, nid
        # the rule on a scale straight from each pole to its middle is the
        # mix from each pole to the new neutral
        mid = theme.neutral_hex(mode)
        straight = ([theme.mix_oklab(lo, mid, i / 5) for i in range(6)]
                    + [theme.mix_oklab(mid, hi, i / 5) for i in range(1, 6)])
        for nid in theme.neutral_choice_ids(mode):
            n = theme.neutral_hex(mode, nid)
            want = ([theme.mix_oklab(lo, n, i / 5) for i in range(6)]
                    + [theme.mix_oklab(n, hi, i / 5) for i in range(1, 6)])
            assert _near(theme.recenter_stops(straight, n), want), nid
    # a library scale: its stored stops at the default neutral, and through
    # any other offered neutral its poles kept and its middle the neutral
    assert theme.dc_voltage_stops("light", None, "coolwarm") == COOLWARM_LIGHT
    for nid in theme.neutral_choice_ids("light"):
        st = theme.dc_voltage_stops("light", nid, "coolwarm")
        assert (st[0], st[10]) == (COOLWARM_LIGHT[0], COOLWARM_LIGHT[10])
        assert st[5] == theme.neutral_hex("light", nid)
    pale = theme.dc_voltage_stops("light", "pale", "coolwarm")
    assert pale != COOLWARM_LIGHT and pale[1] != COOLWARM_LIGHT[1]


def test_a_blue_pole_is_warned_never_refused(tmp_path):
    menu = theme.electrode_scheme_menu()
    light = menu["modes"]["light"]
    for sid in ("coolwarm", "seismic"):
        note = theme.electrode_scheme_note("light", "dc", sid)
        assert note["warn"], sid
        assert "⚠ Its minus pole is in the ions’ blue" in note["text"], sid
        assert light["dc"][sid]["graphite"]["warn"], sid
    coolwarm = theme.electrode_scheme_note("light", "dc", "coolwarm")["text"]
    assert "ΔE 4.4 from the first path color" in coolwarm
    for sid in ("teal", "purple_teal", "teal_red"):
        assert not theme.electrode_scheme_note("light", "dc", sid)["warn"], sid
    # its checks pass as stated misses, not as no misses
    check = {c["id"]: c for c in theme.theme_checks("light")}
    cw = check["electrode_scheme_dc_coolwarm"]
    assert cw["passed"] and "(stated:" in cw["detail"] \
        and "in the blue hues" in cw["detail"]
    # and view.scene draws it, never refuses it
    s = _load("rz", tmp_path)
    r = s.call("view.scene", {"electrode_scheme": {"dc": "coolwarm"}})
    assert r["electrode_colors"]["scheme"]["dc"]["name"] == \
        "coolwarm (matplotlib)"


def test_fewer_than_eight_fills_give_the_neutral_past_the_last(tmp_path):
    for mode in ("light", "dark"):
        assert theme.scheme_fills(mode, "plotly")[:7] == PLOTLY[mode]
    assert theme.scheme_fill_count("plotly") == 7
    cols = theme.drive_colors(8, None, "plotly")
    for k, c in enumerate(cols):
        for mode in theme.MODES:
            if k < 7:
                assert c["slot"] == k + 1
                assert c[mode] == theme.scheme_fills(mode, "plotly")[k]
            else:
                assert c["slot"] is None and c["dash_px"] is None
                assert c[mode] == theme.neutral_hex(mode)
    # view.scene: an eight-phase wave on the toy stack's six rings under
    # Plotly, its 8th group in the neutral, named
    s = _load("rz_rf", tmp_path)
    rings = [e.name for e in s.spec.geometry.electrodes]
    s.execute("drive.build_tw", {"electrodes": rings, "n_phases": 8,
                                 "prefix": "PH"})
    r = s.call("view.scene", {"electrode_scheme": {"fills": "plotly"}})
    neutral = r["drives"]["none"]
    tw = next(d for d in r["drives"]["dimensions"] if d["id"] == "tw_phase")
    assert tw["legend_title"] == "Electrodes by TW phase · Plotly (plotly)"
    for k, g in enumerate(tw["groups"]):
        if k < 7:
            assert g["slot"] == k + 1
            assert g["color"]["light"] == PLOTLY["light"][k]
        else:
            assert g["slot"] is None
            assert {m: g["color"][m] for m in theme.MODES} == \
                {m: neutral[m] for m in theme.MODES}
            assert g["note"] == ("past the 7 colors of Plotly (plotly): "
                                 "filled in the neutral")
    # a slot pick past the set's last color is the neutral, said in its note
    r = s.call("view.scene", {"electrode_scheme": {"fills": "plotly"},
                              "picks": [{"choice": "each", "key": rings[0],
                                         "slot": 8}]})
    first = next(e for e in r["electrodes"] if e["name"] == rings[0])
    assert first["colors"]["each"]["light"] == neutral["light"]
    (stmt,) = r["electrode_colors"]["picks"]["statements"]
    assert stmt["note"].startswith("Plotly slot 8 is past its 7 colors: the "
                                   "neutral")
    pick = r["electrode_colors"]["pick"]
    assert [c["slot"] for c in pick["palette"]] == [1, 2, 3, 4, 5, 6, 7]
    assert pick["family"] == "Plotly"


@pytest.fixture(scope="module")
def lens_solved(tmp_path_factory):
    s = _load("rz", tmp_path_factory.mktemp("lens"))
    s.execute("field.solve", {})
    return s


def test_the_scheme_is_sent_with_view_scene_and_view_capture(tmp_path,
                                                            lens_solved):
    s = _load("rz", tmp_path)
    sch = {"dc": "coolwarm", "fills": "plotly"}
    r = s.call("view.scene", {"electrode_scheme": sch})
    ec = r["electrode_colors"]
    # the DC fills are the chosen scale's, at each electrode's voltage
    scale = theme.dc_voltage_scale(None, "coolwarm")
    lim = max(abs(e["dc_v"]) for e in r["electrodes"])
    for e in r["electrodes"]:
        t = 0.5 + 0.5 * e["dc_v"] / lim
        assert e["colors"]["dc_voltage"]["light"] == \
            theme.scale_color(scale["light"], t), e["name"]
        assert e["colors"]["each"]["light"] == \
            PLOTLY["light"][e["label"] - 1], e["name"]
    assert ec["legends"]["dc_voltage"]["stops"]["light"] == scale["light"]
    assert ec["legends"]["dc_voltage"]["title"] == \
        "Electrodes by DC voltage (V) · coolwarm (matplotlib)"
    assert ec["legends"]["each"]["title"] == \
        "Electrodes by electrode · Plotly (plotly)"
    assert ec["scheme"]["foot"]["text"] == (
        "Scheme: DC voltage scale coolwarm (matplotlib) · Electrode fills "
        "Plotly (plotly)")
    # the default draws as before, named Teal–orange
    d = s.call("view.scene", {})
    assert d["electrode_colors"]["legends"]["dc_voltage"]["stops"]["light"] \
        == SHIPPED_DC["light"]
    assert d["electrode_colors"]["scheme"]["dc"]["default"]
    # refused by name
    for bad, words in (({"dc": "plasma"}, "DC voltage scale 'plasma' is not "
                                           "offered"),
                       ({"fill": "plotly"}, "electrode_scheme names 'fill'"),
                       ("coolwarm", "'electrode_scheme' must be dict")):
        with pytest.raises(CommandRefused, match=words):
            s.call("view.scene", {"electrode_scheme": bad})
    # view.capture draws and names it
    out = tmp_path / "lens.png"
    cap = lens_solved.execute("view.capture", {
        "path": str(out), "colors": "dc_voltage", "electrode_scheme": sch})
    assert "Colors: DC voltage, coolwarm (matplotlib), on the fill" in \
        cap["note"]
    each = lens_solved.execute("view.capture", {
        "path": str(out), "colors": "each", "electrode_scheme": sch})
    assert "Colors: Each electrode, Plotly (plotly)" in each["note"]
    with pytest.raises(CommandRefused, match="Electrode fills 'set2' is not "
                                             "offered"):
        lens_solved.execute("view.capture", {
            "path": str(out), "electrode_scheme": {"fills": "set2"}})


def test_electric_bugaloo_offers_no_scheme_and_keeps_its_colors():
    menu = theme.electrode_scheme_menu()
    b = menu["modes"]["bugaloo"]
    assert b == {"enabled": False, "reason": theme.scheme_fixed_reason(
        "bugaloo")}
    assert b["reason"].startswith("Electric Bugaloo keeps its own electrode "
                                  "colors")
    assert menu["modes"]["light"]["enabled"] and \
        menu["modes"]["dark"]["enabled"]
    # its neon under any scheme: the DC stops and the fills
    neon = theme.dc_voltage_stops("bugaloo")
    groups = theme.tokens("bugaloo")["colors"]["groups"]
    for sid in theme.scheme_choice_ids("dc"):
        assert theme.dc_voltage_stops("bugaloo", None, sid) == neon, sid
    for sid in theme.scheme_choice_ids("fills"):
        n = theme.scheme_fill_count(sid)
        assert [c["bugaloo"] for c in theme.drive_colors(n, None, sid)] == \
            groups[:n], sid
    assert theme.electrode_scheme_checks("bugaloo") == []
