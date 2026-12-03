"""Theme tokens: one file, every renderer.

ion_gym/viz/theme_tokens.json is the one source of fonts, sizes, line
weights and colours. These checks hold what the renderers rely on:
both modes carry the same colour roles, every colour is a hex string,
the categorical palette has the same length in both modes, an unknown
mode is refused, and each renderer form (Plotly template, matplotlib
rcParams, viz_core style keys) builds from the tokens without touching
any global default on import.
"""
import re
from pathlib import Path

import pytest

from ion_gym.viz import theme, theme_registry

HEX = re.compile(r"^#[0-9a-fA-F]{6}$")
# The core themes, held to the checks below: an imported theme (its file's
# 'imported') ships unreviewed, its misses stated in its note
# (test_imported_files_are_well_formed_ruled_and_bundled holds it to what
# binds it).
CORE = tuple(m for m in theme.MODES if m not in theme_registry.imported_ids())
# a mode's words, not colours: its name and what it is
MODE_TEXT = ("label", "about")


def _colour_leaves(d, prefix=""):
    for k, v in d.items():
        if not prefix and k in MODE_TEXT:
            continue
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            yield from _colour_leaves(v, key + ".")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                yield f"{key}[{i}]", x
        else:
            yield key, v


def test_modes_share_roles():
    light = dict(_colour_leaves(theme.tokens("light")["colors"]))
    dark = dict(_colour_leaves(theme.tokens("dark")["colors"]))
    assert set(light) == set(dark), sorted(set(light) ^ set(dark))


@pytest.mark.parametrize("mode", theme.MODES)
def test_every_colour_is_hex(mode):
    bad = [(k, v) for k, v in _colour_leaves(theme.tokens(mode)["colors"])
           if not (isinstance(v, str) and HEX.match(v))]
    assert not bad, bad


def test_unknown_mode_refused():
    for fn in (theme.tokens, theme.plotly_template, theme.mpl_rcparams,
               theme.viz_style):
        with pytest.raises(ValueError, match="theme mode"):
            fn("sepia")


def test_tokens_are_copies():
    t = theme.tokens("light")
    t["colors"]["categorical"][0] = "#000000"
    assert theme.tokens("light")["colors"]["categorical"][0] != "#000000"


def test_import_changes_no_default():
    # a fresh interpreter: the app sets the default on purpose, and an
    # earlier test may already have built one in this process
    import subprocess
    import sys
    code = ("import plotly.io as pio; d = pio.templates.default; "
            "import ion_gym.viz.theme; "
            "assert pio.templates.default == d, pio.templates.default")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr


def test_group_outlines_never_match_a_series_colour():
    n = theme.drive_slot_count()
    for mode in CORE:
        series = set(theme.tokens(mode)["colors"]["categorical"])
        groups = [c[mode] for c in theme.drive_colors(n)]
        assert len(set(groups)) == len(groups), groups
        if mode in theme.noted_modes():
            # Electric Bugaloo's drive colors are its series colors: a
            # failure its note states, not a rule it keeps
            assert "electrode_fills_slot1" in [x["id"] for x in
                                               theme.theme_note(mode)["failed"]]
        else:
            assert not series & set(groups), series & set(groups)
        assert theme.viz_style(mode)["groups"] == groups
        none = theme.viz_style(mode)["group_none"]
        assert none not in groups
        # past the palette: the none gray, never a generated color
        assert [c[mode] for c in theme.drive_colors(n + 2)][n:] == [none] * 2


def test_fate_colors_distinct_and_unknown_grey():
    from ion_gym.physics.ion_envelope import FATE_NAME, UNKNOWN_FATE
    for mode in CORE:
        named = [k for k in FATE_NAME if k != UNKNOWN_FATE]
        cols = [theme.fate_color(k, mode) for k in named]
        assert len(set(cols)) == len(cols), cols
        grey = theme.tokens(mode)["colors"]["semantic"]["unknown"]
        assert theme.fate_color(UNKNOWN_FATE, mode) == grey
        assert theme.fate_color(99, mode) == grey
        assert grey not in cols


@pytest.mark.parametrize("mode", theme.MODES)
def test_renderer_forms_build(mode):
    import matplotlib
    import plotly.graph_objects as go
    from ion_gym.viz import viz_core as V
    fig = theme.pin_template(go.Figure(), mode)
    assert fig.layout.template.layout.paper_bgcolor == \
        theme.tokens(mode)["colors"]["surface"]
    with matplotlib.rc_context(theme.mpl_rcparams(mode)):
        pass
    style = theme.viz_style(mode)
    assert set(style) <= set(V.STYLE), sorted(set(style) - set(V.STYLE))


def _luminance(hexv):
    def ch(c):
        c = c / 255.0
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (int(hexv[i:i + 2], 16) for i in (1, 3, 5))
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def _contrast(a, b):
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


# every text-on-fill pairing the web shell draws; WCAG AA for body text
UI_TEXT_PAIRS = [("text", "bg"), ("text", "panel"), ("text", "raised"),
                 ("muted", "bg"), ("muted", "panel"), ("muted", "raised"),
                 ("accent_text", "panel"), ("accent_text", "accent_soft"),
                 ("on_accent", "accent"), ("fresh_fg", "fresh_bg"),
                 ("stale_fg", "stale_bg"), ("error_fg", "error_bg")]


@pytest.mark.parametrize("mode", CORE)
def test_ui_text_meets_contrast(mode):
    ui = theme.tokens(mode)["colors"]["ui"]
    low = [(fg, bg, round(_contrast(ui[fg], ui[bg]), 2))
           for fg, bg in UI_TEXT_PAIRS if _contrast(ui[fg], ui[bg]) < 4.5]
    assert not low, f"{mode}: under 4.5:1: {low}"


# The field scale choices as approved: 11 stops per mode; the dark magnitude versions cut at 0.25,
# the dark signed versions on the dark-neutral construction.
BOARD_STOPS = {
    ("magnitude", "plasma"): (
        "#0d0887 #41049d #6a00a8 #8f0da4 #b12a90 #cc4778 #e16462 #f2844b "
        "#fca636 #fcce25 #f0f921",
        "#7e03a8 #99159f #b12a90 #c5407e #d6556d #e66c5c #f2844b #fa9e3b "
        "#feba2c #fad824 #f0f921"),
    ("magnitude", "viridis"): (
        "#440154 #482475 #414487 #355f8d #2a788e #21918c #22a884 #44bf70 "
        "#7ad151 #bddf26 #fde725",
        "#3b528b #31668e #2a788e #238a8d #1e9c89 #28ae80 #44bf70 #6ccd5a "
        "#9bd93c #cde11d #fde725"),
    ("magnitude", "cividis"): (
        "#00224e #083370 #35456c #4f576c #666970 #7d7c78 #948e77 #aea371 "
        "#c8b866 #e5cf52 #fee838",
        "#434e6c #555c6d #666970 #777776 #888578 #9b9476 #aea371 #c2b369 "
        "#d6c35d #ebd44b #fee838"),
    ("signed", "blue_red"): (
        "#3b4cc0 #5977e3 #7b9ff9 #9ebeff #c0d4f5 #dddcdc #f2cbb7 #f7ac8e "
        "#ee8468 #d65244 #b40426",
        "#88a7fd #7b94d8 #7082b3 #647090 #585f6e #4d4d4d #6f5955 #91645d "
        "#b46e65 #d7786d #fb8274"),
    ("signed", "purple_orange"): (
        "#2d004b #532687 #8073ac #b1aad1 #d8daeb #f7f7f6 #fee0b6 #fcb761 "
        "#e08214 #b25706 #7f3b08",
        "#c190f6 #a983d2 #9176af #79688d #635b6d #4d4d4d #6d5a50 #8e6751 "
        "#af7351 #d2804f #f58b4b"),
}
# The board's contrast claims, from the validator (palettes/validator.txt
# run 28): per opacity step 0.25 .. 1.0, in dark, the receding end (the
# magnitude low end, the signed neutral) blended over the surface.
BOARD_DARK_RECEDING = {
    "plasma": [1.09, 1.19, 1.33, 1.52, 1.76, 2.04],
    "viridis": [1.18, 1.33, 1.52, 1.73, 2.00, 2.29],
    "cividis": [1.17, 1.30, 1.47, 1.64, 1.86, 2.11],
    "blue_red": [1.16, 1.28, 1.44, 1.63, 1.82, 2.06],
    "purple_orange": [1.16, 1.28, 1.44, 1.63, 1.82, 2.06],
}


def _blend(c, s, a):
    rgb = [round(a * int(c[i:i + 2], 16) + (1 - a) * int(s[i:i + 2], 16)
                 + 1e-9) for i in (1, 3, 5)]
    return "#" + "".join(f"{v:02x}" for v in rgb)


def test_field_scale_choices_are_the_board_stops():
    fc = theme.field_colors()
    got = {(k, c["id"]): (" ".join(c["light"]), " ".join(c["dark"]))
           for k, s in fc["scales"].items() for c in s["choices"]
           if c["imported"] is None}
    assert got == BOARD_STOPS
    assert [fc["scales"][k]["default"] for k in theme.SCALE_KINDS] == [
        "plasma", "blue_red"]
    for (kind, cid), (light, dark) in BOARD_STOPS.items():
        assert theme.scale_stops(kind, cid, "dark") == dark.split()
    with pytest.raises(ValueError, match="magnitude scale 'inferno'"):
        theme.scale_stops("magnitude", "inferno", "light")
    with pytest.raises(ValueError, match="scale kind 'hue'"):
        theme.scale_stops("hue", "plasma", "light")


def test_field_scale_contrasts_hold_as_the_board_claims():
    """The receding end in dark, blended at each opacity step, reads as the
    board says (the targets hold at 1.0, the 0.85 miss is the recorded
    one); the signed poles 3:1 at 1.0; every served contour ink 3.8:1 or
    more over its blended stop, in both modes, at every step."""
    fc = theme.field_colors()
    steps = fc["opacity_steps"]
    assert steps == [0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    surf = {m: theme.tokens(m)["colors"]["surface"] for m in CORE}
    worst = dict.fromkeys(CORE, 99.0)
    for kind, sc in fc["scales"].items():
        for c in sc["choices"]:
            if c["imported"] is not None:
                continue
            d = c["dark"]
            near = d[5] if kind == "signed" else d[0]
            got = [round(_contrast(_blend(near, surf["dark"], a),
                                   surf["dark"]), 2) for a in steps]
            assert got == BOARD_DARK_RECEDING[c["id"]], c["id"]
            if kind == "signed":
                assert min(_contrast(p, surf[m]) for m in CORE
                           for p in (c[m][0], c[m][-1])) >= 3.0, c["id"]
            for m in CORE:
                assert len(c["inks"][m]) == len(steps)
                for a, inks in zip(steps, c["inks"][m]):
                    for ink, stop in zip(inks, c[m]):
                        worst[m] = min(worst[m], _contrast(
                            ink, _blend(stop, surf[m], a)))
            assert len(c["opacity_notes"]) == len(steps)
    # the board's figure for its themes; every theme 3.8:1 or more
    assert round(min(worst[m] for m in ("light", "dark", "bugaloo")),
                 2) == 3.81
    assert min(worst.values()) >= 3.8, worst
    note = fc["scales"]["magnitude"]["choices"][0]["opacity_notes"][4]
    assert note == {"text": "plasma at 0.85: dark low end 1.76:1 (ΔE 27.8) "
                            "· light top end 1.11:1 (recorded) · far ends "
                            "11.22 and 10.44:1. Under target: dark low end "
                            "under 2:1.", "warn": True}


def test_field_controls_and_path_palettes_carry_labels_and_defaults():
    fc = theme.field_colors()
    f = fc["field"]
    assert (f["shading"]["label"], f["shading"]["key"],
            f["shading"]["default"]) == ("Shading", "S", False)
    assert (f["contours"]["label"], f["contours"]["key"],
            f["contours"]["default"]) == ("Contours", "C", True)
    assert f["shading"]["opacity"]["default"] == 0.85
    assert f["contours"]["lines"]["default"] == 8
    assert f["off"]["label"] == "Off"
    p = fc["paths"]
    assert p["label"] == "Path palette" and p["default"] == "same"
    assert [(c["id"], c["label"]) for c in p["choices"]] == [
        ("same", "Same as plot palette"), ("ion_gym", "ion_gym"),
        ("okabe_ito", "Okabe–Ito"), ("deep", "Deep")]
    assert theme.path_scheme("same", "deep") == "deep"
    assert theme.path_scheme("okabe_ito", "deep") == "okabe_ito"
    with pytest.raises(ValueError, match="path palette 'Plotly'"):
        theme.path_scheme("Plotly", "ion_gym")
    for k in ("label", "applies", "help"):
        assert all(fc["scales"][kind][k] for kind in theme.SCALE_KINDS)


def test_pe_sheet_is_the_ruled_look_with_its_misses_stated():
    """The PE surface's look: topo in Light (the four greens, the mesh and
    contour inks, the soft light), the Magnitude scale in Dark and
    Electric Bugaloo; its opacity in the field layer's shading steps,
    default 1; the viewer's choice Topo or the Magnitude scale; the mesh
    step held at mesh_lines_max lines per axis; the topo ramp's checks in
    Light, its misses failed by name, and none in a Magnitude mode."""
    p = theme.field_colors()["pe_sheet"]
    assert {m: p["modes"][m] for m in CORE} == {
        "light": "topo", "dark": "magnitude", "bugaloo": "magnitude",
        "slate": "magnitude", "blueprint": "magnitude", "paper": "topo"}
    # an imported theme takes its base's look
    for m in theme_registry.imported_ids():
        assert p["modes"][m] == p["modes"][theme_registry.info(m)["base"]]
    t = p["topo"]
    assert t["stops"] == ["#d9f5e3", "#b6e2c7", "#92d0ab", "#70bd91"]
    assert (t["mesh"], t["contour"], t["lighting"]) == (
        "#2d6a4f", "#5a3412", {"ambient": 0.85, "key": 0.4})
    assert p["opacity"]["steps"] == \
        theme.field_controls()["shading"]["opacity"]["steps"]
    assert p["opacity"]["default"] == 1.0
    assert [c["id"] for c in p["choice"]["choices"]] == ["topo", "magnitude"]
    assert p["choice"]["default"] == "topo"
    m = p["mesh_lines_max"]

    def lines(n, step):
        return (n - 1) // step + 1 + (1 if (n - 1) % step else 0)
    for n, stride in ((1, 1), (m, 1), (m + 1, 1), (5 * m, 1), (7 * m, 3)):
        step = theme.pe_mesh_step(n, stride)
        assert step % stride == 0 and lines(n, step) <= m
        assert step == stride or lines(n, step - stride) > m
    checks = {c["id"]: c for c in theme.pe_sheet_checks("light")}
    assert [k for k, c in checks.items() if c["passed"]] == [
        "pe_sheet_monotone", "pe_sheet_steps"]
    assert checks["pe_sheet_low_end"]["detail"].startswith("#d9f5e3 1.13:1")
    assert checks["pe_sheet_lines"]["detail"] == \
        "worst mesh #2d6a4f on #70bd91 2.85:1"
    assert theme.pe_sheet_checks("dark") == [] \
        and theme.pe_sheet_checks("bugaloo") == []
    assert set(checks) <= {c["id"] for c in theme.theme_checks("light")}


def test_web_field_colors_are_current():
    path = (Path(__file__).resolve().parent.parent / "web_client" / "src"
            / "theme" / "fieldColors.json")
    assert path.read_text(encoding="utf-8") == theme.field_colors_json(), \
        "fieldColors.json is stale: regenerate it from theme.field_colors_json()"


def test_web_tokens_css_is_current():
    css = (Path(__file__).resolve().parent.parent / "web_client" / "src"
           / "theme" / "tokens.css")
    assert css.read_text(encoding="utf-8") == theme.ui_css(), \
        "tokens.css is stale: regenerate it from theme.ui_css()"
    assert "--ig-ui-accent:" in theme.ui_css()


# ------------------------------------------------------- Electric Bugaloo
# The theme's approved values (TOKENS().bugaloo): each must reach the
# tokens exactly.
R13 = {
    "ui": dict(bg="#000000", panel="#07000f", raised="#12001f",
               border="#4a1470", border_strong="#b026ff",
               border_control="#00f0ff", text="#f2fbff", muted="#ff6ec7",
               faint="#a77bff", accent="#00f0ff", accent_text="#7dfcff",
               accent_soft="#002e33", on_accent="#000000", focus="#ffe600",
               fresh_bg="#003311", fresh_fg="#39ff14", stale_bg="#332b00",
               stale_fg="#ffe600", error_bg="#3d0018", error_fg="#ff2079",
               grid_dot="#3b0a5c"),
    "surface": "#05000a", "text": "#f2fbff", "axis": "#ff6ec7",
    "grid": "#2a0a40", "metal": "#4b4bff",
    "categorical": "#00f0ff #ff2079 #ffe600 #b026ff #39ff14 #ff00ff "
                   "#ff6a00 #00ff9c".split(),
    "magnitude": "#33005c #52008f #7400c2 #9a00e6 #c010f0 #e830e0 #ff50b8 "
                 "#ff7a80 #ffa040 #ffd000 #fffaa0".split(),
    "signed": "#00f0ff #00c4dc #0098b4 #0e6f8c #2a4a6a #3d3d5c #6a2f73 "
              "#94268f #c01aac #e60dd6 #ff00ff".split(),
    "groups": "#39ff14 #ff00ff #00f0ff #ffe600 #ff6a00 #7df9ff #ff2079 "
              "#b026ff".split(),
    "semantic": dict(detected="#39ff14", lost="#ff2079", unknown="#8a7aa8",
                     warning="#ffe600", rf_electrode="#b026ff",
                     dc_electrode="#7d7dff"),
    "detect": "#39ff14",
}
# the checks the board states Electric Bugaloo fails, by the engine's ids
R13_FAILS = {"series_band", "series_cvd_all", "series_normal_all",
             "magnitude_steps", "magnitude_low_end", "electrode_fills_slot1",
             "electrode_fills_hue", "electrode_fills_contrast"}


def test_bugaloo_carries_every_dark_key_and_every_choice_a_version():
    dark = dict(_colour_leaves(theme.tokens("dark")["colors"]))
    bug = dict(_colour_leaves(theme.tokens("bugaloo")["colors"]))
    assert set(dark) <= set(bug), sorted(set(dark) - set(bug))
    assert theme.mode_label("bugaloo") == "Electric Bugaloo"
    for p in theme.palettes():
        assert len(p["bugaloo"]) == len(p["dark"]), p["id"]
    by_id = {p["id"]: p for p in theme.palettes()}
    assert by_id["ion_gym"]["bugaloo"] == R13["categorical"]
    # Okabe-Ito and Deep keep their dark versions (Q2)
    for pid in ("okabe_ito", "deep"):
        assert by_id[pid]["bugaloo"] == by_id[pid]["dark"]
        assert theme.scheme_colors(pid, "bugaloo") == by_id[pid]["dark"]
    for kind in theme.SCALE_KINDS:
        for cid in theme.scale_choice_ids(kind):
            assert len(theme.scale_stops(kind, cid, "bugaloo")) == \
                theme.SCALE_STOP_COUNT
    for cid in theme.scale_choice_ids("magnitude"):
        assert len(theme.density_stops(cid, "bugaloo")) == \
            theme.SCALE_STOP_COUNT
    # Bugaloo's drive fills are its own neon eight
    c = theme.drive_colors(2)[0]
    assert c["bugaloo"] == R13["groups"][0]
    assert theme.plotly_template("bugaloo").layout.paper_bgcolor == \
        R13["surface"]


def test_bugaloo_is_the_boards_values_exactly():
    c = theme.tokens("bugaloo")["colors"]
    assert c["ui"] == R13["ui"]
    for k in ("surface", "text", "axis", "grid", "metal", "categorical",
              "groups"):
        assert c[k] == R13[k], k
    assert {k: c["semantic"][k] for k in R13["semantic"]} == R13["semantic"]
    assert c["stations"]["detect"] == R13["detect"]
    assert theme.scale_stops("magnitude", "plasma", "bugaloo") == \
        R13["magnitude"]
    assert theme.scale_stops("signed", "blue_red", "bugaloo") == R13["signed"]
    # the defaults go neon; the other choices keep their dark versions
    for kind, cid in (("magnitude", "viridis"), ("signed", "purple_orange")):
        assert theme.scale_stops(kind, cid, "bugaloo") == \
            theme.scale_stops(kind, cid, "dark")


def test_bugaloo_magnitude_lightness_rises_monotonically():
    ls = [theme.oklch(s)[0]
          for s in theme.scale_stops("magnitude", "plasma", "bugaloo")]
    assert all(b > a for a, b in zip(ls, ls[1:])), ls
    (mono,) = [x for x in theme.theme_checks("bugaloo")
               if x["id"] == "magnitude_monotone"]
    assert mono["passed"]


def test_bugaloo_note_states_the_failed_checks_in_the_engines_words():
    checks = theme.theme_checks("bugaloo")
    note = theme.theme_note("bugaloo")
    failed = [x for x in checks if not x["passed"]]
    # the note is the checks: the same ids, the same words, nothing typed
    assert [x["id"] for x in note["failed"]] == [x["id"] for x in failed]
    assert {x["id"] for x in failed} == R13_FAILS
    for x in failed:
        assert f"{x['subject']}, {x['check']} ({x['detail']})" in note["text"]
    assert note["text"].startswith(
        f"Electric Bugaloo fails {len(failed)} of {len(checks)} checks: ")
    # the board's numbers, from the engine's own checks
    by_id = {x["id"]: x for x in checks}
    assert "ΔE 1.8, protan" in by_id["series_cvd_all"]["detail"]
    assert "ΔE 9.9" in by_id["series_normal_all"]["detail"]
    assert "1.28:1" in by_id["magnitude_low_end"]["detail"]
    assert "ΔE 18.0, deutan" in by_id["series_cvd_neighbors"]["detail"]
    assert by_id["text"]["passed"] and "4.73:1" in by_id["text"]["detail"]
    # only noted modes carry a note: of the core themes, Bugaloo alone (an
    # imported theme is noted too, its misses stated)
    assert [m for m in theme.noted_modes() if m in CORE] == ["bugaloo"]
    assert set(theme.noted_modes()) - set(CORE) == \
        set(theme_registry.imported_ids())
    with pytest.raises(ValueError, match="carries no note"):
        theme.theme_note("dark")
    # the Field menu states Bugaloo's own scale misses too
    plasma = theme.field_colors()["scales"]["magnitude"]["choices"][0]
    last = plasma["mode_notes"]["bugaloo"][-1]
    assert last["warn"] and "low end 1.28:1" in last["text"]


def test_web_theme_notes_are_current():
    path = (Path(__file__).resolve().parent.parent / "web_client" / "src"
            / "theme" / "themeNotes.json")
    assert path.read_text(encoding="utf-8") == theme.theme_notes_json(), \
        "themeNotes.json is stale: regenerate it from theme.theme_notes_json()"


def test_web_themes_are_current():
    folder = Path(__file__).resolve().parent.parent / "web_client" / "src" \
        / "theme"
    assert (folder / "themes.json").read_text(encoding="utf-8") == \
        theme.themes_json(), \
        "themes.json is stale: regenerate it from theme.themes_json()"
    assert (folder / "plotPalettes.json").read_text(encoding="utf-8") == \
        theme.plot_palettes_json(), \
        "plotPalettes.json is stale: regenerate it from " \
        "theme.plot_palettes_json()"


def test_glow_is_bugaloos_alone():
    g = theme.glow()
    assert g["px"]["light"] == g["px"]["dark"] == 0 < g["px"]["bugaloo"]
    css = theme.ui_css()
    block = css[css.index(':root[data-theme="bugaloo"] {'):]
    assert f"--ig-ui-glow: {g['px']['bugaloo']:g}px;" in block
    # :root, system dark, and every theme's own block but Bugaloo's
    assert css.count("--ig-ui-glow: 0px;") == len(theme.MODES)
    # System never yields Bugaloo: no media query selects its block
    assert block.count("prefers-color-scheme") == 0


def test_imported_files_are_well_formed_ruled_and_bundled():
    """The imported palettes board, Q4: an imported theme or color map
    (its file's 'imported') ships unreviewed, so it is held only to this:
    its file is well formed (the registries read it), it names a source
    file that ships beside it under ion_gym/viz/sources/ with its project's
    license and in the package data, an imported map keeps the color rule
    where it binds (ion_gym.viz.color_rule), and an imported theme states
    its misses in its note and takes its electrode colors from its base.
    The core themes and maps carry no 'imported'."""
    from ion_gym.viz import color_rule
    from ion_gym.viz import colormap_registry as CR
    root = Path(__file__).resolve().parent.parent
    sources = root / "ion_gym" / "viz" / "sources"
    imported = theme_registry.imported_ids()
    assert imported, "no imported theme"
    used = set()
    for m in imported:
        info = theme_registry.info(m)
        f = sources / info["imported"]["file"]
        assert f.is_file(), f
        used.add(f.parent)
        note = theme.theme_note(m)
        assert note["text"].startswith(
            f"Imported from {info['imported']['project']}, not reviewed: ")
        base = info["base"]
        assert theme.tokens(m)["colors"]["groups"] == \
            theme.tokens(base)["colors"]["groups"], m
        assert theme.dc_voltage_stops(m) == theme.dc_voltage_stops(base), m
        assert (m in theme.scheme_modes()) == (base in theme.scheme_modes())
    for core in CORE:
        assert theme_registry.info(core)["imported"] is None, core
    maps = CR.registry()["maps"]
    n_imported = 0
    for mid, d in maps.items():
        imp = d.get("imported")
        if imp is None:
            continue
        n_imported += 1
        if not imp["file"].startswith("matplotlib/"):
            f = sources / imp["file"]
            assert f.is_file(), (mid, f)
            used.add(f.parent)
        for menu in d["menus"]:
            v = {t: CR.version(d, t) for t in theme.MODES} \
                if menu in ("magnitude", "signed") else \
                {t: CR.version(d, t) for t in theme.scheme_modes()}
            assert color_rule.misses(menu, v) == [], (mid, menu)
    assert n_imported, "no imported color map"
    # every source folder ships its project's license, and the package
    # data carries the folders
    for folder in used:
        assert any(p.name.upper().startswith("LICENSE")
                   for p in folder.iterdir()), folder
    assert '"sources/*/*"' in (root / "pyproject.toml").read_text(
        encoding="utf-8")
    # the rule, on the colors it was fitted to
    assert color_rule.is_pink("#faccfa") and color_rule.is_pink("#c39693")
    assert not color_rule.is_pink("#d62728") and \
        not color_rule.is_pink("#9467bd")
    assert color_rule.is_baby_food("#9e9947") and \
        color_rule.is_baby_food("#5d6828")
