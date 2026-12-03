"""The MCP server's tool table and result shaping, without the SDK.

  * the tools are the registry: one per command, named one to one, plus
    the session tools; a read-only server leaves out exactly the effects;
  * every input schema is valid JSON Schema, and its defaults build the
    command's arguments (Registry.build_args);
  * a command's kind (query, effect, destructive, job) comes from its
    registration, and the annotations follow it;
  * every path argument is confined: outside the allowed folders is
    refused by name, symlinks are followed before the check, and a write
    into the shipped examples is refused;
  * results are plain and trimmed (no array floods a model's context),
    and a figure becomes an HTML file plus a summary.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from ion_gym.engine import REGISTRY, CommandRefused
from ion_gym.engine.registry import CommandSpec, Registry
from ion_gym.mcp import tools as T
from ion_gym.engine.confine import Confinement, is_path_arg, path_args

QUERIES = {"analysis.hotspots", "analysis.impact", "analysis.plot",
           "analysis.stats", "analysis.thermal", "assembly.beam",
           "assembly.beam_check", "assembly.beam_fit",
           "assembly.beam_phase", "assembly.seams", "assembly.show",
           "cache.list",
           "deck.advisories", "deck.changes", "deck.check", "deck.choices",
           "deck.examples", "deck.mesh_sizing", "deck.show",
           "deck.validate", "deck.values",
           "drive.list_tw", "field.list", "files.folders", "files.list",
           "files.save_name", "geometry.sizing",
           "physics.cross_sections", "physics.dt_limits",
           "physics.pe_surface", "prefs.profiles", "session.about",
           "session.diagnostics",
           "view.density",
           "view.field", "view.ion", "view.mesh_preview", "view.paths",
           "view.pe_drape_color",
           "view.probe", "view.scene"}
# the viewer's preference profiles write the preferences file: settings
# that are also effects
PREF_WRITES = {"prefs.activate", "prefs.delete", "prefs.duplicate",
               "prefs.export", "prefs.import", "prefs.new", "prefs.rename",
               "prefs.reset", "prefs.save"}
SETTINGS = {"session.set_options"} | PREF_WRITES
DESTRUCTIVE = {"cache.clear", "cache.remove", "prefs.delete", "run.clear",
               "session.revert_launch"}
JOBS = {"assembly.fly", "assembly.solve", "cache.clear", "cache.remove",
        "field.solve", "fly.run"}
PATH_ARGS = {"assembly.load": ("path", "loaded_from"),
             "assembly.save": ("path",),
             "cache.export": ("out_dir",),
             "deck.check": ("path", "loaded_from"),
             "deck.load": ("path",), "deck.load_json": ("loaded_from",),
             "deck.save": ("path",), "drive.import_groups": ("path",),
             "field.list": ("directory",), "field.load": ("path",),
             "field.open": ("path",), "field.relabel": ("path", "directory"),
             "field.save": ("directory",), "files.folders": ("directory",),
             "files.list": ("directory",),
             "files.make_folder": ("directory",),
             "prefs.export": ("path",), "prefs.import": ("path",),
             "run.export": ("path",), "run.load": ("path",),
             "run.save": ("path",),
             "session.revert_launch": ("loaded_from",),
             "view.capture": ("path",), "view.field_export": ("path",)}


def test_one_tool_per_command_plus_the_session_tools():
    tools = {**T.command_tools(REGISTRY), **T.session_tools()}
    by_cmd = {t["command"]: n for n, t in tools.items() if t["command"]}
    assert sorted(by_cmd) == REGISTRY.names()
    assert all(n == c.replace(".", "_") for c, n in by_cmd.items())
    assert set(tools) - set(by_cmd.values()) == set(T.SESSION_TOOLS)
    assert len(tools) == len(REGISTRY.names()) + len(T.SESSION_TOOLS)


def test_read_only_leaves_out_exactly_the_effects():
    full = T.command_tools(REGISTRY)
    ro = T.command_tools(REGISTRY, read_only=True)
    left = {full[n]["command"] for n in set(full) - set(ro)}
    assert left == {n for n in REGISTRY.names() if REGISTRY.get(n).effect}
    # deck.from_meshes is not an effect (a content-addressed cache write);
    # files.make_folder is (it makes a folder on the server's disk), and so
    # is every write of the preferences file (prefs.profiles reads only)
    assert len(left) == 12 + len(PREF_WRITES)
    assert "deck.from_meshes" not in left
    assert "files.make_folder" in left and PREF_WRITES <= left


def test_kinds_come_from_the_registration():
    names = REGISTRY.names()
    assert {n for n in names if REGISTRY.get(n).query} == QUERIES
    assert {n for n in names if REGISTRY.get(n).setting} == SETTINGS
    assert {n for n in names if REGISTRY.get(n).destructive} == DESTRUCTIVE
    assert {n for n in names if REGISTRY.get(n).job} == JOBS
    tools = T.command_tools(REGISTRY)
    for t in tools.values():
        spec = REGISTRY.get(t["command"])
        a = t["annotations"]
        assert a["read_only_hint"] is spec.query
        assert a["destructive_hint"] is spec.destructive
        assert t["description"].startswith(spec.doc)
        assert T.kind_line(spec) in t["description"]
        assert (T.WAIT_ARG in t["input_schema"]["properties"]) is spec.job


def test_a_query_cannot_also_write():
    from dataclasses import dataclass

    @dataclass
    class Q:
        def run(self, session):
            return None

    r = Registry()
    with pytest.raises(ValueError, match="a query reads only"):
        r.register(CommandSpec(name="x.y", args_cls=Q, invalidates=None,
                               edits_deck=False, doc="", effect=True,
                               query=True))


def test_schemas_are_json_schema_and_their_defaults_build_the_arguments():
    jsonschema = pytest.importorskip("jsonschema")
    for name, t in T.command_tools(REGISTRY).items():
        schema = t["input_schema"]
        jsonschema.Draft202012Validator.check_schema(schema)
        props = {k: v for k, v in schema["properties"].items()
                 if k != T.WAIT_ARG}
        if schema.get("required"):
            continue                       # nothing to build from defaults
        args = {k: v["default"] for k, v in props.items()}
        jsonschema.validate(dict(args), schema)
        REGISTRY.build_args(t["command"], args)


def test_path_arguments_are_found_by_name_and_all_are_strings():
    assert path_args(REGISTRY) == PATH_ARGS
    # the rule, both ways: nothing else in the registry looks like a path
    for n in REGISTRY.names():
        for a in REGISTRY.schema(n)["args"]:
            assert is_path_arg(a["name"]) == (a["name"] in PATH_ARGS.get(n,
                                                                         ()))


def test_confinement(tmp_path):
    allowed, ro, outside = (tmp_path / "ok", tmp_path / "ok" / "examples",
                            tmp_path / "elsewhere")
    for d in (allowed, ro, outside):
        d.mkdir(parents=True, exist_ok=True)
    c = Confinement(allowed=[allowed], read_only=[ro])
    inside = allowed / "deck.json"
    assert c.check("deck.load", {"path": str(inside)}, ("path",),
                   writes=False) == {"path": str(inside.resolve())}
    # a relative path with '..' that leaves the folder
    with pytest.raises(CommandRefused, match="'path'.*outside the allowed"):
        c.check("deck.load", {"path": str(allowed / ".." / "elsewhere" / "x")},
                ("path",), writes=False)
    # a symlink inside the folder that points out of it
    link = allowed / "link"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(CommandRefused, match="outside the allowed"):
        c.check("run.load", {"path": str(link / "t.npz")}, ("path",),
                writes=False)
    # the shipped examples: read yes, write no
    c.check("deck.load", {"path": str(ro / "d.json")}, ("path",),
            writes=False)
    with pytest.raises(CommandRefused, match="read-only"):
        c.check("run.save", {"path": str(ro / "t.npz")}, ("path",),
                writes=True)
    # empty values: None passes (the engine's default folder), "" refuses
    assert c.check("field.list", {"directory": None}, ("directory",),
                   writes=False) == {"directory": None}
    with pytest.raises(CommandRefused, match="must be a path"):
        c.check("field.list", {"directory": " "}, ("directory",),
                writes=False)


def test_default_confinement_allows_the_examples_and_refuses_home():
    from ion_gym.io.paths import examples_dir
    c = Confinement.default()
    deck = examples_dir() / "einzel_round_r-z.json"
    c.check("deck.load", {"path": str(deck)}, ("path",), writes=False)
    with pytest.raises(CommandRefused, match="outside the allowed"):
        c.check("deck.load", {"path": "/etc/hosts"}, ("path",), writes=False)


def test_plain_trims_and_names_what_it_cannot_inline():
    from dataclasses import dataclass

    @dataclass
    class S:
        x: np.ndarray
        tag: str

    big = np.arange(1000, dtype=float)
    out = T.plain(dict(a=big, b=b"\x00" * 12, s=S(np.arange(3.0), "t"),
                       n=np.float64(2.5), bad=float("nan"),
                       long=list(range(60)), k={1: "x"}))
    assert out["a"]["count"] == 1000 and out["a"]["min"] == 0.0 \
        and out["a"]["max"] == 999.0 and len(out["a"]["first"]) == T.LIST_HEAD
    assert out["b"] == "<12 bytes>"
    assert out["s"] == {"x": [0.0, 1.0, 2.0], "tag": "t"}
    assert out["n"] == 2.5 and out["bad"] == "nan"
    assert out["long"]["count"] == 60
    assert out["k"] == {"1": "x"}
    json.dumps(out)                    # strict JSON: no NaN token
    assert T.plain([1.0, 2.0], trim=False) == [1.0, 2.0]
    assert not math.isnan(T.plain(np.float32(1.5)))


def test_a_figure_becomes_an_html_file_and_a_summary(tmp_path):
    import plotly.graph_objects as go
    fig = go.Figure(go.Scatter(x=[0, 1], y=[1, 2], name="ion 0"))
    fig.update_layout(title="y vs x", xaxis_title="x (mm)",
                      yaxis_title="y (mm)")
    out = T.shape_result("analysis.plot",
                         dict(figure=fig.to_dict(), run="r1",
                              series=list(range(100))), tmp_path)
    assert "figure" not in out
    assert out["figure_summary"]["title"] == "y vs x"
    assert out["figure_summary"]["axes"] == {"xaxis": "x (mm)",
                                             "yaxis": "y (mm)"}
    assert out["figure_summary"]["traces"] == [{"type": "scatter",
                                                "name": "ion 0"}]
    page = Path(out["figure_file"])
    assert page.parent == tmp_path and page.suffix == ".html"
    assert "y vs x" in page.read_text(encoding="utf-8")
    assert out["series"]["count"] == 100
    # a second figure in the same second gets its own file
    again = T.shape_result("analysis.plot", dict(figure=fig.to_dict()),
                           tmp_path)
    assert again["figure_file"] != out["figure_file"]
    # a figure with no true-scale statement fills the window as before;
    # one that states it is fitted at one px per mm by the page's script
    # (Plotly's own resize off), and a statement that cannot be read is
    # refused before any page is written
    from ion_gym.viz.viz_core import VizError, apply_zoom_policy
    text = page.read_text(encoding="utf-8")
    assert "Not drawn at true scale" not in text
    assert '"responsive": true' in text
    apply_zoom_policy(fig, (0.0, 4.0, 0.0, 1.0), true_scale=True)
    mapped = Path(T.write_figure(fig.to_dict(), tmp_path, "map"))
    text = mapped.read_text(encoding="utf-8")
    assert '"responsive": false' in text
    assert "Not drawn at true scale" in text and "scaleanchor" not in text
    bad = fig.to_dict()
    bad["layout"]["meta"]["true_scale"]["extent"] = [1.0, 1.0, 0.0, 1.0]
    with pytest.raises(VizError, match="x1 > x0"):
        T.write_figure(bad, tmp_path, "bad")


def test_a_command_that_returns_nothing_fails_loudly():
    with pytest.raises(RuntimeError, match="session.undo returned nothing"):
        T.shape_result("session.undo", None, None)
    assert T.shape_result("x.y", 3, None) == {"result": 3}


def test_value_sources_leave_the_schema_for_the_description():
    """x-choices-from is the registry's own keyword; a strict MCP client
    refuses unknown keywords, so a tool's schema carries the source in the
    property's description instead, and nothing else changes."""
    tools = T.command_tools(REGISTRY)
    seen = 0
    for t in tools.values():
        reg = REGISTRY.json_schema(t["command"])
        for name, p in t["input_schema"]["properties"].items():
            # no registry keyword reaches a strict client
            assert not [k for k in p if k.startswith("x-")], p
            src = reg["properties"].get(name, {}).get("x-choices-from")
            if src is None:
                continue
            seen += 1
            assert p["description"].endswith(
                f"Takes one of the deck's {src} (deck.choices).")
            assert p["description"].startswith(
                reg["properties"][name]["description"])
            rest = {k: v for k, v in p.items() if k != "description"}
            assert rest == {k: v for k, v in reg["properties"][name].items()
                            if k != "description" and not k.startswith("x-")}
    assert seen >= 20
    # a property with a source and no description still names it
    js = {"type": "object", "properties": {"a": {"type": "string",
                                                 "x-choices-from": "runs"}}}
    assert T.strict_schema(js)["properties"]["a"] == {
        "type": "string",
        "description": "Takes one of the deck's runs (deck.choices)."}
    assert "x-choices-from" in js["properties"]["a"]      # input untouched


def test_command_list_groups_by_namespace():
    tools = {**T.command_tools(REGISTRY), **T.session_tools()}
    cl = T.command_list(REGISTRY, tools)
    assert sorted(cl) == sorted({n.split(".")[0] for n in REGISTRY.names()})
    fly = {e["tool"]: e for e in cl["fly"]}["fly_run"]
    assert fly["kind"] == "job"
    clear = {e["tool"]: e for e in cl["cache"]}["cache_clear"]
    assert clear["kind"] == "effect, destructive, job"
