"""The registry's generated schemas: what every front end (the web client,
the MCP server) builds forms, tools and validation from.

Pinned here:
  * every command has a JSON Schema object: one property per dataclass
    field, the required list exactly the fields without defaults, no
    additional properties, defaults present and JSON-serialisable;
  * types map bool/int/float/str/dict/list and Optional[...] of them;
    units ride in the description; choices become an enum and refuse a
    value outside them by name; a number's range refuses a value outside
    it by name, and every float refuses NaN and infinity;
  * a command keeps its full docstring (summary = its first line);
  * the literal choices in the commands equal the core constants they
    mirror (kept literal so registering commands imports no plotting);
  * no command is silent: every path through its run() returns a value,
    so a valid call always gives its caller feedback.
"""
import dataclasses
import json

import pytest

import ion_gym.engine.commands  # noqa: F401  (registers the commands)
from ion_gym.engine import CommandRefused
from ion_gym.engine.registry import REGISTRY


@pytest.mark.parametrize("name", REGISTRY.names())
def test_every_command_has_a_json_schema(name):
    spec = REGISTRY.get(name)
    js = REGISTRY.json_schema(name)
    fields = dataclasses.fields(spec.args_cls)
    assert js["type"] == "object" and js["additionalProperties"] is False
    assert list(js["properties"]) == [f.name for f in fields]
    want_required = [f.name for f in fields
                     if f.default is dataclasses.MISSING
                     and f.default_factory is dataclasses.MISSING]
    assert js.get("required", []) == want_required
    json.dumps(js)                            # serialisable, defaults too
    for f in fields:
        unit = f.metadata.get("unit")
        if unit:
            assert f"unit: {unit}" in js["properties"][f.name]["description"]
            # and as data, so a client never parses it from the prose
            assert js["properties"][f.name]["x-unit"] == unit
        else:
            assert "x-unit" not in js["properties"][f.name]
    assert spec.doc and spec.summary == spec.doc.splitlines()[0]


def test_type_mapping():
    props = REGISTRY.json_schema("analysis.plot")["properties"]
    # x and y are optional, with plain defaults (t and z)
    assert props["x"]["type"] == "string" and props["x"]["default"] == "t"
    assert "x" not in REGISTRY.json_schema("analysis.plot").get(
        "required", [])
    assert REGISTRY.json_schema("drive.set_dc")["properties"]["electrode"][
        "type"] == "string"
    assert props["bins"]["type"] == "integer"
    assert props["alpha"]["type"] == "number"
    assert props["masses"]["type"] == ["array", "null"]
    assert props["name"]["type"] == ["string", "null"]
    assert props["label_mode"]["enum"] == ["mass", "m/z", None]
    assert props["mode"]["enum"] == ["traj", "end", "hist", "hist_traj"]
    assert props["mode"]["default"] == "traj"
    js = REGISTRY.json_schema("drive.set_dc")
    assert js["properties"]["volts"]["type"] == "number"
    assert "unit: V" in js["properties"]["volts"]["description"]


def test_choices_refuse_by_name():
    with pytest.raises(CommandRefused, match="must be one of"):
        REGISTRY.build_args("run.export", {"kind": "xlsx"})
    with pytest.raises(CommandRefused, match="must be one of"):
        REGISTRY.build_args("analysis.plot", {"x": "t", "y": "x",
                                              "mode": "pie"})
    assert REGISTRY.build_args("run.export", {"kind": "csv"}).kind == "csv"


def test_ranges_and_finite_numbers_refuse_by_name():
    """A number argument's range (metadata minimum/maximum, exclusive or
    not) refuses a value outside it by name, with its label, range and
    unit, before the command runs; every float refuses NaN and infinity;
    both schemas carry the range (JSON Schema keywords, kept on the MCP
    tools); registration refuses a range no value meets."""
    from ion_gym.engine.registry import CommandSpec, Registry
    from ion_gym.mcp import tools as T
    nan, inf = float("nan"), float("inf")
    with pytest.raises(CommandRefused, match="'tail_pctl' .Tail-fit from. "
                                             "must be from 0 to 100, got "
                                             "100.5"):
        REGISTRY.build_args("analysis.thermal", {"tail_pctl": 100.5})
    for ok in (0, 100):
        assert REGISTRY.build_args("analysis.thermal",
                                   {"tail_pctl": ok}).tail_pctl == ok
    with pytest.raises(CommandRefused, match="'dt_ns' .Time step. must be "
                                             "more than 0 ns, got 0.0"):
        REGISTRY.build_args("integration.set", {"dt_ns": 0.0})
    for bad in (nan, inf, -inf):
        with pytest.raises(CommandRefused, match="'volts' .DC voltages. must "
                                                 "be finite, got"):
            REGISTRY.build_args("drive.set_dc", {"electrode": "a",
                                                 "volts": bad})
    with pytest.raises(CommandRefused, match="'mz_list' must be finite"):
        REGISTRY.build_args("source.set", {"mz_list": [100.0, nan]})
    props = REGISTRY.json_schema("analysis.thermal")["properties"]
    assert (props["tail_pctl"]["minimum"], props["tail_pctl"]["maximum"]) \
        == (0.0, 100.0)
    assert REGISTRY.json_schema("integration.set")["properties"]["dt_ns"][
        "exclusiveMinimum"] == 0.0
    args = {a["name"]: a for a in REGISTRY.schema("analysis.thermal")["args"]}
    assert args["tail_pctl"]["range"] == {"minimum": 0.0, "maximum": 100.0}
    assert args["bins"]["range"] == {"minimum": 1}
    assert args["name"]["range"] is None
    tool = next(t for t in T.command_tools(REGISTRY).values()
                if t["command"] == "analysis.thermal")
    assert tool["input_schema"]["properties"]["tail_pctl"]["maximum"] == 100.0

    def spec(meta):
        @dataclasses.dataclass
        class Args:
            n: float = dataclasses.field(default=1.0,
                                         metadata={"label": "N", **meta})

            def run(self, session):
                return {}
        return CommandSpec("t.range", Args, None, False, "t")

    Registry().register(spec({"minimum": 0.0, "exclusive_maximum": 1.0}))
    for bad, words in (({"minimum": 2.0, "maximum": 1.0}, "no value meets"),
                       ({"minimum": 0.0, "exclusive_minimum": 0.0},
                        "one bound per end"),
                       ({"maximum": "10"}, "finite number"),
                       ({"minimum": nan}, "finite number")):
        with pytest.raises(ValueError, match=words):
            Registry().register(spec(bad))


def test_full_docstring_is_kept():
    doc = REGISTRY.get("analysis.plot").doc
    assert len(doc.splitlines()) > 1 and "hist_traj" in doc
    assert REGISTRY.schema("analysis.plot")["doc"] == doc


def test_literal_choices_equal_the_core_constants():
    from ion_gym.engine.commands import analysis as A
    from ion_gym.engine.commands import run as R
    from ion_gym.physics.ion_envelope import (DEFAULT_ION_LABEL,
                                              ION_LABEL_MODES, ion_mode_noun)
    from ion_gym.viz import theme
    from ion_gym.viz.run_figures import HIT_KEY
    from ion_gym.viz.viz_core import ANALYSIS_GROUPS, ANALYSIS_MODES
    assert A.MODES == ANALYSIS_MODES
    assert A.GROUPS == ANALYSIS_GROUPS
    assert A.SCHEMES == theme.SCHEMES
    assert A.LABEL_MODES == ION_LABEL_MODES
    assert A.DEFAULT_LABEL_MODE == DEFAULT_ION_LABEL
    assert A.LABEL_MODE_LABELS == {m: ion_mode_noun(m)
                                   for m in ION_LABEL_MODES}
    assert set(A.HIST_AXES) <= set(HIT_KEY)
    assert R.EXPORT_KINDS == ("csv", "npz")
    # the hot-spot planes are the view table's 2-D views, in its words
    from ion_gym.viz.view_scene import AXIS_TABLE
    # (on r-z under 'r', where the section keeps the table's own title)
    table = {kind: A._hotspot_planes(kind, "r" if kind == "rz" else None)
             for kind in AXIS_TABLE}
    assert set(A.HOTSPOT_PLANES) == {r.id for rows in table.values()
                                     for r in rows}
    for rows in table.values():
        for r in rows:
            assert r.label.startswith(A.HOTSPOT_PLANE_LABELS[r.id])


def _choice_spec(meta):
    from ion_gym.engine.registry import CommandSpec

    @dataclasses.dataclass
    class Args:
        mode: str = dataclasses.field(default="a", metadata=meta)

        def run(self, session):
            return {}

    return CommandSpec("t.choice", Args, None, False, "t")


def test_choice_labels_name_every_choice_and_stay_off_mcp():
    """x-choice-labels: the short name a front end shows for each value of
    a fixed set (no front end keeps its own table of them), in the
    choices' order, in both schemas;
    labels that miss a choice, add a key, are empty or have no choices to
    name refuse at registration; the MCP tools' schemas carry none."""
    from ion_gym.engine.registry import Registry
    from ion_gym.mcp import tools as T
    props = REGISTRY.json_schema("physics.pe_surface")["properties"]
    want = {
        "component": {"effective": "Effective", "dc": "DC part",
                      "pseudopotential": "Pseudopotential"},
        "electrodes": {"barrier": "Barrier", "dc": "DC bias",
                       "hole": "Hole"},
        "drape_scope": {"auto": "Auto", "slice": "Slab near the cut",
                        "path": "Whole path, projected"},
        "plane": {"rz": "z–r", "xy": "x–y", "xz": "x–z", "yz": "y–z"},
    }
    args = {a["name"]: a for a in REGISTRY.schema("physics.pe_surface")[
        "args"]}
    for name, labels in want.items():
        got = props[name]["x-choice-labels"]
        assert got == labels
        assert list(got) == [v for v in props[name]["enum"] if v is not None]
        assert args[name]["choice_labels"] == labels
    # an argument that gives none carries none
    assert "x-choice-labels" not in REGISTRY.json_schema("run.export")[
        "properties"]["kind"]
    assert args["species"]["choice_labels"] is None
    tool = next(t for t in T.command_tools(REGISTRY).values()
                if t["command"] == "physics.pe_surface")
    for p in tool["input_schema"]["properties"].values():
        assert "x-choice-labels" not in p
    # registration refuses what does not name exactly the choices
    good = {"label": "Mode", "choices": ("a", "b")}
    Registry().register(_choice_spec(dict(good, choice_labels={
        "a": "A", "b": "B"})))
    for bad in ({"a": "A"}, {"a": "A", "b": "B", "c": "C"},
                {"a": "A", "b": " "}, ["A", "B"]):
        with pytest.raises(ValueError, match="choice_labels"):
            Registry().register(_choice_spec(dict(good, choice_labels=bad)))
    with pytest.raises(ValueError, match="no fixed choices"):
        Registry().register(_choice_spec({"label": "Mode",
                                          "choice_labels": {"a": "A"}}))


def _silent_paths(fn):
    """Lines of `fn`'s own body (not its nested functions) that return
    nothing, and whether the body can fall off its end."""
    import ast
    import inspect
    import textwrap
    f = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    bad = []

    def walk(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.Lambda)):
                continue                 # a helper's returns are its own
            if isinstance(child, ast.Return) and (
                    child.value is None
                    or (isinstance(child.value, ast.Constant)
                        and child.value.value is None)):
                bad.append(child.lineno)
            walk(child)

    walk(f)
    falls_off = not isinstance(f.body[-1], (ast.Return, ast.Raise))
    return bad, falls_off


@pytest.mark.parametrize("name", REGISTRY.names())
def test_no_command_is_silent(name):
    bad, falls_off = _silent_paths(REGISTRY.get(name).args_cls.run)
    assert not bad and not falls_off, (
        f"{name}: run() can return nothing (lines {bad} of run; falls off "
        f"its end: {falls_off}); return what it did")
