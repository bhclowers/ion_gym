"""
PYTEST BRIDGE.

The battery is MIXED: ~35 script-style gates (check()/main(), explicit
ALL-PASS lines, exit codes) plus pytest-native files. Bare `pytest
tests/` used to collect ONLY the pytest subset and report green while
silently skipping most of the battery — the tw2d-Gate-B failure class
at suite scale. This bridge closes that hole: every `__main__`-guarded,
non-pytest gate is discovered automatically and subprocess-run as its
own pytest case, so

    python -m pytest tests/          # runs EVERYTHING, one exit code
    python -m pytest tests/ -k lint  # select as usual

Script gates stay runnable standalone (`python tests/test_x.py`) — the
bridge subprocess-runs them exactly that way, so there is ONE execution
convention per gate, not two. Discovery is dynamic: a new script gate
is bridged the day it lands; a gate that grows pytest functions drops
out of the bridge automatically (pytest then owns it natively).

TIERS. A script gate declares its own pytest marks, so the default run
(`-m 'not slow and not instrument'`) leaves its physics gates out the
same way it leaves out pytest-native ones. Two forms are read, at module
level, from the gate's SOURCE (importing a script gate would run it):

    GATE_MARKS = ("slow",)          # a script gate that does not import pytest
    pytestmark = pytest.mark.slow   # pytest's own form, also a list or tuple

A mark that is not registered in the pytest configuration (pyproject
`markers`) is refused by name at collection, as is a declaration the
bridge cannot read as literal mark names: either would put the gate in
a tier nobody chose.
"""
import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TIMEOUT_S = 900
MARK_NAMES = ("GATE_MARKS", "pytestmark")


def _script_gates():
    out = []
    for p in sorted(HERE.glob("test_*.py")):
        if p.name == Path(__file__).name:
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        if "__main__" not in src:
            continue                 # module-level files: pytest imports run them
        if re.search(r"^def test_", src, re.M):
            # pytest collects any top-level `def test_*` whether or not
            # the file imports pytest (the old import-based
            # heuristic double-ran test_stl3d — once collected, once as
            # a bridged script — against this bridge's own ONE-execution
            # bridge). Files with collectible tests are pytest's; the
            # bridge carries only pure script gates.
            continue
        out.append(p.name)
    return out


def _mark_name(gate, var, node):
    """One mark name from one element of a declaration: a string in
    GATE_MARKS, `pytest.mark.<name>` in pytestmark."""
    if var == "GATE_MARKS":
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        raise ValueError(
            f"{gate}: GATE_MARKS must hold mark names as string literals; "
            f"found {ast.unparse(node)!r}")
    if var == "pytestmark":
        if (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)
                and node.value.attr == "mark"
                and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "pytest"):
            return node.attr
        raise ValueError(
            f"{gate}: pytestmark must be pytest.mark.<name> (or a list or "
            f"tuple of them) for the bridge to read it without importing "
            f"the gate; found {ast.unparse(node)!r}")
    raise ValueError(f"{gate}: {var!r} is not a mark declaration "
                     f"(expected one of {MARK_NAMES})")


def _declared_marks(gate):
    """The marks a script gate declares at module level, read from its
    source with ast (never imported: a script gate runs on import)."""
    path = HERE / gate
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    marks = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets, value = [stmt.target], stmt.value
        else:
            continue     # only a module-level assignment declares marks
        for t in targets:
            if not (isinstance(t, ast.Name) and t.id in MARK_NAMES):
                continue     # an ordinary module variable, not a declaration
            if value is None:
                raise ValueError(f"{gate}: {t.id} is annotated but given "
                                 f"no value")
            elts = value.elts if isinstance(value, (ast.Tuple, ast.List)) \
                else [value]
            marks += [_mark_name(gate, t.id, e) for e in elts]
    return marks


def _registered_marks(config):
    """Mark names registered in the pytest configuration (pyproject
    `markers`: "name: description" or "name(args): description")."""
    return {line.split(":", 1)[0].split("(", 1)[0].strip()
            for line in config.getini("markers")}


def pytest_generate_tests(metafunc):
    if metafunc.function.__name__ != "test_script_gate":
        raise ValueError(f"the bridge parametrizes test_script_gate only; "
                         f"{metafunc.function.__name__} asked")
    known = _registered_marks(metafunc.config)
    params = []
    for gate in _script_gates():
        names = _declared_marks(gate)
        unknown = sorted(set(names) - known)
        if unknown:
            raise ValueError(
                f"{gate} declares mark(s) {unknown} that the pytest "
                f"configuration does not register (registered: "
                f"{sorted(known)}). Register the mark in pyproject or fix "
                f"the declaration.")
        params.append(pytest.param(
            gate, id=gate, marks=[getattr(pytest.mark, n) for n in names]))
    metafunc.parametrize("gate", params)


def test_script_gate(gate):
    env = dict(os.environ)
    r = subprocess.run([sys.executable, str(HERE / gate)], cwd=ROOT,
                       env=env, capture_output=True, text=True,
                       timeout=TIMEOUT_S)
    if r.returncode != 0:
        tail = "\n".join((r.stdout + "\n" + r.stderr).splitlines()[-25:])
        pytest.fail(f"{gate} exited {r.returncode}\n--- tail ---\n{tail}",
                    pytrace=False)
