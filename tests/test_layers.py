"""Layer gate: core, then engine, then front ends; a layer imports only
the layers below it.

Layers, lowest first:
  core        ion_gym.physics, io, viz, cad, projects, examples
  engine      ion_gym.engine (session, commands, pipeline)
  front ends  ion_gym.web, cli, mcp

Core never imports the engine, a front end, or a UI toolkit (Panel,
Bokeh); the engine never imports a front end or a UI toolkit. The MCP
and web servers import no other front end and no UI toolkit, and no front
end but the CLI imports them. This is
what lets several front ends (the web client, the CLI, an MCP server)
drive one engine, and lets notebooks use the core without a server.

The retired Panel dashboard (ion_gym.ui) and editor (ion_gym.edit) are
imported by no Python file of the tree outside its parked folder.

Every import is read from the syntax tree, including imports inside
functions (each Panel import this gate first caught sat inside a
function). Nothing is imported or run.
"""
import ast
from pathlib import Path

import pytest

PKG = Path(__file__).resolve().parent.parent / "ion_gym"

CORE = ("physics", "io", "viz", "cad", "projects", "examples")
ENGINE = ("engine",)
MCP = ("mcp",)
WEB = ("web",)
FRONT_END_MODULES = ("ion_gym.web", "ion_gym.cli", "ion_gym.mcp")
UI_TOOLKITS = ("panel", "bokeh")

# the MCP and web servers are front ends of their own over the engine
# (and the core); only the CLI launches them
FORBIDDEN = {
    "core": ("ion_gym.engine",) + FRONT_END_MODULES + UI_TOOLKITS,
    "engine": FRONT_END_MODULES + UI_TOOLKITS,
    "mcp": tuple(m for m in FRONT_END_MODULES if m != "ion_gym.mcp")
    + UI_TOOLKITS,
    "web": tuple(m for m in FRONT_END_MODULES if m != "ion_gym.web")
    + UI_TOOLKITS,
}


def _imports(path):
    """(line, module) for every import in a file, at any depth."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out += [(n.lineno, a.name) for a in n.names]
        elif isinstance(n, ast.ImportFrom) and n.level == 0 and n.module:
            out.append((n.lineno, n.module))
            # `from ion_gym import ui` names the subpackage in the alias
            if n.module == "ion_gym":
                out += [(n.lineno, f"ion_gym.{a.name}") for a in n.names]
    return out


def _hits(module, forbidden):
    return any(module == f or module.startswith(f + ".") for f in forbidden)


def _violations(layer, subpackages):
    bad = []
    for sub in subpackages:
        root = PKG / sub
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            for line, mod in _imports(p):
                if _hits(mod, FORBIDDEN[layer]):
                    bad.append(f"{p.relative_to(PKG.parent)}:{line} "
                               f"imports {mod}")
    return bad


@pytest.mark.parametrize("layer,subs", [("core", CORE),
                                        ("engine", ENGINE),
                                        ("mcp", MCP),
                                        ("web", WEB)])
def test_layer_imports_only_layers_below(layer, subs):
    bad = _violations(layer, subs)
    assert not bad, (f"{layer} reaches a layer above it:\n  "
                     + "\n  ".join(bad))


RETIRED = ("ion_gym.ui", "ion_gym.edit")
# not walked: parked code (kept as it was, importing what is retired),
# hidden folders (.git, .claude and the worktrees under it), the client's
# node_modules and run outputs
NOT_WALKED = {"node_modules", "outputs", "__pycache__"}


def test_no_python_file_outside_parked_imports_a_retired_package():
    """The Panel dashboard (ion_gym.ui) and its editor (ion_gym.edit) are
    retired; only the parked folder may still import them."""
    import os
    root = PKG.parent
    parked = root / "internal" / "parked"
    bad = []
    for d, dirs, files in os.walk(root):
        here = Path(d)
        dirs[:] = sorted(x for x in dirs if not x.startswith(".")
                         and x not in NOT_WALKED and here / x != parked)
        for f in sorted(files):
            if f.endswith(".py"):
                p = here / f
                bad += [f"{p.relative_to(root)}:{line} imports {mod}"
                        for line, mod in _imports(p) if _hits(mod, RETIRED)]
    assert not bad, "retired packages imported:\n  " + "\n  ".join(bad)


def test_every_subpackage_is_in_a_layer():
    # a new subpackage must be placed in a layer, or the gate cannot
    # check it
    placed = set(CORE) | set(ENGINE) | {m.split(".")[1]
                                        for m in FRONT_END_MODULES}
    subs = {p.name for p in PKG.iterdir()
            if p.is_dir() and (p / "__init__.py").exists()}
    assert subs <= placed, f"not in any layer: {sorted(subs - placed)}"
