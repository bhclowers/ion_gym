"""test_one_relation.py -- a shared physics relation is computed in ONE place.

A relation that every route, reader and figure needs (kinetic energy from
speed, speed from kinetic energy, ...) must live in one function that
everything calls. A second copy can be correct the day it is written and
still drift later: a units change, a clipped negative, a different
constant. Reviews that read one change at a time do not catch it, because
each copy looks right where it sits; only a search of the whole tree for
the RELATION shows the duplication. This gate is that search, run on
every edit.

WHAT IS SCANNED. The Python CODE of the package (ion_gym/, third-party
vendor code excluded) and the code cells of the shipped notebooks.
Comments and string literals are removed first, so prose that describes
a formula is not a copy of it. Tests and the validation notebooks
(notebooks/V*.ipynb) are not scanned: they restate a relation on
purpose, as an independent reference the code is checked against.

RELATIONS. Each entry names the relation, the module that owns it (never
flagged), and regular expressions that recognise a hand-written copy in
code. A match outside the owner is a copy.

RATCHET. Copies that exist when a relation is added are recorded per
file in a baseline kept in the development tree, as debt to be paid down.
A count may fall, never rise: a new copy fails this gate naming the file,
line and code. When counts fall, `--tighten` lowers the baseline; it
never raises one. A line that matches a pattern but is not a copy of the
relation belongs in ALLOW below with its reason, not in the baseline.

In a public checkout the development tree is absent; there is nothing to
ratchet against, so the gate says so and exits cleanly.
"""
import _bootstrap  # noqa: F401
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "internal" / "tools"
BASELINE = TOOLS / "one_relation_baseline.json"

# relation -> owner (repo-relative files that ARE the one place) and the
# patterns that recognise a hand-written copy in code, with comments and
# strings removed and tokens joined by single spaces
RELATIONS = {
    "kinetic_energy": {
        "owner": ("ion_gym/physics/kinematics.py",),
        "why": "KE [eV] = 1/2 m v^2 / e and its inverse; call "
               "physics.kinematics.ke_ev / speed_mm_us (or "
               "io.records.derived_channel for a record channel)",
        "patterns": (
            # 1/2 m v^2 written with the atomic mass constant
            r"\b0\.5\b.*\b(?:KG_AMU|_?AMU|AMU_KG|_AMU_KG)\b.*"
            r"(?:\*\*\s*2|/\s*E_CH(?:G|ARGE)\b)",
            # 1/2 m v^2 / e written with a mass already in kg, squared
            # by ** or by a product, divided by e directly or after a
            # closing parenthesis
            r"\b0\.5\b.*\*\*\s*2\s*/\s*E_CH(?:G|ARGE)\b",
            r"\b0\.5\b\s*\*\s*m\w*\b.*/\s*E_CH(?:G|ARGE)\b",
            # speed from energy: sqrt(2 K e / m) or sqrt(2 ACC K / m),
            # with the 2 first or after the energy
            r"\bsqrt\s*\(\s*2(?:\.0)?\s*\*.*\b(?:E_CH(?:G|ARGE)|ACC)\b",
            r"\bsqrt\s*\(.*\*\s*2(?:\.0)?\s*\*\s*(?:E_CH(?:G|ARGE)|ACC)\b",
            # energy from speed through the acceleration constant:
            # m v^2 / (2 ACC)
            r"/\s*\(\s*2(?:\.0)?\s*\*\s*ACC\s*\)",
        ),
    },
}

RELATIONS["mirror_unfold"] = {
    "owner": ("ion_gym/physics/symmetry.py",),
    "why": "unfold an array stored on one side of a mirror plane (2n - 1 "
           "nodes, the plane once); call physics.symmetry.mirror_unfold / "
           "mirror_unfold_coords",
    "patterns": (
        # a concatenation of a reversed slice or a flip: arr[::-1],
        # arr[:, :0:-1] or np.flip(arr) joined to the array
        r"\bconcatenate\s*\(.*(?::\s*:\s*-\s*1|:\s*0\s*:\s*-\s*1|\bflip\b)",
    ),
}

# Permanent, reasoned exceptions: (path, regex the CODE LINE must match).
ALLOW = [
    # the frozen reference kernel: the 3-D tracer as validated, kept
    # byte-for-byte as the anchor a later kernel is checked against;
    # routing it through the current conversion would change the anchor
    ("ion_gym/physics/tracer3d_v61_frozen.py", r"^KE = 0\.5 \* m \*"),
]


class UnreadableSource(Exception):
    """A scanned file the gate cannot tokenize into code lines."""


def _code_lines(src, where):
    """(line_no, code) for every line, comments and strings removed."""
    drop = {tokenize.COMMENT, tokenize.STRING, tokenize.NL,
            tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT,
            tokenize.ENDMARKER}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END"):
        if hasattr(tokenize, name):
            drop.add(getattr(tokenize, name))
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    except (tokenize.TokenError, SyntaxError) as e:
        raise UnreadableSource(
            f"{where}: cannot be tokenized as Python ({type(e).__name__}: "
            f"{e}), so code cannot be told apart from comments and "
            f"strings. Fix the source; the gate does not guess.") from e
    lines = {}
    for tok in toks:
        if tok.type not in drop:
            lines.setdefault(tok.start[0], []).append(tok.string)
    return [(n, " ".join(parts)) for n, parts in sorted(lines.items())]


def _sources(root):
    """(rel, where, code) for every scanned code line."""
    out = []
    for path in sorted((root / "ion_gym").rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if "/vendor/" in f"/{rel}":
            continue        # third-party code shipped verbatim
        src = path.read_text(encoding="utf-8")
        out += [(rel, f"line {n}", code)
                for n, code in _code_lines(src, rel)]
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        rel = path.relative_to(root).as_posix()
        if path.name.startswith("V"):
            # The validation notebooks (V01, V02, ...) restate the physics
            # on purpose, as an analytic reference the simulator is
            # checked against. Routing that reference through the code
            # under test would make the check compare the code with
            # itself, so, like tests/, they are not scanned.
            continue
        nb = json.loads(path.read_text(encoding="utf-8"))
        if "cells" not in nb:
            raise UnreadableSource(f"{rel}: notebook JSON has no 'cells' "
                                   f"list; a notebook without cells is "
                                   f"malformed.")
        for ci, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            text = "".join(cell["source"])
            # IPython magics and shell escapes are not Python; they hold
            # no arithmetic, so they are blanked rather than tokenized
            text = re.sub(r"(?m)^\s*[%!].*$", "", text)
            out += [(rel, f"cell {ci} line {n}", code)
                    for n, code in _code_lines(text, f"{rel} cell {ci}")]
    return out


def _allowed(rel, code):
    return any(rel == p and re.search(rx, code) for p, rx in ALLOW)


def scan(root=ROOT):
    """{rel: {relation: [(where, code), ...]}} over the scanned code."""
    found = {}
    for rel, where, code in _sources(root):
        if _allowed(rel, code):
            continue
        for name, rule in RELATIONS.items():
            if rel in rule["owner"]:
                continue
            if any(re.search(rx, code) for rx in rule["patterns"]):
                found.setdefault(rel, {}).setdefault(name, []).append(
                    (where, code[:160]))
    return found


def counts(found):
    return {f: {r: len(h) for r, h in rels.items()}
            for f, rels in found.items()}


def main(argv):
    if not TOOLS.is_dir():
        print("one-relation gate: SKIPPED -- no development tree here, so "
              "there is no baseline of recorded copies to ratchet against.")
        return 0
    try:
        found = scan()
    except UnreadableSource as e:
        print(f"ONE-RELATION GATE: FAIL -- {e}")
        return 1
    now = counts(found)
    if "--init" in argv:
        if BASELINE.exists():
            print(f"REFUSED: {BASELINE} exists; --init would overwrite "
                  f"the ratchet. Use --tighten.")
            return 1
        BASELINE.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
        print(f"baseline written: "
              f"{sum(sum(c.values()) for c in now.values())} copies in "
              f"{len(now)} files -> {BASELINE.name}")
        for f in sorted(found):
            for r, hits in sorted(found[f].items()):
                for where, code in hits:
                    print(f"  {f} {where} [{r}]: {code}")
        return 0
    if not BASELINE.is_file():
        print(f"REFUSED: no baseline at {BASELINE}. Create it once with "
              f"--init; after that it may only be tightened.")
        return 1
    base = json.loads(BASELINE.read_text())
    over, under = [], 0
    for f in sorted(set(now) | set(base)):
        for r in sorted(set(now.get(f, {})) | set(base.get(f, {}))):
            n, b = now.get(f, {}).get(r, 0), base.get(f, {}).get(r, 0)
            if n > b:
                over.append((f, r, n, b))
            elif n < b:
                under += b - n
    if "--tighten" in argv:
        if over:
            print("REFUSED: --tighten cannot run while counts are OVER the "
                  "baseline; fix those first (it never raises a count).")
            return 1
        tight = {f: {r: n for r, n in rels.items() if n}
                 for f, rels in now.items()}
        tight = {f: rels for f, rels in tight.items() if rels}
        BASELINE.write_text(json.dumps(tight, indent=1, sort_keys=True)
                            + "\n")
        print(f"baseline tightened by {under} copies")
        return 0
    total = sum(sum(c.values()) for c in now.values())
    if over:
        print(f"ONE-RELATION GATE: FAIL -- {len(over)} file/relation counts "
              f"rose above the baseline:")
        for f, r, n, b in over:
            # the baseline holds counts, not lines, so every copy of the
            # relation in that file is listed; the new one is among them
            print(f"  {f} [{r}] {n} > baseline {b}; all {n} copies:")
            for where, code in found[f][r]:
                print(f"      {where}: {code}")
            print(f"    use the one place: {RELATIONS[r]['why']}")
        return 1
    print(f"ONE-RELATION GATE: PASS -- {total} recorded copies, none above "
          f"the baseline" + (f"; {under} fewer than recorded (run "
                             f"--tighten to lock that in)" if under else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
