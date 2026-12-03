"""Colour comes from the theme tokens: a ratchet on hex colour literals.

Colour comes only from the theme tokens (ion_gym/viz/theme_tokens.json,
read by ion_gym.viz.theme), so one file decides every colour. The display
code still holds hex colour literals from before the tokens existed. This
gate counts them per file, in Python string tokens only (comments are not
code), and refuses any file whose count rises above the baseline kept in
the development tree. Paying the debt down lowers the count; `--tighten`
then lowers the baseline to match.

Scanned: every .py under ion_gym/viz, except ion_gym/viz/theme.py (the
token reader). A literal is #rrggbb or
#rrggbbaa inside a string.

The publication style's values in viz_core (OKABE_ITO, KELLY_20,
PUBLICATION_STYLE) are counted like any other literal: they are a second
palette, and they move into the tokens with the user-selectable palettes.

In a public checkout the development tree is absent; there is nothing to
ratchet against, and the gate says so and passes.

    python tests/test_colour_literals.py            # check
    python tests/test_colour_literals.py --init     # once, writes baseline
    python tests/test_colour_literals.py --tighten  # lower to current
"""
import io
import json
import re
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "internal" / "tools"
BASELINE = TOOLS / "colour_literal_baseline.json"
SCAN_DIRS = ("ion_gym/viz",)
SKIP = {"ion_gym/viz/theme.py"}
HEX = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6})(?![0-9a-fA-F])")


def count_file(path):
    """Hex colour literals inside string tokens of one Python file."""
    text = path.read_text(encoding="utf-8")
    n = 0
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == tokenize.STRING:
            n += len(HEX.findall(tok.string))
    return n


def scan():
    out = {}
    for d in SCAN_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            rel = p.relative_to(ROOT).as_posix()
            if rel in SKIP:
                continue
            n = count_file(p)
            if n:
                out[rel] = n
    return out


def main(argv):
    if not TOOLS.is_dir():
        print("colour-literal gate: SKIPPED -- no development tree here, so "
              "there is no baseline to ratchet against.")
        return 0
    now = scan()
    total = sum(now.values())
    if "--init" in argv:
        if BASELINE.exists():
            print(f"REFUSED: {BASELINE} exists; --init would overwrite the "
                  f"ratchet. Use --tighten.")
            return 1
        BASELINE.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
        print(f"baseline written: {total} literals in {len(now)} files")
        return 0
    if not BASELINE.is_file():
        print(f"REFUSED: no baseline at {BASELINE}. Create it once with "
              f"--init; after that it may only be tightened.")
        return 1
    base = json.loads(BASELINE.read_text(encoding="utf-8"))
    over = [(f, n, base.get(f, 0)) for f, n in sorted(now.items())
            if n > base.get(f, 0)]
    if over:
        print("COLOUR-LITERAL GATE: FAIL -- colour belongs in the theme "
              "tokens (ion_gym/viz/theme_tokens.json):")
        for f, n, b in over:
            print(f"  {f}: {n} hex colour literals, baseline {b}")
        return 1
    if "--tighten" in argv:
        BASELINE.write_text(json.dumps(now, indent=1, sort_keys=True) + "\n")
        print(f"baseline tightened to {total} literals in {len(now)} files")
        return 0
    under = sum(base.values()) - total
    print(f"COLOUR-LITERAL GATE: PASS -- {total} literals, none above the "
          f"baseline" + (f"; {under} fewer than recorded (run --tighten to "
                         f"lock that in)" if under > 0 else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
