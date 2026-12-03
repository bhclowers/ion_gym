"""EXAMPLES-DRAW GATE: every shipped example deck (examples/*.json as the
engine's deck.examples lists them, less those marked _ui_hidden: the
decks a front end offers) loads, solves through the engine (field.solve),
and draws: view.scene, from the solved labels, gives every 2-D view it
enables a section of the domain's shape, draws metal in at least one of
them, draws a surface in its 3-D view, and every view it does not draw
says why. A single 2-D section may hold no metal: a slice through the
axis can pass between rods (a hexapole's rods at 30 + k*60 degrees miss
the y = 0 plane), and a mirror plane at mid-gap holds none by design. This is the gate the A-3 mutation check showed to be the
ONLY one catching a disabled renderer. It solves every shipped deck:
tier 3, run deliberately."""
import _bootstrap  # noqa: F401  -- repo root on sys.path
import json
import sys
import time
from pathlib import Path

import numpy as np

from ion_gym.engine import Session


def example_decks():
    """[(rel, path)]: deck.examples' rows directly in the examples folder,
    less the _ui_hidden ones. A row deck.examples could not read fails."""
    rows = Session().call("deck.examples", {})["decks"]
    bad = [f"{r['rel']}: {r['problem']}" for r in rows if "problem" in r]
    if bad:
        raise AssertionError("deck.examples lists unreadable decks: "
                             + "; ".join(bad))
    out = []
    for r in rows:
        if "/" in r["rel"].replace("\\", "/"):
            continue                    # a folder's deck (an assembly stage)
        d = json.loads(Path(r["path"]).read_text(encoding="utf-8"))
        if d.get("_ui_hidden") is True:
            continue
        out.append((r["rel"], r["path"]))
    if not out:
        raise AssertionError("no example deck to draw")
    return out


def check_deck(path):
    """Load, solve and draw one deck; a short summary, or AssertionError
    naming the view that did not draw."""
    s = Session()
    s.execute("deck.load", {"path": str(path)})
    s.execute("field.solve", {})
    r = s.call("view.scene", {"source": "solved"})
    assert r["source"] == "solved", f"source {r['source']!r}"
    drawn = []
    metal = []
    for v in r["views"]:
        if not v["enabled"]:
            assert v["reason"], f"{v['id']}: not drawn and no reason"
            continue
        if v["kind"] == "3d":
            m = r["mesh3d"]
            assert m is not None and len(m["index"]) >= 1, \
                f"{v['id']}: empty 3-D surface"
        else:
            # a section's label cells, or an r-z end-on view's rings
            # (each triangle labeled by its electrode)
            sec = r["sections"][v["id"]]
            lab = np.asarray(sec["labels"] if "labels" in sec
                             else sec["tri_label"])
            assert lab.size >= 1, f"{v['id']}: empty section"
            if (lab > 0).any():
                metal.append(v["id"])
        drawn.append(v["id"])
    assert drawn, "no view draws"
    twod = [v["id"] for v in r["views"] if v["enabled"] and v["kind"] != "3d"]
    assert not twod or metal, f"no 2-D view draws metal ({', '.join(twod)})"
    empty = [i for i in twod if i not in metal]
    return (f"views {', '.join(drawn)}"
            + (f"; no metal in the {', '.join(empty)} slice" if empty else ""))


def main():
    failures = []
    decks = example_decks()
    print(f"A-2 sweep: {len(decks)} examples")
    for rel, path in decks:
        t0 = time.time()
        try:
            what = check_deck(path)
            print(f"  [{time.strftime('%H:%M:%S')}] OK  {rel}  {what}  "
                  f"({time.time() - t0:.0f}s)")
        except (AssertionError, ValueError, KeyError, OSError,
                RuntimeError) as e:
            failures.append((rel, repr(e)[:100]))
            print(f"  [{time.strftime('%H:%M:%S')}] RED {rel}: {e!r}"[:120])
    print(f"\nA-2: {len(decks) - len(failures)}/{len(decks)} examples "
          f"draw")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
