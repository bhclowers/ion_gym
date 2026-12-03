"""test_except_policy.py -- gate E: no exception handler may HIDE a special case.

Broad handlers must not hide special use cases.

The failure this gates against is not that exceptions are caught; it is that a
BROAD catch silently substitutes a DIFFERENT BEHAVIOUR for the one asked for,
so the code takes a hidden branch on one configuration and nobody is told:

  * build_planar._solve: `except Exception` around the multigrid import ALSO
    caught multigrid THROWING, and silently recomputed the field with a
    DIFFERENT SOLVER (SOR).  A certified number then depends on whether an
    exception happened to fire.
  * build_planar._cache_key: `except Exception` meant a key that RAISED
    silently produced a DIFFERENT key -- the very thing its own docstring warns
    about ("two notions of the same geometry is one cache too many").
  * build_planar._will_solve: `except Exception: return False` answered "is this
    cached?" with a confident NO whenever anything went wrong, and the UI
    believed it.
  * pe_view.compute_component: `except TypeError` used as a capability probe,
    which reported a THROWING SOLVER as a missing geometry (see D1).

POLICY.  In the modules that decide PHYSICS -- what gets solved, by which
solver, with which cache key -- a handler must be NARROW (a named, expected
exception) and must not swallow.  `except Exception` there is refused.

This is an ALLOWLIST that must SHRINK.  It is not a licence: every entry is a
known handler that has been read and judged, and the count may never grow
without someone reading the new one.
"""
import _bootstrap  # noqa: F401
import pathlib
import sys

# Modules where a hidden branch changes a NUMBER, not a pixel.
PHYSICS = ["build_planar.py", "build_rz.py", "build_stl3d.py", "solver3d.py",
           "multigrid3d.py", "basis_cache.py", "sim_build.py",
           # ADDED in a cleanup pass: stats
           # decides the NUMBERS on the run card (per-ion m/z, TOF stats);
           # build_stl decides WHICH SOLVER runs and whether a solve
           # happens at all.  Both carried unlisted broad handlers (the
           # multigrid silent-substitution archetype among them); both are now at budget 0
           # and covered so they cannot regrow one silently.
           "stats.py", "build_stl.py",
           # DISPLAY path.  A hidden branch here cannot corrupt a NUMBER, but it
           # can make one INVISIBLE -- and an absent electrode is a wrong figure
           # just as surely as a wrong voltage is (absence is a different
           # answer).  One of these was hiding exactly that: pe_view's electrode
           # overlay was wrapped in `except Exception: pass` AND cast its int16
           # labels to a boolean mask, so every electrode drew identically.
           "pe_view.py", "viz_core.py"]

# Known-and-judged broad handlers, by (file, kind).  MUST ONLY SHRINK.
# A RATCHET, not a licence.  Every entry is a handler that has been READ and
# judged; the number may only shrink.
ALLOW = {
    # pe_view keeps only the front-end-free core: its audited broad
    # handlers were all UI boundaries, and none stayed with it
    ("pe_view.py", "Exception"): 0,
    ("viz_core.py", "Exception"): 0,    # loop-eater removed: collects+reports
}

# SILENT handlers (broad or narrow) whose body is only pass / continue /
# a constant / `return <constant>` and that never touch the exception:
# each is pinned by (file, enclosing function, caught types) -> (how many
# such handlers that function may hold, the reason none is a swallow).
# Identity, not a file-wide count, so one cannot be swapped for another;
# an entry that no longer matches fails the gate (the list only shrinks).
# Each is read and judged before it is pinned. None is pinned now.
SILENT_ALLOW = {}

ROOT = pathlib.Path(__file__).resolve().parent.parent
from tools.except_policy import scan_source  # noqa: E402 -- the scanner


def main():
    bad, ok = [], 0
    seen_silent = set()
    for f in PHYSICS:
        # a module the gate cannot find is a FAILURE: a rename used to drop
        # it out of the gate silently
        try:
            p = _bootstrap.locate(f)
        except FileNotFoundError as e:
            bad.append(f"{f}: not found ({e}); update PHYSICS")
            continue
        broad, problems, silent = scan_source(p.read_text(), f)
        budget = sum(v for (fn, _), v in ALLOW.items() if fn == f)
        over = len(broad) > budget
        print(f"  {f:20s} broad handlers: {len(broad):2d}  allowed: "
              f"{budget}{'   <-- OVER' if over else ''}")
        for ln, k in broad:
            print(f"        line {ln}: except {', '.join(k)}")
        if over:
            bad.append(f"{f}: {len(broad)} broad handlers, budget {budget}")
        bad += [f"{f}: {msg}" for msg in problems]
        per_key = {}
        for ln, key in silent:
            seen_silent.add(key)
            per_key.setdefault(key, []).append(ln)
        for key, lines in per_key.items():
            allowed = SILENT_ALLOW.get(key, (0, ""))[0]
            if len(lines) > allowed:
                bad.append(f"{f}: line(s) {lines}: silent handler(s) in "
                           f"{key[1]} (except {', '.join(key[2])}), "
                           f"{len(lines)} > {allowed} pinned -- report it, "
                           f"narrow its job, or pin it in SILENT_ALLOW with "
                           f"the reason")
        if not (over or problems):
            ok += 1
    for key in sorted(set(SILENT_ALLOW) - seen_silent):
        bad.append(f"SILENT_ALLOW entry {key} matches no handler; remove it")

    print()
    if bad:
        for b in bad:
            print(f"  !! {b}")
        print("EXCEPT POLICY: FAIL -- a handler in the physics/display path "
              "can hide a failure or substitute a different answer.")
        return 1
    print(f"EXCEPT POLICY: PASS ({ok} modules clean; broad budget "
          f"{sum(ALLOW.values())}, {len(SILENT_ALLOW)} pinned silent "
          f"handlers; both may only shrink)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
