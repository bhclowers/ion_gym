"""
Gate: assembly JSON (io/assembly_json.py) — the declarative front end for
staged multi-region flight.

  A1  load_assembly builds the declared regions with the declared poses
      (translation + rotation) and exit planes, and the from_stage beam.
  A2  fly_packet flies the beam across the seam: an ion hands off into
      the second, rotated stage.
  A3  schema/shape refusals: wrong schema, path-form stage spec, and a
      malformed exit plane each raise a NAMED error (no silent skip).
  A4  gas mode: an unknown gas string is refused.
  A5  the spec loader routes a staged assembly to a useful diagnostic.

On the two-stage toy assembly (tests/support/toy_decks.two_stage_assembly,
its stack in vacuum so the ions cross the seam): two toy r-z lenses, each
a solve of a fraction of a second. Its second stage is turned about the
beam axis (x), about which the r-z lens is symmetric, so the rotation is
read and applied without changing what the ions meet. Every file it writes
goes to a temporary folder.

Run: python tests/test_assembly_json.py
"""

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ion_gym.physics.staged_flight import fly_packet, load_assembly  # noqa: E402
from tests.support import toy_decks  # noqa: E402

N_PER_MASS = 6                 # the beam's ions (one mass)
SEED = 4                       # the source's seed: the same ions every run
ROT_DEG = [90.0, 0.0, 0.0]     # lens2 turned about x, its axis of symmetry
# lens2's exit plane, declared in the world frame; a region holds it in its
# stored frame (world minus the stage's offset along the axis)
LENS2_EXIT_WORLD_MM = 35.0
FAILED = []


def check(name, fn):
    try:
        fn()
        print(f"  [PASS] {name}")
    except AssertionError as e:
        FAILED.append(name)
        print(f"  [FAIL] {name}: {e}")


def toy_doc():
    """The gate's assembly: the two-stage toy, stack in vacuum, both
    stages' sources seeded (SEED), lens2 turned by ROT_DEG with an exit
    plane at LENS2_EXIT_WORLD_MM."""
    doc = toy_decks.two_stage_assembly(n=N_PER_MASS, stack_gas="vacuum")
    for stage in doc["stages"]:
        stage["spec"]["source"]["seed"] = SEED
    doc["stages"][1]["pose"]["rot_deg"] = list(ROT_DEG)
    doc["stages"][1]["exit"] = {"axis": "x", "value_mm": LENS2_EXIT_WORLD_MM,
                                "sign": 1}
    return doc


def main(folder):
    path = toy_decks.write_assembly(folder, toy_doc(), "toy.json")

    def tmp_doc(mutate):
        doc = toy_doc()
        mutate(doc)
        return toy_decks.write_assembly(folder, doc, "mutated.json")

    # ONE load shared by A1/A2: from_stage beam generation flies the
    # source stage, so loading is the expensive step — pay it once.
    shared = {}

    def a1():
        regions, beam = load_assembly(str(path))
        shared["regions"], shared["beam"] = regions, beam
        assert [r.name for r in regions] == ["stack", "lens2"], \
            [r.name for r in regions]
        assert regions[0].pose.rot_deg is None, \
            "stack declares no rotation, yet one was loaded"
        assert list(regions[1].pose.offset_mm) == [toy_decks.SEAM_MM, 0, 0], \
            f"lens2 offset not loaded: {regions[1].pose.offset_mm}"
        assert regions[1].pose.rot_deg == ROT_DEG, \
            f"lens2 rotation not loaded: {regions[1].pose.rot_deg}"
        assert (regions[0].exit is not None
                and regions[0].exit.value_mm == toy_decks.SEAM_MM), \
            "stack exit plane (the seam) not loaded"
        # region exits are STORED-FRAME: the world value minus the offset
        stored = LENS2_EXIT_WORLD_MM - toy_decks.SEAM_MM
        assert (regions[1].exit is not None
                and abs(regions[1].exit.value_mm - stored) < 1e-6), \
            (f"lens2 exit plane not loaded in its stored frame (want "
             f"{stored} mm): {regions[1].exit}")
        ions = beam["ions"]
        assert len(ions) == N_PER_MASS, f"from_stage beam: {len(ions)} ions"
        assert sorted(set(beam["mz_per_ion"])) == [100.0], \
            sorted(set(beam["mz_per_ion"]))
    check("A1 load builds regions with poses + exits (from_stage beam)",
          a1)

    def a2():
        if "regions" not in shared:
            raise AssertionError("A1 did not load the assembly")
        regions, beam = shared["regions"], shared["beam"]
        out = fly_packet(regions, beam, keep_traces=N_PER_MASS)
        assert out["n"] == N_PER_MASS, out["n"]
        # a trace is per-stage segments; a handoff means the SECOND
        # stage's segment exists and is non-empty for some ion
        crossed = sum(
            1 for tr in out["traces"]
            if any(s.get("name") == "lens2" and len(s.get("x", [])) > 1
                   for s in (tr.get("regions") or [])))
        assert crossed >= 1, \
            "no trace carries a lens2 segment - seam handoff untested"
    check("A2 fly_packet hands the packet across the seam", a2)

    def a3():
        # wrong schema
        p = tmp_doc(lambda d: d.update(schema="bogus/9"))
        try:
            load_assembly(str(p))
            raise AssertionError("bad schema not refused")
        except ValueError as e:
            assert "schema" in str(e), str(e)
        # path-form stage spec (the inline doctrine made the PATH FORM
        # itself the refusal — a manifest of paths can drift from what it
        # names — so this fires before any file check)
        p = tmp_doc(lambda d: d["stages"][0].update(spec="nope/x.json"))
        try:
            load_assembly(str(p))
            raise AssertionError("path-form spec not refused")
        except TypeError as e:
            assert "INLINE" in str(e), str(e)
        # malformed exit (no value_mm)
        p = tmp_doc(lambda d: d["stages"][0].update(exit={"axis": "x"}))
        try:
            load_assembly(str(p))
            raise AssertionError("bad exit not refused")
        except ValueError as e:
            assert "exit plane" in str(e), str(e)
    check("A3 schema / path-form-spec / bad-exit each refused by name", a3)

    def a4():
        p = tmp_doc(lambda d: d["stages"][0].update(gas="argonish"))
        try:
            load_assembly(str(p))
            raise AssertionError("bad gas not refused")
        except ValueError as e:
            assert "gas" in str(e), str(e)
    check("A4 unknown gas mode refused", a4)

    def a5():
        # the spec loader must RECOGNISE the staged-assembly schema and
        # refuse it with a USEFUL diagnostic (points to load_assembly),
        # not the generic "unrecognised JSON" (this was hit in the app).
        from ion_gym.io.spec_io import load_any_spec, sniff
        txt = path.read_text(encoding="utf-8")
        assert sniff(txt) == "staged_assembly", sniff(txt)
        try:
            load_any_spec(txt)
            raise AssertionError("staged assembly not refused by spec loader")
        except ValueError as e:
            m = str(e)
            assert "STAGED ASSEMBLY" in m and "load_assembly" in m, m
    check("A5 spec loader routes staged assembly to a useful diagnostic",
          a5)

    print("=" * 60)
    print(f"PASSED {5 - len(FAILED)}   FAILED {len(FAILED)}")
    print("=" * 60)
    return 1 if FAILED else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="assembly_json_gate_") as d:
        code = main(d)
    sys.exit(code)
