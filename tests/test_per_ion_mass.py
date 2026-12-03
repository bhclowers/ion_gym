"""
test_per_ion_mass.py — one run may mix ion masses.

generate_births already assigns each ion a mass from mz_list[i % len] and
sets its birth velocity from that mass (heavier ion, same KE -> slower).
This test confirms every tracer (planar, r-z, funnel) then FLIES each ion
with its own mass and acceleration, so a single ensemble can hold several
species — the basis for the quad stable/unstable demo and for isobaric /
multi-species studies.

Gates:
  P-1 BIRTH: two masses get birth speeds in the sqrt(m2/m1) ratio.
  P-2 PLANAR: the planar tracer flies the two masses distinctly.
  P-3 RZ: the r-z tracer flies the two masses distinctly (TOF differs).
  P-4 FUNNEL: the native funnel example (generic r-z route, relocated
      tracer) flies the two masses distinctly.
  P-5 RETIRED with its subject (a device-named make_fly_fn,
      deleted with the retired build half).
  P-6 FLOWN q/m: on every route (planar, r-z, 3-D native, 3-D STL, and a
      staged assembly whose beam is born from its stage), each ion FLIES
      at its own mass, independent of births. Every ion is born at rest at
      one off-axis point at t = 0 in vacuum, so its first step is (q/m)
      times the same field integral: v(record 1) x m (a staged trace
      records positions, so there the displacement x m) is the same vector
      for every ion, and each ion's recorded mass is its species, by the
      contiguous-block rule (ion i -> mz_list[i // n_ions]). P-2 to P-4
      compare ions whose births already differ by mass, so a flight at the
      wrong mass, or masses dealt out in the wrong order, passed them.
"""
import _bootstrap  # noqa: F401  -- repo root on sys.path

from ion_gym.io.sim_spec import SimSpec
import sys
import math
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from ion_gym.physics.sim_build import generate_births, build_run
from ion_gym.physics.ensemble_driver import run
from tests.support import toy_decks


def _einzel_spec(lens_v=-100.0, mm_per_gu=0.2, n_ions=15):
    """Planar-einzel test spec, inlined on retirement of einzel_planar_fixture.
    Duplicated per-gate on purpose: K9 forbids a test importing a fixture from
    another test, so each consumer carries its own copy."""
    from ion_gym.io.sim_spec import (SimSpec, GeometrySpec, ElectrodeSpec,
        ShapeSpec, SourceSpec, CollisionSpec, IntegrationSpec, ViewSpec)
    from ion_gym.io.sim_spec import SymmetrySpec
    W, H = 40.0, 20.0
    BORE, THICK, GAP = 3.0, 1.5, 8.0
    CX, CY = W / 2, H / 2
    MARGIN = 1.0
    PLATE_H = H - 2 * MARGIN
    def _plate(name, xc, dc):
        return ElectrodeSpec(name=name, dc=dc, shapes=[
            ShapeSpec("rect", {"x_mm": xc - THICK / 2, "y_mm": MARGIN,
                               "width_mm": THICK, "height_mm": PLATE_H}),
            ShapeSpec("cutout", {}, children=[
                ShapeSpec("ellipse", {"cx_mm": xc, "cy_mm": CY,
                                      "rx_mm": BORE, "ry_mm": BORE})])])
    return SimSpec(
        geometry=GeometrySpec(width_mm=W, height_mm=H, mm_per_gu=mm_per_gu,
            symmetry=SymmetrySpec(coords="xyz", planes={"y": "mirror"}),
            electrodes=[_plate("entrance", CX - GAP, 0.0),
                        _plate("lens", CX, lens_v),
                        _plate("exit", CX + GAP, 0.0)]),
        source=SourceSpec(seed=0, distribution="line", n_ions=n_ions, x0_mm=1.5,
            y0_mm=CY - 1.5, len_mm=3.0, axis="y", direction=[1.0, 0.0, 0.0],
            ke_lo=50.0, ke_hi=50.0, mz_list=[100.0], tob_span_us=0.0),
        collisions=CollisionSpec(enabled=False),
        integration=IntegrationSpec(dt_ns=0.5, t_max_us=15.0, rec_every=8,
            record_channels=["speed", "ke_ev", "e_field"]),
        view=ViewSpec(mode="2d", planes=["xy"]),
        name="einzel lens (native)")



def _mean_tof(results, idxs):
    return float(np.mean([results[i].summary["tof"] for i in idxs]))


# ---- P-6 flown q/m ---------------------------------------------------------
# Two species three times apart in mass, two ions each, so the block rule
# (ion i -> species i // n_ions) and an interleave (i % n_mz) disagree.
P6_MASSES = [100.0, 300.0]
P6_N_IONS = 2
# records kept past the birth row (rec_every 1); only record 1 is read
P6_STEPS = 4
# From rest the first step is (q/m) x the field integral over the step,
# evaluated where the ion sits; the ions part by about a x dt^2 / 2, so the
# field each samples differs by that much times its gradient, about 1e-6
# of itself on these toys. 1e-3 is far above that and far below the factor
# 3 a wrong mass gives.
P6_RTOL = 1e-3
# one off-axis birth point per toy (mm), in the field and clear of metal:
# beside the quadrupoles' axis, and on the r-z lens's gap between its
# entrance and centre tubes, 1 mm off the axis
P6_BIRTH_MM = {"planar_rf": (5.6, 5.3, 1.0), "rz": (8.0, 1.0, 0.0),
               "xyz_rf": (5.6, 5.3, 3.0), "xyz_stl_rf": (5.6, 5.3, 3.0)}


def _p6_at_rest(spec, birth):
    """The toy spec set up for P-6: vacuum, P6_N_IONS ions of each of
    P6_MASSES born at rest at one point at t = 0, every step recorded,
    P6_STEPS steps long."""
    s = spec.source
    s.distribution = "point"
    s.x0_mm, s.y0_mm, s.z0_mm = birth
    s.ke_lo = s.ke_hi = 0.0
    s.temperature_k = 0.0
    s.tob_span_us = 0.0
    s.mz_list = list(P6_MASSES)
    s.n_ions = P6_N_IONS
    s.seed = 0
    spec.collisions.enabled = False
    spec.integration.rec_every = 1
    spec.integration.t_max_us = P6_STEPS * spec.integration.dt_ns * 1e-3
    return spec


def _p6_same_vector(label, per_mass):
    """per_mass: one vector per ion (a first-step change times the ion's
    species mass). They must agree within P6_RTOL of their size, which
    must not be zero (a fieldless birth point would pass any mass)."""
    ref = per_mass[0]
    size = float(np.linalg.norm(ref))
    worst = max(float(np.linalg.norm(p - ref)) for p in per_mass)
    ok = size > 0.0 and worst <= P6_RTOL * size
    print(f"    {label}: |change x m| = {size:.4g}, worst spread "
          f"{worst / size if size else float('inf'):.2e} (tol {P6_RTOL:g})"
          f"  ->  {'PASS' if ok else 'FAIL'}")
    return ok


def _p6_route(name, spec):
    """Fly the P-6 spec on its route; True when every ion flew at its own
    species' mass and recorded it."""
    from ion_gym.physics.sim_build import build_route
    route = build_route(spec).builder
    _m, fly, cols, births = build_run(spec)
    n = P6_N_IONS * len(P6_MASSES)
    if len(births) != n or np.any(np.asarray(births)[:, 3:6] != 0.0):
        print(f"  P-6 {name} ({route}): births are not {n} ions at rest")
        return False
    res = run(n, fly, check_every=5, decimate=1)
    iv = [cols.index(c) for c in ("vx", "vy", "vz")]
    ok, per_mass = True, []
    for i, r in enumerate(res.results):
        species = P6_MASSES[i // P6_N_IONS]
        if r.traj.shape[0] < 2 or np.any(r.traj[0, iv] != 0.0):
            print(f"  P-6 {name} ({route}): ion {i} has no first step from "
                  f"rest ({r.traj.shape[0]} records)")
            return False
        per_mass.append(r.traj[1, iv] * species)
        if float(r.summary["mz"]) != species:
            print(f"  P-6 {name} ({route}): ion {i} recorded m/z "
                  f"{r.summary['mz']}, its species is {species}")
            ok = False
    print(f"  P-6 {name} ({route}):")
    return _p6_same_vector("v(record 1) x m", per_mass) and ok


def _p6_assembly(folder):
    """The toy staged assembly in vacuum, its beam born from its stage
    (from_stage): the per-ion masses come from the stage's source, and
    each ion's first recorded displacement times its mass is one vector."""
    import json
    from ion_gym.physics.staged_flight import fly_packet, load_assembly
    asm = toy_decks.gas_assembly()
    stage = SimSpec.from_dict(asm["stages"][0]["spec"])
    asm["stages"][0]["spec"] = _p6_at_rest(stage, P6_BIRTH_MM["rz"]).to_dict()
    path = Path(folder) / "assembly.json"
    path.write_text(json.dumps(asm, indent=1), encoding="utf-8")
    regions, beam = load_assembly(str(path))
    n = P6_N_IONS * len(P6_MASSES)
    species = [P6_MASSES[i // P6_N_IONS] for i in range(n)]
    ok = [float(m) for m in beam["mz_per_ion"]] == species
    if not ok:
        print(f"  P-6 assembly: beam masses {beam['mz_per_ion']}, the "
              f"stage's species by block are {species}")
    out = fly_packet(regions, beam, check_seams=False, keep_traces=n)
    flown = [float(p["mz"]) for p in sorted(out["per_ion"],
                                            key=lambda p: p["i"])]
    if flown != species:
        print(f"  P-6 assembly: ions flew at {flown}, their species are "
              f"{species}")
        ok = False
    per_mass = []
    for tr in sorted(out["traces"], key=lambda t: t["i"]):
        rg = tr["regions"][0]
        pos = np.column_stack([rg["x"], rg["y"], rg["z"]])
        if len(pos) < 2 or float(rg["t_us"][0]) != 0.0:
            print(f"  P-6 assembly: ion {tr['i']} has no first step from "
                  f"its birth ({len(pos)} records)")
            return False
        per_mass.append((pos[1] - pos[0]) * species[tr["i"]])
    if len(per_mass) != n:
        print(f"  P-6 assembly: {len(per_mass)} traces kept of {n} ions")
        return False
    print("  P-6 assembly (from_stage):")
    return _p6_same_vector("displacement(record 1) x m", per_mass) and ok


def p6_flown_qm():
    """Gate P-6 on every route; True when all pass."""
    import tempfile
    ok = True
    for name in ("planar_rf", "rz", "xyz_rf"):
        spec = SimSpec.from_dict(toy_decks.deck(name))
        ok &= _p6_route(name, _p6_at_rest(spec, P6_BIRTH_MM[name]))
    with tempfile.TemporaryDirectory() as td:
        spec = SimSpec.from_json(str(toy_decks.write("xyz_stl_rf", td)))
        ok &= _p6_route("xyz_stl_rf",
                        _p6_at_rest(spec, P6_BIRTH_MM["xyz_stl_rf"]))
        ok &= _p6_assembly(td)
    print(f"P-6 flown q/m: every route  ->  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ok = True

    # P-1 birth speeds scale as sqrt(m)
    # The toy r-z lens (tests/support/toy_decks.py); P-1 tests birth-speed
    # scaling, which is geometry-independent, and P-3 flies the same deck.
    spec = SimSpec.from_dict(toy_decks.deck("rz"))
    spec.source.mz_list = [100.0, 200.0]
    spec.source.n_ions = 8
    b = generate_births(spec)
    sp = np.hypot(b[:, 3], np.hypot(b[:, 4], b[:, 5]))
    # SAMPLING: the builder assigns
    # m/z in CONTIGUOUS BLOCKS (i // n_ions); sp[0]/sp[1] compared two
    # m100 ions and read exactly 1.000 forever.
    ratio = sp[0] / sp[8]
    g1 = abs(ratio - math.sqrt(2.0)) < 0.02
    ok &= g1
    print(f"P-1 birth: v(m100)/v(m200) = {ratio:.3f} (sqrt2=1.414)  ->  "
          f"{'PASS' if g1 else 'FAIL'}")

    # P-2 planar tracer distinct masses
    psp = _einzel_spec(-100.0)
    psp.source.mz_list = [100.0, 250.0]
    psp.source.n_ions = 8
    pm, pf, pc, pb = build_run(psp)
    pres = run(len(pb), pf, check_every=5, decimate=1)
    # compare mean speed of first recorded step (birth) via trajectories
    # blocks: 0..7 = m100, 8..15 = m250
    v100 = np.mean([np.hypot(pres.results[i].traj[0, 4],
                             pres.results[i].traj[0, 5])
                    for i in range(0, 8)])
    v250 = np.mean([np.hypot(pres.results[i].traj[0, 4],
                             pres.results[i].traj[0, 5])
                    for i in range(8, 16)])
    g2 = abs(v100 / v250 - math.sqrt(2.5)) < 0.05
    ok &= g2
    print(f"P-2 planar: v(m100)/v(m250) = {v100 / v250:.3f} "
          f"(sqrt2.5=1.581)  ->  {'PASS' if g2 else 'FAIL'}")

    # P-3 r-z tracer distinct TOF
    spec.integration.t_max_us = 200.0
    rm, rf, rc, rb = build_run(spec)
    rres = run(len(rb), rf, check_every=5, decimate=1)
    # blocks: 0..7 = m100, 8..15 = m200
    t100 = _mean_tof(rres.results, range(0, 8))
    t200 = _mean_tof(rres.results, range(8, 16))
    g3 = t200 > t100 + 1.0     # heavier is slower through the same optics
    ok &= g3
    print(f"P-3 rz: TOF m100 {t100:.1f}us < m200 {t200:.1f}us  ->  "
          f"{'PASS' if g3 else 'FAIL'}")

    # P-4 funnel_sim tracer distinct masses
    # Examples are JSON-only; the STL
    # funnel example was removed then. The native funnel (F-1 referenced)
    # drives the same tracer and serves P-4's distinct-mass purpose.
    # KEY REPAIRED: the menu keys by filename slug now; the
    # old display-name key was a pre-existing red found (and owned)
    # by the build-half retirement, whose verification this gate is.
    # KEY -> PATH: the menu is keyed by DISPLAY NAME (a deck
    # can also be _ui_hidden and absent from the menu entirely), so a gate
    # that indexes the menu by filename slug breaks whenever the gallery is
    # curated. Load the deck the gate actually means, by its repo-relative
    # path -- stable under any menu presentation.
    # The toy r-z RF ring stack in N2 (tests/support/toy_decks.py) drives
    # the same gas r-z tracer as the shipped funnel it replaces. As built,
    # its 1 eV ions start in front of ring 1 (10 V) and its 3 us flight
    # ends every ion at the time limit, which would give both masses the
    # same TOF. So the ions start past ring 1 (x = 4.75 mm, between rings
    # 1 and 2), in N2 at 0.05 Torr, and fly until they leave the stack
    # down its DC ladder. DECLARED seed: unseeded, a light ion held by the
    # rings' RF can stay to the time limit and pull its block's mean TOF
    # anywhere; at seed 1 (measured) m100 ions leave in 15 to 20 us (one
    # strikes a ring at 10 us) and m2000 ions in 33 to 42 us, all through
    # x = 20 mm, so every ion has ended inside the 50 us limit.
    fsp = SimSpec.from_dict(toy_decks.deck("rz_rf"))
    fsp.source.x0_mm = 4.75
    fsp.source.seed = 1
    fsp.collisions.P_torr = 0.05
    fsp.integration.t_max_us = 50.0
    # MASS PAIR WIDENED: with the desync
    # fixed, [300,600] separates by only ~0.5 us here — HS mobility at
    # fixed sigma goes as 1/sqrt(reduced mass), nearly saturated against
    # N2 at these masses; the old 2.6 us "separation" was partly the
    # desync artifact. [100,2000] gives a real ~10% reduced-mass lever.
    fsp.source.mz_list = [100.0, 2000.0]
    fsp.source.n_ions = 6
    fm, ff, fc, fb = build_run(fsp)
    fres = run(len(fb), ff, check_every=10, decimate=1)
    # SAMPLING REPAIRED: ions are assigned per-m/z
    # in CONTIGUOUS BLOCKS (ion i -> mz_list[i // n_ions]); the old
    # even/odd interleave compared m300 against ITSELF and passed on
    # Monte-Carlo noise (a false pass — the stale-ALL-PASS class).
    ta = _mean_tof(fres.results, range(0, 6))      # m100 block
    tb = _mean_tof(fres.results, range(6, 12))     # m2000 block
    g4 = abs(ta - tb) > 1.0
    ok &= g4
    print(f"P-4 funnel: TOF m100 {ta:.1f}us vs m2000 {tb:.1f}us "
          f"(distinct)  ->  {'PASS' if g4 else 'FAIL'}")

    # P-5 RETIRED with its subject: it tested a device-named
    # make_fly_fn's scalar-m_ion back-compat, and that API was deleted in
    # the retired build half. The
    # scalar/mz_list contract on the LIVE route is exercised by P-3/P-4
    # (build_rz's fly chooses per-ion mass the same way).

    # P-6 flown q/m, independent of births
    ok &= p6_flown_qm()

    print("\nPER-ION MASS GATES:", "ALL PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
