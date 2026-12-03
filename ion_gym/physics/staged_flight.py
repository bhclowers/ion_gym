"""Staged multi-region flight — fly an ion through SEPARATE field regions,
handing its state across the boundary between them (assemblies are
NOT all coaxial: an oa-TOF pushes ions 90 deg to the beam,
so the honest model is staged field regions with an ion handoff, not one
rotated grid).

WHY THIS AND NOT A COAXIAL FLATTEN
    io/assembly.py folds a COAXIAL stack into one grid and solves once —
    correct and efficient WHEN the units share an axis. It cannot express
    (nor should it fake) a region the beam enters at an angle: the oa
    pusher extracts orthogonally, the reflectron sits at the drift angle.
    Those are DISTINCT field regions the ion crosses between. This module
    flies that: region 1 to its exit plane, transform the ion's state into
    region 2's frame, continue — each region solved in its OWN grid at its
    OWN resolution, no giant rotated domain.

THE HANDOFF, AND THE DOCTRINE IT INHERITS
    A Region owns: a solved `fields` pack (tracer3d.fly3d input), a `pose`
    (translation + rotation of the region's local frame in the world/lab
    frame), and an `exit` surface (a plane in local coords) where the ion
    leaves for the next region. Flight in a region runs in LOCAL coords
    (the fields are local); the ion's exit state is mapped local->world by
    the pose, then world->local of the next region.

    SEAM DOCTRINE (inherited from the oaTOF bench seam work, gate M-2):
    a handoff belongs where the field is DEAD. The ion must cross the seam
    field-free, or the two regions' fields would both act at the boundary
    and double-count. We do NOT mesh/blend/resample fields between regions
    (seam doctrine: fields are never blended between field-array instances). Instead
    each region declares its field_extent; outside it the ion is field-free
    drift, and the seam must lie in that dead zone. check_seam() MEASURES
    |E| at the handoff from the actual solves and refuses a live seam
    rather than silently double-counting — the same refuse-with-diagnostic
    the bench uses.

NON-GOALS
    No field blending. No auto-solving (regions arrive solved). No implicit
    coaxial assumption — a region at any pose is expressible. Collisions
    within a region use that region's gas; the drift between regions is
    vacuum unless a region owns it.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ion_gym.physics.tracer3d import fly3d
from ion_gym.physics.collision3d import (E_CHG, KG_AMU,
                                        gas_kernel_scalars,
                                        resolve_collisions)
from ion_gym.physics.ccs import ion_sigma_m2   # per-ion HS cross section
# Imported, not redefined. Three definitions of this constant already
# exist in the tree (stats, sim_build, and the oa_mrt study); a fourth
# would be a fourth place for it to drift, and a resolution computed with
# a stale conversion is wrong in a way no test would name.
from ion_gym.physics.stats import FWHM_PER_SIGMA, ONE_INSTANT
# An ion born inside metal SPLATS AT BIRTH, with a warning, and the rest
# of the packet flies on; every other refusal aborts the
# packet. Worded like a region's metal impact ("hit metal (kind 0)").
from ion_gym.physics.raster2d import BirthInMetal
from ion_gym.physics.stations import PLATE_FATES
from ion_gym.physics.numba_rng import call_rng_preserved
_BORN_IN_METAL = "splat at birth: born inside metal (kind 0)"
# a BirthInMetal subclass (physics.birth_domain): reported apart
_BORN_OUTSIDE = "left at birth: born outside the solved domain (kind 1)"


def packet_ion_seed(base, i):
    """The kernel seed of packet ion i under base seed `base`. Base 0 is
    i + 1, the seeds every packet flew with before packets took a seed,
    so an unseeded packet is bit-identical to before. Any other base
    derives each ion's seed from (base, i) with numpy's SeedSequence, so
    different bases give independent streams (base + i would make base 1
    replay base 0 shifted by one ion)."""
    if int(base) == 0:
        return int(i) + 1
    import numpy as _np
    return int(_np.random.SeedSequence([int(base), int(i)])
               .generate_state(1)[0] & 0x7FFFFFFF) or 1


def _region_station_planes(reg, off):
    """A region's stations as kernel planes (5-tuples), through the ONE
    shared builder every single-stage route uses (stations.station_planes),
    so the staged route cannot drift from the ruled station contract.

    FRAME: a stage's stations are authored
    in the STAGE's own frame -- the frame the stage deck flies in alone --
    not the assembly world frame (exits are the world-frame objects).
    `off` is that frame minus the kernel's: the pack's mirror offset, plus
    the planar anchor on a planar region."""
    from ion_gym.physics.stations import station_planes
    return station_planes(reg, tuple(float(v) for v in off))


def _rot_matrix(rot_deg):
    """rot_deg = [rx, ry, rz] (deg) -> 3x3, R = Rz @ Ry @ Rx: rotate about
    the FIXED world x, then world y, then world z (extrinsic X-Y-Z, the
    same as intrinsic Z-Y'-X''). Identity for None/zeros. The convention
    matters only when two or more angles are nonzero; the assembly view
    (viz_core) builds the same matrix, and tests/test_pose_convention.py
    pins both. Small, explicit; no scipy dependency."""
    if rot_deg is None:
        return np.eye(3)
    rx, ry, rz = (np.radians(a) for a in rot_deg)
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


@dataclass
class Pose:
    """Rigid placement of a region's LOCAL frame in the world frame:
    world = R @ local + t. offset_mm is t; rot_deg is the EXTRINSIC
    X-Y-Z rotation (about world x, then y, then z: R = Rz Ry Rx; see
    _rot_matrix). A coaxial unit has rot_deg=None (identity) —
    so this generalizes the old (axial, radial) offset without breaking
    it: a pure translation is just Pose(offset_mm=[dx,dy,dz])."""
    offset_mm: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    rot_deg: Optional[List[float]] = None

    def R(self):
        return _rot_matrix(self.rot_deg)

    def local_to_world(self, p_local, v_local):
        R = self.R()
        t = np.asarray(self.offset_mm, float)
        return R @ np.asarray(p_local, float) + t, R @ np.asarray(v_local,
                                                                  float)

    def world_to_local(self, p_world, v_world):
        R = self.R()
        t = np.asarray(self.offset_mm, float)
        return R.T @ (np.asarray(p_world, float) - t), R.T @ np.asarray(
            v_world, float)


@dataclass
class ExitPlane:
    """The surface where the ion leaves a region for the next, in the
    region's LOCAL coords. axis in {'x','y','z'}, at `value` mm; `sign`
    is the crossing direction (+1: exit when coord exceeds value). The
    region's own impact planes still terminate the ion on metal/aperture;
    this is the HANDOFF surface (seam), which must sit in the field-dead
    zone (checked)."""
    axis: str = "x"
    value_mm: float = 0.0
    sign: int = +1


@dataclass
class Region:
    """One solved field region in a staged instrument.

    name      : label (prefixes stats, like the coaxial flatten does).
    fields    : a solved tracer3d.fly3d fields pack (EAx.. + channels/ele).
    pose      : placement of this region's local frame in the world frame.
    exit      : the handoff surface (local coords) to the NEXT region;
                None for the final region (ion terminates on its own
                impact/timeout).
    gas       : collision spec for flight INSIDE this region (None=vacuum).
    field_extent_mm : optional [x0,x1,y0,y1,z0,z1] local crop; outside it
                the region's field is not applied (the seam must lie here).
    dt_ns, t_max_us : per-region integration controls.
    """
    name: str
    fields: dict
    pose: Pose = field(default_factory=Pose)
    exit: Optional[ExitPlane] = None
    gas: Optional[object] = None
    field_extent_mm: Optional[List[float]] = None
    dt_ns: float = 1.0
    t_max_us: float = 50.0
    stations: Optional[List[object]] = None   # the stage's own detect/
    #   monitor planes. Detection belongs to the DECK, not to analysis
    #   kwargs: a region that does not declare a detector does not have
    #   one, and staged flight must not invent it.
    rec_every: int = 1
    max_records: int = 100000
    charge: Optional[int] = None   # the ION's signed charge state, from
    #   the stage spec (load_assembly; every stage must agree -- one ion
    #   crosses them all). Every region flyer reads it (staged planar and
    #   3-D once flew z = +1, staged r-z defaulted a missing pack value to
    #   1); None REFUSES at flight rather than assuming +1.
    metal_z_half_mm: Optional[float] = None   # half of the
    #   stage's DECLARED metal depth. Where declared, metal is finite in
    #   z, so an ion beyond it has LEFT THE HARDWARE and must terminate
    #   rather than fly on through plates that do not exist there. None /
    #   0 = undeclared, and then nothing is imposed: the planar model's
    #   z-invariance is the honest default when no claim was made.
    deck_shift_mm: tuple = (0.0, 0.0, 0.0)   # the stage's DECK frame
    #   minus this region's local frame (stage_frame_shift_mm): a 3-D
    #   stage's declared origin (x, y, 0), zero on r-z and planar. The
    #   stage's stations, declared bounds and births are authored in the
    #   deck frame, so they convert by the mirror offset PLUS this; they
    #   were converted by the mirror offset alone, which put them
    #   origin_mm off on a signed-origin 3-D stage.
    bounds: Optional[object] = None   # the stage's OWN declared
    #   BoundsSpec. The single-stage path has always honoured these
    #   (`make_planar_fly_fn` feeds `spec.bounds.as_tuple()` straight to
    #   the kernel); staged flight ignored them and built bounds from the
    #   exit plane alone. That parity gap is why an ion drifted to
    #   z = 324 mm through an analyzer whose deck DECLARES
    #   z_max = 226.85: the terminating bound existed, was written down,
    #   and was never read.


def _local_h(fields):
    return float(fields["h_mm"] if isinstance(fields, dict)
                 else fields.h_mm)


def _mirror_off(fields):
    """Canonical-frame offset carried by a solved fields pack (see
    build_stl3d: field mm + offset = canonical mm, mirror plane at 0 on
    mirrored axes). Zero vector when absent (non-mirrored packs and any
    pack built before the convention) — behaviour unchanged for those."""
    mo = fields.get("mirror_off_mm")
    return (np.zeros(3) if mo is None else np.asarray(mo, float))


def _seam_index(region, axis, offset_mm, h, n):
    """Grid index of the region's declared exit plane on `axis`, REFUSED
    when the plane lies outside the field grid. The seam gate used
    to clamp the index to the grid edge, so its verdict could be about a
    plane nobody declared (a 370 mm typo for 37 mm was judged at the
    edge). offset_mm maps the stored grid to the declared frame."""
    v = float(region.exit.value_mm)
    k = int(round((v - float(offset_mm)) / h))
    if not 0 <= k <= n - 1:
        lo = float(offset_mm)
        hi = lo + (n - 1) * h
        raise ValueError(
            f"region {region.name!r}: exit plane {axis} = {v:g} mm is outside "
            f"its field grid ({axis} spans {lo:g} .. {hi:g} mm). The seam "
            f"check would judge a plane that was not declared; move the "
            f"exit inside the stage or extend the stage's solve domain.")
    return k


# The worst-case |E| (V/mm) above which a seam is LIVE: stated loudly,
# never refused (fly_staged's advisory). One value for the flight's
# preflight and every front end's seam table.
SEAM_TOL_V_PER_MM = 1.0


def check_seam(region_a: Region, region_b: Region, mz_Da,
               samples=64, tol_v_per_mm=SEAM_TOL_V_PER_MM):
    """(ok, |E|worst_max, report) of measure_seam: the flight's preflight
    form of the one seam measurement."""
    m = measure_seam(region_a, region_b, mz_Da, samples=samples,
                     tol_v_per_mm=tol_v_per_mm)
    return m["ok"], m["e_max_v_per_mm"], m["report"]


def measure_seam(region_a: Region, region_b: Region, mz_Da,
                 samples=64, tol_v_per_mm=SEAM_TOL_V_PER_MM):
    """Measure the WORST-CASE |E| at region_a.exit from a's ACTUAL solved
    field — DC plus EVERY drive channel at its amplitude bound, worst
    phase — and report a live seam as a QUANTIFIED DEFECT. Returns
    {ok, e_max_v_per_mm, e_dc_v_per_mm, tol_v_per_mm, report}; the report
    states DC and worst-case separately. Does NOT blend anything — it only
    measures.

    This measurement supersedes two prior defects in one move: the
    r-z branch refused ANY RF-on region categorically (over-conservative
    — RF decays spatially, and the funnel terminator ring measurably
    kills it in the bore), while the planar and 3-D branches sampled DC
    ONLY (under-conservative — a seam with 11.5 V/mm of RF amplitude
    and 0.5 of DC read as dead). Both are wrong in the same way: neither
    measured the quantity the seam doctrine cares about, which is the
    field an ion can actually see crossing the plane.

    THE BOUND: |E(t)| = |A + sum_k w_k(t) B_k| <= sqrt(sum_c (|A_c| +
    sum_k W_k |B_k,c|)^2) pointwise, with W_k the channel's amplitude
    bound (|amp|+|off| for sin/cos/square at |base|<=1; |amp|*max|tab|
    + |off| for tables; unit-peak drive channels for r-z; gate channels at
    full). Rigorous for every phase, waveform and duty — an ion can
    never see more. A pass is therefore a real pass; a fail states the
    ceiling.
    """
    if region_a.exit is None:
        raise ValueError(f"region {region_a.name!r} has no exit plane to "
                         f"check a seam at")
    f = region_a.fields
    route = f.get("route")
    h = _local_h(f)
    if route == "planar":
        if region_a.exit.axis == "z":
            raise ValueError(
                f"seam for planar region {region_a.name!r} is on z, which "
                f"a planar solve does not model as a field axis. A seam "
                f"there is trivially 'dead' and the check would be "
                f"meaningless rather than reassuring.")
        ExA, EyA = np.asarray(f["ExA"]), np.asarray(f["EyA"])
        ax = {"x": 0, "y": 1}[region_a.exit.axis]
        anchor = f.get("anchor_mm", (0.0, 0.0))
        k_plane = _seam_index(region_a, region_a.exit.axis, anchor[ax], h,
                              ExA.shape[ax])
        sl = [slice(None)] * 2
        sl[ax] = k_plane
        sl = tuple(sl)
        # UNITS: planar pack stores V/m (see the field cache manifest);
        # tol is V/mm. Scale once at the end.
        bx, by = np.abs(ExA[sl]), np.abs(EyA[sl])
        dc_mag = np.sqrt(ExA[sl] ** 2 + EyA[sl] ** 2) * 1e-3
        # planar channels: UNIT waveforms (physics.waveform.wave_unit:
        # |base| <= 1 for sin/cos/square; a table up to its max |value|)
        # over amplitude-baked ExK/EyK bases.
        ExK = np.asarray(f.get("ExK", np.zeros((0,) + ExA.shape)))
        EyK = np.asarray(f.get("EyK", np.zeros((0,) + EyA.shape)))
        kinds = np.asarray(f.get("ch_kind", np.zeros(0, np.int64)))
        tab_v = np.asarray(f.get("tab_v", np.zeros(0)))
        tab_off = np.asarray(f.get("tab_off", np.zeros(1, np.int64)))
        for k in range(ExK.shape[0]):
            if int(kinds[k]) in (3, 4):
                o0, o1 = int(tab_off[k]), int(tab_off[k + 1])
                W = float(np.max(np.abs(tab_v[o0:o1]))) if o1 > o0 else 0.0
            else:
                W = 1.0
            bx = bx + W * np.abs(ExK[k][sl])
            by = by + W * np.abs(EyK[k][sl])
        mag = np.sqrt(bx ** 2 + by ** 2) * 1e-3
    elif route == "rz":
        # An exit on the axial coordinate indexes axis 0; a transverse
        # exit is a RADIUS, not a signed y, so it is refused rather than
        # silently indexed as one.
        if region_a.exit.axis != "x":
            raise ValueError(
                f"seam for r-z region {region_a.name!r} is on "
                f"{region_a.exit.axis!r}, but an r-z field is solved on "
                f"(axial, radial): the transverse coordinate is a radius, "
                f"not a signed axis. Put the handoff on the axial "
                f"coordinate (x).")
        EzA, EuA = np.asarray(f["EzA"]), np.asarray(f["EuA"])
        k_plane = _seam_index(region_a, "x", 0.0, h, EzA.shape[0])
        dc_mag = np.sqrt(EzA[k_plane] ** 2 + EuA[k_plane] ** 2) * 1e-3
        # drive channels: E = EA + sum_k w_k(t) E_k (the amplitude is
        # baked into each channel basis, tracer_rz) with |w_k| <= 1 for
        # sin/square and max|table| for a table channel, as the planar
        # branch above
        bz = np.abs(EzA[k_plane])
        bu = np.abs(EuA[k_plane])
        kinds = np.asarray(f["ch_kind"])
        tab_v = np.asarray(f["tab_v"])
        tab_off = np.asarray(f["tab_off"])
        for _k in range(np.asarray(f["EzK"]).shape[0]):
            if int(kinds[_k]) in (3, 4):
                o0, o1 = int(tab_off[_k]), int(tab_off[_k + 1])
                W = float(np.max(np.abs(tab_v[o0:o1]))) if o1 > o0 else 0.0
            else:
                W = 1.0
            bz = bz + W * np.abs(f["EzK"][_k][k_plane])
            bu = bu + W * np.abs(f["EuK"][_k][k_plane])
        mag = np.sqrt(bz ** 2 + bu ** 2) * 1e-3
    elif route == "3d":
        # UNITS: the 3-D pack stores V/mm natively (tracer3d.fly_one) —
        # no scaling, and adding one to "match" the others would
        # understate every 3-D seam by 1000x.
        EAx, EAy, EAz = (np.asarray(f[k]) for k in ("EAx", "EAy", "EAz"))
        ax = {"x": 0, "y": 1, "z": 2}[region_a.exit.axis]
        _off = _mirror_off(f)[ax]
        k_plane = _seam_index(region_a, region_a.exit.axis, _off, h,
                              EAx.shape[ax])
        sl = [slice(None)] * 3
        sl[ax] = k_plane
        sl = tuple(sl)
        dc_mag = np.sqrt(EAx[sl] ** 2 + EAy[sl] ** 2 + EAz[sl] ** 2)
        bx, by, bz = np.abs(EAx[sl]), np.abs(EAy[sl]), np.abs(EAz[sl])
        # drive channels via the SAME normalization the tracer uses
        # (legacy single-sin packs expand to one channel): w(t) =
        # amp*base(t) + off, |base| <= 1 except tables (volts).
        from ion_gym.physics.tracer3d import _resolve_channels
        ch = _resolve_channels(f)
        ExK = np.asarray(ch.get("ExK", np.zeros((0,) + EAx.shape)))
        if ExK.shape[0]:
            EyK = np.asarray(ch["EyK"])
            EzK = np.asarray(ch["EzK"])
            kinds = np.asarray(ch["ch_kind"])
            amp = np.asarray(ch.get("ch_amp", np.ones(ExK.shape[0])))
            off = np.asarray(ch.get("ch_off", np.zeros(ExK.shape[0])))
            tab_v = np.asarray(ch.get("tab_v", np.zeros(0)))
            tab_off = np.asarray(ch.get("tab_off", np.zeros(1, np.int64)))
            for k in range(ExK.shape[0]):
                if int(kinds[k]) in (3, 4):
                    o0, o1 = int(tab_off[k]), int(tab_off[k + 1])
                    base = (float(np.max(np.abs(tab_v[o0:o1])))
                            if o1 > o0 else 0.0)
                else:
                    base = 1.0
                W = abs(float(amp[k])) * base + abs(float(off[k]))
                bx = bx + W * np.abs(ExK[k][sl])
                by = by + W * np.abs(EyK[k][sl])
                bz = bz + W * np.abs(EzK[k][sl])
        mag = np.sqrt(bx ** 2 + by ** 2 + bz ** 2)
    else:
        # NO SILENT CATCH-ALL (see the untagged-pack history below the
        # route dispatch): an unknown route is refused by name.
        raise ValueError(
            f"region {region_a.name!r}: fly_fields declares route "
            f"{route!r}, which the seam gate has no field convention for. "
            f"Known: 'planar' and 'rz' (DC in V/m, transverse span "
            f"sampled) and '3d' (V/mm). A pack with no route tag is "
            f"hand-built rather than builder-produced and must declare "
            f"one. Refusing rather than guessing which channels to read.")
    emax = float(np.nanmax(mag)) if mag.size else 0.0
    dcmax = float(np.nanmax(dc_mag)) if np.size(dc_mag) else 0.0
    ok = emax <= tol_v_per_mm
    report = (f"seam {region_a.name!r}->{region_b.name!r} at "
              f"{region_a.exit.axis}={region_a.exit.value_mm:g}mm: "
              f"worst-case |E|max={emax:.3g} V/mm (DC {dcmax:.3g}) "
              f"({'DEAD, ok' if ok else f'LIVE > {tol_v_per_mm} tol'})")
    return dict(ok=ok, e_max_v_per_mm=emax, e_dc_v_per_mm=dcmax,
                tol_v_per_mm=float(tol_v_per_mm), report=report)


def _region_charge(reg):
    """The ion's charge for this region (Region.charge), refused by name
    when unset or zero -- never assumed +1."""
    q = reg.charge
    if q is None:
        raise ValueError(
            f"region {reg.name!r}: Region.charge is unset. load_assembly "
            f"sets it from the stage spec's source.charge; a hand-built "
            f"Region must state the ion's charge.")
    if int(q) == 0:
        raise ValueError(
            f"region {reg.name!r}: the stage spec declares charge 0; an "
            f"uncharged ion has no electric acceleration.")
    return int(q)


def _region_sds(reg, mz_Da, q_e):
    """(sds_on, damping, mfp, V, log_mr, stats) for one ion in one
    region, from the shared SDS door; inert placeholders when the region's
    gas is off or hard-sphere. The gas FLOW is not here: it applies to
    hard-sphere regions too, so callers read collision3d.gas_flow (this
    returned it for SDS only, and HS regions flew still gas)."""
    from ion_gym.physics import sds as _sds
    if not _sds.sds_active(reg.gas):
        return (False, 0.0, 0.0, 0.0, 0.0, np.zeros((5, 1002)))
    from ion_gym.physics.collision3d import resolve_collisions
    col = resolve_collisions(reg.gas)
    p = _sds.sds_ion_params(col, mz_Da, q_e)
    return (True, p["damping"], p["mfp_mm"], p["V_mm_us"],
            p["log_mr_ratio"], _sds.jump_statistics())


def _fly_region(reg, mz_Da, *, r0_mm, v0_mm_us, tob_us, seed, planes,
                st_off=(0.0, 0.0, 0.0)):
    """Fly one region with the kernel its solve route calls for.

    planes: the exit seam as (axis, value, sign) in the kernel frame.
    st_off: stage frame minus kernel frame (the pack's mirror offset),
    for converting the region's stations into kernel planes.

    Dispatch is on the pack's declared `route`, never on which keys are
    present. A missing key cannot distinguish "this is a different route"
    from "this solve is incomplete", and flying a region with the wrong
    kernel produces a trajectory that looks entirely plausible -- the
    failure would surface as a resolution that is merely disappointing,
    which is the hardest kind of defect to attribute.

    An unrecognised route REFUSES. There is no default kernel, because
    guessing here is exactly the mistake above.
    """
    route = reg.fields.get("route")
    if route == "3d":
        # the region's model and the ion's charge, as on the single-stage
        # 3-D route (build_stl3d dispatches the same way)
        from ion_gym.physics.sds import sds_active
        q_e = _region_charge(reg)
        # FACES: the exit seam and the stage's DECLARED bounds,
        # armed per face exactly as the planar and r-z regions arm them
        # (_merge_declared_bounds: same precedence, same dead-handoff
        # refusal), in the kernel frame (stage frame - st_off). fly3d
        # takes them as (axis, value, sign) planes and reports WHICH plane
        # ended the flight, so a seam and a bound are told apart by face
        # identity, as on the other routes.
        bnd_on, bnd_val = [False] * 6, [0.0] * 6
        src = [SRC_NONE] * 6
        seam_faces = set()
        for ax, val, sgn in (planes or []):
            k = 2 * "xyz".index(ax) + (1 if float(sgn) > 0 else 0)
            bnd_on[k], bnd_val[k], src[k] = True, float(val), SRC_SEAM
            seam_faces.add(k)
        _merge_declared_bounds(reg, bnd_on, bnd_val, src,
                               tuple(float(v) for v in st_off))
        faces = [k for k in range(6) if bnd_on[k]]
        # stations THEN faces -- the order kernel_planes gives every
        # single-stage route; the tracer tells them apart by length
        st_planes = _region_station_planes(reg, st_off)
        planes = st_planes + [("xyz"[k // 2], bnd_val[k],
                               1.0 if k % 2 else -1.0) for k in faces]
        # The REGION's recording settings, as the planar and r-z region
        # flyers pass them (this used each kernel's own default --
        # every 10 steps for fly3d, every 50 for fly3d_sds -- so the gas
        # model changed the recording density, and post-hoc station timing
        # interpolates along those records).
        if sds_active(reg.gas):
            from ion_gym.physics.tracer3d import fly3d_sds
            res = fly3d_sds(reg.fields, mz_Da, q_e, r0_mm, v0_mm_us, tob_us,
                            reg.gas, dt_ns=reg.dt_ns,
                            t_max_us=reg.t_max_us,
                            record_every=int(reg.rec_every),
                            max_records=int(reg.max_records), seed=seed,
                            planes=planes)
        else:
            res = fly3d(reg.fields, mz_Da, r0_mm=r0_mm, v0_mm_us=v0_mm_us,
                        tob_us=tob_us, dt_ns=reg.dt_ns,
                        t_max_us=reg.t_max_us,
                        record_every=int(reg.rec_every),
                        max_records=int(reg.max_records),
                        collisions=reg.gas,
                        seed=seed, planes=planes, charge=q_e)
        if res.get("truncated"):
            # the same refusal as the planar and r-z regions
            raise RuntimeError(
                f"region {reg.name!r}: the trajectory buffer filled "
                f"({int(reg.max_records)} records at "
                f"rec_every={reg.rec_every}) before the flight ended. The "
                f"trace is TRUNCATED, so any station crossing after that "
                f"point is invisible and the ion would be reported as never "
                f"detected. Raise max_records or rec_every.")
        # the plane that ended the flight -> its FACE (or -1: none, or a
        # station, whose kinds 5/6 are not 3 and need no face)
        ip = int(res.get("plane_hit", -1))
        k = faces[ip - len(st_planes)] if ip >= len(st_planes) else -1
        res["bnd_face"] = k
        res["bnd_src"] = tuple(src)
        res["seam_faces"] = frozenset(seam_faces)
        res["bnd_user_val"] = (bnd_val[k] + float(st_off[k // 2])
                               if k >= 0 else None)
        return res
    if route == "planar":
        return _fly_region_planar(reg, mz_Da, r0_mm=r0_mm,
                                  v0_mm_us=v0_mm_us, tob_us=tob_us,
                                  seed=seed, planes=planes, st_off=st_off)
    if route == "rz":
        return _fly_region_rz(reg, mz_Da, r0_mm=r0_mm,
                              v0_mm_us=v0_mm_us, tob_us=tob_us,
                              seed=seed, planes=planes, st_off=st_off)
    raise ValueError(
        f"region {reg.name!r}: fields pack declares route {route!r}. "
        f"Staged flight dispatches on this tag and knows 'planar', 'rz' "
        f"and '3d'. A pack with no route tag came from a builder that "
        f"does not yet publish one (tw2d is the known case) "
        f"-- that builder must publish a tagged pack "
        f"rather than this call guessing a kernel.")


def _fly_region_planar(reg, mz_Da, *, r0_mm, v0_mm_us, tob_us, seed, planes,
                       st_off=(0.0, 0.0, 0.0)):
    """Planar region flight, returned in the same shape fly3d emits.

    A planar solve is z-INVARIANT by construction, so the kernel carries
    z as an exact field-free drift (z = z0 + vz*t) rather than as a solved
    axis. That is not an approximation of a 3-D solve -- it is the
    closed-form statement of the same symmetry, and it is why a planar
    stage must NOT be extruded into a 3-D grid to join an assembly.

    Consequence worth stating: an exit plane on the z axis is a drift
    landmark, not a field boundary, and a planar region cannot terminate
    an ion on geometry in z because it has none.
    """
    from ion_gym.physics.build_planar import _fly_planar
    import numpy as _np

    f = reg.fields
    if planes:
        for ax, _val, _sgn in planes:
            if ax == "z":
                raise ValueError(
                    f"region {reg.name!r} is planar and its exit plane is "
                    f"on z, but a planar solve has no geometry in z -- the "
                    f"axis is a field-free drift. Put the handoff on x or "
                    f"y, or solve this stage on a route that models z.")
    anchor = f.get("anchor_mm", (0.0, 0.0))
    x0 = float(r0_mm[0]) - float(anchor[0])
    y0 = float(r0_mm[1]) - float(anchor[1])
    bnd_on, bnd_val, seam_faces = _planar_bounds(planes, anchor)
    src = [SRC_SEAM if k in seam_faces else SRC_NONE for k in range(6)]
    # The DECLARED metal envelope is a terminating aperture
    # in z, armed on every region. The seam can never own faces 4/5 on a
    # planar region (a z exit plane is refused upstream), so this arming
    # cannot collide with a seam face.
    _mz_half = getattr(reg, "metal_z_half_mm", None)
    if _mz_half and float(_mz_half) > 0:
        _h = float(_mz_half)
        for _k, _v in ((4, -_h), (5, _h)):
            if not bnd_on[_k]:
                bnd_on[_k] = True
                bnd_val[_k] = _v
                src[_k] = SRC_APERTURE
    # DECLARED TERMINATING BOUNDS, armed ON
    # EVERY REGION: the kernel reports the
    # terminating FACE, and fly_staged discriminates seam from bounds by
    # face identity, so the interim no-exit-plane restriction (which
    # existed only because a bare kind = 3 could not be attributed) is
    # lifted. Precedence and refusals live in _merge_declared_bounds.
    _off = (float(anchor[0]), float(anchor[1]), 0.0)   # z unanchored
    _merge_declared_bounds(reg, bnd_on, bnd_val, src, _off)
    # The kernel is numba-jitted: argument TYPES are part of its contract,
    # not just their values. nch_flags is unpacked into 13 channel
    # booleans, the bounds are typed arrays, and the SDS statistics table
    # is indexed even when SDS is off -- so none of these can be a scalar
    # placeholder or None. Marshalled exactly as make_planar_fly_fn does.
    # Gas comes from the REGION, uniformly with every other route --
    # not hardcoded here. This previously passed collisions OFF as eight
    # literal zeros, which silently flew a gas-filled planar stage in
    # vacuum: it completes, it transmits, and it reports a resolution
    # that is simply wrong.
    g = gas_kernel_scalars(reg.gas)
    nch = tuple([False] * 13)
    bnd_on = _np.array(bnd_on, _np.bool_)
    bnd_val = _np.array(bnd_val, _np.float64)
    # LENGTH IS A CONTRACT, NOT A DETAIL. `_fly_planar` indexes
    # bnd_on[5]/bnd_val[5] on every step with numba boundscheck OFF, so a
    # short array reads uninitialized heap and terminates ions at random
    # with a plausible fate and an implausible time. Checked here, at the
    # boundary between Python and the kernel, because it is the last point
    # where a wrong length is still a catchable error rather than a silent
    # wrong answer. Cheap: once per ion per region, against a 157 us
    # integration.
    if bnd_on.shape != (6,) or bnd_val.shape != (6,):
        raise ValueError(
            f"region {reg.name!r}: the planar kernel's bounds contract is "
            f"SIX flags and SIX values [x_min, x_max, y_min, y_max, "
            f"z_min, z_max], but this call built bnd_on{bnd_on.shape} and "
            f"bnd_val{bnd_val.shape}. The kernel indexes all six "
            f"unconditionally and does not bounds-check, so a short array "
            f"is read past its end. Fix the builder, not this check.")
    # the ion's charge and the region's SDS model, as on the single-stage
    # planar route (this flyer once used q/m = e/m and SDS off)
    q_e = _region_charge(reg)
    (sds_on, sds_damp, sds_mfp, sds_V, sds_logmr,
     sds_stats) = _region_sds(reg, mz_Da, q_e)
    # declared gas flow, all three axes (the planar gas is 3-D)
    from ion_gym.physics.build_planar import planar_gas_flow
    gfx, gfy, gfz = planar_gas_flow(reg.gas, f"region {reg.name!r}")
    # STATION PLANES: the stage-frame stations in the kernel's
    # anchored frame -- the same anchor single-stage planar applies; z
    # carries no anchor (the field-free drift coordinate).
    from ion_gym.physics.tracer3d import pack_planes
    _st = pack_planes(_region_station_planes(
        reg, (float(st_off[0]) + float(anchor[0]),
              float(st_off[1]) + float(anchor[1]), float(st_off[2]))),
        f"region {reg.name!r}")
    ncol = 7
    max_records = int(reg.max_records)
    rec = _np.empty((max_records, ncol))
    acc = q_e * E_CHG / (mz_Da * KG_AMU)
    n, kind, _nc, bface = call_rng_preserved(_fly_planar,
        x0, y0, float(v0_mm_us[0]), float(v0_mm_us[1]), float(tob_us),
        float(mz_Da), f["ExA"], f["EyA"], f["ExK"], f["EyK"],
        f["ch_kind"], f["ch_om"], f["ch_ph"], f["ch_duty"],
        f["tab_t"], f["tab_v"], f["tab_off"],
        f["ele"].astype(_np.float64), float(f["h_mm"]), acc,
        float(reg.dt_ns) * 1e-3, float(reg.t_max_us),
        g["enabled"], g["T_k"], g["P_pa"],
        ion_sigma_m2(resolve_collisions(reg.gas), mz_Da, q_e),
        g["c_star"], g["c_bar"], g["sig1d"], g["m_gas"],
        rec, int(reg.rec_every), nch, bnd_on, bnd_val, int(seed),
        float(r0_mm[2]), float(v0_mm_us[2]),
        sds_on, sds_damp, sds_mfp, sds_V, sds_logmr, sds_stats,
        *_st, gfx, gfy, gfz)
    if n >= max_records:
        raise RuntimeError(
            f"region {reg.name!r}: the trajectory buffer filled "
            f"({max_records} records at rec_every={reg.rec_every}) before "
            f"the flight ended. The trace is TRUNCATED, so any station "
            f"crossing after that point is invisible and the ion would be "
            f"reported as never detected. Raise max_records or rec_every.")
    tr = rec[:n]
    _bval_user = (float(bnd_val[bface]) + _off[bface // 2]
                  if bface >= 0 else None)
    return dict(x=tr[:, 1] + float(anchor[0]), y=tr[:, 2] + float(anchor[1]),
                z=tr[:, 3], t_us=tr[:, 0], kind=kind,
                vx=tr[:, 4], vy=tr[:, 5], vz=tr[:, 6],
                tof_us=float(tr[-1, 0]),
                v_mm_us=(float(tr[-1, 4]), float(tr[-1, 5]),
                         float(tr[-1, 6])),
                bnd_face=int(bface), bnd_src=tuple(src),
                seam_faces=frozenset(seam_faces), bnd_user_val=_bval_user)


def _planar_bounds(planes, anchor):
    """Translate an exit plane into the planar kernel's bounds contract.

    SIX flags and SIX values, [x_min, x_max, y_min, y_max, z_min, z_max].
    This length is not a convention, it is the kernel's contract:
    `_fly_planar` indexes bnd_on[4], bnd_on[5], bnd_val[4] and bnd_val[5]
    UNCONDITIONALLY on every integration step. numba compiles with
    boundscheck off, so a shorter array is not an error -- it is a read of
    whatever heap follows the allocation, re-decided on every run.

    That was the defect here. This function returned
    FOUR, so every staged planar flight tested two garbage bounds per step.
    When the bytes past the end happened to be truthy and the adjacent
    float compared true, the ion terminated with kind=3 -- "crossed the
    exit plane" -- on its FIRST step, with a time of flight of one dt.
    That is exactly the banked sighting: 200/200 credited as arrived at
    T = 0.0011 us, R = 3. Because it is uninitialized memory, it was
    intermittent, it clustered, and the FIELDS were always bit-identical
    between a good run and a bad one -- which is why every hypothesis
    aimed at the solve or the basis cache came up empty.

    It held for ALL configurations, not just this deck: the read is
    unconditional, so any assembly with a planar stage was exposed. The
    single-stage path was never affected -- `make_planar_fly_fn` feeds
    `spec.bounds.as_tuple()`, which is six -- and the r-z staged path
    builds six directly. This was the one caller that did not.

    z is sized but never armed here: `_fly_region_planar` refuses a z exit
    plane upstream, because a planar solve has no geometry in z. The slots
    exist so the kernel reads defined memory, not so z is silently
    supported.

    An exit is a ONE-sided crossing, so only the matching side is armed;
    arming both would stop the ion at whichever it reached first and
    silently report the wrong seam.
    """
    bnd_on = [False] * 6
    bnd_val = [0.0] * 6
    seam_faces = set()
    if not planes:
        return bnd_on, bnd_val, seam_faces
    off = {"x": float(anchor[0]), "y": float(anchor[1])}
    idx = {("x", +1): 1, ("x", -1): 0, ("y", +1): 3, ("y", -1): 2}
    for ax, val, sgn in planes:
        k = idx.get((ax, int(sgn)))
        if k is None:
            raise ValueError(
                f"planar exit plane ({ax!r}, sign {sgn}) is not one of "
                f"x/y with sign +1 or -1.")
        bnd_on[k] = True
        bnd_val[k] = float(val) - off[ax]
        seam_faces.add(k)
    return bnd_on, bnd_val, seam_faces


FACE_NAMES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")

# bound-source labels, per face: who armed this face. Feeds the
# seam-vs-termination discrimination in fly_staged and the fate text.
SRC_NONE, SRC_SEAM, SRC_APERTURE, SRC_DECLARED = 0, 1, 2, 3
_SRC_TEXT = {SRC_APERTURE: "declared metal envelope",
             SRC_DECLARED: "declared bounds"}


def _merge_declared_bounds(reg, bnd_on, bnd_val, src, off):
    """Merge the stage's declared BoundsSpec into the kernel bounds, ON
    EVERY REGION (superseding an interim
    no-exit-plane restriction). Safe because the
    kernel reports WHICH face terminated the flight, so fly_staged
    discriminates a seam arrival from a bounds termination by face
    identity rather than being unable to tell them apart.

    Precedence, per face:
      * unarmed             -> arm the declared value (SRC_DECLARED).
      * armed by the seam   -> the seam keeps the face. A declared bound
        AT OR BEYOND the seam value is provably unreachable inside this
        region (the ion hands off at the seam first), so skipping it is
        semantically exact, and stated here rather than silent. A
        declared bound STRICTLY TIGHTER than the seam would terminate
        every ion before it could ever reach the seam -- a dead handoff
        is a mis-declared deck, and it REFUSES by name rather than
        flying an assembly whose seam is unreachable.
      * armed by the aperture -> both are terminations; the TIGHTER
        value is armed and the source label follows it, so the fate
        text names the surface the ion actually left through.

    `off` is the kernel-frame offset per axis (planar anchors x/y; z is
    never anchored), matching the interim fix's convention exactly.
    """
    b = getattr(reg, "bounds", None)
    if b is None:
        return
    bf, bv = b.as_tuple()
    for k in range(6):
        if not bf[k]:
            continue
        v = float(bv[k]) - off[k // 2]
        if not bnd_on[k]:
            bnd_on[k] = True
            bnd_val[k] = v
            src[k] = SRC_DECLARED
            continue
        if src[k] == SRC_SEAM:
            lo_side = (k % 2 == 0)
            tighter = (v > bnd_val[k]) if lo_side else (v < bnd_val[k])
            if tighter:
                raise ValueError(
                    f"region {reg.name!r}: declared bound "
                    f"{FACE_NAMES[k]} = {float(bv[k]):g} mm sits INSIDE "
                    f"the exit plane on the same face (seam at "
                    f"{bnd_val[k] + off[k // 2]:g} mm) -- every ion "
                    f"would terminate on the bound before reaching the "
                    f"seam, so the handoff is dead. Move the bound past "
                    f"the seam or move the seam.")
            # at-or-beyond the seam: unreachable within this region --
            # the seam statement is strictly stronger. Exact, not lossy.
            continue
        if src[k] == SRC_APERTURE:
            lo_side = (k % 2 == 0)
            if (v > bnd_val[k]) if lo_side else (v < bnd_val[k]):
                bnd_val[k] = v
                src[k] = SRC_DECLARED
            continue
        raise RuntimeError(
            f"region {reg.name!r}: face {FACE_NAMES[k]} armed by "
            f"unknown source {src[k]} -- the arming code and this "
            f"merge have diverged.")


def _fly_region_rz(reg, mz_Da, *, r0_mm, v0_mm_us, tob_us, seed, planes,
                   st_off=(0.0, 0.0, 0.0)):
    """r-z region flight, returned in the shape fly3d emits.

    The r-z kernel carries FULL 3-D Cartesian ion state against a field
    solved on the (axial, radial) half-plane, so an ion in an r-z stage
    already has a real (x, y, z) trajectory and hands off to the next
    stage without any reconstruction. That is why an r-z stage can sit
    upstream of a planar one at all.

    Bounds are the kernel's own 6-axis contract here (x/y/z min and max),
    not the planar 4-tuple, so an exit plane on ANY axis is expressible
    -- including z, which a planar region cannot honour.
    """
    from ion_gym.physics.build_rz import _fly_rec_full
    import numpy as _np

    f = reg.fields
    bnd_on = _np.zeros(6, _np.bool_)
    bnd_val = _np.zeros(6, _np.float64)
    seam_faces = set()
    idx = {("x", -1): 0, ("x", +1): 1, ("y", -1): 2, ("y", +1): 3,
           ("z", -1): 4, ("z", +1): 5}
    for ax, val, sgn in (planes or []):
        k = idx.get((ax, int(sgn)))
        if k is None:
            raise ValueError(
                f"r-z exit plane ({ax!r}, sign {sgn}) is not x/y/z with "
                f"sign +1 or -1.")
        bnd_on[k] = True
        bnd_val[k] = float(val)
        seam_faces.add(k)
    # DECLARED TERMINATING BOUNDS: the r-z staged path never
    # merged the stage's own BoundsSpec at all -- the same parity gap
    # the planar path had, in its r-z form. Armed on every region, with
    # the same face-identity discrimination downstream. No anchor: the
    # r-z kernel flies in the user frame on all three axes. No aperture
    # source either -- an r-z stage has REAL geometry in z, so its metal
    # terminates ions by impact, not by a declared envelope.
    src = [SRC_SEAM if k in seam_faces else SRC_NONE for k in range(6)]
    _merge_declared_bounds(reg, bnd_on, bnd_val, src, (0.0, 0.0, 0.0))

    # the ion's charge from the REGION (was the pack's value with a silent
    # default of 1) and the region's SDS model (r-z SDS)
    q_e = _region_charge(reg)
    acc = q_e * E_CHG / (mz_Da * KG_AMU)
    (sds_on, sds_damp, sds_mfp, sds_V, sds_logmr,
     sds_stats) = _region_sds(reg, mz_Da, q_e)
    # Same single derivation the planar and 3-D routes use.
    g = gas_kernel_scalars(reg.gas)
    # the declared gas flow, for HS AND SDS regions (it reached the
    # kernel only under SDS)
    from ion_gym.physics.collision3d import gas_flow
    gas_flow_v = gas_flow(reg.gas)
    dt = float(reg.dt_ns) * 1e-3
    ncol = 7
    max_records = int(reg.max_records)
    rec = _np.empty((max_records, ncol))
    # 13 channel flags, all off: the assembly reads position and time off
    # the base columns. Built as a plain 13-tuple to match the kernel's
    # own flag arity -- the r-z registry is LOCAL to build_rz by design
    # (the planar route's global-registry flag bug is the cautionary
    # tale), so this must not be derived from OPTIONAL_CHANNELS.
    f13 = tuple([False] * 13)
    # STATION PLANES: stage-frame stations; the r-z kernel flies
    # the stage frame, so only the pack's mirror offset (zero on r-z
    # packs) separates them.
    from ion_gym.physics.tracer3d import pack_planes
    _st = pack_planes(_region_station_planes(reg, st_off),
                      f"region {reg.name!r}")
    n, kind, _nc, bface = call_rng_preserved(_fly_rec_full,
        float(r0_mm[0]), float(r0_mm[1]), float(r0_mm[2]),
        float(v0_mm_us[0]), float(v0_mm_us[1]), float(v0_mm_us[2]),
        float(tob_us), float(mz_Da),
        f["EzA"], f["EuA"], f["EzK"], f["EuK"],
        f["ch_kind"], f["ch_om"], f["ch_ph"], f["ch_duty"],
        f["tab_t"], f["tab_v"], f["tab_off"],
        f["ele"], f["u0"], f["h_mm"], acc,
        dt, float(reg.t_max_us),
        g["T_k"], g["P_pa"],
        ion_sigma_m2(resolve_collisions(reg.gas), mz_Da, q_e),
        g["c_star"], g["c_bar"],
        g["sig1d"], g["m_gas"],
        sds_on, sds_damp, sds_mfp, sds_V, sds_logmr, sds_stats,
        gas_flow_v[0], gas_flow_v[1], gas_flow_v[2],
        rec, int(reg.rec_every), int(seed),
        *f13, bnd_on, bnd_val, *_st)
    if n >= max_records:
        raise RuntimeError(
            f"region {reg.name!r}: the trajectory buffer filled "
            f"({max_records} records at rec_every={reg.rec_every}) before "
            f"the flight ended. The trace is TRUNCATED, so any station "
            f"crossing after that point is invisible.")
    tr = rec[:n]
    _bval_user = float(bnd_val[bface]) if bface >= 0 else None
    return dict(x=tr[:, 1], y=tr[:, 2], z=tr[:, 3], t_us=tr[:, 0],
                vx=tr[:, 4], vy=tr[:, 5], vz=tr[:, 6], kind=kind,
                tof_us=float(tr[-1, 0]),
                v_mm_us=(float(tr[-1, 4]), float(tr[-1, 5]),
                         float(tr[-1, 6])),
                bnd_face=int(bface), bnd_src=tuple(src),
                seam_faces=frozenset(seam_faces), bnd_user_val=_bval_user)


def _extend_final_region(reg, res, moff):
    """DRIFT EXTENSION for the FINAL region: an ion that left the
    region's solved domain toward a station or bound the stage declares
    beyond it gets ONE analytically exact record (physics.drift_extension,
    the function every single-stage route calls), ending on a terminating
    station or bound with its fate. Works in the STAGE frame (stations
    and bounds are authored there) against the region's own clock, gas,
    stations and bounds; returns `res` extended (kernel frame, like the
    rest of it) or unchanged."""
    import types as _types
    from ion_gym.physics.drift_extension import (extend_ballistic,
                                                 pack_edge_fields,
                                                 pack_escape_face)
    from ion_gym.io.sim_spec import BoundsSpec
    if int(res["kind"]) != 1 or not len(res["t_us"]):
        return res
    bounds = reg.bounds if reg.bounds is not None else BoundsSpec()
    if not (reg.stations or any(bounds.as_tuple()[0])):
        return res                    # nothing declared to extend TO
    f = reg.fields
    an = (f.get("anchor_mm", (0.0, 0.0)) if f.get("route") == "planar"
          else (0.0, 0.0))
    p_k = (float(res["x"][-1]) - float(an[0]),
           float(res["y"][-1]) - float(an[1]), float(res["z"][-1]))
    fk, fa, fs, fn = pack_escape_face(f, p_k)
    mo = [float(v) for v in moff]
    cols = ["t", "x", "y", "z", "vx", "vy", "vz"]
    traj = np.column_stack([res["t_us"], np.asarray(res["x"]) + mo[0],
                            np.asarray(res["y"]) + mo[1],
                            np.asarray(res["z"]) + mo[2],
                            res["vx"], res["vy"], res["vz"]])
    spec_like = _types.SimpleNamespace(
        integration=_types.SimpleNamespace(t_max_us=float(reg.t_max_us)),
        bounds=bounds, stations=list(reg.stations or []),
        collisions=reg.gas)
    traj, kind, info = extend_ballistic(
        traj, cols, 1, spec_like, edge_e_vpermm=pack_edge_fields(f)[fk],
        face_axis=fa, face_side=fs, edge_face=fn,
        label=f"region {reg.name!r}")
    if info is None:
        return res
    r = dict(res)
    r["t_us"] = traj[:, 0]
    r["x"], r["y"], r["z"] = (traj[:, 1] - mo[0], traj[:, 2] - mo[1],
                              traj[:, 3] - mo[2])
    r["vx"], r["vy"], r["vz"] = traj[:, 4], traj[:, 5], traj[:, 6]
    r["kind"] = int(kind)
    r["tof_us"] = float(traj[-1, 0])
    if int(kind) == 3:
        # ended ON a declared bound: name the face, as the kernels do
        # (fly_staged reads it)
        r["bnd_face"] = int(info["bnd_face"])
    return r


def _detect_hit(reg, res, moff=(0.0, 0.0, 0.0)):
    """First IN-WINDOW crossing of this region's detect station, or None,
    in the STAGE frame the station is authored in (the trace is the
    kernel frame; `moff` is the pack's mirror offset that separates them
    -- the comparison used to be made without it).

    Reuses physics.stations.station_hits rather than reimplementing plane
    crossing: that function already interpolates the crossing state
    between records, counts the crossing ordinal k (which is the fold
    order for a multi-reflecting analyzer), and applies the station's
    window. A second implementation here would be a second place for the
    interpolation convention to drift, and the arrival TIME is the whole
    measurement.

    A detect with on_hit="pass" is NON-DESTRUCTIVE: the ion flies on
    through the plane, and the arrival is the FIRST in-window crossing
    read back off the completed trace. A detect with on_hit="splat" is a
    kernel plane: the kernel absorbs the ion AT the crossing
    (kind 6) and writes that exact state as the trace's final record, so
    that record is the arrival -- the first in-window crossing by
    construction (k = 1).
    """
    import numpy as _np
    from ion_gym.physics.stations import station_hits, FATE_DETECT

    dets = [s for s in (reg.stations or [])
            if getattr(s, "kind", None) == "detect"]
    if not dets:
        return None
    if len(dets) > 1:
        raise ValueError(
            f"region {reg.name!r} declares {len(dets)} detect stations "
            f"({[d.name for d in dets]}); staged flight cannot choose "
            f"which one defines arrival. Declare one, or name it in the "
            f"stage entry.")
    mo = [float(v) for v in moff]
    if int(res["kind"]) == FATE_DETECT:
        return dict(t_us=float(res["t_us"][-1]), k=1, in_window=True,
                    x=float(res["x"][-1]) + mo[0],
                    y=float(res["y"][-1]) + mo[1],
                    z=float(res["z"][-1]) + mo[2],
                    vx=float(res["vx"][-1]), vy=float(res["vy"][-1]),
                    vz=float(res["vz"][-1]))
    traj = _np.column_stack([res["t_us"], _np.asarray(res["x"]) + mo[0],
                             _np.asarray(res["y"]) + mo[1],
                             _np.asarray(res["z"]) + mo[2],
                             res["vx"], res["vy"], res["vz"]])
    cols = ["t", "x", "y", "z", "vx", "vy", "vz"]
    for h in station_hits(traj, cols, dets[0]):
        if h["in_window"]:
            return h
    return None

def fly_staged(regions: List[Region], mz_Da, p0_world, v0_world_mm_us,
               tob_us=0.0, seed=1, check_seams=True,
               seam_tol_v_per_mm=SEAM_TOL_V_PER_MM):
    """Fly ONE ion through the regions in order, handing its state across
    each seam. Positions/velocities in WORLD mm / mm-per-us. Returns a
    dict: per-region traces (world coords), the handoff states, cumulative
    tof, the final fate, and any seam advisories (a live seam is a loudly
    stated, never-blocking, quantified defect).

    Contract: regions arrive SOLVED. The ion enters region i in that
    region's local frame (world->local via its pose), flies to its exit
    plane (or terminates), and its exit state maps back to world for the
    next region. Each region's trace carries the positions (world), the
    times and the speed |v| per record (mm/us; frame-invariant, so no
    velocity components). Between regions the ion is on the seam
    (field-dead), so no drift model is imposed here — adjacent poses place
    the next entry face at the same world point as the exit.
    """
    if not regions:
        raise ValueError("fly_staged: no regions")
    # seam preflight: MEASURE every non-final region's seam. A live seam
    # is a QUANTIFIED DEFECT, stated LOUDLY and never blocking (this
    # supersedes an earlier hard refusal): the flight proceeds,
    # and the user is told exactly how much field an ion can see at the
    # crossing while the upstream region's contribution is dropped there
    # — that magnitude bounds the trajectory error introduced at the
    # seam. Advisory contract: magnitude-stating, never-blocking, once
    # per flight (fly_packet runs the preflight on ion 0 only).
    seam_advisories = []
    if check_seams:
        for a, b in zip(regions[:-1], regions[1:]):
            if a.exit is not None:
                ok, emax, rep = check_seam(a, b, mz_Da,
                                           tol_v_per_mm=seam_tol_v_per_mm)
                if not ok:
                    msg = (f"[SEAM ADVISORY] {rep} — the handoff is NOT "
                           f"field-dead: an ion crossing at worst phase "
                           f"can see up to {emax:.3g} V/mm while "
                           f"{a.name!r}'s field is dropped at the plane, "
                           f"so trajectories near this seam carry a "
                           f"defect bounded by that magnitude. Stated, "
                           f"not refused; reduce "
                           f"it with a DC terminator electrode or a "
                           f"longer field-free gap.")
                    from ion_gym.advisories import advise
                    advise(msg)
                    seam_advisories.append(msg)

    p_world = np.asarray(p0_world, float)
    v_world = np.asarray(v0_world_mm_us, float)
    tof = float(tob_us)
    out = {"regions": [], "handoffs": [], "mz": mz_Da,
           "seam_advisories": seam_advisories}
    fate = "completed"

    for i, reg in enumerate(regions):
        # world -> this region's local frame
        p_loc, v_loc = reg.pose.world_to_local(p_world, v_world)
        # the region's LOCAL frame is CANONICAL (mirror plane at 0); the
        # tracer flies in the field's array frame. Convert on the way in
        # (positions and plane values; velocities are frame-invariant) and
        # back on the way out. _moff is zero for non-mirrored packs.
        _moff = _mirror_off(reg.fields)
        _axi = {"x": 0, "y": 1, "z": 2}
        planes = None
        if reg.exit is not None:
            # the exit plane is a boundary crossing in local coords: the
            # tracer stops the ion at the plane (kind 1 = left the box),
            # and we read its interpolated state there. Contract is a list
            # of (axis, value_mm, sign) tuples.
            planes = [(reg.exit.axis,
                       reg.exit.value_mm - _moff[_axi[reg.exit.axis]],
                       reg.exit.sign)]
        # the stage's DECK frame (stations, declared bounds) minus the
        # kernel frame: the mirror offset plus the deck shift (a 3-D
        # stage's declared origin; Region.deck_shift_mm)
        _shift = np.asarray(reg.deck_shift_mm, float)
        _soff = _moff + _shift
        res = _fly_region(reg, mz_Da,
                          r0_mm=tuple(np.asarray(p_loc, float) - _moff),
                          v0_mm_us=tuple(v_loc),
                          tob_us=tof, seed=seed, planes=planes,
                          st_off=tuple(_soff))
        if reg.exit is None:
            # the final region: honour declarations beyond its domain
            res = _extend_final_region(reg, res, _soff)
        # map the whole trace back to world for a coherent path
        R = reg.pose.R()
        t = np.asarray(reg.pose.offset_mm, float)
        P = np.stack([res["x"], res["y"], res["z"]], axis=1) + _moff
        Pw = (R @ P.T).T + t                  # canonical local -> world
        # SPEED per record (mm/us): the kernel's own velocity record, |v|
        # taken in the kernel frame. The kernel frame, the stage's deck
        # frame and the world differ by a rotation (the pose) and
        # translations (the mirror offset, the deck shift), and |v| is
        # unchanged by both, so this is the speed in every one of them;
        # the components are not, so they are not kept. Same expression as
        # every kernel's speed channel (tracer_rz._write_row,
        # build_stl3d's record fill), so it is the number a single-deck
        # run of this stage records.
        vx, vy, vz = (np.asarray(res[c], float) for c in ("vx", "vy", "vz"))
        out["regions"].append(dict(name=reg.name, x=Pw[:, 0], y=Pw[:, 1],
                                   z=Pw[:, 2], t_us=res["t_us"],
                                   speed=np.sqrt(vx * vx + vy * vy + vz * vz),
                                   kind=res["kind"]))
        # ARRIVAL. A region that declares a detector defines the ion's
        # arrival by the FIRST in-window crossing of it, not by where the
        # integration happened to stop. Without this the ion runs to
        # t_max and the run reports a timeout with a plausible partial
        # trajectory -- which reads as a transmission failure rather than
        # as a detector that was never consulted.
        _hit = _detect_hit(reg, res, _soff)
        if _hit is not None:
            # WORLD coordinates, like every other position this function
            # returns (the traces, the handoffs): the hit is in the stage's
            # deck frame, and it used to be published as-is, so /flight and
            # the impact tab drew a posed stage's arrivals in the wrong
            # place. The pose places the region's local frame, so the deck
            # shift comes off first. Identity-posed, unshifted stages are
            # unchanged.
            _pw, _vw = reg.pose.local_to_world(
                np.array([_hit["x"], _hit["y"], _hit["z"]], float) - _shift,
                np.array([_hit["vx"], _hit["vy"], _hit["vz"]], float))
            out["detection"] = dict(region=reg.name, t_us=float(_hit["t_us"]),
                                    k=int(_hit["k"]),
                                    x=float(_pw[0]), y=float(_pw[1]),
                                    z=float(_pw[2]),
                                    # station_hits interpolates the FULL
                                    # crossing state; narrowing it to
                                    # position here is what made speed and
                                    # ke_ev underivable downstream.
                                    # Same interpolated
                                    # sample, no second convention.
                                    vx=float(_vw[0]),
                                    vy=float(_vw[1]),
                                    vz=float(_vw[2]))
            out["regions"][-1]["detected_t_us"] = float(_hit["t_us"])
            tof = float(_hit["t_us"])
            fate = "detected"
            break
        tof = float(res["tof_us"])
        # exit state -> world for the next region. res['v_mm_us'] is in
        # mm/us; the pose rotation is unit-agnostic (a rotation), so map
        # in mm/us and keep mm/us in world.
        p_exit_loc = (np.array([res["x"][-1], res["y"][-1], res["z"][-1]])
                      + _moff)                # canonical local frame
        v_exit_loc = np.asarray(res["v_mm_us"])
        p_world, v_world = reg.pose.local_to_world(p_exit_loc, v_exit_loc)
        out["handoffs"].append(dict(after=reg.name, p_world=p_world.copy(),
                                    v_world=v_world.copy(), tof_us=tof,
                                    kind=res["kind"]))
        # kind: 0 impact metal, 1 left box, 2 timeout, 3 crossed the exit
        # plane. Only kind 3 (reached the declared seam) continues the
        # chain; anything else terminates the ion here.
        # DID IT ACTUALLY REACH THE SEAM? The kernel reports every bound
        # crossing as kind = 3, so "kind 3" alone cannot tell a seam
        # arrival from an ion leaving through the declared metal
        # aperture. Handing the latter across the seam would report a
        # transmitted ion that in reality struck hardware -- a wrong
        # answer with a plausible trajectory. Discriminate by FACE
        # IDENTITY: the kernel reports WHICH
        # armed face terminated the flight, and the flyer labels each
        # face's source, so a seam arrival is a crossing of a seam-armed
        # face and everything else is a termination. This supersedes the
        # interim position test (an aperture hit at |z| >= half-depth),
        # which could only discriminate the one source that lived on an
        # axis the seam can never occupy -- face identity discriminates
        # ALL sources on ALL axes with no position tolerance at all.
        # EVERY route reports the face now: the 3-D region maps fly3d's
        # terminating plane to its face (it used to arm no bounds
        # and declare -2 for "kind 3 is the seam by construction"). A
        # kind = 3 with no face is impossible by the kernels' own
        # contract -- if it arrives, the contract broke, and that is
        # surfaced, not padded over.
        _crossed_exit = res["kind"] == 3
        if _crossed_exit:
            _face = int(res["bnd_face"])
            if _face >= 0:
                _crossed_exit = _face in res["seam_faces"]
            else:
                raise RuntimeError(
                    f"region {reg.name!r}: kernel returned kind = 3 "
                    f"with no terminating face -- the kernel's "
                    f"face-reporting contract is broken.")
        if reg.exit is None or not _crossed_exit:
            # a station plate (aperture plate, impact plane) is a
            # TERMINATION even in the final region: "completed" there
            # would count a splatted ion as an arrival (measured)
            if reg.exit is None and int(res["kind"]) not in PLATE_FATES:
                fate = "completed"
            elif res["kind"] == 3:
                _face = int(res["bnd_face"])
                _src = _SRC_TEXT.get(res["bnd_src"][_face],
                                     f"source {res['bnd_src'][_face]}")
                fate = (f"terminated in {reg.name}: crossed "
                        f"{FACE_NAMES[_face]} at "
                        f"{res['bnd_user_val']:.4f} mm ({_src}) "
                        f"without reaching the seam")
            else:
                # WORDS, not kind numbers ("(kind 2)" in
                # the loss tally read as died-on-hardware; kind 2 is a
                # TIMEOUT). The number rides in parentheses for grep.
                # The timeout names the CLOCK THAT EXPIRED (raising
                # "total time" in the UI once moved
                # nothing, because each region flies on ITS OWN stage's
                # t_max — the edit landed on a different spec and the
                # 30 us hexapole clock cut every run at the same z).
                _kind_words = {0: "hit metal", 1: "left the solve box",
                               2: (f"TIMED OUT at THIS STAGE'S OWN "
                                   f"t_max = {reg.t_max_us:g} us — "
                                   f"still in flight when it expired; "
                                   f"raise this stage's integration "
                                   f"t_max_us (or the stage's override "
                                   f"in the instrument JSON), not "
                                   f"another stage's"),
                               3: "crossed a bound",
                               # a stage-frame aperture_plate outside its
                               # opening, an impact_plane inside its
                               # window; kind 6 (detect splat) is
                               # an arrival and never reaches this branch
                               5: "splat on a station aperture plate "
                                  "(outside its opening)",
                               7: "stopped on a station impact plane"}
                fate = (f"terminated in {reg.name}: "
                        f"{_kind_words.get(int(res['kind']), 'unknown')}"
                        f" (kind {res['kind']})")
            break

    out["fate"] = fate
    out["tof_us"] = tof
    return out


# =====================================================================
# STAGED-ASSEMBLY JSON: load_assembly SOLVES each stage's fields via
# build_run — "JSON doc -> solved Regions" is builder-layer work, and
# this module already owns Region / Pose / ExitPlane / fly_staged
# (it once lived under an io name; no re-exports remain).
# Section doc:
# """Declarative assembly JSON -> staged flight regions.
# 
# The front end for physics/staged_flight: an instrument.json declares the
# stages of a (possibly non-coaxial) instrument -- which spec each stage
# solves, where it sits (pose: translation + rotation), and the seam to the
# next stage -- and load_assembly() builds the solved Regions ready for
# fly_staged.
# 
# WHY A SEPARATE FILE FROM THE UNITS
#     A Region needs a SOLVED field pack, which cannot live in JSON. So the
#     assembly JSON references each stage's OWN spec (by relative path, the
#     same portable-folder convention as STLs: instrument.json sits beside
#     the stage folders), and this loader solves each and assembles them.
#     The instrument is therefore a DIRECTORY:
# 
#         my_instrument/
#           instrument.json          <- this schema
#           cooler/    spec.json (+ stls/)
#           pusher/    spec.json (+ stls/)
#           reflectron/spec.json (+ stls/)
# 
#     Zipping that directory is transport; the structure is the folder +
#     this JSON, human-readable, no opaque archive.
# 
# SCHEMA (instrument.json)
#     {
#       "schema": "ion_gym.assembly/1",
#       "name": "oa-TOF bench",
#       "stages": [
#         {
#           "name": "beamline",
#           "spec": "cooler/spec.json",        # relative to THIS file
#           "pose": {"offset_mm": [0,0,0]},    # rot_deg optional
#           "exit": {"axis":"x","value_mm":37.8,"sign":1},
#           "gas":  "spec",                    # 'spec'|'vacuum' (default spec)
#           "dt_ns": 2.0, "t_max_us": 40.0
#         },
#         {
#           "name": "pusher",
#           "spec": "pusher/spec.json",
#           "pose": {"offset_mm": [37.8,0,0], "rot_deg": [0,0,90]},
#           "exit": null                       # final stage: no seam
#         }
#       ],
#       "beam": {                              # initial ion state (world)
#         "mz": 622.0, "p0_mm": [1,0,0], "v0_mm_us": [5,0,0], "tob_us": 0.0
#       }
#     }
# 
# DOCTRINE
#     Seam checks run by default (fly_staged): a live handoff is loudly
#     quantified, never silently double-counted. Poses generalize the
#     plain coaxial offset (a
#     stage with no rot_deg is a pure translation). Nothing is auto-placed
#     or auto-rotated by inference -- every pose is declared.
# """
# =====================================================================
import json
from pathlib import Path
from typing import Optional

from ion_gym.io.spec_io import load_any_spec
from ion_gym.physics.sim_build import build_run

SCHEMA = "ion_gym.assembly/1"

_POSE_KEYS = ("offset_mm", "rot_deg")


def _pose_from(d) -> Pose:
    """Build a stage Pose from its declared JSON block.

    `offset_mm` IS THE CANONICAL KEY.
    It is the `Pose` dataclass field and the name the flight has always
    actually honoured.

    Why this refuses instead of defaulting: the assembly document was
    being read under TWO key names -- the app's overview drew from
    `origin_mm` while this function flew from `offset_mm` -- and because
    `.get(..., [0,0,0])` silently supplies a default, a stage declared
    only under the other name was posed at the world origin with no
    complaint. Every reference-assembly pose was [0,0,0], so the two agreed by
    coincidence and the split stayed invisible. Pose a stage off-origin
    and the instrument would DRAW displaced and FLY coaxial: a wrong
    answer with a plausible picture.

    Note the name it must not be confused with: `geometry.origin_mm` is
    the SOLVE GRID's anchor, an entirely different quantity from
    a stage's rigid placement. That collision is precisely why the wrong
    key looked right to two different readers.

    A pose key this function does not know is therefore an ERROR, not
    something to skip -- silently ignoring it is the defect being fixed.
    """
    if not d:
        return Pose()
    unknown = [k for k in d if k not in _POSE_KEYS]
    if unknown:
        hint = ""
        if "origin_mm" in unknown:
            hint = (" `origin_mm` was an older spelling of `offset_mm` and "
                    "is no longer accepted, because a pose silently read "
                    "under one name and written under another places the "
                    "stage at the world origin without saying so. "
                    "Note that `geometry.origin_mm` is a DIFFERENT thing -- "
                    "the solve grid's anchor -- and is unaffected.")
        raise ValueError(
            f"stage pose declares unknown key(s) {unknown}; a pose is "
            f"{list(_POSE_KEYS)}.{hint}")
    return Pose(offset_mm=list(d.get("offset_mm", [0.0, 0.0, 0.0])),
                rot_deg=(list(d["rot_deg"]) if d.get("rot_deg") else None))



def _exit_from(d) -> Optional[ExitPlane]:
    if not d:
        return None
    if "axis" not in d or "value_mm" not in d:
        raise ValueError(f"assembly exit plane needs 'axis' and 'value_mm'; "
                         f"got {d}")
    return ExitPlane(axis=str(d["axis"]), value_mm=float(d["value_mm"]),
                     sign=int(d.get("sign", +1)))


def exit_world_to_local(ex: ExitPlane, pose: Pose) -> ExitPlane:
    """Map a WORLD-authored exit plane into a region's LOCAL frame,
    honouring the FULL pose — rotation included.

    Why this exists (mixed-geometry assemblies): routes
    carry different axial conventions — the r-z kernel's axial axis is
    local x (r = sqrt(y^2+z^2)), the 3-D route's instruments run along
    local z — so joining them coaxially REQUIRES a rotated pose, and the
    previous conversion (subtract the offset component, keep the axis)
    silently produced the wrong local plane for any rotated stage. Every
    zero-rotation deck is bit-identical under this function: R = I gives
    n = e_axis, value - t_axis, sign unchanged — exactly the old
    subtraction.

    Math: world plane  e_a . w = V  with  w = R l + t  becomes
    (R^T e_a) . l = V - e_a . t. The tracers arm AXIS-ALIGNED bounds
    only, so if R^T e_a is not (+/-) a coordinate axis the plane is not
    expressible and this REFUSES with the numbers rather than arming a
    wrong plane.
    """
    e = np.zeros(3)
    axi = {"x": 0, "y": 1, "z": 2}
    e[axi[ex.axis]] = 1.0
    n = pose.R().T @ e
    rhs = ex.value_mm - float(e @ np.asarray(pose.offset_mm, float))
    k = int(np.argmax(np.abs(n)))
    if abs(abs(n[k]) - 1.0) > 1e-9 or np.sum(np.abs(n) > 1e-9) != 1:
        raise ValueError(
            f"exit plane on world {ex.axis!r} maps through this pose "
            f"(rot_deg={pose.rot_deg}) to local normal {np.round(n, 6)}, "
            f"which is not a coordinate axis. The region tracers arm "
            f"axis-aligned bounds only, so a non-axis-aligned seam cannot "
            f"be honored — use 90-degree pose rotations, or re-author "
            f"the seam on an axis this pose preserves.")
    s = 1.0 if n[k] > 0 else -1.0
    return ExitPlane(axis="xyz"[k], value_mm=rhs * s,
                     sign=int(ex.sign * s))


def stage_frame_shift_mm(spec):
    """A stage's deck frame minus the region frame its pose places, (x, y,
    z) mm, so region = deck - shift. The 3-D routes fly a staged region in
    the stored frame plus the mirror offset (fly_staged adds _mirror_off),
    while their deck frame also carries the declared origin
    (build_stl3d.deck_origin_mm); the r-z and planar regions fly in the
    deck frame itself (the planar flyer adds its anchor back). Any other
    route is refused by name."""
    from ion_gym.physics.sim_build import SOLID_3D_BUILDERS, build_route
    route = build_route(spec)
    if route.builder in SOLID_3D_BUILDERS:
        from ion_gym.physics.build_stl3d import deck_origin_mm
        return deck_origin_mm(spec)
    if route.builder in ("rz", "planar", "stl2d"):
        return (0.0, 0.0, 0.0)
    raise ValueError(f"route {route.builder!r} has no staged region frame: "
                     f"no builder flies it as a stage")


def stage_deck_to_world(spec, pose_block):
    """The 4 x 4 matrix that places a stage's deck-frame points in the
    assembly's world frame exactly as the staged flight places the stage:
    world = R @ (deck - shift) + t, with R and t the declared pose
    (Pose.R(), offset_mm; _pose_from) and shift stage_frame_shift_mm. The
    flight's world paths come through the same R and t (fly_staged), so a
    stage's metal mapped by this matrix and the flight's paths share one
    frame."""
    pose = _pose_from(pose_block)
    R = pose.R()
    t = np.asarray(pose.offset_mm, float)
    s = np.asarray(stage_frame_shift_mm(spec), float)
    M = np.eye(4)
    M[:3, :3] = R
    M[:3, 3] = t - R @ s
    return M


def _metal_z_half(spec):
    """Half of a stage's DECLARED metal depth, or None when undeclared.

    Takes the LARGEST declared extent among the stage default and any
    per-electrode override: the aperture is the
    hardware's outer envelope, and a stage whose widest plate is 30 mm
    does not stop ions at 10 mm because a narrower plate exists
    elsewhere. Undeclared (0/None everywhere) returns None, imposing
    nothing.
    """
    g = spec.geometry
    d = [float(getattr(g, "metal_depth_mm", 0.0) or 0.0)]
    for el in g.electrodes:
        v = getattr(el, "metal_depth_mm", None)
        if v is not None:
            d.append(float(v))
    m = max(d) if d else 0.0
    return (0.5 * m) if m > 0 else None


def stage_shape_boxes_world(spec, pose):
    """World-frame boxes of every individual rect shape in a stage.

    PER SHAPE, and the granularity is the finding.
    Per-STAGE boxes span mirror-to-mirror and overlap on
    everything (91/91 electrode pairs on a reference MRT). Per-ELECTRODE is
    also wrong, non-obviously: an MRT electrode holds a MIRROR-SYMMETRIC
    PAIR of shapes (cap plates at symmetric +/-x), so unioning an
    electrode's shapes invents a phantom slab spanning the whole analyzer
    through the middle of which nothing exists. Per shape: 672 pairs ->
    26, all of them the one REAL case (pusher plates vs the drift liner).

    Each shape's z extent comes from its electrode's `metal_depth_mm`
    override, else the stage's declarations. Rotation
    Returns [(label, x0, x1, y0, y1, z0, z1), ...].

    ROTATION: supported by boxing
    the ROTATED corners. The earlier objection was to an axis-aligned box
    taken in the LOCAL frame and merely translated — that reports
    clearance for the wrong volume. The world-frame AABB of the rotated
    corner set is exact for the box's own extent claim, uses the SAME
    rotation matrix the flight handoff applies (display == flight), and
    unlocks the non-coaxial assemblies this route exists for.
    """
    import numpy as _np
    R = _rot_matrix(pose.rot_deg) if pose.rot_deg and any(
        abs(float(v)) > 1e-9 for v in pose.rot_deg) else None
    ox, oy, oz = (list(pose.offset_mm) + [0.0, 0.0, 0.0])[:3]
    g = spec.geometry
    # ROUTE FRAME (mixed-geometry assemblies): an r-z
    # stage's rect shapes live on the (axial, radial) half-plane — axial
    # is the r-z kernel's LOCAL X, and the shape revolves about that
    # axis. Boxing them as planar world x/y rects put the funnel's rings
    # on the wrong axes entirely (a wrong volume passes or refuses
    # clearance with a plausible label). The revolved solid's exact AABB
    # in the local frame is [x0,x1] x [-r_out,+r_out]^2, same extent
    # doctrine as the rotated-corner AABB below.
    _is_rz = (getattr(getattr(g, "symmetry", None), "coords", None) == "rz")
    out = []
    for el in g.electrodes:
        d = (el.metal_depth_mm
             if getattr(el, "metal_depth_mm", None) is not None
             else float(getattr(g, "metal_depth_mm", 0.0) or 0.0))
        hz = 0.5 * float(d)
        for k, sh in enumerate(el.shapes or []):
            if sh.type != "rect":
                continue
            pr = sh.params if hasattr(sh, "params") else {}
            x0 = float(pr.get("x_mm", 0.0)); y0 = float(pr.get("y_mm", 0.0))
            x1 = x0 + float(pr.get("width_mm", 0.0))
            y1 = y0 + float(pr.get("height_mm", 0.0))
            if _is_rz:
                # axial span [x0,x1] on local x; outer radius y1 bounds
                # the revolution on local y AND z. Inner radius y0 is
                # real but inexpressible in an AABB — the box is the
                # solid's exact axis-aligned extent, exactly as the
                # rotated-corner path claims for its own boxes.
                lo3 = (x0, -y1, -y1)
                hi3 = (x1, +y1, +y1)
            else:
                lo3 = (x0, y0, -hz)
                hi3 = (x1, y1, +hz)
            if R is None:
                out.append((f"{el.name}#{k}",
                            lo3[0] + ox, hi3[0] + ox,
                            lo3[1] + oy, hi3[1] + oy,
                            lo3[2] + oz, hi3[2] + oz))
            else:
                corners = _np.array([[xx, yy, zz]
                                     for xx in (lo3[0], hi3[0])
                                     for yy in (lo3[1], hi3[1])
                                     for zz in (lo3[2], hi3[2])], float)
                w = corners @ _np.asarray(R, float).T
                w += _np.array([ox, oy, oz], float)
                lo, hi = w.min(axis=0), w.max(axis=0)
                out.append((f"{el.name}#{k}",
                            float(lo[0]), float(hi[0]),
                            float(lo[1]), float(hi[1]),
                            float(lo[2]), float(hi[2])))
    return out


def check_stage_clearance(named_stage_boxes):
    """REFUSE interpenetrating declared metal — ONCE, naming EVERY pair.

    (Refusal not warning; per shape; report
    all overlapping pairs in one refusal.) One refusal listing the whole
    picture beats one-per-pair: the user fixing an injection geometry
    needs to see that all 26 hits are OA-plate x LINER — the same
    physical fact — not to fix them one reload at a time.

    Pairs where either shape's declared z thickness is zero are SKIPPED:
    z undeclared means the overlap question is unanswerable, and refusing
    on a claim nobody made would block every legacy planar deck.

    `named_stage_boxes`: [(stage_name, [shape boxes...]), ...].
    """
    import itertools
    hits = []
    for (na, A), (nb, B) in itertools.combinations(named_stage_boxes, 2):
        for a in (A or []):
            for b in (B or []):
                if (a[6] - a[5]) <= 0 or (b[6] - b[5]) <= 0:
                    continue
                if all(a[1 + 2 * k] < b[2 + 2 * k]
                       and b[1 + 2 * k] < a[2 + 2 * k] for k in range(3)):
                    hits.append((na, a[0], nb, b[0]))
    if hits:
        shown = ", ".join(f"{na}.{sa} x {nb}.{sb}"
                          for na, sa, nb, sb in hits[:12])
        more = f" (+{len(hits) - 12} more)" if len(hits) > 12 else ""
        raise ValueError(
            f"stage clearance: {len(hits)} pair(s) of DECLARED metal "
            f"interpenetrate: {shown}{more}. An assembly with overlapping "
            f"stages is not an instrument. Move a "
            f"pose offset, correct a metal_depth_mm — or, if a beam is "
            f"meant to fly THROUGH one of these (an injection aperture in "
            f"a liner), that aperture is not yet declarable and is "
            f"Tier-3 geometry.")


def _beam_charge(doc):
    """(charge, where) for stages that inherit their source: the beam's
    declared charge, else the charge every source-declaring stage states
    (load_assembly refuses a disagreement), else a refusal."""
    from ion_gym.io.sim_spec import charge_error
    beam = doc.get("beam") or {}
    found = None
    if "charge" in beam:
        found = (beam["charge"], "beam.charge")
    else:
        for st in doc.get("stages") or []:
            src = (st.get("spec") or {}).get("source") \
                if isinstance(st.get("spec"), dict) else None
            if isinstance(src, dict) and "charge" in src:
                found = (src["charge"], f"stage {st.get('name')!r}")
                break
    if found is not None:
        err = charge_error(found[0], f"staged assembly {found[1]}")
        if err:
            raise ValueError(err)      # int() would truncate 2.5 to 2
        return int(found[0]), found[1]
    raise ValueError(
        "staged assembly: a stage inherits its source from the beam, but "
        "neither the beam nor any stage states a charge. Add 'charge' to "
        "the assembly's 'beam' block (e.g. \"charge\": 1).")


def _inherited_source(spec_dict, mz, charge):
    """The source a non-birth stage is BUILT with when it declares none:
    one ion at rest at the domain centre with the beam's m/z and charge.
    No ion is ever flown from it -- births come from the beam or the
    from_stage stage -- but the build validates and sizes a source."""
    g = spec_dict.get("geometry") or {}
    org = list(g.get("origin_mm") or []) + [0.0, 0.0, 0.0]
    return {"distribution": "point", "n_ions": 1, "mz_list": [float(mz)],
            "charge": int(charge),
            "x0_mm": float(org[0]) + 0.5 * float(g.get("width_mm", 0.0)),
            "y0_mm": float(org[1]) + 0.5 * float(g.get("height_mm", 0.0)),
            "z0_mm": float(org[2]) + 0.5 * float(g.get("depth_mm", 0.0)),
            "direction": [1.0, 0.0, 0.0], "ke_lo": 0.0, "ke_hi": 0.0,
            "tob_span_us": 0.0, "seed": 0}


def stage_spec_dicts(doc):
    """[(stage entry, inline spec dict)] with a missing source filled in.

    A stage's source is used for births only when the beam names that
    stage (beam.from_stage); otherwise ions come from the beam itself, and
    the only thing read from a stage's source is its charge. So a SimSpec
    stage that is NOT the birth stage may omit its source: it inherits the
    beam's m/z and charge, and the load says so. The birth stage, any
    stage that does declare a source, and any stage in another format (a
    scene3d stage's converter supplies its own source) is loaded exactly
    as written. The ONE authority for the flight loader and the app."""
    from ion_gym.io.spec_io import sniff
    beam = doc.get("beam") or {}
    birth = beam.get("from_stage")
    out = []
    for st in doc.get("stages") or []:
        raw = st.get("spec")
        if (not isinstance(raw, dict) or "source" in raw
                or sniff(raw) != "simspec"):
            out.append((st, raw))
            continue
        if st.get("name") == birth:
            raise ValueError(
                f"stage {birth!r} is the assembly's birth stage "
                f"(beam.from_stage) but declares no source: its source IS "
                f"the packet. Give that stage a source block.")
        if "mz" not in beam:
            raise ValueError(f"assembly 'beam' needs 'mz': {beam}")
        charge, where = _beam_charge(doc)
        filled = dict(raw)
        filled["source"] = _inherited_source(raw, beam["mz"], charge)
        print(f"[ASSEMBLY] stage {st.get('name')!r} declares no source. It "
              f"is not the birth stage, so no ion is born from it; it is "
              f"built with the beam's m/z {float(beam['mz']):g} and charge "
              f"{charge:+d} (from {where}).")
        out.append((st, filled))
    return out


def _stage_gas(st, spec):
    """The collision spec a stage flies in: its spec's gas ('spec', the
    default) or vacuum; any other value refuses by name."""
    gas_mode = st.get("gas", "spec")
    if gas_mode == "vacuum":
        return None
    if gas_mode == "spec":
        return spec.collisions if getattr(spec.collisions, "enabled",
                                          False) else None
    raise ValueError(f"stage {st['name']!r}: gas must be 'spec' or "
                     f"'vacuum', got {gas_mode!r}")


# The assembly document's top-level `view` block once set how many ion
# paths a multi-stage view drew; nothing reads it any more (the viewer
# thins paths itself), so a declared value would be a setting the author
# believes is applied and is not.
_DEAD_VIEW_KEYS = ("trace_fraction", "trace_floor")


def _refuse_dead_view(doc, where):
    """Refuse the document's top-level `view` block by name: its keys
    (trace_fraction, trace_floor) are no longer read."""
    if "view" not in doc:
        return
    v = doc["view"]
    keys = list(v) if isinstance(v, dict) else []
    dead = [k for k in keys if k in _DEAD_VIEW_KEYS]
    other = [k for k in keys if k not in _DEAD_VIEW_KEYS]
    named = (f" declares {dead}, which are no longer read: they set how "
             f"many ion paths a multi-stage view drew, and the viewer now "
             f"chooses that itself" if dead else " is no longer read")
    if other:
        named += f"; it also declares unknown key(s) {other}"
    raise ValueError(
        f"assembly {where}: the top-level 'view' block{named}. Remove the "
        f"'view' block; a setting nothing reads is one the author believes "
        f"is applied and is not.")


def check_assembly(doc, where="assembly"):
    """Every refusal load_assembly makes that needs no solve, in one place,
    so a front end can open an assembly without solving any stage: the
    schema, a top-level 'view' block (no longer read: _refuse_dead_view),
    the stages and their inline specs (read, never built), each
    stage's gas, exit and pose, its stations, one charge across the stages,
    the declared metal's clearance, and the beam's declaration
    (check_beam). `where` names the document in a refusal. Returns
    stage_spec_dicts(doc): [(stage entry, inline spec dict)] in flight
    order, a missing source filled in."""
    schema = doc.get("schema", "")
    if schema != SCHEMA:
        raise ValueError(f"assembly schema {schema!r} != {SCHEMA!r} "
                         f"(file {where})")
    _refuse_dead_view(doc, where)
    stages = doc.get("stages") or []
    if not stages:
        raise ValueError(f"assembly {where} has no stages")
    for st in stages:
        if "name" not in st or "spec" not in st:
            raise ValueError(f"stage needs 'name' and 'spec': {st}")
    # a non-birth stage without a source inherits the beam's (announced)
    pairs = stage_spec_dicts(doc)
    specs = []
    from ion_gym.physics.stations import station_planes
    for st, raw in pairs:
        if isinstance(raw, str):
            raise TypeError(
                f"stage {st['name']!r}: 'spec' is a path ({raw!r}), but "
                f"stage geometry must be INLINE. A single file is the "
                f"instrument; a manifest of paths can drift from what it "
                f"names and cannot be zipped as one artifact. Inline the "
                f"spec dict, e.g. with "
                f"`json.loads(Path(x).read_text())`.")
        if not isinstance(raw, dict):
            raise TypeError(
                f"stage {st['name']!r}: 'spec' must be an inline spec "
                f"object, got {type(raw).__name__}.")
        spec = load_any_spec(json.dumps(raw))
        _stage_gas(st, spec)
        # the exit and the pose parse, and the exit maps into the stage's
        # frame, as stage_region builds them
        _ex = _exit_from(st.get("exit"))
        _po = _pose_from(st.get("pose"))
        if _ex is not None:
            exit_world_to_local(_ex, _po)
        # STATIONS ARE HONOURED on this route: each region hands
        # its stage-frame stations to its kernel (_region_station_planes).
        # Built once here so a malformed station (a window on its own axis,
        # an inverted pair, a detect without on_hit) refuses at LOAD, by
        # name, rather than aborting the packet at its first ion.
        station_planes(spec)
        specs.append(spec)
    # ONE ION crosses every stage, so its charge cannot differ by stage:
    # refused by name rather than letting each region fly its own value.
    _charges = {st["name"]: int(sp.source.charge)
                for (st, _raw), sp in zip(pairs, specs)}
    if len(set(_charges.values())) > 1:
        raise ValueError(
            f"staged assembly: the stages declare different source.charge "
            f"values {_charges}, but one ion crosses every stage. Give every "
            f"stage the same charge state.")
    # Refuse interpenetrating DECLARED metal at load, so an
    # unphysical assembly never reaches a solver. Skips undeclared-z
    # stages by design — see check_stage_clearance.
    check_stage_clearance([
        (st["name"], stage_shape_boxes_world(sp, _pose_from(st.get("pose"))))
        for (st, _raw), sp in zip(pairs, specs)])
    check_beam(doc)
    return pairs


def stage_fields(name, spec, model):
    """The solved fields pack a built stage flies in (model.fly_fields);
    refuses a build that publishes none."""
    fields = getattr(model, "fly_fields", None)
    if fields is None:
        raise ValueError(
            f"stage {name!r}: built model exposes no fly_fields "
            f"pack (builder {spec.builder!r} is not staged-flight "
            f"ready). Every current route publishes one — planar and "
            f"r-z included (route-tagged packs) — so a "
            f"missing pack means this builder predates the contract "
            f"or its solve did not complete; it does NOT mean the "
            f"stage's geometry class is unsupported.")
    return fields


def stage_region(st, spec, fields):
    """The flight Region of one stage entry, from its (built) spec and its
    solved fields pack: the one construction load_assembly and every front
    end fly through."""
    # Integration defaults come from the STAGE'S OWN SPEC, which
    # already declares them, and a stage entry may override. The
    # previous fixed defaults (1 ns / 50 us) silently truncated any
    # instrument whose flight is longer than 50 us -- and a truncated
    # flight reports a timeout fate with a perfectly plausible partial
    # trajectory, which reads as a transmission failure rather than as
    # a setting that was never consulted.
    # Read DIRECTLY: every SimSpec carries integration, and
    # build_run has already resolved an unset dt_ns, so the old
    # getattr fallbacks (1 ns / 50 us / rec_every 1 / 100000 records)
    # could only hide a missing value.
    _integ = spec.integration
    _dt = float(st.get("dt_ns", _integ.dt_ns))
    _tmax = float(st.get("t_max_us", _integ.t_max_us))
    # EXITS ARE AUTHORED IN WORLD COORDINATES; the Region holds them
    # LOCAL. The pose is how a stage lands in the world, and its exit
    # plane is an assembly-level fact (a seam at "x = 12.562" is at
    # x = 12.562 regardless of any stage's internal frame), so the document
    # states it in world and the conversion happens HERE, once —
    # through the FULL pose (exit_world_to_local), rotation included,
    # because mixed-geometry assemblies pose stages with 90-degree
    # rotations to align their differing axial conventions (r-z axial
    # = local x; 3-D axial = local z). Zero-rotation decks are
    # bit-identical to the previous offset-only subtraction.
    _ex = _exit_from(st.get("exit"))
    _po = _pose_from(st.get("pose"))
    if _ex is not None:
        _ex = exit_world_to_local(_ex, _po)
    return Region(
        name=st["name"], fields=fields, pose=_po,
        exit=_ex, gas=_stage_gas(st, spec),
        field_extent_mm=st.get("field_extent_mm"),
        dt_ns=_dt, t_max_us=_tmax,
        stations=list(getattr(spec, "stations", []) or []),
        rec_every=int(st.get("rec_every", _integ.rec_every)),
        max_records=int(st.get("max_records", _integ.max_records)),
        bounds=getattr(spec, "bounds", None),
        charge=int(spec.source.charge),
        metal_z_half_mm=_metal_z_half(spec),
        deck_shift_mm=tuple(float(v) for v in stage_frame_shift_mm(spec)))


def check_beam(doc):
    """The beam's declaration rules, before anything is generated or
    flown. Returns the beam's kind: 'from_stage' (born by flying a stage's
    own source), 'packet' (literal rows) or 'single' (one ion)."""
    stages = doc.get("stages") or []
    beam = doc.get("beam") or {}
    if "mz" not in beam:
        raise ValueError(f"assembly 'beam' needs 'mz': {beam}")
    # A beam is EITHER one ion (p0_mm/v0_mm_us) or a packet (ions table).
    # Both present is ambiguous about what was actually flown, so it
    # refuses rather than picking one -- a resolution reported for the
    # wrong ensemble is indistinguishable from a real one.
    has_single = "p0_mm" in beam or "v0_mm_us" in beam
    has_packet = "ions" in beam
    if "from_stage" in beam:
        if has_single or has_packet:
            raise ValueError(
                "assembly 'beam' declares 'from_stage' AND a literal beam "
                "(ions or p0_mm). Declare one: 'from_stage' means the packet "
                "is PRODUCED by flying that stage from its own source, and a "
                "literal beam beside it makes it undecidable which was "
                "flown.")
        _nm = beam["from_stage"]
        if not [st for st in stages if st.get("name") == _nm]:
            raise ValueError(
                f"beam.from_stage = {_nm!r}, but the assembly's stages "
                f"are {[st.get('name') for st in stages]}")
        return "from_stage"
    if has_single and has_packet:
        raise ValueError(
            "assembly 'beam' declares BOTH a single ion (p0_mm/v0_mm_us) "
            "and a packet ('ions'). Declare one. Which was flown decides "
            "every ensemble number the run reports.")
    if not has_single and not has_packet:
        raise ValueError(
            f"assembly 'beam' declares neither a single ion (p0_mm and "
            f"v0_mm_us) nor a packet ('ions': a table of "
            f"[x,y,z,vx,vy,vz,tob] rows): {beam}")
    if has_packet:
        check_beam_rows(beam["ions"])
        return "packet"
    for k in ("p0_mm", "v0_mm_us"):
        if k not in beam:
            raise ValueError(f"assembly 'beam' needs {k!r}: {beam}")
    return "single"


def check_beam_rows(rows):
    """A packet's rows: inline, not empty, each [x,y,z,vx,vy,vz,tob]."""
    if isinstance(rows, str):
        raise TypeError(
            f"assembly 'beam.ions' is a path ({rows!r}). The packet is "
            f"part of the instrument and must be INLINE, for the same "
            f"reason stage geometry is: one file is the artifact. A "
            f"births CSV can be inlined as a list of "
            f"[x,y,z,vx,vy,vz,tob] rows.")
    if not rows:
        raise ValueError("assembly 'beam.ions' is empty.")
    widths = {len(r) for r in rows}
    if widths != {7}:
        raise ValueError(
            f"assembly 'beam.ions' rows must each be 7 values "
            f"[x,y,z,vx,vy,vz,tob]; found row widths {sorted(widths)}. "
            f"A short row would silently default a velocity or a birth "
            f"time, and the packet's internal time structure is the "
            f"quantity this instrument exists to preserve.")


def stage_births(doc, loaded_from=None):
    """The beam of a from_stage assembly with its packet generated: a copy
    of doc['beam'] carrying 'ions' (world-frame rows), 'mz_per_ion' and
    'ions_provenance'. The birth stage is built (build_run) with beam.n
    ions when the beam states one. loaded_from: the assembly's file, which
    the inline stage's relative files (a births file, STL meshes) resolve
    against, as load_assembly and the engine's assembly.load resolve
    them; None for an assembly given as text (they resolve against the
    working folder)."""
    beam = doc.get("beam") or {}
    stages = doc.get("stages") or []
    # BIRTHS COME FROM A STAGE'S OWN DECLARED SOURCE. This exists
    # because the alternative -- a
    # literal packet frozen at a seam -- silently DECOUPLES the
    # stages: the upstream stage's optics act on nothing, its knobs
    # move nothing, and every downstream number is conditional on one
    # fossilised realisation. A staged assembly once ran exactly that
    # way ("assembly flown" over a 2-record upstream leg); the
    # contract is that beam parameters from one field region are
    # transmitted faithfully into the next -- ALL of them,
    # produced by flight, not asserted.
    #
    # Generated through the stage's own build (same births
    # path as flying that stage alone), then mapped through the
    # stage's pose into the world frame -- one transform, the same
    # one the flight uses (one authority).
    _nm = beam["from_stage"]
    _cand = [st for st in stages if st.get("name") == _nm]
    if not _cand:
        raise ValueError(
            f"beam.from_stage = {_nm!r}, but the assembly's stages "
            f"are {[st.get('name') for st in stages]}")
    _spec = load_any_spec(json.dumps(_cand[0]["spec"]))
    if loaded_from is not None:
        _spec._loaded_from = str(loaded_from)
    if int(beam.get("n") or 0) > 0:
        _spec.source.n_ions = int(beam["n"])
    _model, _fly_fn, _cols, _births = build_run(_spec)
    # BIRTHS ARE POSITIONAL [x,y,z,vx,vy,vz,tob] ROWS. `_cols` names
    # the TRAJECTORY record columns (t first), not the births --
    # mapping births by those names shifted every quantity by one
    # column, and the packet came out centred at the y-box instead of
    # the storage gap. Caught by the smoke run's birth extents, not
    # by reading.
    import numpy as _np
    _ba = _np.asarray(_births, dtype=float)
    if _ba.ndim != 2 or _ba.shape[1] < 6:
        raise ValueError(
            f"stage {_nm!r} births have shape {_ba.shape}; expected "
            f"rows of [x,y,z,vx,vy,vz,(tob)]")
    _pose = _pose_from(_cand[0].get("pose"))
    _ox, _oy, _oz = (list(_pose.offset_mm) + [0.0, 0.0, 0.0])[:3]
    # ROTATION IMPLEMENTED (mixed-geometry assemblies; supersedes
    # the earlier refusal). Births are generated in the stage's
    # LOCAL frame, and a posed stage's local frame lands in the world
    # as world = R @ local + t — positions AND velocities, the exact
    # transform the flight applies at every handoff (Pose.
    # local_to_world), so the packet is born where the stage is.
    # Time-of-birth is frame-invariant. Zero-rotation stages take
    # R = I and reproduce the previous offset-only arithmetic
    # bit-for-bit.
    _R = _pose.R()
    # build_run's births are in the stage's DECK frame; the pose places
    # its region frame, so the deck shift (a 3-D stage's declared origin,
    # stage_frame_shift_mm) comes off first. Taking the deck frame as the
    # region frame bore a signed-origin 3-D birth stage's packet
    # origin_mm away, mostly outside its solved domain.
    _shift = np.asarray(stage_frame_shift_mm(_spec), float)
    beam = dict(beam)
    _rows = []
    for b in _ba:
        _p = _R @ (np.array([float(b[0]), float(b[1]), float(b[2])])
                   - _shift)
        _v = _R @ np.array([float(b[3]), float(b[4]), float(b[5])])
        _rows.append([_p[0] + _ox, _p[1] + _oy, _p[2] + _oz,
                      _v[0], _v[1], _v[2],
                      float(b[6]) if _ba.shape[1] > 6 else 0.0])
    beam["ions"] = _rows
    from ion_gym.physics.sim_build import mz_of
    beam["mz_per_ion"] = [float(mz_of(_spec, _i))
                          for _i in range(len(_rows))]
    beam["ions_provenance"] = {
        "from_stage": _nm, "n": len(beam["ions"]),
        "note": "generated at load from the stage's declared source; "
                "posed through the stage's full pose (rotation "
                "included); not a literal packet"}
    return beam


def load_assembly(path):
    """Load an instrument.json, SOLVE each stage's INLINE spec, and return
    (regions, beam). regions is the list for fly_staged; beam is the
    initial ion state dict {mz, p0_mm, v0_mm_us, tob_us}.

    GEOMETRY IS INLINE, NEVER A PATH. One file is the
    instrument. A stage that names an external spec file makes the
    assembly a manifest rather than an artifact: the pair can drift, the
    zip can carry one without the other, and a reader cannot tell what was
    flown from what is in front of them. This module therefore REFUSES a
    path-valued `spec` rather than silently supporting both.
    """
    apath = Path(path)
    doc = json.loads(apath.read_text(encoding="utf-8"))
    # every refusal that needs no solve comes first, before any stage is
    # solved (check_assembly)
    regions = []
    for st, raw in check_assembly(doc, apath):
        spec = load_any_spec(json.dumps(raw))
        # An inline spec has no file of its own, so anything it resolves
        # relative to one (STL meshes) has to resolve against the assembly
        # instead. Stated rather than left to fail deep in the builder.
        spec._loaded_from = str(apath)
        model, _fly, _cols, _births = build_run(spec)
        regions.append(stage_region(st, spec,
                                    stage_fields(st["name"], spec, model)))
    beam = doc.get("beam") or {}
    if "from_stage" in beam:
        beam = stage_births(doc, loaded_from=apath)
        check_beam_rows(beam["ions"])
    return regions, beam


def fly_assembly(path, check_seams=True):
    """Convenience: load an assembly and fly its beam through it. Returns
    the fly_staged result dict."""
    from ion_gym.physics.staged_flight import fly_staged
    regions, beam = load_assembly(path)
    if "ions" in beam:
        return fly_packet(regions, beam, check_seams=check_seams)
    return fly_staged(regions, beam["mz"], beam["p0_mm"], beam["v0_mm_us"],
                      tob_us=float(beam.get("tob_us", 0.0)),
                      check_seams=check_seams)


# How a stage ended for an ion that did not go on, by the region's kind,
# in the words the packet's loss reasons use (fly_packet).
END_KIND_WORDS = {0: "hit metal", 1: "left the solve box", 2: "timed out",
                  3: "crossed a bound",
                  5: "splat on a station aperture plate",
                  7: "stopped on a station impact plane"}


def stage_counts(per_ion, stage_names):
    """Per stage, over the WHOLE packet (fly_packet's per_ion records):
    the ions that entered it, were handed on across its seam, were
    detected in it, and ended in it by kind (END_KIND_WORDS keys); and the
    ions lost at birth (born in metal or outside the domain), which
    entered no stage. Every ion is counted once: n = lost_at_birth + the
    detected and ended counts of every stage. Refuses a record whose stage
    is not one of stage_names, or whose stage count does not match its
    place (stages are entered in flight order)."""
    rows = [dict(stage=nm, entered=0, handed_on=0, detected=0, ended={})
            for nm in stage_names]
    index = {nm: k for k, nm in enumerate(stage_names)}
    lost_at_birth = 0
    for r in per_ion:
        if not r["stages_entered"]:
            lost_at_birth += 1
            continue
        k_last = index.get(r["stage"])
        if k_last is None or r["stages_entered"] != k_last + 1:
            raise ValueError(
                f"ion {r.get('i')}: ended in stage {r['stage']!r} after "
                f"entering {r['stages_entered']} stage(s); the stages in "
                f"flight order are {list(stage_names)}")
        for k in range(k_last + 1):
            rows[k]["entered"] += 1
        for k in range(k_last):
            rows[k]["handed_on"] += 1
        if r["arrived"]:
            rows[k_last]["detected"] += 1
        else:
            kind = int(r["end_kind"])
            ended = rows[k_last]["ended"]
            ended[kind] = ended.get(kind, 0) + 1
    return dict(stages=rows, lost_at_birth=lost_at_birth)


def _ion_stages(res):
    """Where one flown ion ended, from its fly_staged result: the stage it
    was last in, how many stages it entered, and how that stage ended for
    it (the region's kind: 0 hit metal, 1 left the solve box, 2 timed out,
    3 crossed a bound or the seam, 5 a station aperture plate, 7 a
    station impact plane; a detected
    ion's record says so itself, and its kind is the kernel's own end),
    so a per-stage count needs no second reading of the fate text."""
    rg = res["regions"]
    if not rg:
        return dict(stage=None, stages_entered=0, end_kind=None)
    return dict(stage=rg[-1]["name"], stages_entered=len(rg),
                end_kind=int(rg[-1]["kind"]))


def fly_packet(regions, beam, *, check_seams=True, tracker=None,
               keep_traces=0, seed=None):
    """Fly an ENSEMBLE through a staged assembly and report its statistics.

    seed: the packet's base seed (collisions and any other per-ion random
    draw); None takes beam["seed"], and a beam without one uses base 0,
    the seeds packets always flew with (packet_ion_seed). Each repeat of a
    gas packet with the same base is identical; pass another base for an
    independent repeat. The base used is returned as out["seed"].

    Resolution is a property of a packet, not of an ion. A single-ion
    staged flight can prove the seams are sane and the geometry connects,
    but it cannot produce an R at all: R = T / (2 dT) needs a spread, and
    one ion has none. This is the entry point that makes a staged assembly
    comparable against a known answer.

    IONS THAT DO NOT ARRIVE ARE REPORTED, NOT DROPPED. A packet that loses
    thirty ions and reports a beautiful FWHM on the survivors is the
    classic way an instrument looks better than it is -- the lost ions are
    usually the ones with the extreme initial conditions, so discarding
    them silently narrows exactly the distribution being measured. Losses
    are counted, their reasons tallied, and the caller gets both.

    The seam preflight runs ONCE, not per ion: seams are a property of the
    geometry and the solve, and re-checking them 200 times would only
    reprint the same verdict.
    """
    import numpy as _np

    base_seed = seed if seed is not None else beam.get("seed")
    base_seed = 0 if base_seed is None else int(base_seed)
    mz = float(beam["mz"])
    rows = [[float(v) for v in r] for r in beam["ions"]]
    # PER-ION m/z (a 3-mass Ion-tab packet once flew every row
    # at the beam's single scalar mass). A from_stage beam carries
    # mz_per_ion generated by the SAME i//n_ions blocks convention the
    # single-stage flight uses (sim_build.mz_of — one authority); absent
    # (legacy docs, literal packets) every row flies at beam["mz"],
    # bit-identical to before. A wrong-length list is refused, not
    # truncated: a packet whose masses are misaligned by one block
    # mislabels every ion after the first.
    _mzs = beam.get("mz_per_ion")
    if _mzs is not None and len(_mzs) != len(rows):
        raise ValueError(
            f"beam.mz_per_ion has {len(_mzs)} entries for {len(rows)} "
            f"ions — the per-ion mass table must align with the packet "
            f"row for row.")
    def _mz_i(i):
        return float(_mzs[i]) if _mzs is not None else mz
    # Does ANY region declare a detector? If so, arrival means crossing
    # it, and a flight that ends without one has not measured anything.
    _has_detector = any(
        getattr(s, "kind", None) == "detect"
        for rg in regions for s in (rg.stations or []))
    arrivals, losses, per_ion = [], {}, []
    # WHICH ions get their path kept, for DRAWING only (keep_traces).
    # Evenly spaced across the packet, not the first N: the births table
    # is ordered, so the head of it is one corner of the distribution and
    # drawing only that would show a systematically unrepresentative
    # bundle -- narrow where the real packet is wide. A stride spans the
    # whole table. Statistics below are unaffected either way; they are
    # computed from every ion.
    _keep = max(0, int(keep_traces))
    n_rows = len(rows)
    if _keep >= n_rows:
        _keep_idx = set(range(n_rows))
    elif _keep > 0:
        _keep_idx = {int(round(i * (n_rows - 1) / (_keep - 1))) if _keep > 1
                     else 0 for i in range(_keep)}
    else:
        _keep_idx = set()
    traces = []
    it = rows if tracker is None else tracker(rows)
    for i, r in enumerate(it):
        x, y, z, vx, vy, vz, tob = r
        try:
            res = fly_staged(regions, _mz_i(i), (x, y, z), (vx, vy, vz),
                             tob_us=tob, seed=packet_ion_seed(base_seed, i),
                             check_seams=(check_seams and i == 0))
        except BirthInMetal as e:
            # A birth inside metal (or outside the solved domain) is a fact
            # about THIS ion: it is lost at birth, the user is WARNED, and
            # every other ion still flies. Its row carries
            # the birth point and the full diagnostic.
            from ion_gym.physics.birth_domain import BirthOutsideDomain
            why = (_BORN_OUTSIDE if isinstance(e, BirthOutsideDomain)
                   else _BORN_IN_METAL)
            print(f"[staged] WARNING: ion {i}: {why} -- {e}", flush=True)
            losses[why] = losses.get(why, 0) + 1
            per_ion.append(dict(i=i, arrived=False, why=why,
                                detail=str(e), mz=_mz_i(i),
                                x=float(x), y=float(y), z=float(z),
                                stage=None, stages_entered=0,
                                end_kind=None))
            continue
        except ValueError as e:
            # EVERY OTHER refusal is about the configuration, not the ion:
            # a seam the gate cannot evaluate, a kernel contract, an
            # unknown route, a charge/SDS/region refusal. It ABORTS the
            # packet with a warning. It used to be
            # tallied as a lost ion -- configuration errors mixed into
            # transmission -- and a seam refusal on ion 0 (the only ion
            # that runs the seam check) then let every other ion fly
            # unchecked while the packet reported statistics.
            msg = (f"staged packet ABORTED at ion {i} of {n_rows}: {e}")
            print(f"[staged] WARNING: {msg}", flush=True)
            raise ValueError(msg) from e
        fate = res.get("fate", "completed")
        # Kept BEFORE the fate branches below, and regardless of fate: a
        # lost ion's path is the most informative one to look at, and
        # collecting only survivors would draw a picture in which nothing
        # ever goes wrong. Coordinates are already world-frame.
        if i in _keep_idx:
            # TRUNCATED AT DETECTION. Detect stations are non-destructive
            # by design, so the kernel keeps integrating to
            # t_max and the raw trace runs well past the detector --
            # measured on a reference MRT, ~100 mm past the end of the
            # drift window. Drawing that tail invites the
            # reader to interpret travel that happened after the
            # measurement as part of it. The flight ENDS, for every
            # purpose this view serves, at the plane it was measured to.
            _rg_out = []
            for rg in res["regions"]:
                _t = np.asarray(rg["t_us"], float)
                _cut = rg.get("detected_t_us")
                _m = (_t <= float(_cut)) if _cut is not None else slice(None)
                # the speed is cut by the same mask as the positions (a
                # drawing channel: view.paths colors by it and derives the
                # kinetic energy from it with the ion's mass)
                _rg_out.append(dict(
                    name=rg["name"], x=np.asarray(rg["x"], float)[_m],
                    y=np.asarray(rg["y"], float)[_m],
                    z=np.asarray(rg["z"], float)[_m], t_us=_t[_m],
                    speed=np.asarray(rg["speed"], float)[_m],
                    kind=int(rg["kind"])))
            traces.append(dict(i=i, fate=fate, mz=_mz_i(i),
                               regions=_rg_out))
        # DETECTED IS THE ONLY TRANSMISSION: all you can say is how many
        # of the ions flown hit the detector.
        # `arrived` -- the field name kept for the record format -- means
        # DETECTED: the ion crossed a declared detector. Every other
        # ending is a reason it was not detected, never an arrival. That
        # includes a final region that simply ran to its end ("completed"):
        # this used to count as arrived when no detector was declared,
        # so an ion that hit metal or timed out in the last stage was
        # reported transmitted and its stop time fed T and R.
        det = res.get("detection")
        if fate != "detected" or det is None:
            why = fate
            if fate in ("completed", "detected"):
                # "completed" hides HOW the final stage ended; name it
                _k = int(res["regions"][-1]["kind"]) if res["regions"] \
                    else -1
                _end = END_KIND_WORDS.get(_k, f"kind {_k}")
                why = (f"declared detector never crossed (final stage "
                       f"{_end})" if _has_detector
                       else f"no detector declared (final stage {_end}; "
                            f"nothing measured it)")
            losses[why] = losses.get(why, 0) + 1
            per_ion.append(dict(i=i, arrived=False, why=why,
                                mz=_mz_i(i), **_ion_stages(res)))
            continue
        tof = float(res["tof_us"])
        arrivals.append(tof)
        per_ion.append(dict(i=i, arrived=True, tof_us=tof,
                            k=(int(det["k"]) if det else None),
                            # WHERE it landed, not just when. The impact
                            # cross-section is the detector face, and the
                            # crossing state is already interpolated by
                            # station_hits -- dropping it here and
                            # re-deriving it later would be a second
                            # interpolation convention.
                            station=(det.get("region") if det else None),
                            x=(det.get("x") if det else None),
                            y=(det.get("y") if det else None),
                            z=(det.get("z") if det else None),
                            # ...AND HOW FAST. station_hits
                            # interpolates vx/vy/vz at the crossing and
                            # this record threw them away, so speed and
                            # ke_ev were underivable for an assembly
                            # flight -- while the Analysis tab advertised
                            # both and, when they came back empty, blamed
                            # "lost ions" on a flight where every ion
                            # arrived. Keeping them costs three floats and
                            # is the SAME interpolated state the position
                            # above is taken from, by the argument already
                            # made there. mz travels too: ke_ev is
                            # meaningless without it, and re-reading it
                            # from the beam at analysis time would be a
                            # second source for one fact.
                            vx=(det.get("vx") if det else None),
                            vy=(det.get("vy") if det else None),
                            vz=(det.get("vz") if det else None),
                            mz=_mz_i(i),
                            t_us=tof, **_ion_stages(res)))

    n = len(rows)
    # n_arrived = DETECTED, n_lost = NOT detected, losses = the reasons
    # (names kept for the record format)
    out = dict(n=n, n_arrived=len(arrivals), n_lost=n - len(arrivals),
               losses=losses, per_ion=per_ion, seed=base_seed,
               detector_declared=bool(_has_detector),
               # A DRAWN subset, never the measured set. n_traced is
               # reported alongside n so a reader of this dict can never
               # mistake "50 paths shown" for "50 ions flown".
               traces=traces, n_traced=len(traces))
    if not _has_detector:
        # nothing measured these ions: no transmission, no T, no R
        out.update(T_us=float("nan"), fwhm_ns=float("nan"), R=float("nan"),
                   note=(f"no detector declared: {n} ions flown, none can "
                         f"be counted as transmitted. Declare a detect "
                         f"station to measure arrival."))
        return out
    if len(arrivals) < 2:
        # Refusing to compute is the honest outcome: an FWHM over fewer
        # than two arrivals is not a small sample, it is undefined.
        out.update(T_us=float(arrivals[0]) if arrivals else float("nan"),
                   fwhm_ns=float("nan"), R=float("nan"),
                   note=(f"only {len(arrivals)} of {n} ions were detected; "
                         f"a time spread is undefined below two."))
        return out
    if _mzs is not None and len(set(float(v) for v in _mzs)) > 1:
        # A time spread pooled ACROSS masses is not a resolution — the
        # separation between masses would masquerade as peak width. The
        # per-record mz travels on per_ion, so the stats card computes
        # honest per-m/z numbers; this headline refuses.
        out.update(T_us=float("nan"), fwhm_ns=float("nan"),
                   R=float("nan"),
                   note=(f"multi-mass packet "
                         f"({len(set(float(v) for v in _mzs))} masses) — "
                         f"per-mass statistics on the Stats card; a pooled "
                         f"R across masses is undefined."))
        return out
    if min(arrivals) == max(arrivals):
        # every arrival at one instant: the time is the arrival time; a
        # width needs times that differ (it read FWHM 0 and R infinite;
        # W4 ruling 10, extended to the packet headline)
        out.update(T_us=float(arrivals[0]), fwhm_ns=float("nan"),
                   R=float("nan"), note=f"{n} ions flown: {ONE_INSTANT}.")
        return out
    a = _np.asarray(arrivals)
    fwhm_ns = float(FWHM_PER_SIGMA * a.std() * 1e3)
    T_us = float(a.mean())
    out.update(T_us=T_us, fwhm_ns=fwhm_ns, R=T_us * 1e3 / (2.0 * fwhm_ns))
    return out
