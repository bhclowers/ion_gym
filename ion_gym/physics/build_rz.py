"""
ion_gym.build_rz
----------------
The cylindrical (r-z) native builder: a SimSpec with coords='rz' ->
rasterized electrode masks in the z-r half-plane -> bases solved by the
validated direct solver (solver2d.laplace_factor, exact sparse solve with
the correct (1/r) phi_r term and on-axis handling) -> field model +
fly_fn. No external solver anywhere in the run path.

Covers round-bore einzel, IMS drift tubes, and the axial-transport field
of rod systems — everything whose field is genuinely 2-D in (z, r). The
same voltage re-weighting and channel-recording as the planar/funnel
paths; the funnel's validated r-z tracer body is reused.

Geometry convention: in an rz spec, the geometry x-axis is the cylinder
AXIS (z), and the y-axis is RADIUS (r >= 0). Shapes are given in that
(z, r) plane in mm; an electrode that is a ring/tube is a rect in (z, r).
The on-axis mirror (r=0) is handled by the solver, not declared.
"""

import math

import numpy as np

from ion_gym.io.sim_spec import SimSpec, OPTIONAL_CHANNELS, BASE_CHANNELS
from ion_gym.physics.sim_build import generate_births
from ion_gym.physics.solver2d import laplace_factor
from ion_gym.physics.ionbench import build_field_aware
from ion_gym.physics.build_planar import electrode_mask   # shape rasterizer (shared)
from ion_gym.physics.waveform import K_SIN                 # channel kinds (shared)
from ion_gym.physics.symmetry import (verify_symmetry, verify_symmetry_shapes, reduction_summary,
                                      mirror_unfold, mirror_unfold_coords)
from ion_gym.physics.collision3d import (E_CHG, KG_AMU)
from ion_gym.physics.tracer_rz import _fly_rec_full   # THE r-z tracer
from ion_gym.physics.numba_rng import call_rng_preserved


_RZ_BASIS_CACHE = {}


def clear_memory_cache():
    """Drop the in-process basis cache (_RZ_BASIS_CACHE). The disk
    cache is separate (fa_cache.clear_all). Returns the number
    of entries dropped — a visible, reported clear, not a
    silent wipe."""
    n = len(_RZ_BASIS_CACHE)
    _RZ_BASIS_CACHE.clear()
    return n


def rz_is_cached(spec):
    """True if the r-z bases for this geometry are already solved and
    cached — in process OR on disk (a rebuild only re-weights — fast).
    Used by the UI to decide whether to show a solving spinner.  The disk
    probe is the same cheap meta.json existence check build_planar uses:
    no arrays are touched."""
    import os
    from ion_gym.io.paths import cache_root
    ckey = _geometry_key(spec)
    if ckey in _RZ_BASIS_CACHE:
        return True
    return os.path.exists(os.path.join(cache_root(), ckey, "meta.json"))


def _geometry_key(spec):
    """ONE SOURCE OF TRUTH: delegate to
    basis_cache.key — the same canonical, voltage-free key the disk cache
    and field_io use — so the in-memory and on-disk layers can never
    disagree about identity.  The retired local key already included
    is_grid; the canonical key is a superset: full
    electrode dicts minus voltage/name fields (is_grid included), grid
    extents, mm_per_gu, symmetry (whose `coords` distinguishes rz from
    planar), builder, and CACHE_FORMAT so a stored-format change
    invalidates what it invalidates."""
    from ion_gym.io import basis_cache
    return basis_cache.key(spec)


class RZModel:

    """Cylindrical field model on the z-r half-plane; defines the r-z
    model interface the viewer and driver share. Fields carry the r-z
    tracer's expected keys."""
    # Which principal planes this model HAS.  Declared, never sniffed.
    # An r-z model's plane is r-z.  It is NOT xy -- saying so was the bug.
    PLANES = ('rz',)
    # What potential_image() returns with NO argument: the DC potential.
    # The drive peak is rf_phase=pi/2 (each channel's own waveform at that
    # phase). Declared, never sniffed.
    POTENTIAL_IMAGE_DEFAULT = "dc"

    def __init__(self, A, ele, EzA, EuA, EzK, EuK, ch_kind, ch_om,
                 ch_ph, ch_duty, drives, u0, mm,
                 T_k, P_pa, sigma_m2, m_gas, spec, *,
                 tab_t=None, tab_v=None, tab_off=None):
        self.A = A
        from ion_gym.physics.raster2d import (el_masks_from_labels)
        # Named by the deck's own electrode names.
        self.el_masks = el_masks_from_labels(
            ele, getattr(spec.geometry, 'electrodes', None))
        self.ele = ele
        self.EzA, self.EuA = EzA, EuA
        # DRIVE CHANNELS (supersedes the single rf_V*sin*B fold):
        # EzK/EuK are (K, nz, 2nr-1) per-GROUP aware fields with the
        # group amplitude baked in; the kernel weights each with the
        # UNIT waveform (physics.waveform.wave_unit). `drives` keeps the
        # (folded potential, RFGroupSpec) pairs for display and export.
        self.EzK, self.EuK = EzK, EuK
        self.ch_kind = np.asarray(ch_kind, np.int64)
        self.ch_om = np.asarray(ch_om, np.float64)
        self.ch_ph = np.asarray(ch_ph, np.float64)
        self.ch_duty = np.asarray(ch_duty, np.float64)
        self.drives = drives
        self.chan_phi = [B0 for B0, _g in drives]
        self.u0 = u0
        self.mm_per_gu = mm
        # table channels' breakpoints (channel k: [tab_off[k],
        # tab_off[k+1])), as every kernel reads them; none: no tables
        K = len(drives)
        self.tab_t = (np.zeros(0, np.float64) if tab_t is None
                      else np.asarray(tab_t, np.float64))
        self.tab_v = (np.zeros(0, np.float64) if tab_v is None
                      else np.asarray(tab_v, np.float64))
        self.tab_off = (np.zeros(K + 1, np.int64) if tab_off is None
                        else np.asarray(tab_off, np.int64))
        if self.tab_off.shape != (K + 1,):
            raise ValueError(f"RZModel: tab_off has shape "
                             f"{self.tab_off.shape}; {K} channels need "
                             f"({K + 1},)")
        self.T_k, self.P_pa = T_k, P_pa
        self.sigma_m2, self.m_gas = sigma_m2, m_gas
        self.spec = spec

    @property
    def Bk(self):
        """Sin drives as (B_phi, freq_hz, phase_deg) — the planar-model
        surface pe_view keys RF presence on."""
        return [(B0, g.frequency_hz, g.phase_deg) for B0, g in self.drives
                if g.waveform == "sin"]

    def _w_at(self, k, t_us):
        """Unit waveform of channel k at lab time t_us: the kernel's own
        evaluator (physics.waveform.wave_unit), tables included."""
        from ion_gym.physics.waveform import wave_unit
        return float(wave_unit(
            int(self.ch_kind[k]), float(self.ch_om[k]), float(self.ch_ph[k]),
            float(self.ch_duty[k]), self.tab_t, self.tab_v,
            int(self.tab_off[k]), int(self.tab_off[k + 1]), float(t_us)))

    def _w_at_phase(self, k, phase_rad):
        """Unit waveform of channel k with its own clock at `phase_rad`
        (sin or square; wave_unit at unit frequency). A table has no
        phase, so a phase snapshot of one is refused by name."""
        from ion_gym.physics.waveform import K_TAB_HOLD, K_TAB_LIN, wave_unit
        kind = int(self.ch_kind[k])
        if kind in (K_TAB_HOLD, K_TAB_LIN):
            raise ValueError(
                f"drive group {self.drives[k][1].name!r} is a table: it has "
                f"no phase, so a drive snapshot at a phase cannot include "
                f"it. Use dc_surface or pe_surface at a lab time t_us.")
        return float(wave_unit(kind, 1.0, float(self.ch_ph[k]),
                               float(self.ch_duty[k]), self.tab_t,
                               self.tab_v, 0, 0, float(phase_rad)))

    def phi_at(self, t_us):
        """Instantaneous potential on the (folded, r >= 0) grid at LAB
        time t_us: A + sum_k w_k(t) B_k over every drive channel, tables
        included -- what the tracer integrates, as PlanarModel.phi_at."""
        P = self.A.copy()
        for k, B0 in enumerate(self.chan_phi):
            P = P + self._w_at(k, t_us) * B0
        return P

    # ---- plotting surfaces (mirrored to +-r), the shared r-z model API
    def extent(self):
        nz, nr = self.A.shape
        return np.arange(nz) * self.mm_per_gu, np.arange(nr) * self.mm_per_gu

    def has_drive(self):
        """True if this model carries any time-dependent drive. Declared
        by the model from its OWN data (`drives`, always set in __init__),
        never sniffed."""
        return bool(self.drives)

    def potential_image(self, rf_phase=None):
        """DC potential (rf_phase=None), or the drive snapshot with every
        channel's own waveform evaluated at `rf_phase` on its clock (the
        single-sin deck reproduces the old sin(phase)*rf_V*B exactly)."""
        z, r = self.extent()
        phi = self.A.copy()
        if rf_phase is not None:
            for k, B0 in enumerate(self.chan_phi):
                phi = phi + self._w_at_phase(k, float(rf_phase)) * B0
        r_full = mirror_unfold_coords(r)
        img = mirror_unfold(phi, 1)
        em = mirror_unfold(self.ele, 1)
        return z, r_full, img, em

    def pe_surface(self, mz=None, charge=1, plane="rz", t_us=0.0):
        """Effective (adiabatic) potential-energy landscape in eV: DC
        potential energy + the RF Dehmelt pseudopotential
        V_pseudo = q|E0|^2/(4 m Omega^2), per drive group by its
        resolved pe_mode, by the one coherent rule every route uses
        (physics.pseudopotential): sin groups quadrature-compose per
        frequency, squares at one frequency fold in- and anti-phase with
        the digital-trap harmonic factor pi^2/6, a pseudo table is
        refused; 'instant' drives (tables by default) add their real
        potential at t_us. Mass-dependent (heavier -> shallower
        well); valid in the adiabatic regime (Mathieu q ≲ ~0.4).
        Returns (z, r_full, PE_eV, em) mirrored to +-r like
        potential_image.

        The surface is dc_surface (the mass-independent part) plus the
        pseudopotential of mass `mz`; with mz=None it IS dc_surface, on
        every route."""
        # the aware fields EzB/EuB are on the UNFOLDED (+-r) grid (nz,
        # 2nr-1) and already in V/m; dc_surface is on that grid too, so the
        # pseudopotential adds on the unfolded grid directly
        z, r_full, img, em = self.dc_surface(charge=charge, plane=plane,
                                             t_us=t_us)
        if mz is None:
            return z, r_full, img, em
        from ion_gym.physics.pseudopotential import (PseudoChannel,
                                                     compose_pseudo_ev)
        # the r-z fields are E in V/m per channel, amplitude included; a
        # pseudo table is refused by the composition, as on every route
        channels = [PseudoChannel(
            name=g.name, waveform=g.waveform,
            omega=float(self.ch_om[k]) * 1e6, phase=float(self.ch_ph[k]),
            weight=1.0, fields=(self.EzK[k], self.EuK[k]),
            duty=float(self.ch_duty[k]))
            for k, (B0, g) in enumerate(self.drives)
            if g.resolved_pe_mode() == "pseudo"]

        def e0_sq(parts):
            out = None
            for ez, eu in parts:
                out = ez ** 2 + eu ** 2 if out is None \
                    else out + ez ** 2 + eu ** 2
            return out                                    # (V/m)^2

        u = compose_pseudo_ev(channels, e0_sq, mz, charge)
        return z, r_full, (img if u is None else img + u), em

    def dc_surface(self, charge=1, plane="rz", t_us=0.0):
        """The mass-independent potential energy in eV: charge * phi_DC
        plus every 'instant' drive's real potential at lab time t_us, on
        the +-r mirrored grid. No pseudopotential: that term needs the
        ion's mass and is pe_surface's. Returns (z, r_full, PE_eV, em)."""
        if plane not in self.PLANES:
            raise ValueError(
                f"{type(self).__name__} has no {plane!r} plane; it has "
                f"{self.PLANES}. (Declared capability -- not a signature sniff.)")
        z, r = self.extent()
        r_full = mirror_unfold_coords(r)
        img = charge * mirror_unfold(self.A, 1)
        for k, (B0, g) in enumerate(self.drives):
            if g.resolved_pe_mode() == "instant":
                # the slow-drive picture: the real potential at t_us
                # (tables too: a gate shows its pre- or post-switch state)
                w = self._w_at(k, t_us)
                img = img + charge * w * mirror_unfold(B0, 1)
        return z, r_full, img, mirror_unfold(self.ele, 1)

    def efield_magnitude(self):
        """Drive |E| at the sin-reference peak (V/m), matching the planar
        convention: sin channels at cos(phase) — the exact quadrature
        snapshot — squares at +1, tables at their largest-magnitude value.
        The single-sin deck reproduces the old rf_V * |grad B|
        bit-for-bit. A 0 Hz sin or square channel is the constant it
        states (waveform.zero_hz_static, snapshot_weight's rule): drawn at
        that value, as it is flown."""
        from ion_gym.physics.waveform import (K_TAB_HOLD, K_TAB_LIN,
                                              zero_hz_static)
        ez = np.zeros_like(self.EzA)
        eu = np.zeros_like(self.EuA)
        for k in range(len(self.chan_phi)):
            kind = int(self.ch_kind[k])
            static = zero_hz_static(kind, self.ch_om[k], self.ch_ph[k],
                                    self.ch_duty[k])
            if static is not None:
                w = static
            elif kind == K_SIN:
                w = math.cos(self.ch_ph[k])
            elif kind in (K_TAB_HOLD, K_TAB_LIN):
                tv = self.tab_v[int(self.tab_off[k]):int(self.tab_off[k + 1])]
                w = float(tv[np.argmax(np.abs(tv))]) if tv.size else 0.0
            else:
                w = 1.0
            ez = ez + w * self.EzK[k]
            eu = eu + w * self.EuK[k]
        return np.hypot(ez, eu)

    # ---- the field at a drive snapshot, on the stored half plane (the
    # field layer of the views; physics.waveform.snapshot_weight)
    # The deck axis that is axial: an r-z deck stores z in its x slot.
    AXIAL_AXIS = "x"

    def _snapshot_weights(self, snapshot):
        from ion_gym.physics.waveform import snapshot_weight
        return [snapshot_weight(self.ch_kind[k], self.ch_om[k],
                                self.ch_ph[k], self.ch_duty[k], snapshot,
                                g.name)
                for k, (_B, g) in enumerate(self.drives)]

    def potential_at_drive(self, snapshot):
        """The potential (V) on the stored half plane (nz, nr), r >= 0, at
        a drive snapshot: A (DC and every group's offset, folded in at
        assembly) plus each channel's potential (amplitude baked in) at its
        snapshot weight."""
        phi = np.asarray(self.A, float).copy()
        for w, B0 in zip(self._snapshot_weights(snapshot), self.chan_phi):
            if w:
                phi = phi + w * B0
        return phi

    def efield_at_drive(self, snapshot):
        """{deck axis: E component} in V/mm on the stored half plane (nz,
        nr), r >= 0, at a drive snapshot: the fields the kernel flies (EzA,
        EuA and each channel's EzK, EuK, V/m on the mirrored grid), weighted
        as potential_at_drive weights the potentials. 'x' is the axial
        component (z on screen), 'y' the radial one."""
        ez = np.asarray(self.EzA, float).copy()
        eu = np.asarray(self.EuA, float).copy()
        for k, w in enumerate(self._snapshot_weights(snapshot)):
            if w:
                ez = ez + w * self.EzK[k]
                eu = eu + w * self.EuK[k]
        r0 = self.A.shape[1] - 1          # the axis on the mirrored grid
        return {"x": ez[:, r0:] * 1e-3, "y": eu[:, r0:] * 1e-3}


def build_rz_model(spec: SimSpec, verbose=False, masks_override=None):
    """Rasterize + natively solve a cylindrical SimSpec. Bases cached by
    geometry (voltage change re-weights, no re-solve).

    masks_override: {index: (nz,nr) bool} — inject pre-voxelized electrode
    masks (imported geometry) instead of rasterizing from inline shapes. Skips
    the shape requirement and the shape-based symmetry verification (the
    masks are the ground truth)."""
    g = spec.geometry
    h = g.mm_per_gu
    # node-centred grid (see build_planar): n+1 nodes span
    # the declared extent INCLUSIVE — and the r axis finally gets a TRUE
    # r = 0 node (cell-centred sampling put the innermost node at h/2,
    # so the cylindrical axis itself was never on the grid).
    # THE counting function: round+1 == cells+1 for every
    # conforming deck (byte-identical grid); a non-conforming extent is
    # refused with the two nearest conforming extents instead of the
    # remainder being silently rounded away.
    from ion_gym.io.lattice import gu_nodes
    nz = gu_nodes(g.width_mm, h, axis="z",
                  what="width_mm axial extent")     # axis extent (z)
    nr = gu_nodes(g.height_mm, h, axis="r",
                  what="height_mm radial extent")   # radial extent (r)

    ckey = _geometry_key(spec)
    cached = None if masks_override is not None else _RZ_BASIS_CACHE.get(ckey)
    if cached is None and masks_override is None:
        # DISK TIER: the r-z builder was
        # the one memory-only builder, so its fields could not be saved or
        # survive a process (field_io's "cache-backed builders only"
        # refusal).  Same basis_cache pack/load as planar — a miss returns
        # (None, None), a bool-`ele` legacy entry is refused loudly inside
        # basis_cache.load, and a hit warms the in-process dict.
        from ion_gym.io import basis_cache
        dbases, dele = basis_cache.load(spec)
        if dbases is not None:
            cached = (dbases, dele)
            _RZ_BASIS_CACHE[ckey] = cached
            if verbose:
                print(f"rz bases: disk cache hit ({ckey})")
    if cached is not None:
        bases, ele = cached
        # ZERO-NODE RULE ON A CACHE HIT: checked on the solved bases (an
        # electrode with no nodes has an identically zero basis), so the
        # refusal does not depend on what the cache happens to hold.
        from ion_gym.physics.raster2d import (nodes_from_bases,
                                              refuse_empty_mask,
                                              refuse_shared_nodes)
        for _idx, _b in bases.items():
            refuse_empty_mask(g.electrodes[_idx - 1], np.asarray(_b) != 0,
                              route="rz builder (cache hit)", pitch_mm=h)
        refuse_shared_nodes(nodes_from_bases(bases, 1e4), g.electrodes,
                            route="rz builder (cache hit)", pitch_mm=h)
    else:
        if masks_override is not None:
            masks = {i: np.asarray(m, bool) for i, m in
                     masks_override.items()}
        else:
            # rasterize each electrode in the (z, r) plane. build_planar's
            # electrode_mask works on any (X, Y) meshgrid; here X=z, Y=r.
            # kernel frame — see build_planar's rasterizer note:
            # node i acts at i*h; sampling there makes the
            # effective metal equal the spec.
            zs = np.arange(nz) * h
            rs = np.arange(nr) * h
            from ion_gym.physics.raster2d import (plane_grid_views)
            Z, R = plane_grid_views(zs, rs, what="rz rasterizer")
            masks = {}
            for idx, el in enumerate(g.electrodes, start=1):
                if not el.shapes:
                    raise ValueError(
                        f"rz builder needs inline shapes; electrode "
                        f"{el.name!r} has none (STL rz path not wired)")
                masks[idx] = electrode_mask(el, Z, R)

            # declared symmetry: rz forbids y(=r) mirror; remaining
            # declarations are verified here before use. (The r=0 axis is
            # intrinsic to the cylindrical solver, not declared.)
            # Two tiers:
            # MIRROR planes are proven EXACTLY on the continuous shapes
            # (the mask check measures the raster's half-open
            # skin, not the geometry); TRANSLATIONAL planes keep the mask
            # check (no finite-shape witness exists for invariance).
            # Refusal semantics unchanged for both.
            sym = spec.geometry.symmetry.normalized()
            ok, report = verify_symmetry_shapes(
                sym, g.electrodes,
                {"x": g.width_mm, "y": g.height_mm})
            if not ok:
                bad = [d for a, k, o, d, sc in report if not o]
                raise ValueError("declared symmetry not satisfied — refusing "
                                 "to fold a false plane: " + "; ".join(bad))
            mok, mreport = verify_symmetry(sym, masks)
            tbad = [f"{a}:{k} ({f:.1%}, {sc})"
                    for a, k, o, f, sc in mreport
                    if not o and k == "translational"]
            if tbad:
                raise ValueError("declared symmetry not satisfied — refusing "
                                 "to fold a false plane: " + "; ".join(tbad))
            if verbose and (report or mreport):
                print("symmetry verified:", reduction_summary(sym))

        # THIN-ELECTRODE REFUSAL, the same rule as planar and 3-D: an
        # electrode no node lands in would be silently absent from the
        # solve. Checked on injected masks too, which are solved alike.
        from ion_gym.physics.raster2d import (refuse_empty_mask,
                                              refuse_shared_nodes)
        for idx, m in masks.items():
            refuse_empty_mask(g.electrodes[idx - 1], m, route="rz builder",
                              pitch_mm=h)
        # SHARED-NODE REFUSAL, the planar and 3-D rule: a node two
        # electrodes claim would hold the sum of their voltages.
        refuse_shared_nodes(masks, g.electrodes, route="rz builder",
                            pitch_mm=h)
        metal = np.zeros((nz, nr), bool)
        for m in masks.values():
            metal |= m
        # solve one basis per electrode: that electrode at 1e4 V, all
        # other metal at 0 — the fast-adjust bases. Direct sparse solve
        # (exact; no omega/convergence concerns).
        # FACTOR ONCE: every basis shares one matrix (same stencil,
        # same metal union; only the boundary VALUES differ), so the LU is
        # built once and each basis is a back-solve, as build_planar does.
        # This re-factored per basis. Measured on a toy 4-ring deck: A,
        # EzA and EuA bit-identical, build 4.4x faster.
        # open edges (z ends, r_max) reflect, as on every route; the axis
        # keeps its own on-axis stencil
        solve = laplace_factor(metal, h, symmetry="cylindrical",
                               edge_ghost="mirror")
        bases = {}
        for idx, m in masks.items():
            val = np.zeros((nz, nr))
            val[m] = 1e4
            phi = solve(val)
            bases[idx] = phi
            if verbose:
                print(f"basis {idx} ({g.electrodes[idx-1].name}): solved")
        # ele must carry INT16 LABELS, not a boolean mask.
        # A bool `ele` makes `ele == 1` true for EVERY conductor (True == 1)
        # and `ele == 3` true for none, so the PE view and the electrode
        # legend drape every electrode at electrode #1's voltage. This is the
        # identical defect that was root-caused in build_planar; build_rz was
        # never fixed. It does not corrupt the solve (the bases are built from
        # the per-electrode masks, not from `ele`) -- it corrupts DISPLAY,
        # which is exactly the class of bug that "display must equal solver
        # input" exists to forbid.
        # Bool consumers are unaffected: they test `ele > 0.5`.
        ele = np.zeros((nz, nr), np.int16)
        # is_grid TRANSPARENCY: an electrode declared
        # is_grid=True is a Dirichlet boundary for the SOLVE (it is in
        # `masks` above) but the ion flies THROUGH it — a mesh, a
        # reflectron entrance plane, a TOF source exit grid, a detector
        # face. It must stay OUT of the collide-mask `ele` (label 0) or
        # the ion dies on a boundary condition. This is the SAME fix
        # build_planar carries; build_rz never got it, so grids were walls
        # (found flying the reflectron TOF: 800 eV ions impactted on the
        # 0 V entrance grid instead of entering the mirror).
        for idx, m in masks.items():
            if getattr(g.electrodes[idx - 1], "is_grid", False):
                continue
            ele[m] = idx
        if masks_override is None:
            _RZ_BASIS_CACHE[ckey] = (bases, ele)
            # DISK PUBLISH: atomic
            # basis_cache.store — after this, save_field works for r-z
            # and the next process's build is a disk hit.  A failed
            # publish must not kill a successful solve, but it must be
            # SAID: a silent miss here re-solves forever and
            # save_field "mysteriously" refuses.
            try:
                from ion_gym.io import basis_cache
                basis_cache.store(spec, bases, ele)
            except OSError as e:
                print(f"rz bases: disk cache publish FAILED ({e}) — the "
                      f"solve is good but will not persist; save-field "
                      f"and cross-session reuse are unavailable until "
                      f"the cache directory is writable.")

    # assemble A (DC + drive offsets) + per-GROUP drive channels. DC and
    # drives are independent: every electrode's dc always applies; drive
    # membership is via EVERY named group (the first-group-only read and
    # the single signed-B fold were the defect this replaces). A
    # group's offset_v is a STATIC shift of its members (V(t) =
    # amplitude_v * w(t) + offset_v), so it folds into A exactly, for
    # every waveform kind and even when amplitude_v is 0.
    A = np.zeros((nz, nr))
    gmap = {gr.name: gr for gr in (g.rf_groups or [])}
    chan_B, chan_obj, chan_order = {}, {}, []
    # Every drive group is a channel, tables included (hold or linear, any
    # number of breakpoints): V(t) = dc + amp * w(t) + offset_v with w the
    # unit waveform (physics.waveform.wave_unit, the planar and 3-D
    # evaluator). A step table [t0, tau] -> [v0, v1] is a gate: w = v0
    # before tau and v1 from tau on. (This route once carried a separate
    # single-step gate channel and refused every other table.)
    for idx, el in enumerate(g.electrodes, start=1):
        fa = bases[idx] / 1e4
        # dc_effective, not el.dc: add-mode (float) DC groups contribute
        # here; set-mode ladders were already resolved into el.dc
        A = A + spec.dc_effective(el) * fa
        for gname in el.group_names():
            if gname not in gmap:
                raise ValueError(
                    f"electrode {el.name!r} names drive group {gname!r} "
                    f"not in geometry.rf_groups ({sorted(gmap)})")
            drv = gmap[gname]
            drv.validate()
            off = float(getattr(drv, "offset_v", 0.0))
            if off:
                A = A + off * fa
            if drv.amplitude_v == 0.0:
                continue
            if drv.name not in chan_B:
                chan_B[drv.name] = np.zeros((nz, nr))
                chan_obj[drv.name] = drv
                chan_order.append(drv.name)
            # amplitude BAKED into the channel potential; the kernel's
            # w(t) is the UNIT waveform (frequency 0 is NOT skipped —
            # sin/square at 0 Hz are constants the kernel evaluates;
            # table values are the unit waveform too)
            chan_B[drv.name] += drv.amplitude_v * fa
    drives = [(chan_B[n], chan_obj[n]) for n in chan_order]

    Z_mm = np.arange(nz) * h
    U_mm = np.arange(nr) * h
    # the solve's fixed nodes (every electrode, is_grid included), read
    # from the bases on both paths (a node is fixed in exactly the basis
    # that holds it at 1e4 V): at a fixed edge node the normal field is
    # the one-sided difference, at a free one the open edge makes it 0
    from ion_gym.physics.raster2d import nodes_from_bases as _nfb
    fixed = np.zeros((nz, nr), bool)
    for _m in _nfb(bases, 1e4).values():
        fixed |= _m
    _, Ue, EzA, EuA = build_field_aware(Z_mm, U_mm, A, ele,
                                        symmetry="cylindrical", fixed=fixed)
    EzK_l, EuK_l = [], []
    for B0, _drv in drives:
        _, _, Ez_k, Eu_k = build_field_aware(Z_mm, U_mm, B0, ele,
                                             symmetry="cylindrical",
                                             fixed=fixed)
        EzK_l.append(Ez_k)
        EuK_l.append(Eu_k)
    EzK = (np.ascontiguousarray(np.stack(EzK_l)) if EzK_l
           else np.zeros((0,) + EzA.shape))
    EuK = (np.ascontiguousarray(np.stack(EuK_l)) if EuK_l
           else np.zeros((0,) + EuA.shape))
    from ion_gym.physics.waveform import group_kind, group_om
    ch_kind = np.array([group_kind(d) for _B, d in drives], np.int64)
    ch_om = np.array([group_om(d) for _B, d in drives], np.float64)
    ch_ph = np.array([math.radians(d.phase_deg) for _B, d in drives],
                     np.float64)
    ch_duty = np.array([float(d.duty) for _B, d in drives], np.float64)
    # the channels' breakpoints, packed as every kernel reads them: a
    # channel's table is the [tab_off[k], tab_off[k+1]) slice
    tab_t, tab_v, tab_off = [], [], [0]
    for _B, d in drives:
        if d.waveform == "table":
            tab_t += [float(t) for t in d.table_t_us]
            tab_v += [float(v) for v in d.table_v]
        tab_off.append(len(tab_t))
    col = spec.collisions
    from ion_gym.physics.collision3d import gas_kernel_scalars
    return RZModel(A, ele, EzA, EuA, EzK, EuK, ch_kind, ch_om, ch_ph,
                   ch_duty, drives, Ue[0], h,
                   col.T_k, col.P_pa, col.sigma_m2,
                   gas_kernel_scalars(col)["m_gas"], spec,
                   tab_t=np.array(tab_t, np.float64),
                   tab_v=np.array(tab_v, np.float64),
                   tab_off=np.array(tab_off, np.int64))


def unsupported_drive_features(spec):
    """Declared drive features the r-z kernel does NOT apply: NONE.
    The kernel flies per-group channels — every sin, square and table
    (hold or linear) group at its own amplitude, frequency, phase, duty
    and breakpoints, with offset_v folded into the static field and
    multi-group membership honoured, through the one waveform evaluator
    (physics.waveform). Kept as the route's contract statement for the
    field export door."""
    return []


def make_rz_fly_fn(model: RZModel, births, spec: SimSpec, verbose=False):
    """(fly_fn, col_names) reusing the funnel's validated r-z tracer.
    ele mask is mirror-extended (funnel convention)."""
    # The r-z kernel produces exactly these optional channels, in
    # OPTIONAL_CHANNELS order. A requested channel outside this set
    # (Cartesian e_x/e_y/e_z, ke_x/y/z) used to be silently allocated as
    # an UNWRITTEN column of np.empty garbage: col_names listed it, the
    # kernel never wrote it. Refuse with the name instead.
    rz_channels = ("speed", "ke_ev", "ke_x", "ke_y", "ke_z", "e_field",
                   "e_axial", "e_radial", "radius", "n_col", "path_mm",
                   "e_axial_tint", "ke_tint")
    if getattr(spec, "transporter", None) is not None:
        raise ValueError("the r-z route does not implement the periodic "
                         "transporter; remove the "
                         "'transporter' block or fly a 3-D shapes route")

    unsupported = [c for c in spec.integration.record_channels
                   if c not in rz_channels]
    if unsupported:
        raise ValueError(
            f"r-z tracer cannot record channel(s) {unsupported}; the r-z "
            f"kernel produces {list(rz_channels)}. (The kernel state is "
            f"full 3-D Cartesian, so ke_x/ke_y/ke_z ARE available; "
            f"the FIELD, however, is solved as (axial, "
            f"radial) on the half-plane, so e_x/e_y/e_z are not "
            f"produced -- record e_axial/e_radial instead.)")
    chans = [c for c in OPTIONAL_CHANNELS
             if c in spec.integration.record_channels]
    col_names = BASE_CHANNELS + chans
    # the per-ion mass/accel are chosen inside fly_fn so a single run can
    # mix species (an empty mz_list is refused by SimSpec.validate)
    # GAS through the one authority: the same scalars every
    # route takes; vacuum gives P = 0 (collisionless) and inert thermal
    # placeholders. Values are identical to the old inline derivation,
    # so hard-sphere flights are bit-identical.
    from ion_gym.physics.collision3d import (gas_kernel_scalars,
                                             resolve_collisions)
    from ion_gym.physics.ccs import ion_sigma_m2   # per-ion sigma
    from ion_gym.physics.sds import (sds_active, sds_ion_params,
                                     jump_statistics, blank_collision_channel)
    col = spec.collisions
    g = gas_kernel_scalars(col)
    mg, T, P = g["m_gas"], g["T_k"], g["P_pa"]
    c_star, c_bar, sig1d = g["c_star"], g["c_bar"], g["sig1d"]
    # SDS on r-z (implemented, not refused).
    # sds_active refuses an unknown model name.
    sds_on = sds_active(col)
    sds_stats = (jump_statistics() if sds_on
                 else np.zeros((5, 1002)))   # typed placeholder, unread
    # the declared gas flow (mm/us, x axial on this route) for HS AND SDS:
    # it reached the kernel only under SDS, so hard-sphere r-z flew a
    # declared flow as still gas (it is modelled now)
    from ion_gym.physics.collision3d import gas_flow
    vg = list(gas_flow(col))
    ee = mirror_unfold(model.ele, 1).astype(np.float64)
    # r-z tracer flag order == rz_channels order (13 flags; the tuple is
    # built from THIS local registry, never the global one -- the planar
    # route's global-registry flag bug is the cautionary tale).
    f13 = tuple(c in chans for c in rz_channels)
    # ion charge state (SourceSpec.charge, signed integer): the kernel's
    # acceleration scale is q/m, and mz_list carries the ion MASS in Da
    # (node-centred convention, same as the SDS route: fly3d_sds(mz, charge)).
    # Previously the r-z route silently flew every ion at |z| = 1.
    q_e = int(spec.source.charge)
    if q_e == 0:
        raise ValueError("source.charge = 0: an uncharged ion has no "
                         "electric acceleration; state the charge state.")

    dt = spec.integration.dt_ns * 1e-3
    _bf, _bv = spec.bounds.as_tuple()
    bnd_on = np.array(_bf, np.bool_)
    bnd_val = np.array(_bv, np.float64)

    # STATION PLANES for the kernel, from the ONE shared builder. This
    # route flies the frame the deck is authored in (no anchor offset —
    # bounds go in raw, just above), so the offset is zeros. The kernel
    # carries the full (y, z) transverse state, so windows are the same
    # rectangles every other route evaluates.
    from ion_gym.physics.stations import station_planes as _st_planes
    _AXCOL = {"x": 0, "y": 1, "z": 2}
    _pl = _st_planes(spec, (0.0, 0.0, 0.0))
    pl_col = np.array([_AXCOL[p[0]] for p in _pl], np.int64)
    pl_val = np.array([p[1] for p in _pl], np.float64)
    pl_sgn = np.array([p[2] for p in _pl], np.float64)
    pl_w = (np.array([list(p[3]) for p in _pl], np.float64)
            if _pl else np.empty((0, 4), np.float64))
    pl_kind = np.array([p[4] for p in _pl], np.int64)

    # DRIFT EXTENSION: residual |E| on each OPEN boundary face,
    # measured ONCE per model (the guard input). Component magnitudes
    # are worst-case bounds: static A exactly, every drive channel at
    # its worst-case gain -- |w| <= 1 for sin/square, max|table| for
    # table channels (amplitude is baked into the channel), the planar
    # route's rule.
    from ion_gym.physics.drift_extension import (edge_field_max,
                                                 extend_ballistic)
    _tabmax = float(np.max(np.abs(model.tab_v))) if model.tab_v.size \
        else 1.0
    _chw = [(_tabmax if int(k) in (3, 4) else 1.0) for k in model.ch_kind]
    _ez_c = [(model.EzA, 1.0)] \
        + [(model.EzK[_k], _chw[_k]) for _k in range(model.EzK.shape[0])]
    _eu_c = [(model.EuA, 1.0)] \
        + [(model.EuK[_k], _chw[_k]) for _k in range(model.EuK.shape[0])]
    # edge_field_max is unit-passthrough and its consumer contract is
    # V/mm (extend_ballistic's edge_e_vpermm vs EDGE_FIELD_MAX_V_PER_MM);
    # the r-z basis arrays are V/m, so convert here (unconverted, the
    # guard saw 1000x and over-refused).
    _edge_e = {"x_lo": 1e-3 * edge_field_max([_ez_c, _eu_c], 0, "lo"),
               "x_hi": 1e-3 * edge_field_max([_ez_c, _eu_c], 0, "hi"),
               "r_hi": 1e-3 * edge_field_max([_ez_c, _eu_c], 1, "hi")}
    _nx_gu = model.EzA.shape[0]
    # seed policy resolved ONCE per run (the births' base), as on 3-D
    from ion_gym.physics.ion_envelope import run_seed_base
    _seed_base = run_seed_base(spec, verbose=verbose)

    def fly_fn(i):
        b = births[i]
        from ion_gym.physics.raster2d import (refuse_birth_in_metal,
                                              BirthInMetal)
        _r = math.hypot(b[1], b[2])
        try:
            from ion_gym.physics.birth_domain import refuse_birth_outside
            refuse_birth_outside(
                model.ele.shape, (b[0] / model.mm_per_gu,
                                  _r / model.mm_per_gu),
                ("x", "r"), model.mm_per_gu, f"ion {i} ",
                f"(x={b[0]:.3f}, r={_r:.3f}) mm")
            refuse_birth_in_metal(
                model.ele, b[0] / model.mm_per_gu, _r / model.mm_per_gu,
                model.mm_per_gu, spec, i,
                f"(x={b[0]:.3f}, r={_r:.3f}) mm")
        except BirthInMetal as e:
            # splat at birth + warning; the other ions fly (the one rule,
            # ion_envelope.birth_splat). r-z flies the authored frame.
            from ion_gym.physics.ion_envelope import per_ion, birth_splat
            return birth_splat(e, col_names=col_names, birth=b,
                               mz=per_ion(spec, i).mz, label=f"ion {i}")
        # per-ion mass + seed from THE envelope:
        # one derivation for every route — mz via mz_of (contiguous
        # blocks, matching births) and
        # the reproducibility seed. Both the acceleration scaling and
        # the recorded KE depend on mass.
        from ion_gym.physics.ion_envelope import per_ion
        env = per_ion(spec, i, seed_base=_seed_base)
        m_i = env.mz
        acc_i = q_e * E_CHG / (m_i * KG_AMU)
        # SDS per ion: this ion's mass and real charge (ion_params damps
        # with abs(z); the force above carries the sign)
        if sds_on:
            _sp = sds_ion_params(col, m_i, q_e)
            _sds = (_sp["damping"], _sp["mfp_mm"], _sp["V_mm_us"],
                    _sp["log_mr_ratio"])
        else:
            _sds = (0.0, 0.0, 0.0, 0.0)
        # Size the record buffer to the ACTUAL number of records the run
        # will produce (t_max / dt / rec_every) + margin, capped for memory.
        # A fixed buffer truncated the trajectory when it filled, and the
        # final endpoint written afterward drew a straight line to the end —
        # which LOOKED like ions streaming through without colliding
        # (physics was fine; only the recording was clipped). +8 covers the
        # row-0 write, the final-row write, and rounding.
        n_rows = int(spec.integration.t_max_us / dt
                     / max(spec.integration.rec_every, 1)) + 8
        n_rows = min(max(n_rows, 16), 4_000_000)
        rec = np.empty((n_rows, len(col_names)))
        n, kind, ncol, _bface = call_rng_preserved(_fly_rec_full,
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], m_i,
            model.EzA, model.EuA, model.EzK, model.EuK,
            model.ch_kind, model.ch_om, model.ch_ph, model.ch_duty,
            model.tab_t, model.tab_v, model.tab_off, ee, model.u0,
            model.mm_per_gu, acc_i, dt,
            spec.integration.t_max_us, T, P,
            ion_sigma_m2(resolve_collisions(col), m_i, q_e), c_star,
            c_bar, sig1d, mg,
            sds_on, *_sds, sds_stats, vg[0], vg[1], vg[2],
            rec, spec.integration.rec_every,
            env.seed, *f13, bnd_on, bnd_val,
            pl_col, pl_val, pl_sgn, pl_w, pl_kind)
        traj = rec[:n].copy()
        if sds_on:
            # the collision-count rule (sds.SDS_NO_COLLISION_COUNT)
            blank_collision_channel(traj, col_names)
        # Honor declared downstream bounds/stations by exact
        # ballistic algebra when the flight left the solved domain.
        # Escape-face classification mirrors the kernel's own
        # termination tests; the r-z radius convention (sqrt(y^2+z^2))
        # is supplied HERE, where the route owns it.
        if kind == 1:
            _xe = float(traj[-1, 1])
            if _xe < 0.0:
                _fk, _fn = "x_lo", "x low (axial entrance)"
            elif _xe / model.mm_per_gu > _nx_gu - 1:
                _fk, _fn = "x_hi", "x high (axial exit)"
            else:
                _fk, _fn = "r_hi", "radial edge"
            # face map, r-z convention (BoundsSpec: x is the axis, y the
            # radius): x_lo/x_hi -> axis 0; the radial edge -> axis 1 hi.
            _fa, _fs = {"x_lo": (0, "lo"), "x_hi": (0, "hi"),
                        "r_hi": (1, "hi")}[_fk]
            traj, kind, _ext = extend_ballistic(
                traj, col_names, kind, spec,
                edge_e_vpermm=_edge_e[_fk], face_axis=_fa, face_side=_fs,
                edge_face=_fn,
                derived={"radius": lambda prev, row, idx, dt:
                         math.hypot(row[idx["y"]], row[idx["z"]])},
                label=f"ion {i}")
        from ion_gym.io.records import TrajRecord
        end = TrajRecord(traj, col_names).row(-1)
        from ion_gym.physics.ion_envelope import make_summary
        summary = make_summary(
            kind=kind, tof=float(end["t"]), mz=env.mz,
            x_end=float(end["x"]), y_end=float(end["y"]),
            z_end=float(end["z"]),
            r_end=float(math.hypot(end["y"], end["z"])),
            n_col=None if sds_on else ncol)
        return traj, summary
    return fly_fn, col_names


def rz_fly_fields(model: "RZModel", spec: SimSpec):
    """The staged-assembly pack for an r-z region.

    A staged assembly must fly an ARBITRARY state through an
    already-solved region, which `fly_fn` cannot do -- it closes over
    this spec's own births by index. This gathers exactly what
    `_fly_rec_full` needs, so a gas cell or ion guide can be a STAGE of
    an instrument rather than a separate study.

    Route-tagged, not converted. An r-z solve is a half-plane (axial,
    radial) field with full 3-D Cartesian ion state; it is not a
    degenerate 3-D grid and must not be revolved into one to join an
    assembly. The consumer dispatches on `route`.

    GAS IS NOT IN THIS PACK. Gas belongs to the STAGE, not to a
    geometry class -- a drift cell may be r-z and an ion guide planar,
    and either can be gas-filled. `Region.gas` already carries it for
    every route, resolved from the stage's own `spec.collisions` with an
    explicit vacuum override. Duplicating it here would be a second
    authority that drifts from the first, and the drift would be silent:
    a stage flown at the wrong pressure still completes and still
    reports a plausible number.

    CHARGE IS NOT IN THIS PACK either, for the same reason: it is the
    ion's, and `Region.charge` carries it on every route (this pack once
    held it, read with a silent default of 1, while the planar and 3-D
    packs had none).
    """
    return dict(
        route="rz",
        EzA=model.EzA, EuA=model.EuA, EzK=model.EzK, EuK=model.EuK,
        ch_kind=model.ch_kind, ch_om=model.ch_om, ch_ph=model.ch_ph,
        ch_duty=model.ch_duty,
        tab_t=model.tab_t, tab_v=model.tab_v, tab_off=model.tab_off,
        ele=mirror_unfold(model.ele, 1).astype(np.float64),
        u0=model.u0, h_mm=model.mm_per_gu,
    )


def build_rz_run(spec: SimSpec, verbose=False):
    """SimSpec (rz) -> (model, fly_fn, col_names, births). Independent."""
    model = build_rz_model(spec, verbose=verbose)
    births = generate_births(spec)
    fly_fn, cols = make_rz_fly_fn(model, births, spec, verbose=verbose)
    model.fly_fields = rz_fly_fields(model, spec)
    return model, fly_fn, cols, births
