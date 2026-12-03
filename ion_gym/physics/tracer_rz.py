"""
ion_gym.tracer_rz
-----------------
THE r-z tracer — the collision-validated recording kernel every native
cylindrical flight uses: round einzel, IMS drift tube, funnel, the
reflectron TOF assembly. Relocated VERBATIM from a retired
device-named module: a device-named module hosting the universal r-z
tracer was a naming lie; the kernel itself was never funnel-specific.

Provenance carried with the move:
- Body identical to the validated collision kernel plus recording
  (that validation remains the physics gate).
- The impact fix lives here: nearest-node metal predicate
  (_metal_nn) + 40-step bisection backtrack to the impact surface, with
  r recomputed per candidate (the radial coordinate is nonlinear in
  the interpolant).
- Coordinates: x is the axis (mm); the field is 2-D cylindrical on the
  half-plane, so a 3-D ion at (x,y,z) samples radius r = hypot(y,z).
- Recorded E-field is the RAW field (V/mm, the quantity external tools
  reports); the tracer's internal 1e-9*acc scaling is undone at write.

Consumer: build_rz (every native r-z flight). The interim funnel
build half that also flew this kernel is retired.
"""

import math

import numpy as np
from numba import njit

from ion_gym.physics.collision3d import hs_collision_step
from ion_gym.physics.interp import _bilin
from ion_gym.physics.raster2d import (_metal_nn)
from ion_gym.physics.waveform import wave_unit   # THE waveform, every kernel
from ion_gym.physics.kinematics import ke_ev

# The kernel's KE channels and KE integral are the package's one
# conversion, compiled from the same Python source (kinematics stays free
# of numba for io and viz).
_ke_ev = njit(cache=True, inline="always")(ke_ev)
from ion_gym.physics.sds import sds_coefficients, sds_midpoint, sds_step


@njit(cache=True, nogil=True)
def _write_row(rec, k, t, x, y, z, vx, vy, vz, ez, er, ncol, m_ion, path,
               eat, ket,
               cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, crad, cncol, cpath, ceat, cket):
    """Write base kinematics + selected optional channels into rec[k].
    Column layout: [t,x,y,z,vx,vy,vz] then the enabled optional channels
    in OPTIONAL_CHANNELS order (speed, ke_ev, e_field, e_axial, e_radial,
    radius, n_col, path_mm, e_axial_tint, ke_tint). Flags cs..cket select
    them; disabled ones are simply not advanced past (caller sized rec to
    the enabled count). `path` (mm), `eat` (V/mm us) and `ket` (eV us)
    are cumulative kernel accumulators: arc length, integral of the RAW
    axial field over time, integral of kinetic energy over time."""
    rec[k, 0] = t
    rec[k, 1] = x
    rec[k, 2] = y
    rec[k, 3] = z
    rec[k, 4] = vx
    rec[k, 5] = vy
    rec[k, 6] = vz
    c = 7
    sp = math.sqrt(vx * vx + vy * vy + vz * vz)
    r = math.sqrt(y * y + z * z)
    if cs:
        rec[k, c] = sp
        c += 1
    if cke:
        # KE in eV from the package's one conversion (kinematics.ke_ev)
        rec[k, c] = _ke_ev(m_ion, vx * vx + vy * vy + vz * vz)
        c += 1
    # Cartesian component KEs: the r-z SOLVE is a half-plane
    # but the kernel state is full 3-D Cartesian (vx, vy, vz are BASE
    # channels), so per-axis KE is exactly defined and matches the
    # planar/3-D routes' definition; ke_x + ke_y + ke_z == ke_ev by
    # construction. x is the solver axial coordinate on this route.
    if cke_x:
        rec[k, c] = _ke_ev(m_ion, vx * vx)
        c += 1
    if cke_y:
        rec[k, c] = _ke_ev(m_ion, vy * vy)
        c += 1
    if cke_z:
        rec[k, c] = _ke_ev(m_ion, vz * vz)
        c += 1
    if cef:
        rec[k, c] = math.sqrt(ez * ez + er * er)
        c += 1
    if cea:
        rec[k, c] = ez
        c += 1
    if cer:
        rec[k, c] = er
        c += 1
    if crad:
        rec[k, c] = r
        c += 1
    if cncol:
        rec[k, c] = ncol
        c += 1
    if cpath:
        rec[k, c] = path
        c += 1
    if ceat:
        rec[k, c] = eat
        c += 1
    if cket:
        rec[k, c] = ket
        c += 1


@njit(cache=True, nogil=True)
def _fly_rec_full(x, y, z, vx, vy, vz, tob, m_ion, EzA, EuA, EzK, EuK,
                  ch_kind, ch_om, ch_ph, ch_duty, tab_t, tab_v, tab_off,
                  ele, u0, mm, acc, dt, t_max_us,
                  T_k, P_pa, sigma, c_star, c_bar, sig1d, m_gas,
                  sds_on, sds_damping, sds_mfp, sds_V, sds_logmr, sds_stats,
                  vgx, vgy, vgz,
                  rec, rec_every, seed,
                  cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, crad, cncol, cpath, ceat, cket,
                  bnd_on, bnd_val, pl_col, pl_val, pl_sgn, pl_w, pl_kind):
    """Records base kinematics + enabled optional channels every
    rec_every steps. E-field stored is in V/mm per the channel contract
    (basis arrays are V/m; the write scale converts). Returns (nrec, kind, ncol).

    SDS (sds_on): THE shared SDS step (sds.sds_step) the planar and 3-D
    kernels fly. The field is read once per step, at the predicted
    midpoint (sds.sds_midpoint; r = hypot(y, z) there, the radial field
    split along y and z) and t + dt/2; the velocity relaxes exactly toward
    the mobility drift relative to the gas flow (vgx, vgy, vgz; mm/us, x
    axial) on ALL THREE components -- this kernel carries full 3-D state
    -- and the step ends with the isotropic 3-D diffusion jump, so metal,
    box, stations and bounds are tested over the whole step including the
    jump. Recorded field channels are read at the recorded position and
    time. The hard-sphere collision test does not run under SDS (SDS has
    no discrete collisions; the builder reports n_col as absent). The HS
    step runs in the same gas-flow frame (collision3d.hs_collision_step;
    it once collided against still gas whatever flow was declared); zero
    flow is bit-identical.

    DRIVE CHANNELS: the field is
        E(x, r, t) = E_A + sum_k w_k(t) * E_k
    with per-group basis fields EzK/EuK (amplitude baked in) and w_k the
    UNIT waveform physics.waveform.wave_unit evaluates — sin, cos,
    square(duty), hold and linear tables — on the LAB clock, the
    evaluator every kernel uses. A step table is a gate. (This kernel
    once added a separate single-step gate channel, and before that
    flew every sin group as one rf_V * sin(om t) * B fold.)"""
    np.random.seed(seed)
    nx, nu = EzA.shape
    K = ch_kind.shape[0]

    def _efield(px, pr, tt):
        gx = px / mm
        gu = (pr - u0) / mm
        ez = _bilin(EzA, gx, gu, nx, nu)
        er = _bilin(EuA, gx, gu, nx, nu)
        for k in range(K):
            w = wave_unit(ch_kind[k], ch_om[k], ch_ph[k], ch_duty[k],
                          tab_t, tab_v, tab_off[k], tab_off[k + 1], tt)
            ez = ez + w * _bilin(EzK[k], gx, gu, nx, nu)
            er = er + w * _bilin(EuK[k], gx, gu, nx, nu)
        return ez * 1e-9 * acc, er * 1e-9 * acc
    t = 0.0
    ncol = 0
    step = 0
    # cumulative arc length (mm): sum of per-step |dr|. Within a leapfrog
    # step the position update is a straight segment, so this is exact
    # to the integrator; collisions change velocity, never position.
    path = 0.0
    # time integrals of the axial field (V/mm us; fscale converts) and kinetic
    # energy (eV us): midpoint rule over each dt with the step's field and
    # the post-step velocity; exact per-step, no dependence on rec_every.
    eat = 0.0
    ket = 0.0
    # the shared SDS step's coefficients: damping and dt are fixed for the
    # flight (sds_coefficients refuses a negative or non-finite damping)
    if sds_on:
        sE, sw, ss = sds_coefficients(sds_damping, dt)
    else:
        # unread: only the SDS branch below uses them
        sE = 0.0
        sw = 0.0
        ss = 0.0
    # field at the birth point for row 0 (lab clock = tob)
    r0 = math.sqrt(y * y + z * z)
    ez0, er0 = _efield(x, r0, tob)
    # RECORDED FIELD UNITS: V/mm, per the channel contract (sim_spec
    # OPTIONAL_CHANNELS). The basis arrays EzA/EuA/... are stored in V/m
    # (ionbench.build_field_aware scales the mm-grid gradient by 1e3 so
    # the acceleration path's `E * 1e-9 * acc` is dimensionally exact).
    # fscale therefore does TWO things at once: it un-scales the
    # acceleration factor (1 / (1e-9 * acc)) to recover the raw stored
    # field, and converts that V/m value to the declared V/mm (* 1e-3).
    # Root cause of a real 1000x defect: an earlier note here claiming
    # "changing THIS scale does not move the recorded number" was a
    # confounded experiment — this IS the only write path; the 1000x came
    # from the V/m basis storage meeting the V/mm channel label.
    fscale = 1e-3 / (1e-9 * acc) if acc != 0 else 0.0
    _write_row(rec, 0, tob, x, y, z, vx, vy, vz,
               ez0 * fscale, er0 * fscale, ncol, m_ion, path, eat, ket,
               cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, crad, cncol, cpath, ceat, cket)
    nrec = 1
    kind = 2
    face = -1                     # terminating bound face, -1 = none
    # ez, er: the step's field (the Verlet step's end field, or the SDS
    # step's midpoint field), which the axial-field integral takes;
    # rez, rer: the field at the recorded position, which a row records
    ez = ez0
    er = er0
    rez = ez0
    rer = er0
    # True while the last row written holds the current state (row 0, the
    # birth): the final row is written only when it does not, so a flight
    # that ends on a recorded step does not record its last state twice
    last_written = True
    while t < t_max_us:
        last_written = False
        # old state for the impact backtrack (bisection to the boundary)
        xo = x
        yo = y
        zo = z
        vxo = vx
        vyo = vy
        vzo = vz
        to = t
        if sds_on:
            # THE shared SDS step (sds.sds_step), as on planar and 3-D: the
            # field read once, at the predicted midpoint and t + dt/2, the
            # radial field split along that point's y and z. The jump is
            # part of the step, so the chord xo -> (x, y, z) below, which
            # the arc length, the metal backtrack and the plane crossings
            # take, runs over the whole step.
            xmid, ymid, zmid = sds_midpoint(x, y, z, vx, vy, vz, dt)
            rmid = math.sqrt(ymid * ymid + zmid * zmid)
            ez, er = _efield(xmid, rmid, tob + t + 0.5 * dt)
            rrm = rmid if rmid > 1e-9 else 1e-9
            x, y, z, vx, vy, vz = sds_step(
                x, y, z, vx, vy, vz, ez, er * ymid / rrm, er * zmid / rrm,
                vgx, vgy, vgz, sds_damping, sE, sw, ss, True, sds_stats,
                sds_logmr, sds_V, sds_mfp, dt)
        else:
            # velocity Verlet (vacuum or HS)
            r = math.sqrt(y * y + z * z)
            ez, er = _efield(x, r, tob + t)
            rr = r if r > 1e-9 else 1e-9
            vx += 0.5 * ez * dt
            vy += 0.5 * er * y / rr * dt
            vz += 0.5 * er * z / rr * dt
            x += vx * dt
            y += vy * dt
            z += vz * dt
            r = math.sqrt(y * y + z * z)
            ez, er = _efield(x, r, tob + t + dt)
            rr = r if r > 1e-9 else 1e-9
            vx += 0.5 * ez * dt
            vy += 0.5 * er * y / rr * dt
            vz += 0.5 * er * z / rr * dt
        dpath = math.sqrt((x - xo) * (x - xo) + (y - yo) * (y - yo)
                          + (z - zo) * (z - zo))
        path += dpath
        t += dt
        step += 1
        sp = math.sqrt(vx * vx + vy * vy + vz * vz)
        # the step's share of the running integrals, kept so a terminating
        # step can trim them to the fraction it flew (as the position is).
        # Both are of the free-flight state: the collision, when the step
        # continues, resets the velocity for the next step.
        deat = ez * fscale * dt
        dket = _ke_ev(m_ion, sp * sp) * dt
        eat += deat
        ket += dket
        r = math.sqrt(y * y + z * z)
        # TERMINATION CHECKS, in the order every kernel runs them: metal,
        # then the planes (stations and declared bounds, the earliest
        # crossing in the step wins), then the grid-box exit LAST. A step
        # cut short carries no collision, and the periodic record comes
        # after all of them, so no row is written past the end state.
        # f_end is the fraction of the step flown; above 1 means the step
        # continues.
        f_end = 2.0
        in_metal = _metal_nn(ele, x / mm, (r - u0) / mm, nx, nu)
        if in_metal:
            # bisect back to the impact surface (nearest-node
            # shell; r recomputed per candidate since the
            # radial coordinate is nonlinear in the interpolant).
            f0 = 0.0
            f1 = 1.0
            for _bs in range(40):
                fm = 0.5 * (f0 + f1)
                ym = yo + fm * (y - yo)
                zm = zo + fm * (z - zo)
                rm = math.sqrt(ym * ym + zm * zm)
                if _metal_nn(ele, (xo + fm * (x - xo)) / mm,
                             (rm - u0) / mm, nx, nu):
                    f1 = fm
                else:
                    f0 = fm
            f_end = f1
            kind = 0
        # STATION PLANES (fate 5 aperture_plate / 6 detect / 7
        # impact_plane; physics.stations.WINDOW_STOPS) and DECLARED
        # BOUNDS (fate 3). Identical crossing math and window sense to
        # tracer3d and the planar kernel, from the ONE shared plane
        # builder (physics.stations.station_planes). Among every plane
        # that terminates the flight in this step, the one crossed
        # EARLIEST (smallest chord fraction f) wins; ties keep list order,
        # stations first, then the bound faces in face order. This kernel
        # carries a full 3-D transverse state (y, z with r = sqrt(y^2+z^2)
        # supplying the cylindrical field lookup only), so a rectangular
        # y/z window needs no r-z-specific reinterpretation: it is the
        # same window the other routes evaluate.
        if (not in_metal) and pl_col.shape[0] > 0:
            for ip in range(pl_col.shape[0]):
                pcol = pl_col[ip]
                if pcol == 0:
                    cn = x
                    co = xo
                elif pcol == 1:
                    cn = y
                    co = yo
                else:
                    cn = z
                    co = zo
                sgn = pl_sgn[ip]
                val = pl_val[ip]
                if sgn == 0.0:
                    crossed = (cn - val) * (co - val) <= 0.0 and cn != co
                else:
                    crossed = ((cn - val) * sgn >= 0.0
                               and (co - val) * sgn < 0.0)
                if crossed:
                    den = cn - co
                    if den == 0.0:
                        f = 0.0
                    else:
                        f = (val - co) / den
                    if f < 0.0:
                        f = 0.0
                    if f > 1.0:
                        f = 1.0
                    # candidate crossing point FIRST: a pass-window hit
                    # must leave the step untouched
                    xc = xo + f * (x - xo)
                    yc = yo + f * (y - yo)
                    zc = zo + f * (z - zo)
                    if pcol == 0:
                        w1 = yc
                        w2 = zc
                    elif pcol == 1:
                        w1 = xc
                        w2 = zc
                    else:
                        w1 = xc
                        w2 = yc
                    _ins = (pl_w[ip, 0] <= w1 <= pl_w[ip, 1]
                            and pl_w[ip, 2] <= w2 <= pl_w[ip, 3])
                    if pl_kind[ip] == 6 or pl_kind[ip] == 7:
                        if not _ins:
                            continue    # detector, impact plane: outside
                    elif _ins:          #   passes
                        continue        # plate: inside the opening passes
                    if f < f_end:
                        f_end = f
                        kind = pl_kind[ip]
        # optional bounding/impact planes (fate 3). In r-z, x is axis, the
        # transverse coordinate is (y,z); check y and z against the
        # y-bounds (radial aperture) symmetrically. A bound terminates
        # when the step ENDS beyond it, and the end state is interpolated
        # to the bound plane (t, position, velocity at the crossing
        # fraction), as the station planes are; an ion already beyond it
        # when the step began (a birth outside the bound) ends where the
        # step began. Reported per face so fly_staged's seam-vs-bounds
        # discrimination can read WHICH face terminated the flight.
        if not in_metal:
            for k in range(6):
                if not bnd_on[k]:
                    continue
                a = k // 2
                if a == 0:
                    cn = x
                    co = xo
                elif a == 1:
                    cn = y
                    co = yo
                else:
                    cn = z
                    co = zo
                val = bnd_val[k]
                if k % 2 == 0:
                    out_n = cn < val
                    out_o = co < val
                else:
                    out_n = cn > val
                    out_o = co > val
                if not out_n:
                    continue
                if out_o:
                    f = 0.0
                else:
                    f = (val - co) / (cn - co)
                    if f < 0.0:
                        f = 0.0
                    if f > 1.0:
                        f = 1.0
                if f < f_end:
                    f_end = f
                    kind = 3
                    face = k
        if f_end <= 1.0:
            # the step was only flown to fraction f_end: move the state
            # back to the impact surface or plane, and trim the running
            # integrals by the unflown remainder, as the position is
            path -= (1.0 - f_end) * dpath
            eat -= (1.0 - f_end) * deat
            ket -= (1.0 - f_end) * dket
            x = xo + f_end * (x - xo)
            y = yo + f_end * (y - yo)
            z = zo + f_end * (z - zo)
            vx = vxo + f_end * (vx - vxo)
            vy = vyo + f_end * (vy - vyo)
            vz = vzo + f_end * (vz - vzo)
            t = to + f_end * dt
            break
        # GRID-BOX EXIT (kind 1), checked LAST so a station or bound at
        # or within one step of the grid edge wins over it. The faces:
        # x < 0, x past node nx-1, and the solved outer radius. The field
        # is mirror-unfolded across the axis (nu = 2 nr - 1 columns from
        # u0 = -(nr - 1) h), so the solved edge r = (nr - 1) h is column
        # nu - 1; the radial test is on (r - u0), the column coordinate
        # every field lookup uses. Past node nx-1 the flight would
        # integrate on what _bilin's unclamped fraction makes a linear
        # extrapolation of the last two field columns -- fabricated
        # field, growing with distance -- so it ends there like every
        # other face; legitimate downstream flight is the drift
        # extension's job, exact algebra, not extrapolated integration.
        if x < 0.0 or x / mm > nx - 1 or (r - u0) / mm > nu - 1:
            kind = 1
            break
        # the hard-sphere collision test, on steps that continue only;
        # under SDS the gas acted through the step itself (no discrete
        # collisions)
        if (not sds_on) and P_pa > 0.0:
            vx, vy, vz, _hit = hs_collision_step(
                vx, vy, vz, vgx, vgy, vgz, dt, 1.0, T_k, P_pa, sigma,
                c_star, c_bar, m_ion, m_gas, sig1d)
            if _hit:
                ncol += 1
        if step % rec_every == 0 and nrec < rec.shape[0] - 1:
            if sds_on:
                # the field at the recorded position and time
                rez, rer = _efield(x, math.sqrt(y * y + z * z), tob + t)
            else:
                rez = ez
                rer = er
            _write_row(rec, nrec, tob + t, x, y, z, vx, vy, vz,
                       rez * fscale, rer * fscale, ncol, m_ion,
                       path, eat, ket,
                       cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, crad, cncol, cpath, ceat, cket)
            nrec += 1
            last_written = True
    if not last_written:
        if sds_on:
            rez, rer = _efield(x, math.sqrt(y * y + z * z), tob + t)
        else:
            rez = ez
            rer = er
        _write_row(rec, nrec, tob + t, x, y, z, vx, vy, vz,
                   rez * fscale, rer * fscale, ncol, m_ion,
                   path, eat, ket,
                   cs, cke, cke_x, cke_y, cke_z, cef, cea, cer, crad, cncol, cpath, ceat, cket)
        nrec += 1
    return nrec, kind, ncol, face
