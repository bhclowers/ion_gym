"""Physical limits on the integration time step dt, named, with their basis.

One function, dt_limits, states every clock a deck's dt must resolve, so
the app's dt guidance, the spec's advisories and a notebook read the same
numbers. Each limit gives a RECOMMENDED step and the step ABOVE WHICH a
deck is flagged; for the RF drive they differ, for the gas clocks they
are the same:

  rf   the fastest active RF period T (SimSpec.active_rf_frequencies).
       Recommended dt = T / RF_RECOMMENDED_STEPS_PER_PERIOD (the step
       auto-dt uses); flagged above T / RF_MIN_STEPS_PER_PERIOD, below
       which the drive is under-resolved and heats ions numerically.
  hs   hard-sphere collisions: one collision at most is applied per step,
       so dt must be small against the mean collision time of an ion at
       the speed it is born with (every birth term added: beam, drift,
       source temperature, per-axis spread), never slower than the gas's
       thermal speed
       (collision3d.hs_collision_times). dt = tau /
       HS_DT_PER_COLLISION_TIME, over every declared species; the
       tightest species sets it.
  sds  statistical diffusion: the mobility relaxation time 1/damping
       must be resolved. dt = (1/damping) / SDS_DT_PER_DAMPING_TIME, over
       every declared species, from the per-ion numbers the kernels fly
       (sds.transport_params).

Takes a spec (a snapshot of the controls, in the app), never widget
values. Returns [] when nothing bounds dt (no active RF and no gas).
"""
from __future__ import annotations


def dt_limits(spec) -> list:
    """The limits on dt for `spec`, as a list of dicts with keys name
    ('rf', 'hs' or 'sds'), recommended_ns, flag_above_ns, and the numbers
    behind them (period_ns; or mz, tau_ns, mfp_mm, v_mm_us, speed_from,
    speed_note, which speed was timed and why; or mz, damping_time_ns).
    Refuses (ValueError) a deck whose gas clock cannot be evaluated: an
    invalid cross-section model or no declared mass."""
    from ion_gym.io.sim_spec import (RF_MIN_STEPS_PER_PERIOD,
                                     RF_RECOMMENDED_STEPS_PER_PERIOD)
    from ion_gym.physics.collision3d import (HS_DT_PER_COLLISION_TIME,
                                             gas_mass, hs_collision_times,
                                             resolve_collisions)
    from ion_gym.physics import sds as _sds
    out = []
    fs = spec.active_rf_frequencies()
    if fs:
        period_ns = 1e9 / max(fs)
        out.append(dict(name="rf", period_ns=period_ns,
                        recommended_ns=period_ns
                        / RF_RECOMMENDED_STEPS_PER_PERIOD,
                        flag_above_ns=period_ns / RF_MIN_STEPS_PER_PERIOD))
    col = resolve_collisions(getattr(spec, "collisions", None))
    if col is None:
        # vacuum: no gas clock bounds dt; the RF limit (if any) stands
        return out
    model = str(col.model).lower()
    if model == "hs":
        rows = hs_collision_times(spec)
        r = min(rows, key=lambda row: row["tau_ns"])
        dt = r["tau_ns"] / HS_DT_PER_COLLISION_TIME
        out.append(dict(name="hs", mz=r["mz"], tau_ns=r["tau_ns"],
                        mfp_mm=r["mfp_mm"], v_mm_us=r["v_mm_us"],
                        speed_from=r["speed_from"],
                        speed_note=r["speed_note"],
                        recommended_ns=dt, flag_above_ns=dt))
    elif model == "sds":
        masses = [float(m) for m in spec.source.mz_list]
        if not masses:
            raise ValueError("source.mz_list is empty; declare at least "
                             "one species mass")
        charge = int(spec.source.charge)
        mg = gas_mass(col.gas)
        t_damp_ns, mz = min(
            (1e3 / _sds.transport_params(
                m, charge, mg, float(col.gas_diam_nm), float(col.T_k),
                float(col.P_torr), gas_name=col.gas,
                species=_sds.species_entry(col.sds_species, m))["damping"],
             m)
            for m in masses)                      # damping in 1/us
        dt = t_damp_ns / _sds.SDS_DT_PER_DAMPING_TIME
        out.append(dict(name="sds", mz=mz, damping_time_ns=t_damp_ns,
                        recommended_ns=dt, flag_above_ns=dt))
    else:
        raise ValueError(f"dt_limits: collision model {col.model!r} is "
                         f"neither 'hs' nor 'sds'; no rule bounds its step")
    return out
