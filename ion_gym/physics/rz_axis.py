"""On-axis quantities of an r-z deck: drift time and the time-averaged landscape.

The low-field drift time along the axis sizes a buffer-gas flight-time
limit and is the reference a flown arrival time is read against:

    t = integral dz / (K E_z(z)),   K from ccs.low_field_mobility_m2Vs

with E_z the on-axis static field of the SOLVED potential (model.A, the
r = 0 row of the r-z solve) between two planes. The RF does not enter: on
the axis of a ring stack its time-averaged axial push is the effective-
potential ripple, which the static estimate ignores. Diffusion spreads
arrivals about this value and an off-axis start lengthens the path, so it
is a reference, not a prediction of the spread.

The second half is the on-axis landscape an ion sees when the RF is
time-averaged:

    U(z) = q phi(z) + gamma q^2 E0(z)^2 / (4 m omega^2)

phi the solved static potential, E0 the amplitude of the solved on-axis
RF field (Tolmachev et al. 2000, Eq. 5, the effective potential) and
gamma = omega^2 tau^2 / (1 + omega^2 tau^2) the gas factor, with tau the
momentum-relaxation time m K / q of the SAME Mason-Schamp mobility the
drift time uses. Local minima of U along the axis are the axial wells
that small exit apertures make. The landscape is adiabatic: it is a
prediction where the adiabaticity parameter eta is small, and it can
predict wells a light ion at large eta does not stay in.

Every function here reads an r-z model and refuses any other symmetry
by name (AxisRefused).
"""
from __future__ import annotations

import math

import numpy as np

from ion_gym.physics.constants import E_CHG as E_CHARGE_C
from ion_gym.physics.constants import K_B as KB_J_PER_K
from ion_gym.physics.constants import KG_AMU as AMU_KG

__all__ = ["AxisRefused", "WELL_MIN_DEPTH_KT", "axial_potential",
           "drift_time_on_axis_us", "momentum_relaxation_time_s",
           "axial_rf_amplitude", "axial_landscape", "axial_wells",
           "axial_force_kT_per_mm"]

# A local minimum of U shallower than this (in kT) is not reported as a
# well: thermal motion crosses it within a few collisions. Named default,
# overridable per call.
WELL_MIN_DEPTH_KT = 0.5

# Waveform kinds of the model's drive channels (build_planar._wave_eval):
# 0 sin and 1 cos are sinusoids at the channel frequency, so their on-axis
# fields add as phasors. Squares and tables have harmonics and are refused.
_SIN, _COS = 0, 1


class AxisRefused(ValueError):
    """The deck or field cannot give an on-axis drift time."""


def axial_potential(model, spec):
    """(x_mm, phi_V) on the axis of an r-z model, from the solver's grid."""
    coords = str(spec.geometry.symmetry.coords)
    if coords != "rz":
        raise AxisRefused(
            f"on-axis drift time needs an r-z deck; this one is {coords!r}")
    phi = np.asarray(model.A, float)
    h_mm = float(model.mm_per_gu)
    return np.arange(phi.shape[0]) * h_mm, phi[:, 0]


def drift_time_on_axis_us(model, spec, mass_amu, x_from_mm=None,
                          x_to_mm=None):
    """Low-field on-axis drift time (us) of one ion between two planes.

    mass_amu is the ion's MASS in Da (what source.mz_list holds and every
    route flies), and the charge is spec.source.charge.

    x_from_mm defaults to the source plane (spec.source.x0_mm) and x_to_mm
    to the transmission plane (spec.bounds.x_max). The field must push the
    ion forward everywhere in between; a reversed or zero field (a DC well)
    is refused by name, since no drift time exists across it.
    """
    from ion_gym.physics.ccs import low_field_mobility_m2Vs
    x_mm, phi = axial_potential(model, spec)
    x0 = float(spec.source.x0_mm if x_from_mm is None else x_from_mm)
    x1 = float(spec.bounds.x_max if x_to_mm is None else x_to_mm)
    if not x_mm[0] <= x0 < x1 <= x_mm[-1]:
        raise AxisRefused(
            f"planes {x0} to {x1} mm must lie inside the solved axis "
            f"{x_mm[0]} to {x_mm[-1]} mm, in increasing order")
    sel = (x_mm >= x0) & (x_mm <= x1)
    xs = x_mm[sel] * 1.0e-3
    ez = -np.gradient(phi, x_mm * 1.0e-3)[sel]            # V/m on the axis
    if (spec.source.charge * ez).min() <= 0.0:
        where = xs[np.argmin(spec.source.charge * ez)] * 1e3
        raise AxisRefused(
            f"the on-axis field does not push a charge {spec.source.charge} "
            f"ion forward everywhere between {x0} and {x1} mm (worst at "
            f"x = {where:.2f} mm); there is no drift time across a well")
    k = low_field_mobility_m2Vs(spec.collisions, mass_amu, spec.source.charge)
    return float(np.trapezoid(1.0 / (k * np.abs(ez)), xs) * 1.0e6)


def momentum_relaxation_time_s(collisions, mass_amu, charge):
    """tau = m K / q (s), from the Mason-Schamp mobility the drift time uses.

    mass_amu is the ion's MASS in Da for every charge (the package
    convention, review C-11), so m = mass_amu x 1 Da with no factor of
    the charge, and q = abs(charge) e."""
    from ion_gym.physics.ccs import low_field_mobility_m2Vs
    k = low_field_mobility_m2Vs(collisions, mass_amu, charge)
    m = float(mass_amu) * AMU_KG
    return m * k / (abs(int(charge)) * E_CHARGE_C)


def axial_rf_amplitude(model, spec):
    """(x_mm, E0 in V/m, omega in rad/s) of the on-axis RF field amplitude.

    The r-z model holds each drive channel's axial field on a radially
    mirrored grid (EzK[k], axis at the middle column) already scaled by
    the channel's amplitude. Channels are summed as phasors, which needs
    one frequency and sinusoidal waveforms. Anything else is refused by
    name, since a single effective potential does not describe it.
    """
    coords = str(spec.geometry.symmetry.coords)
    if coords != "rz":
        raise AxisRefused(
            f"the on-axis landscape needs an r-z deck; this one is {coords!r}")
    ezk = np.asarray(model.EzK, float)
    if ezk.ndim != 3 or ezk.shape[0] == 0:
        raise AxisRefused(
            f"the model has no RF field channels (EzK shape {ezk.shape}); "
            "an effective potential needs at least one drive")
    if ezk.shape[2] % 2 != 1:
        raise AxisRefused(
            f"EzK has {ezk.shape[2]} radial columns; the mirrored r-z grid "
            "has an odd count with the axis in the middle")
    kinds = [int(k) for k in model.ch_kind]
    bad = [k for k in kinds if k not in (_SIN, _COS)]
    if bad:
        raise AxisRefused(
            f"drive channel waveform kinds {kinds} include non-sinusoidal "
            f"{bad}; the effective potential here is for sin/cos drives only")
    oms = np.asarray(model.ch_om, float)
    if not np.allclose(oms, oms[0], rtol=1e-12, atol=0.0):
        raise AxisRefused(
            f"drive channels run at different frequencies {list(oms)} rad/us; "
            "one effective potential needs one frequency")
    j_axis = ezk.shape[2] // 2
    phase = np.asarray(model.ch_ph, float) + np.where(
        np.asarray(kinds) == _COS, 0.5 * math.pi, 0.0)
    e_cos = np.zeros(ezk.shape[1])
    e_sin = np.zeros(ezk.shape[1])
    for k in range(ezk.shape[0]):
        e_cos += math.cos(phase[k]) * ezk[k][:, j_axis]
        e_sin += math.sin(phase[k]) * ezk[k][:, j_axis]
    x_mm = np.arange(ezk.shape[1]) * float(model.mm_per_gu)
    return x_mm, np.hypot(e_cos, e_sin), float(oms[0]) * 1.0e6


def axial_landscape(model, spec, mass_amu, charge=None):
    """The time-averaged on-axis potential energy of one ion, in eV.

    mass_amu is the ion's MASS in Da (not m/z), as for the drift time.
    Returns a dict of arrays on the solver's axial grid: x_mm, dc_eV
    (q phi), pseudo_eV (the collisionless effective potential), gamma
    (scalar gas factor), u_eV (dc_eV + gamma pseudo_eV), and kT_eV.
    """
    charge = int(spec.source.charge if charge is None else charge)
    x_mm, phi = axial_potential(model, spec)
    x_rf, e0, omega = axial_rf_amplitude(model, spec)
    if x_rf.shape != x_mm.shape:
        raise AxisRefused(
            f"static axis ({x_mm.size} nodes) and RF axis ({x_rf.size} "
            "nodes) differ; the two fields are not on one grid")
    from ion_gym.physics.pseudopotential import dehmelt_ev
    pseudo_ev = dehmelt_ev(e0 ** 2, float(mass_amu), charge, omega)
    tau = momentum_relaxation_time_s(spec.collisions, mass_amu, charge)
    gamma = (omega * tau) ** 2 / (1.0 + (omega * tau) ** 2)
    dc_ev = charge * phi
    return dict(x_mm=x_mm, dc_eV=dc_ev, pseudo_eV=pseudo_ev, gamma=gamma,
                u_eV=dc_ev + gamma * pseudo_ev,
                kT_eV=KB_J_PER_K * float(spec.collisions.T_k) / E_CHARGE_C)



def axial_wells(landscape, x_from_mm, x_to_mm, min_depth_kT=WELL_MIN_DEPTH_KT):
    """Wells of a landscape between two planes: [(x_mm, depth_kT)].

    A well is a local minimum of U whose depth, the highest U reached
    downstream before U falls below the minimum again, is at least
    min_depth_kT. The depth is what an ion at the minimum must climb to
    move on toward the exit, which is the barrier that holds it.
    """
    x = landscape["x_mm"]
    sel = (x >= float(x_from_mm)) & (x <= float(x_to_mm))
    if sel.sum() < 3:
        raise AxisRefused(
            f"planes {x_from_mm} to {x_to_mm} mm hold {int(sel.sum())} axial "
            "nodes; a well search needs at least three")
    xs = x[sel]
    us = landscape["u_eV"][sel] / landscape["kT_eV"]
    wells = []
    for i in range(1, len(us) - 1):
        if not (us[i] < us[i - 1] and us[i] <= us[i + 1]):
            continue
        downstream = us[i:]
        below = np.nonzero(downstream < us[i] - 1e-12)[0]
        reach = downstream[:below[0]] if below.size else downstream
        depth = float(reach.max() - us[i])
        if depth >= float(min_depth_kT):
            wells.append((float(xs[i]), depth))
    return wells


def axial_force_kT_per_mm(landscape):
    """-dU/dx in kT per mm: positive pushes the ion toward the exit, and
    a stretch where it is negative is a barrier in front of a well."""
    return -np.gradient(landscape["u_eV"] / landscape["kT_eV"], landscape["x_mm"])
