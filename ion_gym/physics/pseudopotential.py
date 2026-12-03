"""The Dehmelt pseudopotential: ONE formula and ONE composition rule for
every route (planar, r-z, 3-D, the on-axis landscape, the mosaic plane).

    U = factor * q^2 |E0|^2 / (4 m Omega^2)

is the time-averaged potential energy of an ion (mass m, charge q) in a
fast drive whose field amplitude is E0 at angular frequency Omega. It
is a VISUALIZATION and analysis quantity: the tracers always integrate
the real time-varying field.

Composition (compose_pseudo_ev), the coherent sum:
  * channels are grouped by frequency; within a group the fields are
    summed WITH THEIR PHASES before squaring;
  * sin: E(t) = sin(Omega t) Es + cos(Omega t) Ec with Es = sum cos(ph) E_k
    and Ec = sum sin(ph) E_k, so |E0|^2 = |Es|^2 + |Ec|^2 (a cos drive is
    a sin drive 90 degrees ahead);
  * square: groups at one frequency must be in phase or in anti-phase
    (0 or 180 degrees apart); they fold with a sign, E = sum +-E_k, and
    carry the digital-trap harmonic factor pi^2/6 (the sum over odd n of
    (4 / n pi)^2 / n^2). Any other phase offset has no single envelope
    and is refused. The factor is for duty 0.5; a square of any other
    duty (a different harmonic sum and a static mean) is refused;
  * table: no adiabatic envelope; refused;
  * a negative frequency composes as the positive one with the phase
    mirrored (sin(-w t + p) = sin(w t + pi - p));
  * a 0 Hz drive is a constant, not a fast drive: RFGroupSpec
    .resolved_pe_mode draws it as its static potential, so it never
    reaches here (one that does is a route defect, refused loudly).
Sin and square groups at one frequency are composed separately (no
sin-square cross term). Refusals name the group and the remedy
(pe_mode='instant', which shows the drive's real potential).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from ion_gym.physics.constants import E_CHG, KG_AMU

# digital-trap harmonic sum: sum over odd n of (4 / (n pi))^2 / n^2
SQUARE_FACTOR = math.pi ** 2 / 6.0

# two square groups closer than this (degrees) are in phase or anti-phase
_PHASE_TOL_DEG = 1e-6


def dehmelt_ev(e0_sq, mass_da, charge, omega_rad_s, factor=1.0):
    """The pseudopotential energy in eV: factor * q^2 |E0|^2 /
    (4 m Omega^2), for |E0|^2 in V^2/m^2, the ion's MASS in Da and its
    charge state, Omega in rad/s."""
    q_c = charge * E_CHG
    m_kg = mass_da * KG_AMU
    return charge * (factor * q_c * e0_sq / (4.0 * m_kg * omega_rad_s ** 2))


@dataclass(frozen=True)
class PseudoChannel:
    """One drive channel as the composition reads it.

    name      the drive group's name (for refusals)
    waveform  'sin' | 'cos' | 'square' | 'table'
    omega     angular frequency, rad/s
    phase     rad
    weight    multiplies the fields (the amplitude, or 1.0 when the
              fields already carry it)
    fields    arrays LINEAR in the drive: potentials or field components,
              whatever the route's e0_sq squares
    duty      squares only: the fraction of the period HIGH (the group's
              duty); the composition takes 0.5 alone
    """
    name: str
    waveform: str
    omega: float
    phase: float
    weight: float
    fields: tuple
    duty: float = 0.5


def compose_pseudo_ev(channels, e0_sq, mass_da, charge):
    """The summed pseudopotential (eV) of `channels`, by the coherent rule
    above, or None when there is no pseudo channel.

    e0_sq(parts) -> |E0|^2 in V^2/m^2: parts is a list of composed field
    tuples (one per in-phase or quadrature part) whose squared magnitudes
    add; the route says how its fields square (a gradient of potentials,
    a sum of field components)."""
    sin_groups: dict = {}            # omega key -> [omega, Es, Ec]
    sq_groups: dict = {}             # omega key -> [omega, base_deg, E]
    for ch in channels:
        if ch.waveform == "table":
            raise ValueError(
                f"pseudopotential: drive group {ch.name!r} is a table; it has "
                f"no adiabatic envelope. Set its pe_mode to 'instant' to show "
                f"its real potential.")
        if ch.waveform not in ("sin", "cos", "square"):
            raise ValueError(
                f"pseudopotential: drive group {ch.name!r} has waveform "
                f"{ch.waveform!r}; known: sin, cos, square, table")
        if ch.omega == 0.0:
            # resolved_pe_mode draws a 0 Hz drive as the constant it is
            # ('instant'); reaching here means a route passed one anyway
            raise ValueError(
                f"pseudopotential: drive group {ch.name!r} runs at 0 Hz and "
                f"was passed as a pseudo channel; a constant drive belongs "
                f"in the static (dc) surface. This is a defect in the "
                f"route that built the channel list.")
        # a negative frequency is the positive one with the phase mirrored:
        # sin(-w t + p) = sin(w t + pi - p), cos(-w t + p) = cos(w t - p),
        # so it composes coherently with a same-magnitude positive drive
        omega, phase = ch.omega, ch.phase
        if omega < 0.0:
            omega = -omega
            phase = -phase if ch.waveform == "cos" else math.pi - phase
        key = round(omega, 6)
        if ch.waveform in ("sin", "cos"):
            ph = phase + (0.5 * math.pi if ch.waveform == "cos" else 0.0)
            ent = sin_groups.get(key)
            if ent is None:
                ent = sin_groups[key] = [omega, _zeros(ch.fields),
                                         _zeros(ch.fields)]
            ws, wc = ch.weight * math.cos(ph), ch.weight * math.sin(ph)
            ent[1] = tuple(a + ws * f for a, f in zip(ent[1], ch.fields))
            ent[2] = tuple(a + wc * f for a, f in zip(ent[2], ch.fields))
            continue
        if ch.duty != 0.5:
            raise ValueError(
                f"pseudopotential: square drive group {ch.name!r} has duty "
                f"{ch.duty:g}; the digital-trap envelope (factor pi^2/6) "
                f"holds for duty 0.5 only, and another duty also adds a "
                f"static mean it does not draw. Set its pe_mode to "
                f"'instant', or view the flown field, to show its real "
                f"potential.")
        deg = math.degrees(phase) % 360.0
        ent = sq_groups.get(key)
        if ent is None:
            ent = sq_groups[key] = [omega, deg, _zeros(ch.fields)]
        d = (deg - ent[1]) % 360.0
        if min(d, 360.0 - d) <= _PHASE_TOL_DEG:
            sign = 1.0
        elif abs(d - 180.0) <= _PHASE_TOL_DEG:
            sign = -1.0
        else:
            raise ValueError(
                f"pseudopotential: square drive group {ch.name!r} at "
                f"{omega / (2 * math.pi):g} Hz is {d:g} degrees from the "
                f"first square group at that frequency; only in-phase or "
                f"anti-phase squares have one envelope. Set pe_mode to "
                f"'instant' on those groups.")
        w = sign * ch.weight
        ent[2] = tuple(a + w * f for a, f in zip(ent[2], ch.fields))
    total = None
    for omega, es, ec in sin_groups.values():
        u = dehmelt_ev(e0_sq([es, ec]), mass_da, charge, omega)
        total = u if total is None else total + u
    for omega, _base, e in sq_groups.values():
        u = dehmelt_ev(e0_sq([e]), mass_da, charge, omega,
                       factor=SQUARE_FACTOR)
        total = u if total is None else total + u
    return total


def _zeros(fields):
    import numpy as np
    return tuple(np.zeros_like(np.asarray(f, dtype=float)) for f in fields)
