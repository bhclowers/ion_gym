"""Kinetic energy and speed of an ion: the one conversion.

Every place in the package that turns a velocity into a kinetic energy, or
a kinetic energy into a speed, calls these two functions, so the relation
and its units are written once:

    KE [eV] = 1/2 m v^2 / e,   m = mass_da * KG_AMU [kg],   v [mm/us] = 1e3 m/s

Units are the package's native ones: mass in Da, speed in mm/us, energy in
eV. A caller working in SI converts the speed it gets back (mm/us * 1e3 =
m/s); it does not restate the relation.

Both functions are plain numpy arithmetic and accept scalars or arrays.
Dependency-free apart from numpy and the constants module, so io/ and viz/
import it without pulling in numba.
"""
from __future__ import annotations

import numpy as np

from ion_gym.physics.constants import E_CHG, K_B, KG_AMU

# eV carried by 1 Da moving at 1 mm/us: 1/2 * KG_AMU * (1e3 m/s)^2 / e
KE_EV_PER_DA_MM2_PER_US2 = 0.5 * KG_AMU * 1.0e6 / E_CHG


def ke_ev(mass_da, v_sq_mm2_per_us2):
    """Kinetic energy (eV) of mass `mass_da` (Da) at squared speed
    `v_sq_mm2_per_us2` ((mm/us)^2).

    Pass vx*vx + vy*vy + vz*vz for the total energy, or one component
    squared for the energy carried along that axis; the per-axis energies
    then sum to the total exactly as the squares do."""
    return KE_EV_PER_DA_MM2_PER_US2 * mass_da * v_sq_mm2_per_us2


def speed_mm_us(mass_da, energy_ev):
    """Speed (mm/us) of mass `mass_da` (Da) carrying kinetic energy
    `energy_ev` (eV); the inverse of ke_ev.

    A negative energy has no real speed and is refused, naming the most
    negative value, rather than returned as nan."""
    e = np.asarray(energy_ev, dtype=float)
    if np.any(e < 0):
        raise ValueError(f"speed_mm_us: kinetic energy must be >= 0 eV, "
                         f"got {float(e.min()):g} eV")
    return np.sqrt(e / (KE_EV_PER_DA_MM2_PER_US2 * mass_da))


def mean_thermal_speed_mm_us(mass_da, temperature_k):
    """Maxwell mean speed sqrt(8 kT / (pi m)) in mm/us of mass `mass_da`
    (Da) at `temperature_k` (K)."""
    t = np.asarray(temperature_k, dtype=float)
    if np.any(t < 0):
        raise ValueError(f"mean_thermal_speed_mm_us: temperature must be "
                         f">= 0 K, got {float(t.min()):g} K")
    return np.sqrt(8.0 * K_B * t / (np.pi * mass_da * KG_AMU)) * 1.0e-3
