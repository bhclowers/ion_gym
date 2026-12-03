"""THE drive waveform: one evaluator for every kernel and every display.

A drive group applies V(t) = amplitude_v * w(t) + offset_v to its
electrodes (io.sim_spec.RFGroupSpec). w(t) is the UNIT waveform, on the
LAB clock (time of birth + flight time, us):

    kind 0  sin     w = sin(om t + ph)
    kind 1  cos     w = cos(om t + ph)        (planar's folded quadrature)
    kind 2  square  w = +1 / -1: duty 0.5 is sign(sin(om t + ph)) exactly;
                    any other duty is HIGH while frac((om t + ph) / 2 pi)
                    < duty
    kind 3  table, zero-order hold
    kind 4  table, linear interpolation

om in rad/us, ph in rad, t in us. Tables clamp to their end values
outside the breakpoint range; a channel's breakpoints are the [o0, o1)
slice of shared tab_t / tab_v arrays. A sin or square at om = 0 is the
constant it states (sin(ph), or the square's level).

wave_unit is compiled (numba, inlined into the kernels that call it);
the planar, r-z and 3-D kernels, the PE surfaces and drive_voltage all
evaluate through it, so a waveform cannot mean one thing in flight and
another on screen.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

K_SIN, K_COS, K_SQUARE, K_TAB_HOLD, K_TAB_LIN = 0, 1, 2, 3, 4

# an empty breakpoint table, for channels that are not tables
NO_TABLE = np.zeros(0, np.float64)


@njit(cache=True, fastmath=False, inline="always", nogil=True)
def wave_unit(kind, om, ph, duty, tab_t, tab_v, o0, o1, t):
    """The unit waveform w(t) of one channel at LAB time t (us); see the
    module docstring for the kinds."""
    if kind == 0:
        return math.sin(om * t + ph)
    if kind == 1:
        return math.cos(om * t + ph)
    if kind == 2:
        if duty == 0.5:
            return 1.0 if math.sin(om * t + ph) >= 0.0 else -1.0
        frac = ((om * t + ph) / (2.0 * math.pi)) % 1.0
        return 1.0 if frac < duty else -1.0
    n = o1 - o0
    if n == 0:
        return 0.0
    if t <= tab_t[o0]:
        return tab_v[o0]
    if t >= tab_t[o1 - 1]:
        return tab_v[o1 - 1]
    lo = o0
    hi = o1 - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if tab_t[mid] <= t:
            lo = mid
        else:
            hi = mid
    if kind == 3:
        return tab_v[lo]
    f = (t - tab_t[lo]) / (tab_t[hi] - tab_t[lo])
    return tab_v[lo] + f * (tab_v[hi] - tab_v[lo])


# The drive snapshots a field display is drawn at, one rule on every route:
# 'rf_peak' every drive channel at the reference peak instant w t = pi/2 on
# its own clock (the convention each model's POTENTIAL_IMAGE_DEFAULT
# documents);
# 'dc' every drive channel at 0 (the static field: DC and offsets only).
SNAPSHOTS = ("rf_peak", "dc")
PEAK_PHASE_RAD = math.pi / 2


def zero_hz_static(kind, om, ph, duty):
    """The constant a sin or square channel at om = 0 (rad/us) holds,
    wave_unit at om = 0 and t = 0, or None for a channel that is driven
    (om != 0) or a table (whose timing is its breakpoints). Every field
    view draws a 0 Hz channel at this value, as it is flown."""
    if int(kind) in (K_TAB_HOLD, K_TAB_LIN) or float(om) != 0.0:
        return None
    return float(wave_unit(int(kind), 0.0, float(ph), float(duty),
                           NO_TABLE, NO_TABLE, 0, 0, 0.0))


def snapshot_weight(kind, om, ph, duty, snapshot, name):
    """The unit waveform one drive channel contributes to a drive snapshot
    (SNAPSHOTS): 0 for 'dc'; for 'rf_peak' its own waveform at w t = pi/2
    (wave_unit at unit frequency), so a sin group gives sin(pi/2 + ph) =
    cos(ph), the planar route's folded cos channel 0, and a square its
    level there. A sin or square channel at om = 0 (rad/us) is the
    constant it states, which is static: both snapshots draw that value,
    wave_unit at om = 0 and t = 0. A table has no phase, so it has no RF
    peak: refused by `name`, the channel's drive group."""
    if snapshot not in SNAPSHOTS:
        raise ValueError(f"drive snapshot {snapshot!r}: one of {SNAPSHOTS}")
    static = zero_hz_static(kind, om, ph, duty)
    if static is not None:
        return static
    if snapshot == "dc":
        return 0.0
    if int(kind) in (K_TAB_HOLD, K_TAB_LIN):
        raise ValueError(f"drive group {name!r} is a table: it has no phase, "
                         f"so it has no RF peak to draw; choose DC only")
    return float(wave_unit(int(kind), 1.0, float(ph), float(duty), NO_TABLE,
                           NO_TABLE, 0, 0, PEAK_PHASE_RAD))


def group_kind(g):
    """The kind code of a drive group (RFGroupSpec): sin, square, or a
    table by its interp. Refuses a waveform it does not know."""
    if g.waveform == "sin":
        return K_SIN
    if g.waveform == "square":
        return K_SQUARE
    if g.waveform == "table":
        return K_TAB_HOLD if g.interp == "hold" else K_TAB_LIN
    raise ValueError(f"drive group {g.name!r}: unknown waveform "
                     f"{g.waveform!r}; known: sin, square, table")


def group_om(g):
    """A group's angular frequency in rad/us (0 for a table, which takes
    its timing from its breakpoints)."""
    if g.waveform == "table":
        return 0.0
    return g.frequency_hz * 1e-6 * 2 * math.pi


def group_wave(g, t_us):
    """The unit waveform of drive group `g` at lab time t_us: wave_unit
    on the group's own kind, frequency, phase, duty and table."""
    tt = np.asarray(g.table_t_us if g.waveform == "table" else (),
                    np.float64)
    tv = np.asarray(g.table_v if g.waveform == "table" else (), np.float64)
    return float(wave_unit(group_kind(g), group_om(g),
                           math.radians(g.phase_deg),
                           float(getattr(g, "duty", 0.5)), tt, tv, 0,
                           tt.size, float(t_us)))
