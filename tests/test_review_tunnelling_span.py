"""The tunnelling advisory's voltage span multiplies a table drive's
peak by its amplitude: table values are dimensionless multipliers of
amplitude_v (tunnelling.voltage_span).

Toy deck: one electrode at 0 V DC in one table group, amplitude 500 V,
table values -1, 1, -1. The electrode swings between -500 and +500 V,
a span of 1000 V; it used to be read as 2 V.
"""
from types import SimpleNamespace

import pytest

from ion_gym.io.sim_spec import RFGroupSpec
from ion_gym.physics.tunnelling import voltage_span


def test_table_span_carries_the_amplitude():
    g = RFGroupSpec(name="GATE", frequency_hz=1.0, amplitude_v=500.0,
                    waveform="table", table_t_us=[0.0, 1.0, 2.0],
                    table_v=[-1.0, 1.0, -1.0])
    el = SimpleNamespace(rf_groups=["GATE"])
    spec = SimpleNamespace(
        geometry=SimpleNamespace(rf_groups=[g], electrodes=[el]),
        dc_effective=lambda e: 0.0)
    assert voltage_span(spec) == pytest.approx(1000.0)
