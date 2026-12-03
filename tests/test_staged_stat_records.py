"""Assembly flight statistics: an undetected ion is never transmitted.

stats.staged_stat_records turns staged_flight's per-ion rows into the
records compute_stats and the stats card read. Detection is an assembly
flight's only transmission, so an undetected ion must not count as
transmitted whatever fate the deck declares, including "held" (fate 2),
the fate the app used to give every undetected ion.
"""
import pytest

from ion_gym.physics.ion_envelope import TRANSMITTED_FATE, UNKNOWN_FATE
from ion_gym.physics.stats import compute_stats, staged_stat_records

PER_ION = [
    dict(i=0, arrived=True, tof_us=10.0, mz=100.0),
    dict(i=1, arrived=True, tof_us=10.2, mz=100.0),
    dict(i=2, arrived=False, why="declared detector never crossed "
                                 "(final stage timed out)", mz=100.0),
    dict(i=3, arrived=False, why="hit metal", mz=100.0),
]


@pytest.mark.parametrize("word", sorted(TRANSMITTED_FATE))
def test_transmission_is_detected_over_flown(word):
    fate = TRANSMITTED_FATE[word]
    recs = staged_stat_records(PER_ION, fate)
    st = compute_stats(recs, transmitted_fate=fate,
                       mz=[r["mz"] for r in recs])
    assert st.transmission == pytest.approx(2 / 4)


def test_held_deck_lost_ions_not_transmitted():
    recs = staged_stat_records(PER_ION, TRANSMITTED_FATE["held"])
    assert [r["kind"] for r in recs] == [2, 2, UNKNOWN_FATE, UNKNOWN_FATE]
    assert [r["tof"] for r in recs] == [10.0, 10.2, None, None]


def test_unknown_transmitted_fate_refused():
    with pytest.raises(ValueError, match="lost ions would count"):
        staged_stat_records(PER_ION, UNKNOWN_FATE)


def test_row_without_arrived_refused():
    with pytest.raises(ValueError, match="arrived"):
        staged_stat_records([dict(i=7, mz=100.0)], 6)
