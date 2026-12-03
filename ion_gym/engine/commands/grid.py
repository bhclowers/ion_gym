"""geometry.set_pitch and geometry.sizing: the solve grid's pitch, set
through io.sim_spec.set_pitch (the domain is re-counted in cells at the
new pitch; electrode shapes stay in mm and rasterize again), and what a
solve at a candidate pitch costs (sim_build.sizing_for), before it is set.
The engine states the cost and never proposes a pitch."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

from ion_gym.engine.deckfile import need_deck, sizing_summary
from ion_gym.engine.pipeline import Stage
from ion_gym.engine.registry import CommandRefused, command

_PITCH = {"label": "Grid pitch", "unit": "mm",
          "doc": "The solve's node spacing (geometry.mm_per_gu), mm per "
                 "node; more than 0."}
_FEATURE = {"label": "Smallest feature", "unit": "mm",
            "exclusive_minimum": 0.0,
            "doc": "The narrowest gap that matters; only sized in cells at "
                   "the pitch (fewer than 6 cells is a sizing warning), "
                   "never written into the deck. Empty: not sized."}


def _moved(changes) -> list:
    """What set_pitch moved, as plain data with its own description."""
    return [dict(axis=c.axis, old_extent_mm=c.old_extent_mm,
                 new_extent_mm=c.new_extent_mm,
                 old_origin_mm=c.old_origin_mm,
                 new_origin_mm=c.new_origin_mm, cells=c.cells,
                 text=c.describe())
            for c in changes if c.moved()]


def _at_pitch(command_name, spec, pitch):
    """(a copy of spec at `pitch`, what moved); refuses, in set_pitch's
    words, a pitch it cannot apply."""
    from ion_gym.io.sim_spec import set_pitch
    if pitch <= 0.0:
        raise CommandRefused(command_name, f"the grid pitch must be more "
                                           f"than 0 mm, got {pitch:g}")
    trial = copy.deepcopy(spec)
    try:
        changes = set_pitch(trial, pitch)
    except ValueError as e:
        raise CommandRefused(command_name, str(e)) from e
    return trial, changes


@command("geometry.set_pitch", invalidates=Stage.RASTER, edits_deck=True)
@dataclass
class SetPitch:
    """Set the solve's grid pitch (io.sim_spec.set_pitch): the domain is
    re-counted in cells at the new pitch, its walls moving outward by less
    than a cell where the extents do not divide; electrode shapes,
    voltages, source and gas never move. The solved field no longer
    matches (the cache keeps the old one). Refuses a pitch of 0 or less,
    the deck's own pitch, and a pitch set_pitch cannot apply (it names the
    axis and the way out). Returns the pitch before and after and what
    moved."""
    pitch_mm: float = field(metadata=_PITCH)

    def run(self, session):
        C = "geometry.set_pitch"
        spec = need_deck(session, C)
        before = float(spec.geometry.mm_per_gu)
        if self.pitch_mm == before:
            raise CommandRefused(C, f"the grid pitch is already "
                                    f"{before:g} mm")
        trial, changes = _at_pitch(C, spec, self.pitch_mm)
        session.spec.geometry = trial.geometry
        return dict(pitch_before_mm=before, pitch_mm=self.pitch_mm,
                    moved=_moved(changes))


@command("geometry.sizing", query=True)
@dataclass
class Sizing:
    """What solving the loaded deck costs at its own pitch (now) and at a
    candidate pitch (at), before the pitch is set: the grid, the nodes, the
    solver, the estimated solve time and the bases' memory
    (sim_build.sizing_for), the estimator's warnings and notes
    (information, such as cost advice), and what
    geometry.set_pitch would move. Refuses a candidate set_pitch cannot
    apply, in its words."""
    pitch_mm: float | None = field(default=None, metadata=dict(
        _PITCH, doc="The candidate pitch, mm per node; empty: the deck's "
                    "own."))
    min_feature_mm: float | None = field(default=None, metadata=_FEATURE)

    def run(self, session):
        C = "geometry.sizing"
        spec = need_deck(session, C)
        now = sizing_summary(spec, min_feature_mm=self.min_feature_mm)
        if self.pitch_mm is None or self.pitch_mm == now["pitch_mm"]:
            return dict(now=now, at=None, moved=[], changes=False)
        trial, changes = _at_pitch(C, spec, self.pitch_mm)
        at = sizing_summary(trial, min_feature_mm=self.min_feature_mm)
        return dict(now=now, at=at, moved=_moved(changes), changes=True)
