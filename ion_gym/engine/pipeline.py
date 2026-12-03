"""Pipeline state: which stages of a session's work are fresh, pending,
stale, running or failed, and why.

Stages, in order: Geometry -> Raster -> Solve -> Weights -> Fly -> Analyze.

Pending and stale are both "not fresh", told apart for the front ends:
pending is a stage that has not run since the deck was loaded (nothing
solved or flown yet: the normal state of a new deck, shown quietly);
stale is a stage that HAS run for this deck and an edit has since put out
of date (shown as a warning). A stage that cannot be computed (an STL
file gone) is stale with the reason, whatever ran before.

What each stage depends on is read from the spec through the package's
own authorities, never restated here:

  Raster, Solve  physics.sim_build.solved_field_key: the key the solved
                 bases are cached under (geometry, pitch, symmetry, STL
                 contents, solver code; every voltage left out). A change
                 that moves it needs a new raster and solve.
  Weights        the field key plus the whole geometry block: a drive
                 change (DC, groups, waveforms) re-weights the cached
                 bases and never re-solves.
  Fly            the weights signature plus the whole spec: a source, gas,
                 integration, bounds or station change re-flies.
  Analyze        stale whenever a new flight lands; analysis settings are
                 the analysis commands' own arguments, not spec fields.

The Fly signature hashes the whole spec, so a change with no effect on a
flight (a renamed deck, edited notes) also marks Fly stale. That is the
conservative side: a list of the fields that do not matter would have to
be kept in step with the spec by hand.

Raster and Solve are one build call today (build_run does both); they
share a signature and are reported separately so a front end can show
both.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import IntEnum


class Stage(IntEnum):
    GEOMETRY = 0
    RASTER = 1
    SOLVE = 2
    WEIGHTS = 3
    FLY = 4
    ANALYZE = 5


FRESH, STALE, RUNNING, FAILED = "fresh", "stale", "running", "failed"
PENDING = "pending"

# the stages whose freshness follows from a spec signature
SIGNED = (Stage.RASTER, Stage.SOLVE, Stage.WEIGHTS, Stage.FLY)

# what a moved signature means, for the stale reason a front end shows
_WHY = {
    Stage.RASTER: "the solved-field key changed (geometry, pitch, "
                  "symmetry, STL contents or solver code)",
    Stage.SOLVE: "the solved-field key changed (geometry, pitch, "
                 "symmetry, STL contents or solver code)",
    Stage.WEIGHTS: "the drive changed (DC, drive groups or waveforms)",
    Stage.FLY: "the deck changed outside the field (source, gas, "
               "integration, bounds, stations or other settings)",
}

# what a fresh stage holds, for the reason a front end shows beside it
# (e.g. why a Solve button has nothing to do)
_FRESH_WHY = {
    Stage.RASTER: "rasterized for the deck's current geometry",
    Stage.SOLVE: "solved for the deck's current geometry",
    Stage.WEIGHTS: "the solved field is weighted for the deck's current "
                   "drive",
    Stage.FLY: "flown with the deck as it stands",
}


def _sha(*parts: str) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(p.encode())
        h.update(b"\x00")
    return h.hexdigest()


def births_digest(spec) -> str | None:
    """The SHA-256 of the births file a deck flies (source.distribution
    'file': the file io.births.births_path resolves, as the build reads
    it), else None. The deck's JSON names the file, not its rows, so a
    signature that must move when the births move (the Fly stage's, the
    build's) hashes this beside the JSON: the same deck text beside other
    rows, or the file edited on disk, is another flight. Raises OSError
    when the file cannot be read."""
    if spec.source.distribution != "file":
        return None
    from ion_gym.io.births import births_path
    path = births_path(spec)
    if path is None:
        # no file named: validate refuses the deck, and the build by name
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _weights_signature(field_key: str, spec) -> str:
    geometry = json.dumps(spec.geometry.to_dict(), sort_keys=True,
                          default=str)
    return _sha(field_key, geometry)


def _fly_signature(weights: str, spec, births: str | None) -> str:
    # a deck that flies no births file signs as it always has
    if births is None:
        return _sha(weights, spec.to_json())
    return _sha(weights, spec.to_json(), births)


def signatures(spec) -> dict:
    """{Stage: signature} for the signed stages of `spec`. Raises when the
    field key cannot be computed (an STL file it hashes cannot be read),
    or the births file the Fly signature hashes (births_digest) cannot be
    read; stage_signatures says so instead."""
    from ion_gym.physics.sim_build import solved_field_key
    field_key = solved_field_key(spec)
    weights = _weights_signature(field_key, spec)
    fly = _fly_signature(weights, spec, births_digest(spec))
    return {Stage.RASTER: field_key, Stage.SOLVE: field_key,
            Stage.WEIGHTS: weights, Stage.FLY: fly}


class UnknownSignature:
    """A stage signature that cannot be computed: the field key reads a
    file that cannot be read (an STL mesh moved or deleted after the deck
    was loaded). It equals nothing, itself included, so a stage at an
    unknown signature is never fresh; `reason` names the file and why."""

    __slots__ = ("reason",)

    def __init__(self, reason: str):
        self.reason = reason

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = None

    def __repr__(self):
        return f"UnknownSignature({self.reason!r})"


def stage_signatures(spec) -> dict:
    """signatures(spec); when a file the field key reads cannot be read,
    an UnknownSignature for every signed stage (each depends on the field
    key), whose reason names the file. What the session checks before and
    after every command, so a deck whose mesh disappeared shows its stages
    stale with the reason, and another deck can still replace it. A births
    file that cannot be read (births_digest) makes only the Fly signature
    unknown: the field does not read it."""
    from ion_gym.physics.sim_build import solved_field_key
    try:
        field_key = solved_field_key(spec)
    except OSError as e:
        why = _unknown("the field key reads", e)
        return {st: why for st in SIGNED}
    weights = _weights_signature(field_key, spec)
    try:
        fly = _fly_signature(weights, spec, births_digest(spec))
    except OSError as e:
        fly = _unknown("the flight reads the births file", e)
    return {Stage.RASTER: field_key, Stage.SOLVE: field_key,
            Stage.WEIGHTS: weights, Stage.FLY: fly}


def _unknown(what: str, e: OSError) -> UnknownSignature:
    """An UnknownSignature whose reason names the file `what` reads and
    why it cannot be read."""
    where = f" {e.filename}" if getattr(e, "filename", None) else ""
    return UnknownSignature(
        f"unknown: {what}{where}, which cannot be read "
        f"({type(e).__name__}: {e.strerror or e}); put it back, or "
        f"load another deck")


def has_unknown(*sigs) -> bool:
    """True when any of the signature dicts holds an UnknownSignature."""
    return any(isinstance(v, UnknownSignature)
               for sig in sigs for v in sig.values())


def first_changed(before: dict, after: dict):
    """The earliest signed stage whose signature differs, or None."""
    for st in SIGNED:
        if before.get(st) != after.get(st):
            return st
    return None


@dataclass
class StageState:
    status: str
    reason: str = ""


class PipelineState:
    """Per-stage status for one session. A stage is fresh when it was
    last completed at the spec's current signature; otherwise stale when
    it has run since the deck was loaded (an edit put it out of date), and
    pending when it has not (module docstring)."""

    def __init__(self):
        self.built: dict = {}          # Stage -> signature it completed at
        self.analyzed_flight = None    # the Fly signature last analysed
        self.current: dict = {}        # Stage -> the spec's signature now
        # the stages completed since the deck was loaded (new_deck clears
        # it): what tells stale from pending. `built` is kept across loads,
        # since a deck whose field is the one built is fresh whatever was
        # loaded before it
        self.ran: set = set()
        self.state = {st: StageState(PENDING, "no deck loaded")
                      for st in Stage}

    def new_deck(self) -> None:
        """A new deck was loaded (a load, never an edit or an undo): every
        stage not fresh for it is pending until it runs for it. A stage
        that is not running is reset to pending, so a failure of the deck
        replaced (failed) is not carried onto the new one; the refresh
        that follows marks fresh what is already built for it."""
        self.ran = set()
        for st in Stage:
            if self.state[st].status != RUNNING:
                self.state[st] = StageState(PENDING, "not yet computed")

    def _outdated(self, st: Stage, why: str) -> StageState:
        """A stage that is not fresh, for a reason other than its own
        signature: stale (with `why`) when it has run for this deck,
        else pending with the same words."""
        return StageState(STALE if st in self.ran else PENDING, why)

    def refresh(self, spec) -> None:
        """Re-derive every stage's status from the spec. A running stage
        keeps its status; its completion decides it. A stage whose
        signature cannot be computed (stage_signatures) is stale with the
        reason, never fresh."""
        if spec is None:
            self.current = {}
            for st in Stage:
                if self.state[st].status != RUNNING:
                    self.state[st] = StageState(PENDING, "no deck loaded")
            return
        sig = stage_signatures(spec)
        self.current = dict(sig)
        self.state[Stage.GEOMETRY] = StageState(FRESH, "the deck is loaded")
        upstream = None                # the earlier stage that is not fresh
        for st in SIGNED:
            if self.state[st].status in (RUNNING, FAILED) and \
                    self.built.get(st) != sig[st] and upstream is None:
                upstream = st
                continue
            if upstream is not None:
                self.state[st] = self._outdated(
                    st, f"waits on {upstream.name.lower()}")
            elif isinstance(sig[st], UnknownSignature):
                self.state[st] = StageState(STALE, sig[st].reason)
                upstream = st
            elif st not in self.ran and self.built.get(st) != sig[st]:
                # never run for this deck (what was built, if anything,
                # was for another deck): its signature moving is no news
                self.state[st] = StageState(PENDING, "not yet computed")
                upstream = st
            elif self.built[st] != sig[st]:
                self.state[st] = StageState(STALE, _WHY[st])
                upstream = st
            else:
                self.state[st] = StageState(FRESH, _FRESH_WHY[st])
        if upstream is not None:
            self.state[Stage.ANALYZE] = self._outdated(Stage.ANALYZE,
                                                       "waits on fly")
        elif self.analyzed_flight != sig[Stage.FLY]:
            self.state[Stage.ANALYZE] = (
                StageState(STALE, "the flight changed since the last "
                                  "analysis")
                if Stage.ANALYZE in self.ran else
                StageState(PENDING, "not yet computed"))
        else:
            self.state[Stage.ANALYZE] = StageState(
                FRESH, "analyzed since the last flight")

    def mark_running(self, stage: Stage) -> None:
        self.state[stage] = StageState(RUNNING)

    def mark_done(self, stages, spec) -> None:
        """Record stages as completed at the spec's current signatures,
        and as run for this deck."""
        sig = signatures(spec)
        for st in stages:
            if st == Stage.ANALYZE:
                self.analyzed_flight = sig[Stage.FLY]
            elif st in sig:
                self.built[st] = sig[st]
            else:
                raise ValueError(f"mark_done: {st!r} has no signature")
            self.ran.add(st)
        self.refresh(spec)

    def mark_failed(self, stage: Stage, error: str) -> None:
        self.state[stage] = StageState(FAILED, error)

    def as_dict(self) -> dict:
        """Plain data for a front end: {stage name: {status, reason}}."""
        return {st.name.lower(): dict(status=s.status, reason=s.reason)
                for st, s in self.state.items()}

    def signatures_dict(self) -> dict:
        """{stage name: signature} of the deck as it stood at the last
        refresh, for the signed stages (each None with no deck). A result
        stamped with a stage's signature (a PE surface carries the Weights
        one) is current while the two match. A signature that cannot be
        computed is None too (the stage's reason says why), so no stamp
        matches it."""
        return {st.name.lower(): (None if isinstance(self.current.get(st),
                                                     UnknownSignature)
                                  else self.current.get(st))
                for st in SIGNED}
