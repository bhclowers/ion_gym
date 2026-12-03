"""drive.*: electrode voltages and drive groups. A drive change re-weights
the cached bases; it never re-solves.

The travelling-wave commands (drive.build_tw, drive.retune_tw,
drive.reverse_tw) call the core's own builders in io.sim_spec
(build_travelling_wave, retune_travelling_wave, reverse_travelling_wave),
so a wave built here is the wave a notebook builds. drive.list_tw reads
the ladders back the way the core finds them, every RF group named
<prefix><integer>, and lists as waves the ones is_wave accepts.

drive.build_dc_ladder makes a linear DC ladder from its electrodes in one
step; its dry run answers what it would build (the match of a name
pattern, the members in order with each one's voltage from the core's own
dc_group_member_values, the refusals) and changes nothing. Ordering by the
number in the names is the core's name_number_order, which
drive.autonumber_dc also uses for by='name'.

Both builders take a name pattern (Add by name) and match it with one
rule, match_names; each says what it leaves out (a DC ladder: an electrode
in another ladder; a traveling wave: none but those already picked).
"""
from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field
from types import SimpleNamespace

from ion_gym.engine.commands.sections import (AMPLITUDE_LABEL, DOCS,
                                              V_IN_LABEL, V_OUT_LABEL,
                                              dc_members)
from ion_gym.engine.pipeline import FRESH, Stage
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.io.sim_spec import DC_GROUP_MODES, RF_WAVEFORMS


def _electrode(name, session, electrode):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    els = session.spec.geometry.electrodes
    for e in els:
        if e.name == electrode:
            return e
    raise CommandRefused(name, f"no electrode {electrode!r}; the deck has "
                               f"{[e.name for e in els]}")


@command("drive.set_dc", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclass
class SetDC:
    """Set one electrode's DC voltage."""
    electrode: str = field(metadata={
        "label": "Electrode",
        "doc": "The electrode to set. A member of a 'set'-mode DC ladder "
               "is refused: its DC comes from the ladder's first and last "
               "electrode voltages.",
        "choices_from": "electrodes"})
    volts: float = field(metadata={
        "label": "DC voltages",
        "unit": "V",
        "doc": "Static (DC) potential on the electrode. In an 'add'-mode "
               "ladder the ladder's value is added on top of it."})

    def run(self, session):
        e = _electrode("drive.set_dc", session, self.electrode)
        if not math.isfinite(self.volts):
            raise CommandRefused("drive.set_dc",
                                 f"volts must be finite, got {self.volts!r}")
        if e.dc_group is not None:
            grp = next((g for g in session.spec.geometry.dc_groups
                        if g.name == e.dc_group), None)
            if grp is None:
                raise CommandRefused(
                    "drive.set_dc", f"electrode {e.name!r} names DC group "
                                    f"{e.dc_group!r}, which the deck does "
                                    f"not declare")
            if getattr(grp, "mode", "set") == "set":
                raise CommandRefused(
                    "drive.set_dc",
                    f"electrode {e.name!r} takes its DC from group "
                    f"{grp.name!r} (mode 'set'); change the group's end "
                    f"voltages instead")
        e.dc = float(self.volts)
        return dict(electrode=e.name, volts=e.dc)


# ------------------------------------------------------------ name patterns
# Add by name, in every builder that takes a pattern (drive.build_dc_ladder,
# drive.build_tw): one matching rule, one answer
def _and(names) -> str:
    """'a', 'a and b', 'a, b and c'."""
    names = [str(n) for n in names]
    if len(names) <= 1:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _glob(pattern: str):
    """A name pattern as a regular expression: * any run of characters
    (none included), ? exactly one, every other character itself; the
    whole name, capital and small letters as written."""
    return re.compile("".join(
        ".*" if ch == "*" else "." if ch == "?" else re.escape(ch)
        for ch in pattern), re.DOTALL)


def match_names(spec, pattern, picked, held=None, kind="", kinds="") -> dict:
    """What a name pattern adds to the picked electrodes, for a builder
    that takes a pattern: every match in the deck's order, less those
    already picked and those the builder cannot take. held(electrode)
    names the group that keeps an electrode from the builder (None: the
    builder can take it), a `kind` ("DC ladder"; `kinds` the words for
    several, "those ladders"); with no `held`, only those already picked
    are left out. Returns pattern, matched, added, not_added
    ([{electrode, why}]) and said ({text, tone})."""
    rx = _glob(pattern)
    els = spec.geometry.electrodes
    matched = [e for e in els if rx.fullmatch(e.name)]
    added, already, elsewhere = [], [], {}
    for e in matched:
        group = None if held is None else held(e)
        if e.name in picked:
            already.append(e.name)
        elif group is not None:
            elsewhere.setdefault(group, []).append(e.name)
        else:
            # the builder takes it: nothing keeps it out
            added.append(e.name)
    if not matched:
        loose = re.compile(rx.pattern, re.DOTALL | re.IGNORECASE)
        case = any(loose.fullmatch(e.name) for e in els)
        text = (f"No electrode matches {pattern}"
                f"{' (capital and small letters differ)' if case else ''}.")
        tone = "warn"
    else:
        k = len(matched)
        text = (f"{k} match{'es' if k == 1 else ''} {pattern}; "
                f"{len(added)} added"
                f"{f', {len(already)} already picked' if already else ''}.")
        if elsewhere:
            n_out = sum(len(v) for v in elsewhere.values())
            parts = "; ".join(f"{_and(v)}, in {kind} {g!r}"
                              for g, v in elsewhere.items())
            place = "it" if len(elsewhere) == 1 else kinds
            text += (f" Not added: {parts}; take "
                     f"{'it' if n_out == 1 else 'them'} out of {place} "
                     f"first.")
        tone = "ok" if added and not elsewhere else "warn"
    return dict(pattern=pattern, matched=[e.name for e in matched],
                added=added,
                not_added=[dict(electrode=n, why=f"in {kind} {g!r}")
                           for g, v in elsewhere.items() for n in v],
                said=dict(text=text, tone=tone))


def check_pattern(C, pattern) -> None:
    """Refuse an empty name pattern; None (no pattern) passes."""
    if pattern is not None and pattern == "":
        raise CommandRefused(C, "pattern is empty; give a name pattern "
                                "(* any run of characters, ? one) or "
                                "leave it out")


# a name pattern's help, as each builder that takes one gives it: how it
# matches and where its matches go; each builder adds what it leaves out
PATTERN_DOC = ("* stands for any run of characters and ? for one; the "
               "pattern matches the whole name, capital and small letters "
               "as written. Its matches are added after the electrodes "
               "given, in the deck's order")


# --------------------------------------------------------- travelling waves
# a phase group is <prefix><integer> (io.sim_spec.travelling_wave_groups
# names them so; retune_travelling_wave reads the integer as the index)
_PHASE_GROUP = re.compile(r"^(?P<prefix>.*\D)(?P<k>\d+)$")


def _need_spec(name, session):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    return session.spec


def _check_prefix(name, prefix):
    if not prefix or not prefix.strip() or prefix != prefix.strip():
        raise CommandRefused(name, f"prefix {prefix!r} must be a non-empty "
                                   f"name without surrounding spaces (an "
                                   f"empty prefix matches every group)",
                             arg="prefix")
    if prefix[-1].isdigit():
        raise CommandRefused(name, f"prefix {prefix!r} ends in a digit, "
                                   f"which would read as part of the phase "
                                   f"index that follows it", arg="prefix")


def _square_duty(name, k, n, waveform):
    """The duty for 'electrodes up' k of n phases (square waves only)."""
    if k is None:
        return None
    if waveform != "square":
        raise CommandRefused(name, f"electrodes_up applies to a square wave "
                                   f"only; the waveform is {waveform!r}",
                             arg="electrodes_up")
    if not 1 <= int(k) < n:
        raise CommandRefused(name, f"electrodes_up {k} is outside 1..{n - 1} "
                                   f"for {n} phases", arg="electrodes_up")
    return int(k) / n


def _validate_groups(name, groups):
    for gr in groups:
        try:
            gr.validate()
        except ValueError as e:
            raise CommandRefused(name, str(e)) from e


def tw_ladders(spec) -> list:
    """Every traveling-wave ladder in the deck, read as the core reads
    one: the RF groups named <prefix><integer> (two or more per prefix),
    in phase-index order. For each: prefix, n_phases, groups, the members
    of each group, each wave parameter the groups share, and the electrode
    the wave moves toward (toward, or None with toward_why); a parameter
    the deck does not determine is None and named in not_recoverable with
    the reason."""
    by_prefix: dict = {}
    for gr in spec.geometry.rf_groups:
        m = _PHASE_GROUP.match(gr.name)
        if m:
            by_prefix.setdefault(m["prefix"], []).append((int(m["k"]), gr))
    out = []
    for prefix, rows in by_prefix.items():
        if len(rows) < 2:
            continue
        rows.sort(key=lambda r: r[0])
        groups = [gr for _k, gr in rows]
        names = [gr.name for gr in groups]
        n = len(groups)
        missing: dict = {}

        def shared(attr, _groups=groups, _missing=missing):
            vals = [getattr(gr, attr) for gr in _groups]
            if all(v == vals[0] for v in vals):
                return vals[0]
            _missing[attr] = f"the phase groups differ: {vals}"
            return None

        amp, freq = shared("amplitude_v"), shared("frequency_hz")
        wave, off = shared("waveform"), shared("offset_v")
        duty = shared("duty")
        k_up = None
        if wave == "square" and duty is not None:
            k = round(duty * n)
            if 1 <= k < n and k / n == duty:
                k_up = k
            else:
                missing["electrodes_up"] = (f"duty {duty} is not a whole "
                                            f"number of the {n} phases")
        phases = [float(gr.phase_deg) for gr in groups]
        step = _phase_step(phases)
        if step is None:
            missing["phase_step_deg"] = (f"the phases {phases} do not "
                                         f"advance by one step")
        members = {gr.name: [e.name for e in spec.geometry.electrodes
                            if gr.name in (e.rf_groups or [])]
                   for gr in groups}
        # the ladder's order is not stored: the deck's electrode order is
        # given when it reproduces the cyclic assignment (electrode j in
        # phase group j % n), which is all a rebuild needs
        ladder = [e for e in spec.geometry.electrodes
                  if any(nm in (e.rf_groups or []) for nm in names)]
        cyclic = all(
            [nm for nm in names if nm in (e.rf_groups or [])]
            == [names[j % n]] for j, e in enumerate(ladder))
        if not cyclic:
            missing["electrodes"] = ("the ladder order is not stored, and "
                                     "the deck's electrode order does not "
                                     "reproduce a cyclic assignment; see "
                                     "members")
        others = [gr.name for gr in spec.geometry.rf_groups
                  if gr.name.startswith(prefix) and gr.name not in names]
        electrodes = [e.name for e in ladder] if cyclic else None
        toward, toward_why = _toward(step, wave, freq, electrodes)
        out.append(dict(
            prefix=prefix, n_phases=n, groups=names, electrodes=electrodes,
            members=members, waveform=wave, electrodes_up=k_up,
            duty=duty, frequency_hz=freq, amplitude_v=amp, offset_v=off,
            # + 0.0: a reversed ladder's -0.0 start reads as 0
            phase_step_deg=step, start_phase_deg=phases[0] + 0.0,
            toward=toward,
            toward_why=toward_why, also_matched=others,
            not_recoverable=missing))
    return out


# a phase that matches k x step from the first group's phase to within this
# (degrees, modulo 360) is on the ladder: room for the float rounding of the
# modulo, never for a group set to a different phase
_PHASE_MATCH_DEG = 1e-9


def _phase_step(phases):
    """The one step by which a ladder's phases advance (group k at the first
    group's phase + k x step, modulo 360), or None when they do not. The
    first group's phase is free: adding one angle to every phase shifts
    the wave in time and leaves its step and direction unchanged. The step
    is given in (-180, 180], so phases that wrap past 360 (350, 35, 80)
    read as +45, not -315; any step equal modulo 360 is the same wave."""
    step = phases[1] - phases[0]
    for k, p in enumerate(phases):
        d = (p - phases[0] - k * step) % 360.0
        if min(d, 360.0 - d) > _PHASE_MATCH_DEG:
            return None
    step %= 360.0
    return step - 360.0 if step > 180.0 else step


def is_wave(ladder) -> bool:
    """True when a ladder tw_ladders lists is a traveling wave: three or
    more phase groups, or two with a direction of travel (a phase step
    the core's direction rule reads as one; io.sim_spec.tw_heading). A
    name alone never makes a wave: a pair of groups 180 degrees apart (a
    confinement RF named RF1, RF2) has no direction and stays RF. The one
    test drive.list_tw, the traveling-wave choices and the viewer's drive
    coloring (view.scene) all use."""
    from ion_gym.io.sim_spec import tw_heading
    n = int(ladder["n_phases"])
    if n >= 3:
        return True
    if n == 2 and ladder["frequency_hz"] is not None:
        heading, _why = tw_heading(ladder["phase_step_deg"],
                                   ladder["waveform"])
        return heading is not None
    return False


def _not_wave_note(ladder):
    """Why a ladder named like a wave is not one, in a sentence."""
    groups = ", ".join(ladder["groups"])
    return (f"{groups}: named like a traveling wave's phase groups, but "
            f"{ladder['toward_why']}; treated as RF, not as a traveling "
            f"wave")


def _toward(step, wave, freq, electrodes):
    """(toward, why): the ladder electrode the wave moves toward, from its
    phase step and waveform by the core's direction rule
    (sim_spec.tw_heading): the first ladder electrode or the last. None,
    with the reason, when they set no direction, the groups do not share
    one frequency, or the ladder's order is not known."""
    from ion_gym.io.sim_spec import tw_heading
    if freq is None:
        return None, ("the phase groups' frequencies differ, so they are "
                      "not one wave")
    heading, why = tw_heading(step, wave)
    if heading is None:
        return None, why
    if electrodes is None:
        return None, ("the ladder order is not known (see not_recoverable), "
                      "so its end electrodes are not")
    return (electrodes[0] if heading < 0 else electrodes[-1]), None


def _ladder(name, spec, prefix):
    for t in tw_ladders(spec):
        if t["prefix"] == prefix:
            return t
    raise CommandRefused(name, f"no traveling wave with prefix {prefix!r}; "
                               f"the deck has "
                               f"{[t['prefix'] for t in tw_ladders(spec)]}")


@command("drive.build_tw", invalidates=Stage.WEIGHTS, edits_deck=True,
         dry_run=True)
@dataclass
class BuildTW:
    """Lay a traveling wave on an ordered list of electrodes in one step
    (io.sim_spec.build_travelling_wave): n_phases RF groups named
    <prefix>0, <prefix>1, ... at stepped phases, and electrode j assigned
    to group j % n_phases (added to its other RF groups). A previous wave
    with the same prefix is replaced unless replace_existing is false. A
    name pattern adds every electrode it matches, in the deck's order,
    after those given; the phases step along that order. With dry_run
    nothing changes: the answer is the match, the ladder as the build
    would take it and the build's refusal, if any (the build tried on a
    copy of the deck), for a front end to show before the build. Returns
    the groups created and the electrodes assigned."""
    electrodes: list = field(metadata={
        "label": "Ladder, in order",
        "doc": "The ladder's electrodes in order along the wave (with any "
               "the pattern adds, at least 2); electrode j drives with "
               "phase group j % n_phases.",
        "choices_from": "electrodes"})
    pattern: str | None = field(default=None, metadata={
        "label": "Add by name",
        "doc": PATTERN_DOC + ", the order the phases step along. One in "
                             "another wave or RF group is added too: the "
                             "builder adds the phase group to its others."})
    n_phases: int | None = field(default=None, metadata={
        "label": "Phases",
        "empty": "needed to build",
        "doc": "Number of distinct phases, >= 2 (4 and 8 are common for "
               "SLIM). Needed to build."})
    waveform: str = field(default="square", metadata={
        "label": "Waveform",
        "choices": RF_WAVEFORMS,
        "doc": "'square' (the stepped SLIM traveling wave) or 'sin'. A "
               "'table' wave needs breakpoints the builder does not give, "
               "so it is refused."})
    electrodes_up: int | None = field(default=None, metadata={
        "label": "Electrodes up",
        "doc": "Square wave: how many adjacent ladder electrodes are high "
               "at any instant, 1..n_phases-1; sets each group's duty to "
               "electrodes_up / n_phases. Empty: duty 0.5."})
    frequency_hz: float = field(default=25e3, metadata={
        "label": "Frequency",
        "unit": "Hz", "doc": "Drive frequency of every phase group."})
    amplitude_v: float = field(default=50.0, metadata={
        "label": AMPLITUDE_LABEL,
        "unit": "V",
        "doc": "Amplitude, zero to peak, of every phase group. A unipolar "
               "0..V drive is amplitude V/2 with offset V/2."})
    offset_v: float = field(default=0.0, metadata={
        "label": "Offset",
        "unit": "V",
        "doc": "Static offset of every phase group (0: bipolar about "
               "ground)."})
    phase_step_deg: float | None = field(default=None, metadata={
        "label": "Phase step",
        "unit": "deg",
        "empty": "first electrode toward the last",
        "doc": "Phase step from one group to the next. The sign sets the "
               "direction of travel (drive.reverse_tw flips it). Empty: "
               "the wave moves away from the first ladder electrode, "
               "toward the last: -360 / n_phases, since each later "
               "electrode then lags the one before it (with 2 phases, 180, "
               "a standing pattern either way)."})
    start_phase_deg: float = field(default=0.0, metadata={
        "label": "Start phase",
        "unit": "deg",
        "doc": "Phase of the first group; group k gets start + k x step. "
               "It sets where the wave's wells sit at t = 0, which matters "
               "for a slow wave whose wells barely move during a flight; "
               "it does not change the step or the direction."})
    prefix: str = field(default="TW", metadata={
        "label": "Group prefix",
        "doc": "Name prefix of the phase groups (<prefix>0, <prefix>1, "
               "...); not ending in a digit."})
    replace_existing: bool = field(default=True, metadata={
        "label": "Replace existing wave",
        "doc": "Replace a wave already built with this prefix (its groups "
               "and assignments). False refuses when a group of that name "
               "exists."})
    dry_run: bool = field(default=False, metadata={
        "label": "Preview only",
        "doc": "Answer what the build would do and change nothing: the "
               "match of the pattern (matched, added, not_added, said), the "
               "ladder as the build would take it (electrodes) and the "
               "build's refusals, found by building on a copy of the "
               "deck."})

    def run(self, session):
        C = "drive.build_tw"
        spec = _need_spec(C, session)
        check_pattern(C, self.pattern)
        picked = [str(n) for n in self.electrodes]
        # nothing keeps a match out but being picked already: the builder
        # takes an electrode in another wave or RF group (it adds the
        # phase group to the electrode's others) and refuses only one
        # named twice
        match = (None if self.pattern is None
                 else match_names(spec, self.pattern, picked))
        names = picked + (match["added"] if match is not None else [])
        if self.dry_run:
            rows, why, summary = self._preview(names)
            return dict(electrodes=names, members=rows,
                        columns=[dict(key="index", label="No.", unit=None),
                                 dict(key="electrode", label="Electrode",
                                      unit=None),
                                 dict(key="group", label="Phase group",
                                      unit=None),
                                 dict(key="phase_deg", label="Phase",
                                      unit="deg")],
                        preview_why=why, summary=summary,
                        refusals=self._trial(C, spec, names),
                        **(match or dict(pattern=None, matched=None,
                                         added=None, not_added=None,
                                         said=None)))
        return self._build(C, spec, names)

    def _step(self, n) -> float:
        """The phase step the wave is laid with: the one given, else the
        step that moves it from the first ladder electrode toward the last
        (sim_spec.tw_step_first_to_last)."""
        from ion_gym.io.sim_spec import tw_step_first_to_last
        if self.phase_step_deg is not None:
            return float(self.phase_step_deg)
        return tw_step_first_to_last(n)

    def _preview(self, names) -> tuple:
        """(rows, why, summary): each ladder electrode in order with the
        phase group it drives with and that group's phase (the core's
        travelling_wave_groups, as the build lays them), and a line on the
        wave and where it moves; or no rows and why there are none yet."""
        from ion_gym.io.sim_spec import travelling_wave_groups
        if len(names) < 2:
            return [], (f"Pick at least 2 electrodes; {len(names)} picked. "
                        f"Each one's phase group and phase show here."), None
        if self.n_phases is None or int(self.n_phases) < 2:
            return [], ("Give the number of phases (2 or more); each "
                        "electrode's phase group and phase show here."), None
        n = int(self.n_phases)
        step = self._step(n)
        groups = travelling_wave_groups(
            n, phase_step_deg=step, prefix=self.prefix,
            start_phase_deg=float(self.start_phase_deg))
        rows = [dict(index=j, electrode=nm, group=groups[(j - 1) % n].name,
                     phase_deg=float(groups[(j - 1) % n].phase_deg))
                for j, nm in enumerate(names, start=1)]
        toward, why = _toward(step, self.waveform, float(self.frequency_hz),
                              names)
        where = (f"moves from {names[0]} toward {toward}"
                 if toward == names[-1]
                 else f"moves toward {toward}, the first electrode"
                 if toward is not None else why)
        return rows, None, (f"{len(names)} electrodes on {n} phase groups, a "
                            f"step of {step:g} deg: {where}")

    def _trial(self, C, spec, names) -> list:
        """The build's refusals ([{electrodes, why}], empty when it would
        build), from building on a copy of the deck."""
        try:
            self._build(C, copy.deepcopy(spec), names)
        except CommandRefused as e:
            # the refusal is the answer here, given in the build's words
            return [dict(electrodes=[], why=e.reason)]
        return []

    def _build(self, C, spec, names) -> dict:
        """Lay the wave on `names`, in that order, as asked."""
        from ion_gym.io.sim_spec import build_travelling_wave
        _check_prefix(C, self.prefix)
        if len(names) < 2:
            raise CommandRefused(C, f"a traveling wave needs at least 2 "
                                    f"ladder electrodes, got {names}",
                                 arg="electrodes")
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise CommandRefused(C, f"electrode(s) {dup} named more than "
                                    f"once", arg="electrodes")
        if self.n_phases is None:
            raise CommandRefused(C, "n_phases is not given; the number of "
                                    "phases is needed to build",
                                 arg="n_phases")
        n = int(self.n_phases)
        if n < 2:
            raise CommandRefused(C, f"n_phases must be >= 2, got {n}",
                                 arg="n_phases")
        if not math.isfinite(float(self.start_phase_deg)):
            raise CommandRefused(C, f"start_phase_deg must be finite, got "
                                    f"{self.start_phase_deg!r}",
                                 arg="start_phase_deg")
        new = [f"{self.prefix}{k}" for k in range(n)]
        have = [g.name for g in spec.geometry.rf_groups]
        # the builder drops every group whose name starts with the prefix:
        # one that is not a phase group of that prefix would be lost
        # without a word, so it is refused instead
        stray = [g for g in have if g.startswith(self.prefix)
                 and not re.fullmatch(re.escape(self.prefix) + r"\d+", g)]
        if self.replace_existing and stray:
            raise CommandRefused(C, f"prefix {self.prefix!r} also matches "
                                    f"group(s) {stray}, which replacing the "
                                    f"wave would remove; choose another "
                                    f"prefix", arg="prefix")
        if not self.replace_existing:
            clash = [g for g in have if g in new]
            if clash:
                raise CommandRefused(C, f"group(s) {clash} already exist; "
                                        f"choose another prefix, or replace "
                                        f"the existing wave", arg="prefix")
        duty = _square_duty(C, self.electrodes_up, n, self.waveform)
        kw = {} if duty is None else dict(duty=duty)
        try:
            groups = build_travelling_wave(
                spec, names, n, frequency_hz=float(self.frequency_hz),
                amplitude_v=float(self.amplitude_v),
                waveform=self.waveform, offset_v=float(self.offset_v),
                phase_step_deg=self._step(n),
                prefix=self.prefix, replace_existing=self.replace_existing,
                start_phase_deg=float(self.start_phase_deg), **kw)
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        _validate_groups(C, [g for g in spec.geometry.rf_groups
                             if g.name in groups])
        return dict(groups=groups, electrodes=names, n_phases=n,
                    duty=(duty if duty is not None else 0.5))


@command("drive.retune_tw", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclass
class RetuneTW:
    """Retune an existing traveling wave in one step
    (io.sim_spec.retune_travelling_wave): every value given is written to
    every phase group of the wave (every RF group whose name starts with
    the prefix); each group keeps its phase unless phase_step_deg re-steps
    the ladder or start_phase_deg moves its start. Empty arguments are
    unchanged. Returns the groups retuned."""
    prefix: str = field(metadata={
        "label": "Traveling wave",
        "doc": "The wave's group-name prefix (drive.list_tw lists them).",
        "choices_from": "travelling_waves"})
    amplitude_v: float | None = field(default=None, metadata={
        "label": AMPLITUDE_LABEL,
        "unit": "V", "doc": "Amplitude, zero to peak, of every phase "
                            "group."})
    frequency_hz: float | None = field(default=None, metadata={
        "label": "Frequency",
        "unit": "Hz", "doc": "Drive frequency of every phase group."})
    waveform: str | None = field(default=None, metadata={
        "label": "Waveform",
        "choices": RF_WAVEFORMS,
        "doc": "Waveform of every phase group: 'square' or 'sin' ('table' "
               "needs breakpoints and is refused unless the groups have "
               "them)."})
    offset_v: float | None = field(default=None, metadata={
        "label": "Offset",
        "unit": "V", "doc": "Static offset of every phase group."})
    electrodes_up: int | None = field(default=None, metadata={
        "label": "Electrodes up",
        "doc": "Square wave: electrodes high at any instant, 1..N-1 for "
               "the wave's N phase groups; sets each group's duty to "
               "electrodes_up / N."})
    phase_step_deg: float | None = field(default=None, metadata={
        "label": "Phase step",
        "unit": "deg",
        "doc": "Re-step the ladder: group k (in phase-index order) gets "
               "phase start + k x step, the start kept unless Start phase "
               "is given. Empty: every phase is kept."})
    start_phase_deg: float | None = field(default=None, metadata={
        "label": "Start phase",
        "unit": "deg",
        "doc": "Phase of the first group. Alone, it shifts every phase by "
               "one angle (the steps kept); with a phase step, group k "
               "gets start + k x step. It sets where the wave's wells sit "
               "at t = 0, which matters for a slow wave. Empty: kept."})

    def run(self, session):
        from ion_gym.io.sim_spec import retune_travelling_wave
        C = "drive.retune_tw"
        spec = _need_spec(C, session)
        _check_prefix(C, self.prefix)
        given = {k: getattr(self, k) for k in (
            "amplitude_v", "frequency_hz", "waveform", "offset_v",
            "electrodes_up", "phase_step_deg", "start_phase_deg")
            if getattr(self, k) is not None}
        if not given:
            raise CommandRefused(C, "names no value to change")
        for k in ("phase_step_deg", "start_phase_deg"):
            v = given.get(k)
            if v is not None and not math.isfinite(float(v)):
                raise CommandRefused(C, f"{k} must be finite, got {v!r}")
        tw = [g for g in spec.geometry.rf_groups
              if g.name.startswith(self.prefix)]
        if not tw:
            have = [g.name for g in spec.geometry.rf_groups]
            raise CommandRefused(C, f"no RF group starts with "
                                    f"{self.prefix!r}; the deck has {have}")
        wave = self.waveform
        if wave is None and self.electrodes_up is not None:
            waves = sorted({g.waveform for g in tw})
            if len(waves) != 1:
                raise CommandRefused(C, f"the phase groups' waveforms differ "
                                        f"({waves}); give waveform with "
                                        f"electrodes_up")
            wave = waves[0]
        duty = _square_duty(C, self.electrodes_up, len(tw), wave)
        try:
            names = retune_travelling_wave(
                spec, amplitude_v=self.amplitude_v,
                frequency_hz=self.frequency_hz, waveform=self.waveform,
                duty=duty, offset_v=self.offset_v,
                phase_step_deg=self.phase_step_deg, prefix=self.prefix,
                start_phase_deg=self.start_phase_deg)
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        _validate_groups(C, tw)
        return dict(groups=names, changed=sorted(given))


@command("drive.reverse_tw", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclass
class ReverseTW:
    """Reverse a traveling wave's direction of travel
    (io.sim_spec.reverse_travelling_wave): every phase of the groups whose
    name starts with the prefix is negated; amplitude, frequency,
    waveform, duty and offset are untouched. Doing it twice restores the
    wave. Returns the groups reversed."""
    prefix: str = field(metadata={
        "label": "Traveling wave",
        "doc": "The wave's group-name prefix (drive.list_tw lists them). "
               "Every group whose name starts with it is reversed, so a "
               "ladder split into halves stays continuous.",
        "choices_from": "travelling_waves"})

    def run(self, session):
        from ion_gym.io.sim_spec import reverse_travelling_wave
        C = "drive.reverse_tw"
        spec = _need_spec(C, session)
        _check_prefix(C, self.prefix)
        try:
            names = reverse_travelling_wave(spec, prefix=self.prefix)
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        return dict(groups=names)


@command("drive.list_tw", query=True)
@dataclass
class ListTW:
    """The traveling waves in the loaded deck, read as the core reads
    them (RF groups named <prefix><integer>, two or more per prefix), and
    kept when they are waves (is_wave: three or more phase groups, or two
    with a direction of travel). For each: prefix,
    n_phases, groups in phase order, the ladder's electrodes (in an order
    that reproduces the cyclic assignment, or None), each group's
    members, and the shared waveform, electrodes_up, duty, frequency_hz,
    amplitude_v, offset_v and phase_step_deg; start_phase_deg is the
    first group's phase, the start the step counts from (any start is
    the same wave shifted in time; drive.build_tw and drive.retune_tw
    take it as Start phase). toward is the ladder
    electrode the wave moves toward (the first or the last of
    `electrodes`, from the sign of the phase step: io.sim_spec.tw_heading;
    drive.reverse_tw swaps it); it is None, with the reason in
    toward_why, for a step of 0 or 180 deg (a standing pattern), an
    unknown step, a 'table' waveform (it ignores the phase), groups that
    differ in waveform or frequency, or an unknown ladder order. A
    parameter the deck does
    not determine is None and named in not_recoverable with the reason;
    also_matched names other groups the prefix matches, which retune and
    reverse also change. A ladder named like a wave that is not one (a
    confinement pair RF1, RF2 at 0 and 180 deg) is in not_waves instead,
    with the same fields and a note saying why. Returns
    {travelling_waves: [...], not_waves: [...]}."""

    def run(self, session):
        spec = _need_spec("drive.list_tw", session)
        ladders = tw_ladders(spec)
        return dict(
            travelling_waves=[t for t in ladders if is_wave(t)],
            not_waves=[dict(t, note=_not_wave_note(t)) for t in ladders
                       if not is_wave(t)])


# ------------------------------------------------------------ DC ladders
def _solve_mask(masks, i, el):
    """An electrode's solve mask, keyed as the builders key it: by the
    declared name (planar, r-z), else by the declared basis or the 1-based
    list position (the STL rasterizers); None when there is none."""
    if el.name in masks:
        return masks[el.name]
    if el.basis is not None and el.basis in masks:
        return masks[el.basis]
    return masks.get(i + 1)


# the order a DC ladder is built in (drive.build_dc_ladder's order): the
# label of each, as the builder's choices read them
LADDER_ORDERS = ("number", "picked")
LADDER_ORDER_LABELS = {"number": "By the number in the name",
                       "picked": "As picked"}


def _no_number_words(no_number) -> str:
    one = len(no_number) == 1
    return (f"{_and(no_number)} {'has' if one else 'have'} no number in "
            f"{'its name' if one else 'their names'}")


def _tie_words(tie) -> str:
    return (f"{_and(tie)} order the same (their numbers and text are equal; "
            f"leading zeros do not count)")


def name_order_refusals(names) -> tuple:
    """(ordered, no_number, ties, refusals): names by the number in them
    (the core's name_number_order; ordered None when refused), the names
    with no number, the groups that order the same, and each refusal as
    {electrodes, why}."""
    from ion_gym.io.sim_spec import name_number_order
    ordered, no_number, ties = name_number_order(names)
    lead = f"{LADDER_ORDER_LABELS['number']} is refused"
    out = []
    if no_number:
        out.append(dict(electrodes=list(no_number),
                        why=f"{lead}: {_no_number_words(no_number)}."))
    for tie in ties:
        out.append(dict(electrodes=list(tie),
                        why=f"{lead}: {_tie_words(tie)}."))
    return ordered, no_number, ties, out


def _next_free_ladder(spec) -> str:
    """The first of DC1, DC2, ... that no DC ladder in the deck is named."""
    have = {g.name for g in spec.geometry.dc_groups}
    k = 1
    while f"DC{k}" in have:
        k += 1
    return f"DC{k}"


def _ends(members) -> str:
    return (f"{members[0]} first, {members[-1]} last" if len(members) > 1
            else f"{members[0]}" if members else "")


def _order_said(asked, used, picked, ordered, no_number, ties) -> dict:
    """The line under the builder's Order, {text, tone}: which order the
    ladder runs in and why."""
    if not picked:
        return dict(text=(f"{LADDER_ORDER_LABELS['number']} when every "
                          f"picked name has one; "
                          f"{LADDER_ORDER_LABELS['picked'].lower()} "
                          f"otherwise."), tone="plain")
    if used == "number" and ordered is not None:
        if len(picked) == 1:
            return dict(text=f"Every picked name has a number "
                             f"({picked[0]}).", tone="ok")
        return dict(text=(f"Every picked name has a number, so the ladder "
                          f"runs by it: {_ends(ordered)}."), tone="ok")
    if used == "number":
        why = "; ".join(([_no_number_words(no_number)] if no_number else [])
                        + [_tie_words(t) for t in ties])
        return dict(text=(f"{why}. Order them as picked, or by z once the "
                          f"field is solved."), tone="err")
    if asked is None:
        return dict(text=(f"{_no_number_words(no_number)}, so the ladder "
                          f"runs as picked: {_ends(picked)}."), tone="plain")
    return dict(text=f"As picked: {_ends(picked)}.", tone="plain")


@command("drive.build_dc_ladder", invalidates=Stage.WEIGHTS, edits_deck=True,
         dry_run=True)
@dataclass
class BuildDCLadder:
    """Make a DC ladder from its electrodes in one step: a new linear
    ladder (interp 'linear', not uniform) whose members are numbered 1 to
    N in ladder order, so the first electrode voltage lands on the first
    member and the last on the last, those between stepped evenly. The
    order is the electrodes' order as given, or by the number in their
    names (digit runs compared as whole numbers, so E9 comes before E10),
    read once here and stored as ladder numbers. A name pattern adds every
    electrode it matches, in the deck's order, after those given; one
    already in another DC ladder is left out and named. With dry_run
    nothing changes: the answer is what the build would do (the match,
    the members in order with each one's voltage, the order and why, a
    one-line summary and every refusal), for a front end to show before
    the build. Returns the ladder, its members in order and the summary."""
    electrodes: list = field(metadata={
        "label": "Members",
        "doc": "The ladder's electrodes, as picked (with any the pattern "
               "adds, at least 2). Each must be in no other DC ladder.",
        "choices_from": "electrodes"})
    name: str | None = field(default=None, metadata={
        "label": "Ladder name",
        "doc": "A name no ladder in the deck has; the next free DC1, DC2, "
               "… to start.",
        "empty": "the next free DC<n>"})
    pattern: str | None = field(default=None, metadata={
        "label": "Add by name",
        "doc": PATTERN_DOC + "; one in another DC ladder is left out and "
                             "named."})
    order: str | None = field(default=None, metadata={
        "label": "Order",
        "choices": LADDER_ORDERS, "choice_labels": LADDER_ORDER_LABELS,
        "doc": "number: by the numbers in the names, compared piece by "
               "piece (003_E1 before 038_E36, E9 before E10); a name with "
               "no number, or two that order the same (E01 and E1), is "
               "refused by name. picked: as the electrodes are given. "
               "Empty: by number when every name has one, else as picked.",
        "empty": "by number when every name has one"})
    v_in: float | None = field(default=None, metadata={
        "label": V_IN_LABEL, "unit": "V", "empty": "needed to build",
        "doc": "The voltage on the first electrode of the ladder. Needed "
               "to build."})
    v_out: float | None = field(default=None, metadata={
        "label": V_OUT_LABEL, "unit": "V", "empty": "needed to build",
        "doc": "The voltage on the last electrode; those between are "
               "stepped evenly by their number. Needed to build."})
    mode: str = field(default="set", metadata={
        "label": "Mode", "choices": DC_GROUP_MODES,
        "doc": DOCS["drive.set_dc_group"]["mode"]})
    dry_run: bool = field(default=False, metadata={
        "label": "Preview only",
        "doc": "Answer what the build would do and change nothing: the "
               "match of the pattern (matched, added, not_added, said), the "
               "members in order with each one's voltage (members, columns), "
               "the order and why (order, order_said), a summary and the "
               "refusals."})

    def run(self, session):
        C = "drive.build_dc_ladder"
        spec = _need_spec(C, session)
        check_pattern(C, self.pattern)
        plan = self._plan(spec)
        if self.dry_run:
            return plan
        if plan["refusals"]:
            raise CommandRefused(C, " ".join(r["why"]
                                             for r in plan["refusals"]))
        return self._build(C, spec, plan)

    def _plan(self, spec) -> dict:
        """What the build would do, refusals included; changes nothing."""
        els = {e.name: e for e in spec.geometry.electrodes}
        have = [g.name for g in spec.geometry.dc_groups]
        name = self.name if self.name is not None else _next_free_ladder(spec)
        refusals = []
        if name.strip() == "" or name != name.strip():
            refusals.append(dict(electrodes=[], why=(
                f"A ladder name is needed, without spaces around it; got "
                f"{name!r}.")))
        elif name in have:
            refusals.append(dict(electrodes=[], why=(
                f"DC ladder {name!r} already exists; give a name no ladder "
                f"in the deck has.")))
        picked = [str(n) for n in self.electrodes]
        match = (None if self.pattern is None else match_names(
            spec, self.pattern, picked,
            held=lambda e: (e.dc_group if e.dc_group not in (None, name)
                            else None),
            kind="DC ladder", kinds="those ladders"))
        if match is not None:
            picked += match["added"]
        refusals += self._member_refusals(els, picked, name)
        ordered, no_number, ties, order_refusals = name_order_refusals(picked)
        used = self.order
        if used is None:
            used = "number" if not no_number else "picked"
        members = picked
        if used == "number":
            refusals += order_refusals
            members = ordered if ordered is not None else []
        if len(picked) < 2:
            refusals.append(dict(electrodes=list(picked), why=(
                f"A ladder needs at least 2 electrodes; "
                f"{len(picked) if picked else 'none'} picked"
                f"{f' ({_and(picked)})' if picked else ''}.")))
        missing = [lbl for v, lbl in ((self.v_in, V_IN_LABEL),
                                      (self.v_out, V_OUT_LABEL)) if v is None]
        if missing:
            refusals.append(dict(electrodes=[], why=(
                f"{_and(missing).capitalize()} "
                f"{'is' if len(missing) == 1 else 'are'} not given.")))
        rows, summary = self._preview(members, missing)
        key, head = (("added_v", "Added") if self.mode == "add"
                     else ("dc_v", "DC"))
        return dict(
            name=name, electrodes=picked, order=used,
            order_said=_order_said(self.order, used, picked, ordered,
                                   no_number, ties),
            members=rows,
            columns=[dict(key="dc_index", label="No.", unit=None),
                     dict(key="electrode", label="Electrode", unit=None),
                     dict(key=key, label=head, unit="V")],
            summary=summary, refusals=refusals,
            **(match or dict(pattern=None, matched=None, added=None,
                             not_added=None, said=None)))

    @staticmethod
    def _member_refusals(els, picked, name) -> list:
        """The picked electrodes the deck cannot take into a new ladder:
        not in the deck, picked twice, or in another DC ladder."""
        out = []
        unknown = [n for n in picked if n not in els]
        if unknown:
            one = len(unknown) == 1
            out.append(dict(electrodes=unknown, why=(
                f"{_and(unknown)} {'is' if one else 'are'} not "
                f"{'an electrode' if one else 'electrodes'} of the deck.")))
        dup = sorted({n for n in picked if picked.count(n) > 1})
        if dup:
            out.append(dict(electrodes=dup, why=(
                f"{_and(dup)} {'is' if len(dup) == 1 else 'are'} picked "
                f"more than once.")))
        elsewhere = {}
        for n in dict.fromkeys(picked):
            e = els.get(n)
            if e is not None and e.dc_group is not None \
                    and e.dc_group != name:
                elsewhere.setdefault(e.dc_group, []).append(n)
        for g, names in elsewhere.items():
            one = len(names) == 1
            out.append(dict(electrodes=names, why=(
                f"{_and(names)} {'is' if one else 'are'} in DC ladder "
                f"{g!r}; take {'it' if one else 'them'} out of it first.")))
        return out

    def _preview(self, members, missing) -> tuple:
        """(rows, summary): each member's number and voltage (the core's
        dc_group_member_values for a linear ladder numbered 1 to N; None
        while a voltage is not given) and the one-line summary (None
        until both voltages are given and there are 2 or more members)."""
        from ion_gym.io.sim_spec import DCGroupSpec, dc_group_member_values
        key = "added_v" if self.mode == "add" else "dc_v"
        if missing or not members:
            return [{"dc_index": i, "electrode": n, key: None}
                    for i, n in enumerate(members, start=1)], None
        grp = DCGroupSpec(name="preview", v_in=float(self.v_in),
                          v_out=float(self.v_out), interp="linear",
                          mode=self.mode, uniform=False)
        mem = [SimpleNamespace(name=n, dc_index=i, dc_weight=None)
               for i, n in enumerate(members, start=1)]
        vals = dc_group_member_values(grp, mem)
        rows = [{"dc_index": m.dc_index, "electrode": m.name,
                 key: vals[m.name]} for m in mem]
        if len(members) < 2:
            return rows, None
        step = (float(self.v_out) - float(self.v_in)) / (len(members) - 1)
        span = (f"adds {self.v_in:g} to {self.v_out:g} V to each one's own DC"
                if self.mode == "add" else f"{self.v_in:g} to {self.v_out:g} V")
        return rows, (f"{len(members)} electrodes · {span} · {step:g} V a "
                      f"step · mode {self.mode}")

    def _build(self, C, spec, plan) -> dict:
        """Add the ladder and number its members 1 to N, as planned."""
        from ion_gym.io.sim_spec import DCGroupSpec
        before = set(spec.dc_ladder_errors())
        spec.geometry.dc_groups.append(DCGroupSpec(
            name=plan["name"], v_in=float(self.v_in), v_out=float(self.v_out),
            interp="linear", mode=self.mode, uniform=False))
        by_name = {e.name: e for e in spec.geometry.electrodes}
        for row in plan["members"]:
            e = by_name[row["electrode"]]
            e.dc_group, e.dc_index = plan["name"], row["dc_index"]
        try:
            spec.resolve_dc_groups()
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        # what the deck's own check refuses that it did not before (a
        # session's restore puts the deck back on the refusal)
        errs = [x for x in spec.dc_ladder_errors() if x not in before]
        if errs:
            raise CommandRefused(C, f"the deck refuses the ladder: {errs}")
        return dict(group=plan["name"],
                    members=[r["electrode"] for r in plan["members"]],
                    order=plan["order"], mode=self.mode,
                    summary=plan["summary"])


# drive.autonumber_dc's ways to number a ladder, each with its label
AUTONUMBER_BY = ("z", "name")
AUTONUMBER_BY_LABELS = {"z": "Axial position (z)",
                        "name": "The number in the name"}


@command("drive.autonumber_dc", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclass
class AutonumberDC:
    """Number a DC ladder's members 1, 2, ... in one of two ways. By z
    (the default): by ascending axial center of their solve masks
    (io.lattice.mask_axial_center_mm), so the first electrode voltage
    lands on the member at the lowest axial position; the order comes
    from the geometry the solver used, so it needs the field built for the
    deck's current geometry, and it is refused on a 2-D x-y cross-section
    (no axial order) and for a member with no solve mask. By name: by the
    number in the members' names (the order drive.build_dc_ladder builds
    by), with no solve; a name with no number, or two that order the
    same, is refused by name. Returns the members in their new order
    (with their axial centers, by z)."""
    name: str = field(metadata={
        "label": "DC ladder",
        "doc": "The DC ladder to number.", "choices_from": "dc_groups"})
    by: str = field(default="z", metadata={
        "label": "Number by",
        "choices": AUTONUMBER_BY, "choice_labels": AUTONUMBER_BY_LABELS,
        "doc": "z: by the members' axial positions in the solved field "
               "(needs a fresh field). name: by the number in their names, "
               "digit runs compared as whole numbers (E9 before E10); no "
               "solve needed."})

    def run(self, session):
        C = "drive.autonumber_dc"
        spec = _need_spec(C, session)
        have = [g.name for g in spec.geometry.dc_groups]
        if self.name not in have:
            raise CommandRefused(C, f"no DC ladder {self.name!r}; the deck "
                                    f"has {have}")
        if self.by == "name":
            return self._by_name(C, spec)
        if self.by != "z":
            raise CommandRefused(C, f"by must be one of {list(AUTONUMBER_BY)}"
                                    f", got {self.by!r}")
        return self._by_z(C, session, spec)

    def _by_name(self, C, spec) -> dict:
        """Number the members by the number in their names."""
        members = dc_members(spec, self.name)
        if not members:
            raise CommandRefused(C, f"DC ladder {self.name!r} has no member")
        ordered, _no_number, _ties, refusals = name_order_refusals(members)
        if ordered is None:
            raise CommandRefused(C, " ".join(r["why"] for r in refusals))
        by_name = {e.name: e for e in spec.geometry.electrodes}
        out = []
        for n, nm in enumerate(ordered, start=1):
            by_name[nm].dc_index = n
            out.append(dict(electrode=nm, dc_index=n))
        try:
            spec.resolve_dc_groups()
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        return dict(group=self.name, by="name", members=out)

    def _by_z(self, C, session, spec) -> dict:
        """Number the members by the axial centers of their solve masks."""
        from ion_gym.io.lattice import mask_axial_center_mm
        masks = getattr(getattr(session.build, "model", None), "el_masks",
                        None)
        st = session.pipeline.state[Stage.RASTER]
        if not masks or st.status != FRESH:
            why = ("no field has been built" if not masks
                   else f"the raster is {st.status} ({st.reason})")
            raise CommandRefused(C, f"needs the solve masks of the deck's "
                                    f"current geometry, and {why}; run "
                                    f"field.solve first")
        h = spec.geometry.mm_per_gu
        rows, no_mask = [], []
        for i, el in enumerate(spec.geometry.electrodes):
            if el.dc_group != self.name:
                continue
            m = _solve_mask(masks, i, el)
            if m is None or not m.any():
                no_mask.append(el.name)
                continue
            zc = mask_axial_center_mm(m, spec.geometry.coords, h)
            if zc is None:
                raise CommandRefused(C, "this is a 2-D x-y cross-section: z "
                                        "is the uniform direction, so the "
                                        "masks have no axial order")
            rows.append((zc, i))
        if no_mask:
            raise CommandRefused(C, f"member(s) {no_mask} have no solve mask "
                                    f"to read a position from")
        if not rows:
            raise CommandRefused(C, f"DC ladder {self.name!r} has no member")
        out = []
        for n, (zc, i) in enumerate(sorted(rows), start=1):
            el = spec.geometry.electrodes[i]
            el.dc_index = n
            out.append(dict(electrode=el.name, dc_index=n, axial_mm=zc))
        try:
            spec.resolve_dc_groups()
        except ValueError as e:
            raise CommandRefused(C, str(e)) from e
        return dict(group=self.name, by="z", members=out)


@command("drive.import_groups", invalidates=Stage.WEIGHTS, edits_deck=True)
@dataclass
class ImportGroups:
    """Replace the loaded deck's RF drive groups and DC ladders with
    another deck's (io.sim_spec.load_drive_template), leaving geometry,
    physics, integration and source as they are. Every electrode's group
    and ladder membership is cleared, since the old groups are gone; each
    electrode keeps its own DC. Refuses a file that is not a readable,
    valid deck. Returns the groups removed and loaded, how many
    electrodes had their membership cleared, so the swap is never silent,
    and the refusals the deck now meets until electrodes join the new
    groups (a DC ladder needs its members), which a solve would give;
    summary says it all in one line."""
    path: str = field(metadata={
        "label": "Deck file",
        "doc": "The deck JSON file whose drive groups and DC ladders to "
               "take."})

    def run(self, session):
        from pathlib import Path

        from ion_gym.engine.deckfile import parse_deck
        from ion_gym.io.sim_spec import load_drive_template
        C = "drive.import_groups"
        spec = _need_spec(C, session)
        p = Path(self.path)
        if not p.is_file():
            raise CommandRefused(C, f"no deck file at {p}")
        source, _doc = parse_deck(C, p.read_text(encoding="utf-8"),
                                  loaded_from=str(p))
        errs = source.validate()
        if errs:
            raise CommandRefused(C, f"deck {source.name!r} in {p} is "
                                    f"refused: {errs}")
        report = load_drive_template(spec, source)
        # a ladder with no member yet is refused until electrodes join it:
        # stated in the result (the next step is the assignment), not
        # refused here, or no deck with a ladder could be imported
        return dict(report, source=source.name, path=str(p),
                    refusals=list(spec.validate()),
                    summary=import_summary(report, source.name, p.name))


def _counted(names, one, many):
    """'no RF group', '1 RF group (a)', '2 RF groups (a, b)'."""
    if not names:
        return f"no {one}"
    return (f"{len(names)} {one if len(names) == 1 else many} "
            f"({', '.join(names)})")


def import_summary(report, source, file_name) -> str:
    """drive.import_groups' report (io.sim_spec.load_drive_template) in one
    line: what came, what went, how many electrodes lost their membership
    and where to assign them."""
    came = (f"{_counted(report['rf_loaded'], 'RF group', 'RF groups')} and "
            f"{_counted(report['dc_loaded'], 'DC ladder', 'DC ladders')}")
    went = [_counted(names, one, many) for names, one, many in (
        (report["rf_removed"], "RF group", "RF groups"),
        (report["dc_removed"], "DC ladder", "DC ladders")) if names]
    removed = (f"removed {' and '.join(went)}" if went else
               "the loaded deck had no group to remove")
    return (f"Imported {came} from {source!r} ({file_name}); {removed}. "
            f"{report['electrodes_cleared']} of "
            f"{report['electrodes_total']} electrodes lost their group "
            f"membership; their DC values are kept. Assign them in Drives › "
            f"Electrodes (Undo brings the old groups back).")
