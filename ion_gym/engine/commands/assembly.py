"""assembly.*: open, inspect, edit, solve, fly and save a staged assembly
(an ion_gym.assembly/1 document: posed stages, each an inline deck, a seam
between neighbors, and a beam), over physics.staged_flight.

assembly.load reads and checks a document (staged_flight.check_assembly:
schema, stages, specs, gas, exits, poses, stations, charges, metal
clearance, the beam) and solves nothing; its first stage becomes the live
deck. assembly.select makes another stage the live deck: every existing
command then edits, solves and draws it, and its edits write back to the
document (engine.assembly). assembly.solve builds the named stages (jobs,
through the solver's caches); assembly.seams measures each seam on the
two solves (staged_flight.measure_seam); assembly.fly flies the beam
across every stage (staged_flight.fly_packet), solving the stages that
need it first, and keeps the per-stage counts (staged_flight.stage_counts)
for the Handoff readout; assembly.save writes the document with every
stage's current deck inline; assembly.close returns to a single deck.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from ion_gym.engine import assembly as A
from ion_gym.engine.deckfile import FILENAME_ARG, confine_deck
from ion_gym.engine.jobs import Progress
from ion_gym.engine.pipeline import PipelineState, Stage, signatures
from ion_gym.engine.registry import CommandRefused, command

C_LOAD, C_SHOW, C_SELECT = "assembly.load", "assembly.show", "assembly.select"
C_SOLVE, C_SEAMS, C_FLY = "assembly.solve", "assembly.seams", "assembly.fly"
C_SAVE, C_CLOSE = "assembly.save", "assembly.close"

# The conventions every assembly flight count follows, in the words a
# front end shows under the Handoff tables (physics.staged_flight states
# each where it is implemented).
CONVENTIONS = (
    "Detected is the only transmission: every other ending is a reason an "
    "ion was not detected. A detect station ends the staged flight at its "
    "first in-window crossing.",
    "Fields are never blended: at a seam the ion leaves one stage's field "
    "and enters the next; a live seam is stated with its magnitude, not "
    "refused.",
    "Every count is over the whole packet; a view may draw a subset, never "
    "the statistics.",
    "Positions are world coordinates: each stage's frame is placed by its "
    "declared pose; nothing is placed by inference.",
)


# ------------------------------------------------------------------ text
def _mm(v) -> str:
    """A signed length with at least one decimal: +0.0, +18.0, +12.562."""
    s = f"{float(v):+.6g}"
    return s if ("." in s or "e" in s) else s + ".0"


def pose_text(st) -> str:
    """'x +18.0 mm, no rotation': the stage's declared pose in words."""
    pose = st.get("pose") or {}
    off = (list(pose.get("offset_mm") or []) + [0.0, 0.0, 0.0])[:3]
    parts = [f"x {_mm(off[0])} mm"] + [f"{ax} {_mm(v)} mm"
                                       for ax, v in zip("yz", off[1:])
                                       if float(v) != 0.0]
    rot = pose.get("rot_deg")
    if rot and any(abs(float(r)) > 0.0 for r in rot):
        turn = ("rotated " + ", ".join(f"{float(r):g}" for r in rot)
                + " deg about x, y, z")
    else:
        turn = "no rotation"
    return ", ".join(parts) + f", {turn}"


def exit_text(st, final: bool) -> str:
    ex = st.get("exit")
    if ex:
        sign = "+" if int(ex.get("sign", 1)) > 0 else "−"
        return (f"exit: {ex['axis']} = {float(ex['value_mm']):g} mm, "
                f"{sign}{ex['axis']}")
    return ("final stage: no exit" if final else
            "no exit declared: ions end in this stage")


def gas_text(st, spec) -> str:
    if st.get("gas", "spec") == "vacuum":
        return "vacuum"
    c = spec.collisions
    if getattr(c, "enabled", False):
        return f"{c.gas}, {float(c.P_torr):g} Torr"
    return "vacuum"


def _names(names) -> str:
    names = list(names)
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}"


def _cost(spec) -> dict:
    """What solving one stage costs, from deckfile.sizing_summary, and
    whether its field is already in the disk cache."""
    from ion_gym.engine.deckfile import sizing_summary
    from ion_gym.io import fa_cache
    from ion_gym.physics.sim_build import solved_field_key
    try:
        s = sizing_summary(spec)
        cached = fa_cache.has(solved_field_key(spec))
    except (OSError, ValueError) as e:
        return dict(text=f"cost unknown ({type(e).__name__}: {e})",
                    est_text=None, cached=False)
    return dict(text=f"{s['grid_text']} nodes, est. {s['est_text']}",
                est_text=s["est_text"], cached=bool(cached))


def _solve_line(session, names) -> str:
    """'stack: 41 × 11 nodes, est. < 1 s (not cached); lens2: ...'."""
    parts = []
    for n in names:
        c = _cost(A.stage_spec(session, n))
        parts.append(f"{n}: {c['text']} "
                     f"({'in the cache' if c['cached'] else 'not cached'})")
    return "; ".join(parts)


# ------------------------------------------------------------- the field
def field_state(session, name: str) -> dict:
    """The stage's field as the stage table shows it: state, label, tone."""
    a = session.assembly
    spec = A.stage_spec(session, name)
    if a.held.solving == name:
        return dict(state="solving", label="solving…", tone="info")
    if A.field_current(session, name):
        return dict(state="solved",
                    label=f"solved, {float(spec.geometry.mm_per_gu):g} mm",
                    tone="ok")
    b = A.stage_build(session, name)
    if b is not None and b.field_key == signatures(spec)[Stage.SOLVE]:
        return dict(state="reweight", label="drive changed: re-weight",
                    tone="warn")
    return dict(state="unsolved", label="not solved", tone="plain")


def _source_line(spec) -> str:
    """One line of a stage's own source: distribution, ions per mass,
    energy, axis and masses."""
    from ion_gym.physics.ion_envelope import ion_label_both
    s = spec.source
    ke = (f"{float(s.ke_lo):g} eV" if float(s.ke_lo) == float(s.ke_hi)
          else f"{float(s.ke_lo):g} to {float(s.ke_hi):g} eV")
    masses = ", ".join(ion_label_both(float(m), int(s.charge))
                       for m in s.mz_list)
    return (f"{s.distribution}, {int(s.n_ions)} ion"
            f"{'s' if int(s.n_ions) != 1 else ''} per mass, {ke} along "
            f"+{s.axis}, {masses}")


def beam_line(session) -> str:
    """The assembly's beam in one line (I/O › Assembly)."""
    from ion_gym.physics.ion_envelope import ion_label_both
    from ion_gym.physics.staged_flight import check_beam
    a = session.assembly
    doc = A.document(session)
    beam = doc.get("beam") or {}
    kind = check_beam(doc)
    if kind == "from_stage":
        nm = beam["from_stage"]
        n = int(beam.get("n") or 0)
        count = (f"{n} ion{'s' if n != 1 else ''} per mass (beam.n)"
                 if n > 0 else "the source's own ion count")
        return (f"Born from {nm}'s source (beam.from_stage), {count}: "
                f"{_source_line(A.stage_spec(session, nm))}.")
    charge = int(A.stage_spec(session, a.names[0]).source.charge)
    mass = ion_label_both(float(beam["mz"]), charge)
    if kind == "packet":
        stamp = "stamped" if isinstance(beam.get("source"), dict) \
            else "no stamp"
        return (f"A packet of {len(beam['ions'])} ions (beam.ions, "
                f"{stamp}), {mass}.")
    return f"One ion (beam.p0_mm, beam.v0_mm_us), {mass}."


# ------------------------------------------------------------- flights
def _stale(session, rec) -> dict:
    """Whether the last flight is still the assembly as it stands, and the
    first stage that changed since (with the earliest pipeline stage)."""
    from ion_gym.engine.pipeline import first_changed
    if json.dumps(A.document(session).get("beam"), sort_keys=True) != \
            rec["_beam"]:
        return dict(stale=True, reason="the beam changed since this flight: "
                                       "the result is kept and marked stale; "
                                       "fly again to update")
    for n in session.assembly.names:
        now = signatures(A.stage_spec(session, n))
        changed = first_changed(rec["_signatures"][n], now)
        if changed is not None:
            what = {Stage.RASTER: "a re-solve", Stage.SOLVE: "a re-solve",
                    Stage.WEIGHTS: "a re-weight",
                    Stage.FLY: "a new flight"}[changed]
            return dict(stale=True,
                        reason=(f"{n} changed since this flight ({what}): "
                                f"the result is kept and marked stale; fly "
                                f"again to update"))
    return dict(stale=False, reason=None)


def handoff_view(session):
    """The last assembly flight as a front end shows it, with whether it
    is stale; None before any."""
    a = session.assembly
    rec = a.held.flight
    if rec is None:
        return None
    return dict({k: v for k, v in rec.items() if not k.startswith("_")},
                **_stale(session, rec))


def flight_pipeline(session) -> dict:
    """The whole assembly's Fly and Analyze, {stage: {status, reason}} as
    the pipeline gives a stage's, for a front end to show while the whole
    assembly is what flies (the stage's own pipeline knows only fly.run).
    Fly: running while assembly.fly runs; failed, with the error, when its
    last run failed; fresh when the last flight is the assembly as it
    stands; pending before any flight (nothing has flown: shown quietly);
    stale once the beam or a stage changed after a flight (the Handoff's
    own reason). Analyze: the Handoff, which the flight itself counts:
    fresh with a fresh flight, pending before any flight, else stale,
    waiting on it."""
    from ion_gym.engine.pipeline import FAILED, FRESH, PENDING, RUNNING, \
        STALE
    a = session.assembly
    job = session.job
    if job is not None and job.name == C_FLY:
        fly = dict(status=RUNNING, reason=f"{C_FLY} is running")
    elif a.held.fly_error is not None:
        fly = dict(status=FAILED, reason=a.held.fly_error)
    elif a.held.flight is None:
        fly = dict(status=PENDING, reason="the assembly has not flown yet")
    else:
        st = _stale(session, a.held.flight)
        fly = (dict(status=STALE, reason=st["reason"]) if st["stale"] else
               dict(status=FRESH, reason="the assembly flown as it stands"))
    if fly["status"] == FRESH:
        analyze = dict(status=FRESH, reason="the flight's Handoff counts "
                                            "(Analyze › Handoff)")
    elif a.held.flight is None:
        analyze = dict(status=PENDING, reason="waits on fly")
    else:
        analyze = dict(status=STALE, reason="waits on fly")
    return dict(fly=fly, analyze=analyze)


def _flight_record(session, out, names, seams, base_seed, run, births):
    from ion_gym.physics.staged_flight import END_KIND_WORDS, stage_counts
    counts = stage_counts(out["per_ion"], names)
    kinds = sorted({k for r in counts["stages"] for k in r["ended"]}
                   | {0, 3})
    order = [0, 3, 1, 2, 5]
    kinds = sorted(kinds, key=lambda k: order.index(k) if k in order
                   else len(order) + k)
    columns = ([dict(key="entered", label="Entered"),
                dict(key="handed_on", label="Handed on"),
                dict(key="detected", label="Detected")]
               + [dict(key=f"end_{k}",
                       label=END_KIND_WORDS.get(k, f"kind {k}")
                       .capitalize()) for k in kinds])
    rows = []
    for i, (n, r) in enumerate(zip(names, counts["stages"])):
        st = A.entry(session.assembly, n)
        final = i == len(names) - 1
        spec = A.stage_spec(session, n)
        vals = dict(entered=r["entered"],
                    handed_on=None if final else r["handed_on"],
                    detected=r["detected"])
        vals.update({f"end_{k}": r["ended"].get(k, 0) for k in kinds})
        rows.append(dict(stage=n, label=f"{i + 1} {n}",
                         span=f"{_span(st)} · {gas_text(st, spec)}",
                         values=vals))
    n, det = int(out["n"]), int(out["n_arrived"])
    if out.get("detector_declared"):
        trans = (f"Transmitted (detected): {det} of {n} "
                 f"({100.0 * det / n:.0f} %).")
    else:
        trans = out.get("note") or "No detector declared."
    return dict(
        name=run, n=n, seed=int(base_seed), births=births,
        columns=columns, stages=rows,
        lost_at_birth=counts["lost_at_birth"], detected=det,
        transmitted=trans, losses=dict(out["losses"]), note=out.get("note"),
        T_us=out.get("T_us"), fwhm_ns=out.get("fwhm_ns"), R=out.get("R"),
        seams=seams, conventions=list(CONVENTIONS),
        _signatures={n_: signatures(A.stage_spec(session, n_))
                     for n_ in names},
        _beam=json.dumps(A.document(session).get("beam"), sort_keys=True))


def _seam_rows(session, regions, mz):
    """Each seam measured on the two stages' fields
    (staged_flight.measure_seam), as the seam tables show it."""
    from ion_gym.physics.staged_flight import measure_seam
    out = []
    for i in range(len(regions) - 1):
        ra, rb = regions[i], regions[i + 1]
        if ra.exit is None:
            continue
        m = measure_seam(ra, rb, mz)
        out.append(_seam_row(session, i, m))
    return out


def _seam_row(session, i, m):
    a = session.assembly
    na, nb = a.names[i], a.names[i + 1]
    st = A.entry(a, na)
    row = dict(index=i + 1, from_stage=na, to_stage=nb,
               label=f"{na} → {nb}", plane=_plane_text(st))
    if m is None:
        return row
    e, dc, tol = m["e_max_v_per_mm"], m["e_dc_v_per_mm"], m["tol_v_per_mm"]
    live = not m["ok"]
    row.update(
        measured=True, e_max_v_per_mm=e, e_dc_v_per_mm=dc, tol_v_per_mm=tol,
        e_text=f"{e:.3g} V/mm", dc_text=f"{dc:.3g} V/mm",
        tol_text=f"{tol:g} V/mm", verdict="live" if live else "dead",
        verdict_label="live: advisory" if live else "dead",
        tone="warn" if live else "ok", report=m["report"],
        text=(f"Live: worst-case |E| {e:.3g} V/mm on the plane (DC "
              f"{dc:.3g}), above the {tol:g} V/mm limit. Stated, not "
              f"refused." if live else
              f"Dead: worst-case |E| {e:.3g} V/mm on the plane (DC "
              f"{dc:.3g}), limit {tol:g} V/mm."))
    return row


def _span(st) -> str:
    """'x +0.0 mm to the seam at x = 18 mm': where a stage starts in the
    world (its pose's x) and where it hands on."""
    start = pose_text(st).split(",")[0]
    end = (f"the {_seam_at(st)}" if st.get("exit") else "its own bounds")
    return f"{start} to {end}"


def _seam_at(st) -> str:
    ex = st["exit"]
    return f"seam at {ex['axis']} = {float(ex['value_mm']):g} mm"


def _plane_text(st) -> str:
    ex = st.get("exit") or {}
    sign = "+" if int(ex.get("sign", 1)) > 0 else "−"
    return (f"{ex.get('axis')} = {float(ex.get('value_mm', 0.0)):g} mm "
            f"(world), {st['name']}'s exit, {sign}{ex.get('axis')}")


# --------------------------------------------------------------- commands
def _parse(command, text):
    try:
        doc = json.loads(text)
    except ValueError as e:
        raise CommandRefused(command, f"the text is not JSON: {e}") from e
    if not isinstance(doc, dict):
        raise CommandRefused(command, f"an assembly is a JSON object, got "
                                      f"{type(doc).__name__}")
    return doc


@command(C_LOAD, invalidates=Stage.GEOMETRY, edits_deck=True, new_deck=True)
@dataclass
class Load:
    """Open an assembly (an ion_gym.assembly/1 document) from a file or as
    text, replacing the loaded deck. It is read and checked
    (staged_flight.check_assembly: the schema, the stages and their inline
    specs, gas, exits, poses, stations, one charge, the declared metal's
    clearance, the beam) and NOTHING is solved; its first stage becomes
    the live deck (the stage being edited). Refuses, in the core's words,
    a document any check refuses; the deck loaded before then stays.
    Returns the assembly's name, its stages and the stage being edited."""
    path: str | None = field(default=None, metadata={
        "label": "Assembly file",
        "doc": "The assembly JSON file to open; empty: give it as text."})
    text: str | None = field(default=None, metadata={
        "label": "Assembly JSON",
        "doc": "The whole assembly as JSON text; empty: give a file."})
    loaded_from: str | None = field(default=None, metadata={
        "label": "Loaded from",
        "doc": "The file the text came from, against which inline stages "
               "resolve their meshes. Empty: none."})

    def run(self, session):
        from ion_gym.io.spec_io import load_any_spec
        from ion_gym.physics.staged_flight import check_assembly
        if (self.text is None) == (self.path is None):
            raise CommandRefused(C_LOAD, "give the assembly as text or as a "
                                         "path, exactly one of them")
        where = self.loaded_from
        text = self.text
        if self.path is not None:
            p = Path(self.path)
            if not p.is_file():
                raise CommandRefused(C_LOAD, f"no assembly file at {p}")
            text, where = p.read_text(encoding="utf-8"), str(p)
        doc = _parse(C_LOAD, text)
        try:
            pairs = check_assembly(doc, where or "the text")
        except (ValueError, TypeError, KeyError) as e:
            raise CommandRefused(C_LOAD, str(e)) from e
        specs = {}
        for st, raw in pairs:
            try:
                spec = load_any_spec(json.dumps(raw))
            except (ValueError, TypeError, KeyError) as e:
                raise CommandRefused(C_LOAD, f"stage {st['name']!r}: {e}") \
                    from e
            if where is not None:
                spec._loaded_from = where
            # on a server, every stage's files lie in the allowed folders
            # (the parked stages are solved and flown from here too)
            confine_deck(session, C_LOAD, spec,
                         where=f"stage {st['name']!r}")
            errs = spec.validate()
            if errs:
                raise CommandRefused(C_LOAD, f"stage {st['name']!r} is "
                                             f"refused: {errs}")
            specs[st["name"]] = spec
        names = [st["name"] for st, _raw in pairs]
        if len(set(names)) != len(names):
            raise CommandRefused(C_LOAD, f"two stages share a name: {names}; "
                                         f"every stage needs its own")
        first = names[0]
        session.assembly = A.Assembly(
            doc=doc, path=where, names=names,
            loaded={n: s.to_json() for n, s in specs.items()},
            parked={n: s for n, s in specs.items() if n != first},
            editing=first, base_text="")
        session.spec = specs[first]
        session.build = None
        session.pipeline = PipelineState()
        session.deck_base = None
        session.assembly.base_text = A.document_text(session)
        return dict(name=doc.get("name") or "assembly", stages=names,
                    editing=first,
                    birth=(doc.get("beam") or {}).get("from_stage"))


@command(C_SHOW, query=True)
@dataclass
class Show:
    """The open assembly as plain data: its name, file and schema, whether
    it is edited since it was loaded or saved, its stages in flight order
    (name, coordinates, gas, pose and exit in words, field state, the cost
    of solving it, born here), the beam in one line, the seams (each
    stage's exit, in world coordinates), what Solve all stages would solve
    and what it costs, what each choice of What flies flies (the whole
    assembly or the stage being edited alone: births, seams, what is
    solved first), and the last assembly flight's Handoff (per stage
    entered, handed on, detected and lost by reason; the seams measured
    before it; stale once a stage or the beam changes). Refuses when no
    assembly is open."""

    def run(self, session):
        from ion_gym.engine.display import coords_label
        a = A.need(session, C_SHOW)
        birth = (a.doc.get("beam") or {}).get("from_stage")
        stages = []
        for i, n in enumerate(a.names):
            st = A.entry(a, n)
            spec = A.stage_spec(session, n)
            g = spec.geometry
            final = i == len(a.names) - 1
            gas = gas_text(st, spec)
            stages.append(dict(
                index=i + 1, name=n, editing=(n == a.editing),
                born_here=(n == birth),
                coords_label=coords_label(g.symmetry.coords, g.depth_mm),
                gas=gas,
                frame=f"{coords_label(g.symmetry.coords, g.depth_mm)} · "
                      f"{gas}",
                pose=st.get("pose") or {}, pose_text=pose_text(st),
                exit=st.get("exit"), exit_text=exit_text(st, final),
                field=field_state(session, n), cost=_cost(spec),
                source_flies=(n == birth),
                source_note=(None if n == birth else
                             f"{n}'s own source does not fly in the "
                             f"assembly: "
                             + (f"the beam is born from {birth}'s source."
                                if birth else
                                "the beam is the document's own "
                                "(Ions › Beam)."))))
        unsolved = [n for n in a.names if not A.field_current(session, n)]
        k = len(a.names)
        n_seams = sum(1 for i, n in enumerate(a.names[:-1])
                      if A.entry(a, n).get("exit"))
        edited = A.edited(session)
        return dict(
            name=a.doc.get("name") or "assembly", schema=a.doc.get("schema"),
            file=a.path,
            file_name=(Path(a.path).name if a.path else None),
            header=(f"{a.doc.get('schema')} · "
                    f"{Path(a.path).name if a.path else 'given as text'} · "
                    f"{k} stage{'s' if k != 1 else ''}, {n_seams} "
                    f"seam{'s' if n_seams != 1 else ''}"),
            edited=edited,
            chip=(dict(text="edited, not saved", tone="warn") if edited
                  else dict(text="saved", tone="plain")),
            edited_stages=A.edited_stages(session),
            editing=a.editing, birth=birth, stages=stages,
            beam=dict(line=beam_line(session),
                      kind=_beam_kind(session)),
            seams=[_seam_row(session, i, None)
                   for i, n in enumerate(a.names[:-1])
                   if A.entry(a, n).get("exit")],
            solve=dict(
                stages=unsolved,
                cost=(_solve_line(session, unsolved) if unsolved
                      else "every stage is solved"),
                disabled=(None if unsolved else
                          "every stage is solved for its geometry and "
                          "drive as they stand"),
                note="Solve in the top bar solves the stage being edited."),
            fly=_fly_scopes(session, unsolved),
            handoff=handoff_view(session))


def _beam_kind(session) -> str:
    from ion_gym.physics.staged_flight import check_beam
    return check_beam(A.document(session))


def _fly_scopes(session, unsolved) -> list:
    """What each choice of What flies flies, in words."""
    a = session.assembly
    doc = A.document(session)
    beam = doc.get("beam") or {}
    birth = beam.get("from_stage")
    ed = a.editing
    seams = [n for n in a.names[:-1] if A.entry(a, n).get("exit")]
    seam_where = ", ".join(_seam_at(A.entry(a, n)) for n in seams)
    hops = [a.names[0]]
    for prev, n in zip(a.names[:-1], a.names[1:]):
        ex = A.entry(a, prev).get("exit")
        hops += [_seam_at(A.entry(a, prev)) if ex else "no seam", n]
    path = " → ".join(hops)
    if birth:
        n = int(beam.get("n") or 0)
        count = (f"{n} ions per mass (beam.n)" if n > 0
                 else "its own ion count")
        births_all = (f"{count} from {birth}'s source, posed into the world "
                      f"through {birth}'s pose.")
    else:
        births_all = f"{beam_line(session)} Positions are world coordinates."
    spec = session.spec
    own = (f"{ed}'s own source: {_source_line(spec)}"
           + ("; beam.n does not apply." if ed == birth else
              ". In the assembly this source is not flown."))
    before_all = ("Nothing: the fields are current." if not unsolved else
                  f"Solves {_names(unsolved)} first: "
                  f"{_solve_line(session, unsolved)}.")
    ed_solved = A.field_current(session, ed)
    before_one = ("Nothing: the field is current." if ed_solved else
                  f"Solves {ed} first: {_solve_line(session, [ed])}.")
    return [
        dict(id="all", command=C_FLY, label="Whole assembly",
             sub=f"{path} ({C_FLY})", births=births_all,
             seams=(f"{len(seams)} seam{'s' if len(seams) != 1 else ''} "
                    f"({seam_where}), measured before the flight on both "
                    f"solves; a live seam is stated, never refused."
                    if seams else "None: no stage declares an exit."),
             before=before_all, fly_label="Fly assembly"),
        dict(id="one", command="fly.run",
             label=f"This stage alone: {ed}",
             sub=f"{ed} as a deck, from its own source, to its own bounds "
                 f"(fly.run)", births=own,
             seams="None: one stage flies alone and ends at its own bounds.",
             before=before_one, fly_label=f"Fly {ed} alone")]


@command(C_SELECT, invalidates=Stage.GEOMETRY, edits_deck=True)
@dataclass
class Select:
    """Make a stage the live deck: the stage every workspace edits, solves
    and draws. Its edits write back to the assembly document; the stage
    edited before keeps its edits and its build. Refuses a name that is
    not one of the assembly's stages."""
    stage: str = field(metadata={
        "label": "Stage", "choices_from": "stages",
        "doc": "The stage to edit, by name."})

    def run(self, session):
        a = A.need(session, C_SELECT)
        A.check_stage(a, C_SELECT, self.stage)
        before = a.editing
        A.select(session, self.stage)
        return dict(editing=self.stage, was=before)


@command(C_SOLVE, job=True)
@dataclass
class Solve:
    """Solve (or load from the cache) and weight the field of each named
    stage, in flight order; empty: every stage whose field is not current
    for its geometry and drive. Each stage builds exactly as field.solve
    builds a deck (through the solver's caches). Returns, per stage, where
    its field came from (field_source: 'session', 'cache', 'solved' or
    'built', as field.solve), its seed and its ion count. Run as a job, it
    reports progress per stage and can be stopped."""
    stages: list | None = field(default=None, metadata={
        "label": "Stages", "items": str, "choices_from": "stages",
        "doc": "The stages to solve, by name; empty: every stage not yet "
               "solved for its geometry and drive."})

    def run(self, session):
        from ion_gym.io import fa_cache
        from ion_gym.physics.sim_build import solved_field_key
        a = A.need(session, C_SOLVE)
        names = (list(self.stages) if self.stages is not None else
                 [n for n in a.names if not A.field_current(session, n)])
        for n in names:
            A.check_stage(a, C_SOLVE, n)
        self.stages = names
        job = session.job
        out = []
        for k, n in enumerate(names):
            if job is not None:
                job.latest = Progress(k, len(names), f"solving {n}")
            key = solved_field_key(A.stage_spec(session, n))
            before = fa_cache.has(key)
            a.held.solving = n
            try:
                b, built = A.ensure_stage_build(session, n, C_SOLVE)
            finally:
                a.held.solving = None
            source = ("session" if not built else "cache" if before
                      else "solved" if fa_cache.has(key) else "built")
            out.append(dict(stage=n, field_source=source, seed=int(b.seed),
                            n_ions=int(b.births.shape[0])))
        return dict(stages=out,
                    note=(None if names else
                          "every stage was current: nothing was solved"))


@command(C_SEAMS, query=True)
@dataclass
class Seams:
    """Each seam (a stage's exit plane, in world coordinates) measured on
    the two stages' solved fields (staged_flight.measure_seam): the
    worst-case |E| on the plane over every drive phase, its DC part, the
    limit, and the verdict (dead, or live: stated, never refused). A seam
    whose two stages are not both solved for their geometry and drive as
    they stand is listed unmeasured, with the reason. Refuses when no
    assembly is open."""

    def run(self, session):
        from ion_gym.physics.staged_flight import measure_seam
        a = A.need(session, C_SEAMS)
        mz = float((A.document(session).get("beam") or {})["mz"])
        rows = []
        for i, n in enumerate(a.names[:-1]):
            if not A.entry(a, n).get("exit"):
                continue
            nb = a.names[i + 1]
            missing = [x for x in (n, nb)
                       if not A.field_current(session, x)]
            if missing:
                row = _seam_row(session, i, None)
                row.update(measured=False,
                           text=(f"Not measured: needs both stages solved "
                                 f"({_names(missing)} "
                                 f"{'is' if len(missing) == 1 else 'are'} "
                                 f"not)."))
                rows.append(row)
                continue
            try:
                m = measure_seam(A.region(session, n), A.region(session, nb),
                                 mz)
            except ValueError as e:
                raise CommandRefused(C_SEAMS, f"seam {n} → {nb}: {e}") \
                    from e
            rows.append(_seam_row(session, i, m))
        return dict(seams=rows)


@command(C_FLY, job=True)
@dataclass
class Fly:
    """Fly the assembly's beam through every stage (staged_flight.
    fly_packet): born from the birth stage's source (beam.from_stage) or
    the document's packet, posed into the world, flown through each stage
    in its own field and handed across each seam. Every stage whose build
    is not current is solved first, inside this job (through the solver's
    caches). The seams are measured before the flight. Keeps the flight as
    the assembly's Handoff (assembly.show): per stage entered, handed on,
    detected and lost by reason, every count over the whole packet; and
    every ion's path in world coordinates, which the View's whole assembly
    draws (view.paths with subject 'assembly'). A
    one-ion beam flies as a packet of one. seed: the packet's base seed
    (collisions); empty: the beam's own, else 0; the one used is recorded
    here. Run as a job, it reports progress per stage solved and per ion,
    and can be stopped (a stopped flight keeps nothing: its counts would
    cover part of the packet)."""
    seed: int | None = field(default=None, metadata={
        "label": "Seed",
        "doc": "The packet's base seed (each ion's collisions); empty: the "
               "beam's own seed, else 0."})

    def run(self, session):
        import sys

        from ion_gym.engine.jobs import _is_interrupt
        a = A.need(session, C_FLY)
        a.held.fly_error = None
        try:
            out = self._fly(session, a)
        finally:
            # a failure, on its way out unchanged, is recorded for the
            # pipeline's Fly (flight_pipeline); a stop keeps the flight
            # before it and is not a failure, whether it ended the flight
            # (JobStopped) or a stage's solve before it (the core's
            # SolveInterrupted, RasterInterrupted)
            e = sys.exc_info()[1]
            if e is not None and not _is_interrupt(e):
                a.held.fly_error = (f"{C_FLY} failed: {type(e).__name__}: "
                                    f"{e}")
        return out

    def _fly(self, session, a):
        from ion_gym.engine.runs import run_name
        from ion_gym.physics.staged_flight import (check_assembly,
                                                   check_beam,
                                                   check_beam_rows,
                                                   fly_packet, stage_births)
        doc = A.document(session)
        try:
            check_assembly(doc, a.path or "the assembly")
        except (ValueError, TypeError, KeyError) as e:
            raise CommandRefused(C_FLY, str(e)) from e
        why = A.fly_refusal(session)
        if why is not None:
            # before any stage is built: nothing is solved for a flight
            # that cannot start
            raise CommandRefused(C_FLY, why)
        job = session.job
        steps = len(a.names)
        for k, n in enumerate(a.names):
            if job is not None:
                job.latest = Progress(k, steps, f"building {n}")
            a.held.solving = n
            try:
                A.ensure_stage_build(session, n, C_FLY)
            finally:
                a.held.solving = None
        regions = [A.region(session, n) for n in a.names]
        kind = check_beam(doc)
        beam = dict(doc["beam"])
        if kind == "from_stage":
            # the birth stage's relative files (a births file, meshes)
            # resolve against the assembly's file, as its loaded stage does
            beam = stage_births(doc, loaded_from=a.path)
            check_beam_rows(beam["ions"])
            births = (f"{len(beam['ions'])} ions from "
                      f"{beam['from_stage']}'s source (beam.from_stage), made "
                      f"in {beam['from_stage']}'s frame and posed into the "
                      f"world ({pose_text(A.entry(a, beam['from_stage']))}).")
        elif kind == "packet":
            births = (f"{len(beam['ions'])} ions of the document's packet "
                      f"(beam.ions), in world coordinates.")
        else:
            beam["ions"] = [list(beam["p0_mm"]) + list(beam["v0_mm_us"])
                            + [float(beam.get("tob_us", 0.0))]]
            births = "One ion (beam.p0_mm, beam.v0_mm_us), flown as a " \
                     "packet of one."
        base = (self.seed if self.seed is not None
                else int(beam.get("seed") or 0))
        self.seed = int(base)
        seams = _seam_rows(session, regions, float(beam["mz"]))
        n_ions = len(beam["ions"])
        started = time.monotonic()

        def tracker(rows):
            from ion_gym.engine.jobs import JobStopped
            for i, r in enumerate(rows):
                if job is not None and job.stopping:
                    # a packet's counts cover the whole packet; a part
                    # of it is not kept
                    raise JobStopped(f"{C_FLY} stopped at ion {i} of "
                                     f"{n_ions}: {job.stop_reason}")
                if job is not None:
                    job.latest = Progress(i, n_ions, "flying")
                yield r

        # every ion's path is kept (world coordinates, staged_flight's), for
        # the View's whole assembly; the view thins what it draws by the one
        # rule (view_scene.path_decimation), never the counts
        out = fly_packet(regions, beam, check_seams=True, tracker=tracker,
                         keep_traces=n_ions, seed=self.seed)
        # a name the last flight does not have, so a front end that keys
        # the flight's paths by it reads the new ones
        name = run_name(session, a.doc.get("name") or "assembly")
        last = None if a.held.flight is None else a.held.flight["name"]
        k, run = 2, name
        while run == last:
            run, k = f"{name} #{k}", k + 1
        rec = _flight_record(session, out, a.names, seams, self.seed, run,
                             births)
        rec["elapsed_s"] = round(time.monotonic() - started, 2)
        rec["_traces"] = out["traces"]
        rec["_per_ion"] = out["per_ion"]
        rec["_charge"] = int(A.stage_spec(session, a.names[0]).source.charge)
        a.held.flight = rec
        return handoff_view(session)


@command(C_SAVE, effect=True)
@dataclass
class Save:
    """Write the assembly document with every stage's current deck inline
    (the edits made in every workspace) and the beam as edited. With a
    path: writes that file, .json added when its name lacks it, refusing a
    name ending in another file kind's ending (deckfile.save_name), one
    inside the shipped examples and a folder that does not exist; the
    assembly then counts as saved there. Without one: returns the bytes and
    the file name, for a front end to send to this computer (the name given
    in filename, .json added when it lacks it; empty, the assembly's own
    file name); the assembly does not count as saved. Returns {path,
    n_bytes, written} (the file written, its size on disk) or {data,
    filename, n_bytes}."""
    path: str | None = field(default=None, metadata={
        "label": "File",
        "doc": "The assembly file to write (.json, added when the name "
               "lacks it); empty: the bytes are returned for a download "
               "instead."})
    filename: str | None = field(default=None, metadata=FILENAME_ARG)

    def run(self, session):
        from ion_gym.engine.deckfile import (_slug_name, save_folder,
                                             save_path, sent_name, written)
        from ion_gym.io.paths import is_shipped_example
        from ion_gym.io.sim_spec import write_text_atomic
        a = A.need(session, C_SAVE)
        name = sent_name(C_SAVE, self.filename, self.path is None,
                         (Path(a.path).name if a.path
                          else _slug_name(a.doc.get("name") or "assembly")))
        text = A.document_text(session)
        if self.path is None:
            data = text.encode("utf-8")
            return dict(data=data, filename=name, n_bytes=len(data))
        p = save_path(session, C_SAVE, self.path)
        if is_shipped_example(p):
            raise CommandRefused(C_SAVE, f"{p} is inside the shipped "
                                         f"examples, which are read-only; "
                                         f"write under another folder")
        save_folder(C_SAVE, p.parent)
        write_text_atomic(p, text)
        a.path = str(p)
        a.base_text = text
        return dict(path=str(p), **written(p))


@command(C_CLOSE, invalidates=Stage.GEOMETRY, edits_deck=True)
@dataclass
class Close:
    """Close the assembly, leaving a single deck: the stage being edited
    stays loaded as the deck, with its build. Edits not saved stay in the
    history (Undo reopens the assembly as it was). Refuses when no
    assembly is open."""

    def run(self, session):
        from ion_gym.engine.deckfile import set_base
        a = A.need(session, C_CLOSE)
        edited = A.edited(session)
        name = a.doc.get("name") or "assembly"
        session.assembly = None
        set_base(session, None, "loaded")
        return dict(closed=name, deck=session.spec.name,
                    unsaved=edited)
