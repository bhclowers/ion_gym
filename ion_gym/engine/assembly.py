"""The session's open assembly: an ion_gym.assembly/1 document, its stages,
the stage being edited, and what each stage has built.

One stage at a time is the stage being edited. Its spec IS session.spec,
its build session.build and its pipeline session.pipeline, so every
existing command (drive.*, source.*, field.solve, fly.run, view.*) edits,
solves and draws it unchanged. The other stages are parked here, each
with its own build and pipeline; assembly.select swaps the live stage.

Edits write back to the document: document() serializes every stage
whose spec differs from the spec it was loaded as; a stage left unchanged
keeps its entry exactly as loaded (so a non-birth stage's inherited source
is not written out). The beam lives in the document itself.

Undo: the session's undo snapshot carries snapshot(session) beside the
live spec, so undoing a stage edit, a select, a beam change, a load or a
close restores the assembly as it was. Builds, pipelines and the last
flight are caches that follow the stages' content (each is checked
against its stage's signatures before use), so the snapshots share them
rather than copy them.
"""
from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field

from ion_gym.engine.pipeline import PipelineState, Stage, signatures
from ion_gym.engine.registry import CommandRefused


@dataclass
class Held:
    """What an assembly keeps beside its document, shared by every undo
    snapshot of it: each parked stage's build and pipeline, the last
    assembly flight's record, the stage assembly.solve is building, and
    why the last assembly.fly failed (None when it did not)."""
    builds: dict = field(default_factory=dict)
    pipelines: dict = field(default_factory=dict)
    flight: dict | None = None
    solving: str | None = None
    fly_error: str | None = None


@dataclass
class Assembly:
    """doc       the document: stage entries as loaded, the beam as edited
    path      the file it was loaded from or last saved to (None: text)
    names     the stage names, in flight order
    loaded    name -> the stage's spec JSON as loaded (edits are measured
              against it)
    parked    name -> the SimSpec of each stage not being edited
    editing   the stage being edited (its spec is session.spec)
    base_text the document as last loaded or saved (edited, not saved)
    held      the shared caches (Held)"""
    doc: dict
    path: str | None
    names: list
    loaded: dict
    parked: dict
    editing: str
    base_text: str
    held: Held = field(default_factory=Held)


def need(session, command: str) -> Assembly:
    """The session's assembly; refuses by name when none is open."""
    a = session.assembly
    if a is None:
        raise CommandRefused(command, "no assembly is loaded; open one "
                                      "with assembly.load")
    return a


def entry(a: Assembly, name: str) -> dict:
    """The document's entry of the named stage."""
    for st in a.doc["stages"]:
        if st["name"] == name:
            return st
    raise ValueError(f"stage {name!r} is not in the assembly "
                     f"({a.names})")


def stage_spec(session, name: str):
    """The named stage's spec as it is now (the live deck for the stage
    being edited)."""
    a = session.assembly
    return session.spec if name == a.editing else a.parked[name]


def stage_build(session, name: str):
    a = session.assembly
    return session.build if name == a.editing else a.held.builds.get(name)


def stage_pipeline(session, name: str) -> PipelineState:
    a = session.assembly
    if name == a.editing:
        return session.pipeline
    p = a.held.pipelines.get(name)
    if p is None:
        p = PipelineState()
        a.held.pipelines[name] = p
    p.refresh(a.parked[name])
    return p


def check_stage(a: Assembly, command: str, name: str) -> str:
    if name not in a.names:
        raise CommandRefused(command, f"no stage {name!r} in the assembly; "
                                      f"its stages are {a.names}")
    return name


def document(session) -> dict:
    """The assembly document as it is now: every stage edited since the
    load written back from its spec, the beam as edited."""
    a = session.assembly
    doc = copy.deepcopy(a.doc)
    for st in doc["stages"]:
        spec = stage_spec(session, st["name"])
        if spec.to_json() != a.loaded[st["name"]]:
            st["spec"] = spec.to_dict()
    return doc


def document_text(session) -> str:
    return json.dumps(document(session), indent=1)


def edited(session) -> bool:
    """True when the document differs from the one last loaded or saved."""
    return document_text(session) != session.assembly.base_text


def edited_stages(session) -> list:
    a = session.assembly
    return [n for n in a.names
            if stage_spec(session, n).to_json() != a.loaded[n]]


# ------------------------------------------------------------ the live stage
def select(session, name: str) -> None:
    """Make the named stage the live deck: the stage being edited is
    parked with its build and pipeline, and the named one installed."""
    a = session.assembly
    if name == a.editing:
        return
    a.parked[a.editing] = session.spec
    a.held.builds[a.editing] = session.build
    a.held.pipelines[a.editing] = session.pipeline
    session.spec = a.parked.pop(name)
    session.build = a.held.builds.pop(name, None)
    session.pipeline = a.held.pipelines.pop(name, None) or PipelineState()
    a.editing = name


def snapshot(session):
    """What undo restores of the assembly (None: none is open)."""
    a = session.assembly
    if a is None:
        return None
    return dict(doc=json.dumps(a.doc), path=a.path, names=list(a.names),
                loaded=dict(a.loaded),
                parked={n: s.to_json() for n, s in a.parked.items()},
                editing=a.editing, base_text=a.base_text, held=a.held)


def restore(session, snap) -> None:
    """Put the assembly back as `snap` holds it. The caller has restored
    session.spec (the live stage's spec in the snapshot). The live stage's
    build and pipeline go back to the stage they belong to."""
    from ion_gym.io.sim_spec import SimSpec
    cur = session.assembly
    if cur is not None:
        # park the build and pipeline the session holds with their stage
        cur.held.builds[cur.editing] = session.build
        cur.held.pipelines[cur.editing] = session.pipeline
    if snap is None:
        session.assembly = None
        return
    held = snap["held"]
    parked = {n: SimSpec.from_json(t) for n, t in snap["parked"].items()}
    if snap["path"] is not None:
        # an inline stage resolves its meshes against the assembly's file
        for sp in [session.spec, *parked.values()]:
            sp._loaded_from = snap["path"]
    session.assembly = Assembly(
        doc=json.loads(snap["doc"]), path=snap["path"],
        names=list(snap["names"]), loaded=dict(snap["loaded"]),
        parked=parked, editing=snap["editing"],
        base_text=snap["base_text"], held=held)
    b = held.builds.pop(snap["editing"], None)
    p = held.pipelines.pop(snap["editing"], None)
    if cur is None:
        # from a single deck (a close undone): the session's build and
        # pipeline are the stage's own unless the assembly parked one
        session.build = b if b is not None else session.build
        session.pipeline = p if p is not None else session.pipeline
    else:
        session.build = b
        session.pipeline = p if p is not None else PipelineState()


# --------------------------------------------------------------- the field
def build_current(session, name: str) -> bool:
    """True when the stage's build was made for its spec as it is now
    (runs.build_matches: its JSON, births file and solved field)."""
    from ion_gym.engine.runs import build_matches
    return build_matches(stage_build(session, name),
                         stage_spec(session, name))


def field_current(session, name: str) -> bool:
    """True when the stage's build holds the field for its geometry and
    drive as they are now (a source or station edit keeps it)."""
    b = stage_build(session, name)
    if b is None:
        return False
    sig = signatures(stage_spec(session, name))
    return (b.field_key == sig[Stage.SOLVE]
            and b.weights_signature == sig[Stage.WEIGHTS])


class StageSession:
    """What runs.ensure_build reads of a session, for a parked stage: its
    spec, build and pipeline, the session's job (so a stop reaches the
    solver) and build options. ensure_build then builds the parked stage
    exactly as it builds the live one."""

    def __init__(self, session, name: str):
        a = session.assembly
        self.spec = a.parked[name]
        self.build = a.held.builds.get(name)
        self.pipeline = stage_pipeline(session, name)
        self.job = session.job
        self.build_options = session.build_options
        self.results = None


class StageView:
    """A session as the view commands read it, for a stage that is not
    being edited (the View's Show of that stage): the stage's own spec and
    build; everything else (the stored runs, the active run, the job, the
    figure folder, the field layer's cache) is the session's, read and
    written through."""

    def __init__(self, session, name: str):
        object.__setattr__(self, "_session", session)
        object.__setattr__(self, "spec", stage_spec(session, name))
        object.__setattr__(self, "build", stage_build(session, name))

    def __getattr__(self, key):
        return getattr(self._session, key)

    def __setattr__(self, key, value):
        setattr(self._session, key, value)


def ensure_stage_build(session, name: str, command: str):
    """The named stage's build for its spec as it is now, made (through
    the solver's caches) when there is none. Returns (build, built: True
    when a build was made now)."""
    from ion_gym.engine.runs import build_is_current, ensure_build
    a = session.assembly
    if name == a.editing:
        fresh = build_is_current(session)
        return ensure_build(session, command), not fresh
    proxy = StageSession(session, name)
    fresh = build_is_current(proxy)
    b = ensure_build(proxy, command)
    a.held.builds[name] = b
    a.held.pipelines[name] = proxy.pipeline
    return b, not fresh


def region(session, name: str):
    """The flight Region of a stage whose build is current
    (staged_flight.stage_region, the construction load_assembly uses)."""
    from ion_gym.physics.staged_flight import stage_fields, stage_region
    a = session.assembly
    spec = stage_spec(session, name)
    b = stage_build(session, name)
    return stage_region(entry(a, name), spec,
                        stage_fields(name, spec, b.model))


def fly_refusal(session):
    """assembly.fly's refusal before anything is built, else None: a beam
    born from a stage (beam.from_stage) whose ion source is not set
    (SourceSpec.unset_reason), with where to set it. A beam given as a
    packet or one ion flies no stage's source."""
    from ion_gym.engine.capabilities import SET_SOURCE_WHERE
    a = session.assembly
    birth = (a.doc.get("beam") or {}).get("from_stage")
    if birth is None or birth not in a.names:
        return None
    why = stage_spec(session, birth).source.unset_reason()
    if why is None:
        return None
    return (f"the beam is born from {birth}'s source (beam.from_stage), and "
            f"{birth}'s {why.removeprefix('the ')}. Edit {birth} and set it in "
            f"{SET_SOURCE_WHERE}, before flying.")


def summary(session):
    """The assembly as the session state carries it (None: none is open):
    its name, the stage being edited, the stages with the birth stage
    marked, whether it is edited since the last load or save, the line a
    front end shows under its name, the run name of the last assembly
    flight (None before any), by which a front end knows its paths
    changed, the View's Show (view_scene.show_choices: its words, the
    default and each choice), and pipeline, the whole assembly's Fly and
    Analyze (commands.assembly.flight_pipeline), which a front end shows
    in place of the stage's own while the whole assembly is what flies,
    and fly_why: why assembly.fly refuses before anything is built
    (fly_refusal; None when it does not), a Fly control's disabled
    reason."""
    from ion_gym.engine.commands.assembly import flight_pipeline
    a = session.assembly
    if a is None:
        return None
    from ion_gym.engine.display import coords_label
    from ion_gym.viz import view_scene as VS
    birth = (a.doc.get("beam") or {}).get("from_stage")
    labels = []
    for n in a.names:
        g = stage_spec(session, n).geometry
        lab = coords_label(g.symmetry.coords, g.depth_mm)
        if lab not in labels:
            labels.append(lab)
    k = len(a.names)
    return dict(name=a.doc.get("name") or "assembly", editing=a.editing,
                stages=[dict(name=n, born_here=(n == birth))
                        for n in a.names],
                birth=birth, edited=edited(session),
                line=(f"assembly · {k} stage{'s' if k != 1 else ''} · "
                      f"{' + '.join(labels)}"),
                flight=(None if a.held.flight is None
                        else a.held.flight["name"]),
                show=dict(label=VS.SHOW_LABEL, help=VS.SHOW_HELP,
                          default=VS.SUBJECT_ASSEMBLY,
                          choices=VS.show_choices(a.names)),
                pipeline=flight_pipeline(session),
                fly_why=fly_refusal(session))
