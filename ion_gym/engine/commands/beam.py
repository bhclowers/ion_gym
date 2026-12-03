"""The open assembly's beam (Ions › Beam and the Beam tab), over
physics.beam_spec.

assembly.beam reads the beam: its kind (born from a stage, a declared
packet, a literal packet or one ion), its declaration when stamped, and the
tables a form needs (formats, the scalars each needs, distributions and
their parameters, plane fields), every label and unit from beam_spec's own
tables. assembly.beam_check checks a declaration without writing anything
(refusals by field, emittance and Twiss per plane); assembly.beam_fit
fits a declaration to the packet's rows (beam_spec.derive_declaration) and
writes nothing; assembly.set_beam regenerates the packet from a
declaration (beam_spec.generate_packet) and stamps it (one undoable
command); assembly.beam_phase draws the packet's phase space per
transverse plane with the declared ellipse (viz.beam_phase).

A declaration travels as the form shows it: {n, position_format,
velocity_format, axis, axis_sign, scalars {key: {kind, parameters}},
planes {plane: size_mm, divergence_mrad, focus_mm, center_mm,
mean_angle_mrad, distribution}}, with no seeds: every random draw takes
the run seed (the stage being edited's source.seed, or the seed given),
each plane and scalar on its own stream of it (beam_spec.RNG_STREAMS).
Angles and the focus are measured along the direction of travel
(axis_sign), so a declaration means the same beam either way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine import assembly as A
from ion_gym.engine.commands.analysis import _figure_dict, _scheme_field
from ion_gym.engine.registry import CommandRefused, command
from ion_gym.physics import beam_spec as BS

C_BEAM, C_SET, C_CHECK = "assembly.beam", "assembly.set_beam", \
    "assembly.beam_check"
C_FIT, C_PHASE = "assembly.beam_fit", "assembly.beam_phase"

AXES = ("x", "y", "z")
# the plane fields a form's Simple view shows; Advanced shows every one
SIMPLE_PLANE_FIELDS = ("size_mm", "divergence_mrad", "focus_mm")


def _labels(table, keys):
    return {k: table[k] for k in keys}


def curvature_text(c, n, *, mark=False):
    """One plane's curvature as a person reads it: the score, or, when the
    packet is too small to read one (c is None,
    beam_spec.FIT_CURVATURE_MIN_IONS), that it was not read, with the
    count and the minimum. mark: say when the score is above the warning
    threshold."""
    if c is None:
        return (f"curvature not read ({n} ions; at least "
                f"{BS.FIT_CURVATURE_MIN_IONS} needed)")
    return f"curvature {c:.2f}" + (
        f" (above {BS.FIT_CURVATURE_WARN:g})"
        if mark and c > BS.FIT_CURVATURE_WARN else "")


# ------------------------------------------------------------------ tables
def _format(fid):
    return dict(id=fid, label=BS.FORMAT_LABELS[fid][0],
                help=BS.FORMAT_LABELS[fid][1])


def tables() -> dict:
    """What a beam form shows, from beam_spec's own tables."""
    fmt = _format
    return dict(
        position_formats=[fmt(f) for f in BS.POSITION_FORMATS],
        velocity_formats=[fmt(f) for f in BS.VELOCITY_FORMATS],
        format_scalars={k: list(v) for k, v in BS.FORMAT_SCALARS.items()},
        scalars={k: dict(label=lab, unit=u)
                 for k, (lab, u) in BS.SCALAR_LABELS.items()},
        distributions=[dict(
            id=d, label=BS.DIST_LABELS[d],
            params=[dict(key=p, label=BS.DIST_PARAM_LABELS[p][0],
                         unit=BS.DIST_PARAM_LABELS[p][1])
                    for p in BS.DIST_FIELDS[d]],
            seeded=d in BS.SEEDED_DISTRIBUTIONS,
            in_form=d != "list") for d in BS.DISTRIBUTIONS],
        plane_fields=[dict(key=k, label=lab, unit=u,
                           simple=k in SIMPLE_PLANE_FIELDS,
                           default=BS.PLANE_DEFAULTS.get(k))
                      for k, (lab, u) in BS.PLANE_FIELDS.items()],
        plane_distributions=[dict(id=d, label=BS.DIST_LABELS[d])
                             for d in BS.PLANE_DISTRIBUTIONS],
        axes=list(AXES), axis_sign_default=BS.AXIS_SIGN_DEFAULT,
        twiss_units=dict(BS.TWISS_UNITS),
        curvature_warn=BS.FIT_CURVATURE_WARN,
        curvature_min_ions=BS.FIT_CURVATURE_MIN_IONS,
        list_note="a list is an array: edit it in the JSON")


# -------------------------------------------------------------------- beam
def _beam(session, command):
    a = A.need(session, command)
    return a, a.doc.get("beam") or {}


def kind_of(beam) -> str:
    """'from_stage', 'declared' (a stamped packet), 'literal' (rows with no
    stamp) or 'single' (one ion); the document's rules are the core's
    (staged_flight.check_beam), checked at load."""
    if "from_stage" in beam:
        return "from_stage"
    if "ions" in beam:
        return "declared" if isinstance(beam.get("source"), dict) \
            else "literal"
    return "single"


def run_seed(session):
    """(seed, where): the run seed every draw of a declaration takes, the
    stage being edited's source.seed (None in random mode)."""
    a = session.assembly
    seed = session.spec.source.seed
    return (None if seed is None else int(seed),
            f"source.seed of stage {a.editing!r}, the stage being edited")


def _mz(beam):
    mz = beam.get("mz")
    return None if mz is None or float(mz) <= 0 else float(mz)


NO_MASS = ("the assembly declares no ion mass (beam.mz), and a beam cannot "
           "be generated without one: energy, speed and temperature all "
           "convert through mass. Set beam.mz in the JSON.")


def _strip(d):
    """A distribution or plane as a form shows it: no seed; a bare number
    as a single value; a list as its kind and length."""
    if not isinstance(d, dict):
        return {"kind": "single", "value": float(d)}
    if d.get("kind") == "list":
        return {"kind": "list", "n_values": len(d.get("values") or [])}
    return {k: v for k, v in d.items() if k != "seed"}


def form_of(decl):
    """A declaration (beam.source, or one fitted to the packet) as the form
    shows it, with no seeds."""
    if decl is None:
        return None
    return dict(
        n=decl.get("n"), position_format=decl.get("position_format"),
        velocity_format=decl.get("velocity_format"), axis=decl.get("axis"),
        axis_sign=float(decl.get("axis_sign", BS.AXIS_SIGN_DEFAULT)),
        scalars={k: _strip(v) for k, v in (decl.get("scalars") or {}).items()},
        planes={ax: _strip(p) for ax, p in (decl.get("planes") or {}).items()})


@command(C_BEAM, query=True)
@dataclass
class Beam:
    """The open assembly's beam: its kind (from_stage: born by flying a
    stage's own source; declared: a packet stamped with the declaration it
    was generated from; literal: rows with no stamp; single: one ion), a
    chip and a status line saying so, the ion count, the mass and charge,
    the run seed a declaration draws with and where it comes from, the
    declaration as the form shows it (when stamped), and the tables the
    form needs (formats, scalars with labels and units, distributions and
    their parameters, plane fields, the Twiss units, the curvature above
    which a fitted ellipse is approximate). For a beam born from a stage,
    what makes it and where its source is edited. Refuses when no
    assembly is open."""

    def run(self, session):
        from ion_gym.physics.ion_envelope import ion_label_both
        a, beam = _beam(session, C_BEAM)
        kind = kind_of(beam)
        seed, seed_from = run_seed(session)
        charge = int(session.spec.source.charge)
        mz = _mz(beam)
        rows = len(beam.get("ions") or [])
        out = dict(kind=kind, n_rows=rows, mz=mz, charge=charge,
                   mass_label=(None if mz is None
                               else ion_label_both(mz, charge)),
                   seed=seed, seed_from=seed_from,
                   declaration=None, form=None, from_stage=None,
                   tables=tables())
        if kind == "from_stage":
            nm = beam["from_stage"]
            n = int(beam.get("n") or 0)
            count = (f"{n} ions per mass (beam.n)" if n > 0
                     else "its own ion count")
            out.update(
                from_stage=dict(
                    stage=nm,
                    title=f"This beam is born from stage '{nm}' "
                          f"(beam.from_stage)",
                    text=(f"The packet is made by flying {nm}'s own "
                          f"source, {count}, and posed into the world. Its "
                          f"source is edited as {nm}'s source, with {nm} "
                          f"as the stage being edited. A declared packet "
                          f"would replace from_stage; that is set in the "
                          f"JSON.")),
                chip=dict(text=f"born from {nm}", tone="info"),
                status=f"{C_BEAM}: born from stage '{nm}' "
                       f"(beam.from_stage), {count}")
            return out
        if kind == "single":
            out.update(chip=dict(text="one ion", tone="plain"),
                       status=f"{C_BEAM}: one ion (beam.p0_mm, "
                              f"beam.v0_mm_us); {C_SET} replaces it with a "
                              f"declared packet")
            return out
        decl = beam.get("source") if kind == "declared" else None
        if kind == "declared":
            how = (f"{decl.get('position_format')} along "
                   f"{'+' if float(decl.get('axis_sign', 1)) > 0 else '−'}"
                   f"{decl.get('axis')}"
                   if decl.get("position_format") == "beam_envelope"
                   else f"{decl.get('position_format')} and "
                        f"{decl.get('velocity_format')}")
            out.update(
                declaration=decl, form=form_of(decl),
                chip=dict(text=f"packet · {rows} ions · stamped", tone="ok"),
                status=(f"{C_BEAM}: declared packet, {rows} ions, {how}, "
                        f"seed {decl.get('seed')}"))
        else:
            out.update(
                chip=dict(text=f"packet · {rows} literal rows · no stamp",
                          tone="warn"),
                status=(f"{C_BEAM}: {rows} literal rows (beam.ions) with no "
                        f"beam.source stamp"))
        return out


# ------------------------------------------------------------- declaration
def _number(v):
    return (not isinstance(v, bool)) and isinstance(v, (int, float))


def field_label(fld) -> str:
    """A declaration field's words, from beam_spec's tables: 'y focus at',
    'kinetic energy σ', 'Ions'; the declaration as a whole for None."""
    if fld is None:
        return "the declaration"
    parts = fld.split(".")
    if parts[0] == "planes" and len(parts) == 3:
        return f"{parts[1]} {BS.PLANE_FIELDS[parts[2]][0].lower()}"
    if parts[0] == "planes":
        return f"plane {parts[1]}"
    if parts[0] == "scalars":
        lab = BS.SCALAR_LABELS.get(parts[1], (parts[1], None))[0]
        if len(parts) == 3:
            lab += " " + BS.DIST_PARAM_LABELS.get(parts[2], (parts[2],))[0]
        return lab
    return {"n": "Ions", "position_format": "Position",
            "velocity_format": "Velocity", "axis": "Axis",
            "axis_sign": "direction of travel", "seed": "the run seed",
            "mz": "the ion mass"}.get(parts[0], fld)


class _Refusals:
    """A declaration's refusals, each by the field it is about."""

    def __init__(self):
        self.items = []

    def add(self, fld, message):
        self.items.append(dict(field=fld, label=field_label(fld),
                               message=str(message)))

    def has(self, prefix):
        return any(r["field"] == prefix or (r["field"] or "").startswith(
            prefix + ".") for r in self.items)


def _scalar(key, d, seed, R):
    """The generator's distribution of one scalar from the form's, or None
    with its refusal."""
    if not isinstance(d, dict):
        R.add(f"scalars.{key}", f"{key}: a distribution is "
                                f"{{kind, parameters}}, got {d!r}")
        return None
    kind = d.get("kind")
    if kind not in BS.DISTRIBUTIONS:
        R.add(f"scalars.{key}", f"{key}: unknown distribution kind "
                                f"{kind!r}; one of {list(BS.DISTRIBUTIONS)}")
        return None
    if kind == "list":
        R.add(f"scalars.{key}", f"{key}: a list is an array: it is "
                                f"declared in the JSON, not in this form")
        return None
    need = BS.DIST_FIELDS[kind]
    extra = sorted(set(d) - set(need) - {"kind"})
    if extra:
        R.add(f"scalars.{key}", f"{key}: {kind} takes {list(need)}, not "
                                f"{extra}")
        return None
    out = {"kind": kind}
    for p in need:
        if not _number(d.get(p)):
            R.add(f"scalars.{key}.{p}", f"{key}: {kind} requires {p!r} as a "
                                        f"number, got {d.get(p)!r}")
            return None
        out[p] = float(d[p])
    if kind in BS.SEEDED_DISTRIBUTIONS:
        out["seed"] = seed
    return out


def _plane(ax, p, seed, R):
    if not isinstance(p, dict):
        R.add(f"planes.{ax}", f"plane {ax}: a plane is a mapping of "
                              f"{list(BS.PLANE_FIELDS)}, got {p!r}")
        return None
    extra = sorted(set(p) - set(BS.PLANE_FIELDS))
    if extra:
        R.add(f"planes.{ax}", f"plane {ax}: unknown field(s) {extra}; a "
                              f"plane has {list(BS.PLANE_FIELDS)}")
        return None
    out = {}
    for k in BS.PLANE_FIELDS:
        if k not in p:
            continue
        if k == "distribution":
            if p[k] not in BS.PLANE_DISTRIBUTIONS:
                R.add(f"planes.{ax}.{k}",
                      f"plane {ax}: shape {p[k]!r} is not one of "
                      f"{list(BS.PLANE_DISTRIBUTIONS)}")
                return None
            out[k] = p[k]
        elif not _number(p[k]):
            R.add(f"planes.{ax}.{k}", f"plane {ax}: {k} must be a number, "
                                      f"got {p[k]!r}")
            return None
        else:
            out[k] = float(p[k])
    out["seed"] = seed
    return out


def declaration(form, seed, mz):
    """(the generator's declaration, refusals) from a form's declaration:
    every random draw takes `seed`; each refusal names its field (n,
    position_format, axis, planes.<p>.<field>, scalars.<key>[.<param>],
    seed, mz, or None for the declaration as a whole), in beam_spec's
    words where beam_spec refuses."""
    R = _Refusals()
    if mz is None:
        R.add("mz", NO_MASS)
    if seed is None:
        R.add("seed", "the run seed is random (source.seed is null in the "
                      "stage being edited): a declared packet is drawn from "
                      "a fixed seed, so it can be drawn again. Set a run "
                      "seed.")
    n = form.get("n")
    if not (isinstance(n, int) and not isinstance(n, bool)) or n < 1:
        R.add("n", f"a packet needs at least 1 ion; got n = {n!r}")
    pf, vf = form.get("position_format"), form.get("velocity_format")
    env = pf == "beam_envelope"
    if (pf == "beam_envelope") != (vf == "beam_envelope"):
        R.add("position_format", "beam_envelope describes position AND "
                                 "velocity together, so both formats must "
                                 "select it")
    decl = {"n": n, "seed": seed, "position_format": pf,
            "velocity_format": vf, "scalars": {}}
    allowed = (["ke_ev", "tob_us"] if env else
               list(BS.FORMAT_SCALARS.get(pf, ())) +
               list(BS.FORMAT_SCALARS.get(vf, ())) + ["tob_us"])
    axis = form.get("axis")
    if env:
        if axis not in AXES:
            R.add("axis", "beam_envelope needs `axis`: the propagation "
                          "direction the divergences are angles RELATIVE "
                          "TO")
        else:
            allowed.append(f"{axis}_mm")
        decl["axis"] = axis
        sign = form.get("axis_sign", BS.AXIS_SIGN_DEFAULT)
        if sign not in (1, -1, 1.0, -1.0):
            R.add("axis_sign", f"the direction of travel is +1 or -1, got "
                               f"{sign!r}")
        decl["axis_sign"] = float(sign) if _number(sign) else sign
        planes = form.get("planes") or {}
        decl["planes"] = {}
        for ax, p in planes.items():
            if ax not in AXES or ax == axis:
                R.add(f"planes.{ax}", f"plane {ax!r} is not transverse to "
                                      f"the axis {axis!r}")
                continue
            got = _plane(ax, p, seed, R)
            if got is not None:
                decl["planes"][ax] = got
    for key, d in (form.get("scalars") or {}).items():
        if key not in allowed:
            R.add(f"scalars.{key}", f"{key} is not a scalar of these formats "
                                    f"(they take {allowed})")
            continue
        got = _scalar(key, d, seed, R)
        if got is not None:
            decl["scalars"][key] = got
    return decl, R


def _twiss(decl, R):
    """Emittance, beta and alpha of every plane that passes, in the units
    beam_spec states; a plane envelope_to_twiss refuses is refused at its
    field (a negative size or divergence there, else the focus)."""
    out = {}
    U = BS.TWISS_UNITS
    for ax, p in (decl.get("planes") or {}).items():
        if R.has(f"planes.{ax}"):
            continue
        missing = [k for k in ("size_mm", "divergence_mrad", "focus_mm")
                   if k not in p]
        if missing:
            R.add(f"planes.{ax}.{missing[0]}",
                  f"beam_envelope plane {ax!r} requires {missing[0]!r}")
            continue
        try:
            eps, beta, alpha = BS.envelope_to_twiss(
                p["size_mm"], p["divergence_mrad"], p["focus_mm"])
        except BS.BeamSpecError as e:
            fld = ("size_mm" if p["size_mm"] < 0 else
                   "divergence_mrad" if p["divergence_mrad"] < 0 else
                   "focus_mm")
            R.add(f"planes.{ax}.{fld}", e)
            continue
        finite = beta != float("inf")
        out[ax] = dict(
            emittance=eps * 1e3, beta=beta if finite else None, alpha=alpha,
            emittance_text=f"{eps * 1e3:.4g} {U['emittance']}",
            beta_text=(f"{beta:.4g} {U['beta']}" if finite
                       else "undefined (a parallel beam)"),
            alpha_text=f"{alpha:.4g}")
    return out


def check(form, seed, mz):
    """(declaration, refusals, planes' emittance and Twiss) of a form: the
    form's own rules, each plane through envelope_to_twiss, each scalar
    through sample_scalar, then the whole through generate_packet."""
    decl, R = declaration(form, seed, mz)
    planes = _twiss(decl, R)
    # a scalar is drawn only with a seed to draw it (a random run seed is
    # refused above, by its own field)
    for key, d in (decl["scalars"].items() if seed is not None else ()):
        try:
            BS.sample_scalar(d, 2, name=key, mass_amu=mz)
        except BS.BeamSpecError as e:
            R.add(f"scalars.{key}", e)
    if not R.items:
        try:
            BS.generate_packet(decl, mass_amu=mz, n=min(int(decl["n"]), 4))
        except BS.BeamSpecError as e:
            R.add(None, e)
    return decl, R.items, planes


def _form_field(name, doc, **meta):
    return field(default=None, metadata=dict(label=name, doc=doc, **meta))


@dataclass
class _Declared:
    """A declaration as the form sends it (see the module doc)."""
    n: int | None = _form_field("Ions", "How many ions the declaration "
                                        "draws.")
    position_format: str | None = _form_field(
        "Position", "The position format (beam_spec.POSITION_FORMATS).",
        choices=BS.POSITION_FORMATS,
        choice_labels=_labels({k: v[0] for k, v in BS.FORMAT_LABELS.items()},
                              BS.POSITION_FORMATS))
    velocity_format: str | None = _form_field(
        "Velocity", "The velocity format (beam_spec.VELOCITY_FORMATS); "
                    "beam_envelope in either sets both.",
        choices=BS.VELOCITY_FORMATS,
        choice_labels=_labels({k: v[0] for k, v in BS.FORMAT_LABELS.items()},
                              BS.VELOCITY_FORMATS))
    axis: str | None = _form_field(
        "Axis", "The direction a beam envelope travels; divergences are "
                "angles relative to it.", choices=AXES)
    axis_sign: float | None = _form_field(
        "Direction of travel", "+1: toward +axis; -1: toward -axis "
                               "(beam envelope).")
    scalars: dict | None = _form_field(
        "Scalars", "{scalar: {kind, parameters}}: each scalar the formats "
                   "need (and tob_us), its distribution and parameters.")
    planes: dict | None = _form_field(
        "Planes", "{plane: {size_mm, divergence_mrad, focus_mm, center_mm, "
                  "mean_angle_mrad, distribution}} of a beam envelope, one "
                  "per transverse plane.")
    seed: int | None = _form_field(
        "Seed", "The seed of every random draw; empty: the run seed "
                "(source.seed of the stage being edited).")

    def form(self) -> dict:
        return dict(n=self.n, position_format=self.position_format,
                    velocity_format=self.velocity_format, axis=self.axis,
                    axis_sign=(BS.AXIS_SIGN_DEFAULT if self.axis_sign is None
                               else self.axis_sign),
                    scalars=self.scalars or {}, planes=self.planes or {})


@command(C_CHECK, query=True)
@dataclass
class BeamCheck(_Declared):
    """Check a declaration without writing anything: each refusal by its
    field in beam_spec's words (n, a format, the axis, a plane's field, a
    scalar or one of its parameters, the seed, the mass), emittance, beta
    and alpha per plane that passes (beam_spec.envelope_to_twiss, with
    TWISS_UNITS), describe()'s lines, and a status line. Refuses when no
    assembly is open."""

    def run(self, session):
        a, beam = _beam(session, C_CHECK)
        seed = self.seed if self.seed is not None else run_seed(session)[0]
        mz = _mz(beam)
        decl, refusals, planes = check(self.form(), seed, mz)
        lines = (BS.describe({"planes": {k: decl["planes"][k]
                                         for k in planes}}, mass_amu=mz)
                 if planes else [])
        eps = "; ".join(f"ε {ax} {p['emittance_text']}"
                        for ax, p in planes.items())
        if refusals:
            first = refusals[0]["label"]
            status = (f"{C_CHECK} refused {first}"
                      + (f" and {len(refusals) - 1} more"
                         if len(refusals) > 1 else ""))
        else:
            status = f"{C_CHECK}: the declaration passes" + (
                f"; {eps}" if eps else "")
        return dict(ok=not refusals, refusals=refusals, planes=planes,
                    describe=lines, seed=seed, status=status)


@command(C_SET, edits_deck=True)
@dataclass
class SetBeam(_Declared):
    """Regenerate the assembly's packet from a declaration
    (beam_spec.generate_packet, at the assembly's beam.mz) and stamp it with
    the declaration (beam.source); one undoable command. The packet it
    replaces (literal rows, a stamped packet or one ion) goes, and Undo
    brings it back; the result says when it carried no stamp. Every random
    draw takes the run seed, recorded here. Refuses a beam born from a
    stage (beam.from_stage: set in the JSON), an assembly with no ion
    mass, a list distribution (an array: declared in the JSON), and every
    refusal assembly.beam_check states, naming its field."""

    def run(self, session):
        a, beam = _beam(session, C_SET)
        kind = kind_of(beam)
        if kind == "from_stage":
            raise CommandRefused(C_SET, f"this beam is born from stage "
                                        f"{beam['from_stage']!r} "
                                        f"(beam.from_stage); a declared "
                                        f"packet would replace it, which is "
                                        f"set in the JSON")
        if self.seed is None:
            self.seed = run_seed(session)[0]
        mz = _mz(beam)
        decl, refusals, _planes = check(self.form(), self.seed, mz)
        if refusals:
            r = refusals[0]
            where = f"{r['field']}: " if r["field"] else ""
            raise CommandRefused(C_SET, f"{where}{r['message']}")
        rows = BS.generate_packet(decl, mass_amu=mz)
        before = dict(kind=kind, n_rows=len(beam.get("ions") or []),
                      stamped=isinstance(beam.get("source"), dict))
        new = {k: v for k, v in beam.items()
               if k not in ("ions", "source", "p0_mm", "v0_mm_us", "tob_us",
                            "mz_per_ion", "ions_provenance")}
        new.update(ions=rows, source=decl)
        a.doc["beam"] = new
        note = None
        if kind == "literal":
            note = (f"The packet replaced had no stamp: {before['n_rows']} "
                    f"literal rows, which no declaration can draw again. "
                    f"Undo brings it back.")
        elif kind == "single":
            note = "The one ion replaced (beam.p0_mm) is gone; Undo brings " \
                   "it back."
        return dict(n=len(rows), seed=int(self.seed), replaced=before,
                    note=note,
                    text=(f"{len(rows)} ions generated from the declaration "
                          f"and stamped (beam.source), seed {self.seed}; "
                          f"assembly.fly flies them."))


@command(C_FIT, query=True)
@dataclass
class BeamFit:
    """Fit a beam envelope to the packet's rows
    (beam_spec.derive_declaration) and return it as the form shows it,
    with each plane's curvature (beam_spec.curvature_frac: 0 when the rows
    are an ellipse, toward 1 for a curved filament) and its text, the
    worst, the threshold above which the fit describes the packet only
    approximately (FIT_CURVATURE_WARN) and that warning. Below
    FIT_CURVATURE_MIN_IONS rows the form still fills, but no curvature is
    read: each plane's curvature is None, curvature_unread and the text
    say why (the count and the minimum), worst is None and nothing warns.
    Writes nothing: the form fills, and assembly.set_beam writes. Refuses
    a beam born from a stage (its rows exist only when it flies), one ion,
    and an assembly with no ion mass."""
    axis: str | None = field(default=None, metadata={
        "label": "Axis", "choices": AXES,
        "doc": "The direction of travel; empty: the component with the "
               "largest mean speed."})

    def run(self, session):
        a, beam = _beam(session, C_FIT)
        kind = kind_of(beam)
        if kind == "from_stage":
            raise CommandRefused(C_FIT, f"this beam is born from stage "
                                        f"{beam['from_stage']!r}: its rows "
                                        f"exist only when it flies, so "
                                        f"there is no packet to fit")
        if kind == "single":
            raise CommandRefused(C_FIT, "the beam is one ion; a spread "
                                        "needs at least 3")
        mz = _mz(beam)
        if mz is None:
            raise CommandRefused(C_FIT, NO_MASS)
        seed = run_seed(session)[0]
        rows = beam["ions"]
        try:
            decl = BS.derive_declaration(
                rows, mass_amu=mz, axis=self.axis,
                **({} if seed is None else {"seed": seed}))
        except BS.BeamSpecError as e:
            raise CommandRefused(C_FIT, str(e)) from e
        curv = decl["derived_from"]["curvature_frac"]
        unread = decl["derived_from"]["curvature_unread"]
        form = form_of(decl)
        filled = (len(form["planes"]) * len(SIMPLE_PLANE_FIELDS)
                  + len(form["scalars"]))
        head = f"Fitted to {len(rows)} ions, axis {decl['axis']}; "
        per_plane = {k: curvature_text(v, len(rows)) for k, v in curv.items()}
        warning = None
        if unread is not None:
            # too few ions: no score, so nothing to warn on; the reason
            # says so in its place, for every plane
            worst = None
            text = head + " and ".join(curv) + f": {unread}."
            status = (f"{C_FIT}: fitted to {len(rows)} rows; curvature not "
                      f"read ({len(rows)} ions, at least "
                      f"{BS.FIT_CURVATURE_MIN_IONS} needed)")
            return dict(form=form, curvature=curv, curvature_unread=unread,
                        curvature_text=per_plane, worst=worst,
                        warn_above=BS.FIT_CURVATURE_WARN,
                        min_ions=BS.FIT_CURVATURE_MIN_IONS, warning=warning,
                        text=text, n_rows=len(rows), filled=filled,
                        status=status)
        worst = max(curv.values())
        text = (head + "curvature " + ", ".join(f"{k} {v:.2f}"
                                                for k, v in curv.items())
                + ".")
        if worst > BS.FIT_CURVATURE_WARN:
            warning = (f"The fit describes this packet only approximately "
                       f"(worst curvature {worst:.2f}; 0 is an ellipse). "
                       f"Regenerating from it produces a more ideal beam "
                       f"than the original, without the curve, so "
                       f"resolution will read optimistically. Use it for "
                       f"statistics and distribution shape, not to "
                       f"re-certify a tune.")
        return dict(form=form, curvature=curv, curvature_unread=None,
                    curvature_text=per_plane, worst=worst,
                    warn_above=BS.FIT_CURVATURE_WARN,
                    min_ions=BS.FIT_CURVATURE_MIN_IONS, warning=warning,
                    text=text, n_rows=len(rows), filled=filled,
                    status=(f"{C_FIT}: fitted to {len(rows)} rows; worst "
                            f"curvature {worst:.2f}"
                            + (f" ({max(curv, key=curv.get)}), above "
                               f"{BS.FIT_CURVATURE_WARN:g}" if warning
                               else "")))


@command(C_PHASE, query=True)
@dataclass
class BeamPhase:
    """The packet's phase space per transverse plane (viz.beam_phase): each
    ion's position against its angle to the direction of travel, with the
    ellipse of a declared envelope (beam_spec.envelope_ellipse, two sigma)
    over it: the form's declaration when given, else the packet's stamp,
    else none. Each plane carries its figure, a caption (the declaration's
    emittance, or the rows' curvature when the form was fitted to the
    packet or there is no declaration), the rows' curvature
    (beam_spec.curvature_frac; None below FIT_CURVATURE_MIN_IONS, with
    curvature_unread saying why and the caption saying it was not read),
    and the q, q' values as a table.
    Refuses a beam born from a stage (its rows exist only when it flies)
    and one ion."""
    form: dict | None = field(default=None, metadata={
        "label": "Declaration",
        "doc": "A declaration as the form sends it, whose ellipse is drawn; "
               "empty: the packet's stamp (beam.source), if any."})
    fitted: bool = field(default=False, metadata={
        "label": "Fitted",
        "doc": "The declaration was fitted to the packet "
               "(assembly.beam_fit): the captions give the curvature."})
    scheme: str = _scheme_field("The series colors: the points first, the "
                                "ellipse second.")

    def run(self, session):
        from ion_gym.viz import beam_phase as BP
        from ion_gym.viz import theme
        a, beam = _beam(session, C_PHASE)
        kind = kind_of(beam)
        if kind == "from_stage":
            raise CommandRefused(C_PHASE, f"this beam is made by flying "
                                          f"stage {beam['from_stage']!r} at "
                                          f"each flight; it has no rows to "
                                          f"draw")
        if kind == "single":
            raise CommandRefused(C_PHASE, "the beam is one ion; a phase "
                                          "space needs a packet")
        mz = _mz(beam)
        if mz is None:
            raise CommandRefused(C_PHASE, NO_MASS)
        try:
            colors = theme.scheme_colors(self.scheme)
        except ValueError as e:
            raise CommandRefused(C_PHASE, str(e)) from e
        rows = beam["ions"]
        if self.form is not None:
            decl, refusals, _p = check(self.form,
                                       run_seed(session)[0] or 0, mz)
            if refusals:
                r = refusals[0]
                raise CommandRefused(C_PHASE, f"{r['field'] or 'the form'}: "
                                              f"{r['message']}")
        else:
            decl = beam.get("source") if kind == "declared" else None
        env = decl is not None and decl.get("position_format") == \
            "beam_envelope"
        try:
            fit = BS.derive_declaration(
                rows, mass_amu=mz, axis=(decl or {}).get("axis"))
        except BS.BeamSpecError as e:
            raise CommandRefused(C_PHASE, str(e)) from e
        axis = fit["axis"]
        curv = fit["derived_from"]["curvature_frac"]
        n = len(rows)
        points = (f"{n} ions generated from the declaration"
                  if self.form is None and kind == "declared"
                  else f"{n} ions of beam.ions")
        ellipse_label = (f"the declared ellipse "
                         f"({BP.ELLIPSE_SIGMA:g}σ)") if env else None
        planes = []
        for ax in AXES:
            if ax == axis:
                continue
            q, qp = BP.plane_points(rows, axis, ax)
            p = (decl.get("planes") or {}).get(ax) if env else None
            ell = eps_text = None
            if p is not None:
                ell = BS.envelope_ellipse(
                    p["size_mm"], p["divergence_mrad"], p["focus_mm"],
                    center_mm=p.get("center_mm",
                                    BS.PLANE_DEFAULTS["center_mm"]),
                    mean_angle_mrad=p.get(
                        "mean_angle_mrad",
                        BS.PLANE_DEFAULTS["mean_angle_mrad"]),
                    n_sigma=BP.ELLIPSE_SIGMA)
                eps = BS.envelope_to_twiss(p["size_mm"], p["divergence_mrad"],
                                           p["focus_mm"])[0]
                eps_text = f"{eps * 1e3:.4g} {BS.TWISS_UNITS['emittance']}"
            c = curv[ax]
            above = c is not None and c > BS.FIT_CURVATURE_WARN
            curv_text = curvature_text(c, n, mark=True)
            by_curv = self.fitted or eps_text is None
            fig = BP.phase_figure(q, qp, ell, plane=ax, colors=colors,
                                  points_label=points,
                                  ellipse_label=ellipse_label)
            planes.append(dict(
                plane=ax, figure=_figure_dict(fig), n=n,
                caption=f"{ax} plane · "
                        + (curv_text if by_curv else f"ε {eps_text}"),
                emittance_text=eps_text, curvature=c,
                curvature_above=above,
                curvature_unread=fit["derived_from"]["curvature_unread"],
                table=dict(columns=[f"{ax} (mm)", f"{ax}′ (mrad)"],
                           rows=[[float(u), float(v)]
                                 for u, v in zip(q, qp)])))
        if self.form is not None:
            sub = ("the packet's rows against the fitted ellipse"
                   if self.fitted else
                   "the packet's rows against the declaration in the form")
        elif kind == "declared":
            sub = "the stamped packet against its declaration"
        else:
            sub = f"the packet's {n} literal rows; no declaration yet"
        legend = [dict(label=points, color=colors[BP.POINTS_SLOT],
                       kind="points")]
        if ellipse_label is not None:
            legend.append(dict(label=ellipse_label,
                               color=colors[BP.ELLIPSE_SLOT], kind="ellipse"))
        return dict(axis=axis, planes=planes, subtitle=sub, legend=legend)
