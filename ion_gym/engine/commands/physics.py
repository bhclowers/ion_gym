"""physics.*: physics readouts of the solved field and of the deck.

physics.dt_limits and physics.cross_sections are queries of the deck alone
(nothing solved or flown): the clocks that bound the time step
(physics.step_limits.dt_limits) with the verdict on the deck's step, and
the hard-sphere cross section each declared mass flies (physics.ccs's pure
pieces), each worded for a front end to print.

view.pe_drape_color is a query defined here beside the PE surface: the
one color the PE surface's draped paths take on its map and landscape, and
its contrast against the sheet drawn in each theme mode; nothing of the
surface is computed.

physics.pe_surface is a query: the potential-energy sheet an ion of one of
the deck's masses sees on one plane of the solved field, through the core
(viz.pe_view: compute_component, the
trust-ring masks, the electrode plateaus, the drape scope). It returns the
node values on the solved lattice (never resampled), the metal and trust
ring masks, the electrode plateaus, the color scale and contour levels,
the landscape's heights, the stored run's paths of that species draped on
the sheet, readouts, the conventions it is drawn under, and the Weights
signature of the drive it was computed for, so a front end marks it stale
when the drive changes.

Arrays travel as the protocol's binary frames; nothing here converts a
unit or invents a label.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ion_gym.engine.commands.analysis import _label_mode_field, _scheme_field
from ion_gym.engine.registry import CommandRefused, command

NAME = "physics.pe_surface"

# the query's words for the core's names (pe_view.compute_component,
# pe_view.electrode_plateaus)
COMPONENTS = {"effective": "effective", "dc": "dc", "pseudopotential": "rf"}
ELECTRODE_MODES = {"barrier": "barrier", "dc": "dc", "hole": "mask"}
DRAPE_CHOICES = ("auto", "slice", "path")
PLANES = ("rz", "xy", "xz", "yz")
# each choice's short name, as a front end's controls show it
COMPONENT_LABELS = {"effective": "Effective", "dc": "DC part",
                    "pseudopotential": "Pseudopotential"}
ELECTRODE_LABELS = {"barrier": "Barrier", "dc": "DC bias", "hole": "Hole"}
DRAPE_LABELS = {"auto": "Auto", "slice": "Slab near the cut",
                "path": "Whole path, projected"}
PLANE_LABELS = {"rz": "z–r", "xy": "x–y", "xz": "x–z", "yz": "y–z"}
# the color scale's stops sent with the sheet (the theme's continuous scale,
# sampled evenly; a front end interpolates between neighbors)
SCALE_STOPS = 33
# the trust radius's range, in cells (the PE tab's trust control)
TRUST_RANGE = (1, 6)
# the landscape's budget: the PE tab's default resolution, points per axis;
# past it the landscape draws every k-th node and says so
LANDSCAPE_POINTS = 200
# the asinh height's knee (the PE tab's default factor)
ASINH_KNEE_EV = 1.0
# the drape's limits: the PE figure's path limit, and the points sent
DRAPE_MAX_PATHS = 60
DRAPE_MAX_POINTS = 200_000
# How an r-z deck's drape places each recorded point on the mirrored sheet
# (rz_signed_radius), in the result's words.
RZ_DRAPE_RULE = ("r-z: each recorded point is drawn once, at the signed "
                 "radius rho = sign(y) · sqrt(y² + z²), y the section "
                 "plane's signed coordinate (the views' Signed x); its "
                 "height is the sheet's at |rho|. No point is copied to the "
                 "other half")

# the units of the result's values, by key (the protocol reads an array's
# unit from this map, nested dicts included)
_UNITS = dict(pe="eV", pe_asinh="eV", a_mm="mm", b_mm="mm", pitch_mm="mm",
              lo="eV", hi="eV", step="eV", levels="eV", value_ev="eV",
              position_mm="mm", slab_mm="mm", trust_mm="mm", points="mm",
              height="eV", height_asinh="eV", t_us="us", window_us="us",
              mass_da="Da", knee_ev="eV", amplitude_v="V",
              frequency_hz="Hz", phase_deg="deg")

_SPECIES_DOC = ("The ion: one of the deck's masses (source.mz_list, as "
                "deck.choices lists them under deck_masses), at the deck's "
                "one charge. Empty: the deck's mass when it lists one.")
_COMPONENT_DOC = ("'effective': the DC potential energy plus the Dehmelt "
                  "pseudopotential, the surface the secular motion rides; "
                  "'dc': the mass-independent part (static, channel offsets, "
                  "'instant' drives at the lab time); 'pseudopotential': the "
                  "pseudopotential alone (effective minus dc).")
_PLANE_DOC = ("The plane of the solved field: 'rz' on an r-z deck, 'xy' on a "
              "planar deck, 'xy', 'xz' or 'yz' on a 3-D deck. Empty: the "
              "deck's first plane.")
_CUT_DOC = ("3-D decks: the node along the plane's normal the plane cuts "
            "(0 to the node count less one; the result states the count and "
            "the position in mm). Empty: the electrode-dense node, the one "
            "with the most metal. Or give cut_mm instead.")
_CUT_MM_DOC = ("3-D decks: where the plane cuts along its normal, in mm; the "
               "nearest node is taken (the result states it), and a "
               "position outside the solved field takes its nearest edge "
               "node and says so. Give this or cut_node, not both. Empty: "
               "cut_node's choice.")
_ELECTRODES_DOC = ("Where an electrode sits on the PE scale. 'barrier': the "
                   "median PE on the trusted vacuum just outside it, the "
                   "wall a secular ion must climb; a landmark, not a PE "
                   "value. 'dc': charge times its DC voltage (an RF rod "
                   "reads 0 V there, a valley where the wall is). 'hole': "
                   "no plateau.")
_TRUST_DOC = ("Nodes this many cells from metal are not drawn: the "
              "pseudopotential diverges at the metal surface, where the "
              "adiabatic approximation has already failed. An arbitrary "
              "display parameter, not a physical one: the result states "
              "it. 1 to 6 cells.")
_LAB_TIME_DOC = ("The lab time the 'instant' drive groups (slow waves the "
                 "ions surf, tables) are drawn at, from 0 to "
                 "integration.t_max_us. Empty: t = 0. A deck with no "
                 "instant drive draws the same sheet at every time; the "
                 "result says so.")
_DRAPE_DOC = ("Drape the stored run's paths of the chosen species on the "
              "sheet. Off: no paths.")
_SCOPE_DOC = ("3-D decks: which part of each path is draped. 'auto': the "
              "whole path when the source launches across the plane, "
              "otherwise the points near the cut; 'slice': only the points "
              "in a slab around the cut (10 % of the sheet's larger extent, "
              "at least 3 cells); 'path': every point, projected onto the "
              "plane. The result states the scope used and why. On r-z "
              "each recorded point is drawn once, at the signed radius "
              "sign(y) * sqrt(y^2 + z^2) on the mirrored sheet; on a "
              "planar deck every point is projected.")
_RUN_DOC = ("The stored run whose paths are draped; empty: the active "
            "run.")
_SCHEME_DOC = ("The palette the draped paths take their species color from, "
               "as paths by mass take it in the views: a front end sends "
               "its viewer's path palette (the plot palette's scheme when "
               "the path palette is the same as the plot palette).")
_CSV_DOC = ("Write the sheet as a CSV file instead of the surface: every "
            "node at full precision (the surface sends single precision), "
            "with the deck, field key, weights signature, what is drawn "
            "and the notes in its header (true: the file's bytes and name; "
            "the drape is not written).")

_3D_ONLY = {"when": {"has_volume": [True]}, "note": "3-D decks only"}


def _run_species(spec, species, name):
    """(mass key, mass in Da, charge, label) of `species` (a mass key of
    the deck's source.mz_list; None: the deck's one mass), refused in
    `name`'s words when the deck lists no mass, several with none named, or
    not the one named."""
    from ion_gym.physics.ion_envelope import ion_label_both
    from ion_gym.viz.viz_core import mz_key
    keys = {}
    for m in spec.source.mz_list:
        keys.setdefault(mz_key(m), float(m))
    if not keys:
        raise CommandRefused(name, "the deck lists no mass "
                                   "(source.mz_list), so there is no ion "
                                   "to draw a PE for")
    if species is None:
        if len(keys) > 1:
            raise CommandRefused(name, f"the deck lists {len(keys)} "
                                       f"masses {list(keys)}; name one "
                                       f"as species")
        key = next(iter(keys))
    elif species not in keys:
        raise CommandRefused(name, f"no mass {species!r} in the "
                                   f"deck; its masses are {list(keys)}")
    else:
        key = species
    charge = int(spec.source.charge)
    try:
        label = ion_label_both(keys[key], charge)
    except (TypeError, ValueError) as e:
        raise CommandRefused(name, str(e)) from e
    return key, keys[key], charge, label


@command(NAME, query=True)
@dataclass
class PESurface:
    """The potential-energy sheet an ion of one of the deck's masses sees on
    one plane of the solved field (through the core, viz.pe_view). Needs
    a field solved for the deck's geometry and weighted
    with its current drive (field.solve); refused otherwise, and refused in
    the core's words for what the core cannot draw (a table drive in
    pseudopotential mode, a plane the deck has not got, a cut off the
    grid). Returns the node grid on the solved lattice, never resampled
    (pe: eV per node, f4, NaN where not drawn; metal nodes carry their
    electrode's plateau), the in-plane coordinates (a_mm, b_mm; axes names
    them, and which one is horizontal), the metal and trust_ring masks and
    the electrode labels, the electrode plateaus, the scale (over the
    trusted vacuum nodes) with its contour levels and its colors (the
    theme's continuous scale as stops, and the look each theme mode gives
    the sheet), the landscape's heights (linear, pe; asinh, pe_asinh),
    the stride it draws at and its mesh's step, the drape
    (the run's paths of that species with their heights, the scope used
    and why, the species color from scheme, the ion and fate of each
    segment with the fates' names, the paths draped; on r-z each point
    once at its signed radius, rz_signed_radius, with the breaks where a
    path changes sides away from the axis), the drape's default color as
    view.pe_drape_color states it (drape_color: the color, the halo and
    their contrast against the sheet), readouts, the conventions text,
    the notes (one list of {text, tone, about, label},
    analysis.result_notes: the sheet's and the drape's, the draped run's
    provenance first), the lab time it was drawn at and whether one
    applies, and weights_signature: the drive it was computed for (session
    state's signatures.weights moves when the drive changes, and the
    result is then stale). With csv, instead: every node of the sheet as
    a CSV file at full precision, as bytes with the file name (the drape
    left out)."""
    species: str | None = field(default=None, metadata={
        "label": "Species", "choices_from": "deck_masses",
        "empty": "the deck's one mass", "doc": _SPECIES_DOC})
    component: str = field(default="effective", metadata={
        "label": "Component", "choices": tuple(COMPONENTS),
        "choice_labels": COMPONENT_LABELS, "doc": _COMPONENT_DOC})
    plane: str | None = field(default=None, metadata={
        "label": "Plane", "choices": PLANES, "choice_labels": PLANE_LABELS,
        "empty": "the deck's first plane", "applies": _3D_ONLY,
        "doc": _PLANE_DOC})
    cut_node: int | None = field(default=None, metadata={
        "label": "Cut", "empty": "the electrode-dense node",
        "applies": _3D_ONLY, "doc": _CUT_DOC})
    cut_mm: float | None = field(default=None, metadata={
        "label": "Cut at", "unit": "mm", "empty": "cut_node's choice",
        "applies": _3D_ONLY, "doc": _CUT_MM_DOC})
    electrodes: str = field(default="barrier", metadata={
        "label": "Electrodes", "choices": tuple(ELECTRODE_MODES),
        "choice_labels": ELECTRODE_LABELS, "doc": _ELECTRODES_DOC})
    trust_cells: int = field(default=2, metadata={
        "label": "Trust radius", "doc": _TRUST_DOC})
    lab_time_us: float | None = field(default=None, metadata={
        "label": "Lab time", "unit": "us", "empty": "t = 0",
        "doc": _LAB_TIME_DOC})
    drape: bool = field(default=True, metadata={
        "label": "Drape the run's paths", "doc": _DRAPE_DOC})
    drape_scope: str = field(default="auto", metadata={
        "label": "Drape scope", "choices": DRAPE_CHOICES,
        "choice_labels": DRAPE_LABELS,
        "applies": {"when": {"drape": [True], "has_volume": [True]},
                    "note": "3-D decks, with the drape on"},
        "doc": _SCOPE_DOC})
    drape_run: str | None = field(default=None, metadata={
        "label": "Run", "choices_from": "runs",
        "applies": {"when": {"drape": [True]}, "note": "with the drape on"},
        "doc": _RUN_DOC})
    scheme: str = _scheme_field(_SCHEME_DOC)
    csv: bool = field(default=False, metadata={
        "label": "Export CSV", "doc": _CSV_DOC})

    def run_species(self, spec):
        """(mass key, mass in Da, charge, label) of the species asked for."""
        return _run_species(spec, self.species, NAME)

    def run(self, session):
        import numpy as np

        from ion_gym.engine.display import FREQUENCY
        from ion_gym.viz import pe_view as PV
        from ion_gym.viz import viz_core as V
        spec = session.spec
        if spec is None:
            raise CommandRefused(NAME, "no deck is loaded")
        key, mass, charge, species_label = self.run_species(spec)
        lo_t, hi_t = TRUST_RANGE
        if not lo_t <= self.trust_cells <= hi_t:
            raise CommandRefused(NAME, f"trust_cells {self.trust_cells} is "
                                       f"outside {lo_t} to {hi_t} cells")
        b = _current_build(session, spec)
        model = b.model
        planes = list(V.model_planes(model))
        plane = self.plane if self.plane is not None else planes[0]
        if plane not in planes:
            raise CommandRefused(NAME, f"this deck's solved field has no "
                                       f"{plane!r} plane; it has {planes}")
        h = float(getattr(model, "h_mm", None)
                  or getattr(model, "mm_per_gu", None) or 0.0)
        if self.cut_node is not None and self.cut_mm is not None:
            raise CommandRefused(NAME, "give cut_node or cut_mm, not both")
        cut = _cut(model, plane, self.cut_node, h, self.cut_mm)
        notes = [] if cut is None or cut["note"] is None else [cut["note"]]
        t_us, lab_time = self._lab_time(spec, model, notes)
        comp = COMPONENTS[self.component]
        try:
            a, bb, PE, ele = PV.compute_component(
                model, mass, charge, comp, plane=plane,
                index=None if cut is None else cut["node"], t_us=t_us)
        except ValueError as e:
            # the core's own words: a table drive in pseudo mode, a square
            # pair with no single envelope, a plane the model has not got
            raise CommandRefused(NAME, str(e)) from e
        a = np.asarray(a, float)
        bb = np.asarray(bb, float)
        PE = np.asarray(PE, float)
        lab = np.asarray(ele).astype(np.int16)
        metal, masked = PV.pe_masks(lab, self.trust_cells)
        ring = masked & ~metal
        trusted = ~masked & np.isfinite(PE)
        if not trusted.any():
            raise CommandRefused(
                NAME, f"no node is drawn: every node of the {plane} plane is "
                      f"metal or within {self.trust_cells} cells of it (or "
                      f"not finite); lower trust_cells or choose another "
                      f"plane or cut")
        bad = int((~masked & ~np.isfinite(PE)).sum())
        if bad:
            notes.append(f"{bad:,} vacuum node(s) outside the trust radius "
                         f"have no finite value and are not drawn")
        electrodes, plateau = _plateaus(spec, PE, lab, masked, ring,
                                        self.electrodes, self.trust_cells,
                                        charge, notes)
        pe = np.full(PE.shape, np.nan)
        pe[trusted] = PE[trusted]
        for idx, v in plateau.items():
            pe[(lab == idx) & metal] = v
        lo, hi = float(PE[trusted].min()), float(PE[trusted].max())
        step, levels = PV.pe_contour_levels(lo, hi)
        if step is None:
            notes.append(f"the sheet is flat ({lo:.4g} eV on every drawn "
                         f"node): no contour lines")
        pe_asinh, asinh_label = PV.scale_pe(pe, "asinh", ASINH_KNEE_EV)
        _, lin_label = PV.scale_pe(np.zeros(1), "linear", 1.0)
        na, nb = pe.shape
        stride = max(1, int(np.ceil(max(na, nb) / LANDSCAPE_POINTS)))
        kind, axes, plane_label = _axes(spec, plane, cut)
        drives, has_pseudo = _drives(spec)
        if comp == "dc" and has_pseudo:
            notes.append("the DC part alone on an RF device hides the "
                         "pseudopotential confinement: choose 'effective' or "
                         "'pseudopotential' to see it")
        comp_label = PV.PE_COMPONENT_LABELS[comp]
        readouts = _readouts(a, bb, PE, trusted, lab, axes, kind, plateau,
                             electrodes, lo, hi, step, levels, ring, metal)
        conventions = PV.pe_conventions(
            component=comp, metal_mode=ELECTRODE_MODES[self.electrodes],
            trust_cells=self.trust_cells, h_mm=h, species=species_label,
            drives=[d["text"] for d in drives], has_pseudo=has_pseudo,
            instant=lab_time["instant_drives"] if lab_time["applied"] else (),
            t_us=t_us)
        subtitle = (f"{plane_label} · electrodes: "
                    f"{dict(barrier='barrier', dc='DC bias', hole='holes')[self.electrodes]}"
                    f" · trust {self.trust_cells} "
                    f"{'cell' if self.trust_cells == 1 else 'cells'}")
        if lab_time["applied"]:
            subtitle += f" · t = {t_us:g} µs"
        if self.csv:
            return _sheet_csv(
                spec, b, a, bb, pe, metal, ring, lab, axes, electrodes,
                h, plane, cut, key, self.component,
                f"{comp_label} · {species_label} · {subtitle}", notes)
        drape = (self._drape(session, spec, b, kind, plane, cut, a, bb, pe,
                             pe_asinh, key, charge, h)
                 if self.drape else None)
        return dict(
            species=key, species_label=species_label, mass_da=mass,
            charge=charge, component=self.component,
            component_label=comp_label, title=f"{comp_label} · "
                                              f"{species_label}",
            subtitle=subtitle,
            summary=(f"computed: {comp_label}, {species_label}, {na} × {nb} "
                     f"nodes on the {plane_label}; "
                     f"{int(trusted.sum()):,} drawn"),
            plane=plane, planes=planes, plane_label=plane_label,
            deck_kind=kind, cut=cut, axes=axes, shape=[na, nb],
            a_mm=a, b_mm=bb, pitch_mm=h,
            pe=pe.astype(np.float32), pe_asinh=pe_asinh.astype(np.float32),
            labels=lab, metal=metal, trust_ring=ring,
            electrodes=electrodes,
            trust=dict(cells=self.trust_cells, trust_mm=self.trust_cells * h,
                       n_ring=int(ring.sum()), n_metal=int(metal.sum()),
                       note="an arbitrary display parameter, not a "
                            "physical one"),
            scale=dict(name=comp_label, quantity="PE", unit="eV", lo=lo,
                       hi=hi, step=step, levels=levels,
                       over="the trusted vacuum nodes",
                       n_nodes=int(trusted.sum()), colors=_colorscale()),
            landscape=dict(
                stride=stride, points_per_axis=LANDSCAPE_POINTS,
                note=("every node" if stride == 1 else
                      f"every {stride} nodes along each axis: {na} × {nb} "
                      f"nodes exceed {LANDSCAPE_POINTS} per axis"),
                mesh=_mesh(na, nb, stride, h),
                heights=dict(
                    linear=dict(key="pe", label=lin_label),
                    asinh=dict(key="pe_asinh", label=asinh_label,
                               knee_ev=ASINH_KNEE_EV))),
            lab_time=lab_time, drives=drives, drape=drape,
            drape_color=default_drape_statement(drape),
            readouts=readouts, conventions=conventions,
            notes=_result_notes(session, notes, drape),
            field_key=b.field_key, weights_signature=b.weights_signature,
            units=dict(_UNITS), display=dict(frequency_hz=FREQUENCY))

    def _lab_time(self, spec, model, notes):
        """(t_us, lab_time block): the time the instant drives are drawn
        at, refused outside [0, integration.t_max_us] as the PE tab
        refuses it."""
        import math

        from ion_gym.viz.pe_view import model_instant_drives
        instant = list(model_instant_drives(model))
        t_max = float(spec.integration.t_max_us)
        t_us = 0.0
        if self.lab_time_us is not None:
            t = float(self.lab_time_us)
            if not math.isfinite(t) or t < 0.0 or t > t_max:
                raise CommandRefused(
                    NAME, f"lab time t = {self.lab_time_us!r} µs is outside "
                          f"the valid window [0, {t_max:g}] µs "
                          f"(integration.t_max_us; the flight this surface "
                          f"belongs to lives there)")
            t_us = t
            if not instant:
                notes.append("this deck has no instant drives: t has no "
                             "effect on the surface (sin drives are the "
                             "averaged pseudopotential)")
        return t_us, dict(
            t_us=t_us, window_us=[0.0, t_max], instant_drives=instant,
            available=bool(instant),
            applied=bool(instant) and self.lab_time_us is not None,
            reason=(None if instant else
                    "no drive group is drawn at a lab time: none resolves "
                    "to pe_mode 'instant' (sin drives are the averaged "
                    "pseudopotential)"))

    def _drape(self, session, spec, b, kind, plane, cut, a, bb, pe,
               pe_asinh, key, charge, h):
        """The stored run's paths of the species, on the sheet."""
        import numpy as np

        from ion_gym.engine.commands.analysis import _flown_charge
        from ion_gym.engine.commands.view import flown_geometry
        from ion_gym.engine.pipeline import Stage, signatures
        from ion_gym.engine.runs import get_run, no_active_why
        from ion_gym.physics.ion_envelope import (FATE_NAME, summary_fate,
                                                  summary_value)
        from ion_gym.viz import pe_view as PV
        from ion_gym.viz import view_scene as VS
        from ion_gym.viz.viz_core import mz_key
        if self.drape_run is None and session.active is None:
            return dict(drawn=False, run=None,
                        reason=f"{no_active_why(session)}: nothing to drape")
        r = get_run(session, self.drape_run, NAME)
        out = dict(drawn=False, run=r.name, species=key,
                   n_ions_run=len(r.results))
        flown, run_key, why = flown_geometry(r)
        if why is None and run_key != b.field_key:
            why = (f"run {r.name!r} flew in another geometry: its deck's "
                   f"solved-field key {run_key} differs from this field's "
                   f"{b.field_key}")
        if why is not None:
            return dict(out, reason=why)
        notes = []
        try:
            if signatures(flown)[Stage.WEIGHTS] != b.weights_signature:
                notes.append(f"run {r.name!r} flew under another drive than "
                             f"the one this sheet is drawn for")
        except (ValueError, OSError) as e:
            notes.append(f"the drive run {r.name!r} flew under cannot be "
                         f"compared ({type(e).__name__}: {e})")
        flown_q, q_note = _flown_charge(session, r)
        if q_note:
            notes.append(q_note)
        elif flown_q != charge:
            notes.append(f"run {r.name!r} flew charge {flown_q:+d}; this "
                         f"sheet is for the deck's charge {charge:+d}")
        cols = (list(r.cols) if r.cols is not None
                else list(spec.column_names()))
        missing = [c for c in ("x", "y", "z") if c not in cols]
        if missing:
            return dict(out, reason=f"run {r.name!r} records no {missing} "
                                    f"channel(s); its columns are {cols}")
        ci = {c: cols.index(c) for c in ("x", "y", "z")}
        mine = [res for res in r.results
                if summary_value(res.summary, "mz") is not None
                and mz_key(summary_value(res.summary, "mz")) == key]
        out["n_ions_species"] = len(mine)
        lengths = [0 if res.traj is None else len(res.traj) for res in mine]
        if not any(lengths):
            return dict(out, reason=(
                f"run {r.name!r} has no ion of {key} Da" if not mine else
                f"run {r.name!r} kept no trajectories of {key} Da (flown "
                f"with keep_traj false)"), notes=notes)
        # scope: the core's rule on a 3-D deck; r-z and planar have none
        slab = None
        if kind == "rz":
            scope, reason = None, ("r-z: each point once, at its signed "
                                   "radius on the sheet; no scope applies")
        elif kind == "planar":
            scope, reason = "path", ("planar deck: the solved field does not "
                                     "change along z, so every point is "
                                     "projected onto the x-y section")
        else:
            try:
                scope, reason = PV.resolve_drape_scope(
                    self.drape_scope, plane, spec.source.direction)
            except ValueError as e:
                raise CommandRefused(NAME, str(e)) from e
            if scope == "slice":
                slab = PV.drape_slab_mm(a, bb, h)
        try:
            dec = VS.path_decimation(lengths, DRAPE_MAX_POINTS,
                                     DRAPE_MAX_PATHS)
        except ValueError as e:
            raise CommandRefused(NAME, str(e)) from e
        ca, cb = PV._PLANE_TRAJ_AXES[plane]
        normal = PV._PLANE_NORMAL_AXIS.get(plane)
        segs, ions, fates = [], [], []
        far = breaks = n_paths = 0
        for p, idx in zip(dec["paths"], dec["records"]):
            res = mine[int(p)]
            pos = np.asarray(res.traj, float)[idx]
            cut_at = np.zeros(len(pos), bool)
            if kind == "rz":
                pa = pos[:, ci["x"]]
                pb, cut_at = VS.rz_signed_radius(pos[:, ci["y"]],
                                                 pos[:, ci["z"]], h)
                breaks += int(cut_at.sum())
            else:
                pa, pb = pos[:, ci[ca]], pos[:, ci[cb]]
            keep = np.ones(len(pa), bool)
            if slab is not None:
                keep = np.abs(pos[:, ci[normal]] - cut["position_mm"]) <= slab
                if not keep.any():
                    far += 1
                    continue
            # one segment per run of kept records, so a path leaving the
            # slab and coming back is not drawn as a chord across the gap;
            # on r-z a segment also ends where the path changes sides away
            # from the axis (rz_signed_radius), not drawn as a chord across
            # the sheet
            n_paths += 1
            edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(np.int8),
                                                 0]))
            for s0, s1 in zip(edges[::2], edges[1::2]):
                # cut_at[i]: a new segment starts at record i
                inner = [int(k) + s0 for k in np.flatnonzero(cut_at[s0:s1])
                         if k > 0]
                starts = [s0, *inner, s1]
                for t0, t1 in zip(starts[:-1], starts[1:]):
                    segs.append(np.column_stack([pa[t0:t1], pb[t0:t1]]))
                    ions.append(int(res.index))
                    fates.append(int(summary_fate(res.summary)))
        if kind == "rz":
            notes.append(RZ_DRAPE_RULE + (
                f"; {breaks:,} break(s) where a path changes sides going "
                f"round the axis (its step passes more than one node pitch, "
                f"{h:g} mm, from it), drawn as a gap, not a chord across "
                f"the sheet" if breaks else
                "; no path changes sides going round the axis"))
        pts = (np.concatenate(segs) if segs else np.zeros((0, 2)))
        # each point's height is its NEAREST node's drawn value (never
        # interpolated): NaN where that node is not drawn (the trust ring)
        # or the point lies off the sheet. On r-z the node is read at the
        # point's radius |rho| (the PE depends only on the radius, and the
        # sheet is the solved half plane mirrored), so a point at -rho
        # takes exactly the height it would at +rho
        across = np.abs(pts[:, 1]) if kind == "rz" else pts[:, 1]
        half = 0.5 * h
        inside = ((pts[:, 0] >= a[0] - half) & (pts[:, 0] <= a[-1] + half)
                  & (across >= bb[0] - half) & (across <= bb[-1] + half))
        ia = np.clip(np.rint((pts[:, 0] - a[0]) / h), 0, len(a) - 1
                     ).astype(int) if h > 0 else np.zeros(len(pts), int)
        ib = np.clip(np.rint((across - bb[0]) / h), 0, len(bb) - 1
                     ).astype(int) if h > 0 else np.zeros(len(pts), int)
        height = np.where(inside, pe[ia, ib], np.nan)
        height_asinh = np.where(inside, pe_asinh[ia, ib], np.nan)
        no_height = int((~np.isfinite(height)).sum())
        if far:
            notes.append(f"{far} path(s) have no point inside the slab")
        if no_height:
            notes.append(f"{no_height:,} draped point(s) are nearest a node "
                         f"that is not drawn (the trust ring) and have no "
                         f"height")
        color = _species_color(_species_index(r, key), self.scheme)
        codes = sorted(set(fates))
        dec_out = {k: v for k, v in dec.items()
                   if k not in ("paths", "records")}
        return dict(
            out, drawn=True, reason=None, scope=scope or "rz",
            scope_reason=reason, slab_mm=slab,
            cut_mm=None if cut is None else cut["position_mm"],
            points=pts.astype(np.float32),
            height=height.astype(np.float32),
            height_asinh=height_asinh.astype(np.float32),
            offsets=np.r_[0, np.cumsum([len(s) for s in segs])
                          ].astype(np.int32),
            ion=np.array(ions, np.int32), fate=np.array(fates, np.int16),
            fate_names={str(k): FATE_NAME.get(k, f"fate {k}")
                        for k in codes},
            paths=n_paths, breaks=breaks if kind == "rz" else None,
            color=color, decimation=dec_out, notes=notes)


def _result_notes(session, notes, drape):
    """The surface's notes list (analysis.result_notes): the sheet's notes
    and the drape's in one list. A drape note saying the draped run does
    not record its deck (its ions labeled with the loaded deck's charge,
    analysis._flown_charge) comes first, as a provenance note; everything
    else is about what was drawn."""
    from ion_gym.engine.commands.analysis import _flown_charge, result_notes
    from ion_gym.engine.runs import get_run
    said = list((drape or {}).get("notes") or [])
    q_note = None
    if drape is not None and drape.get("run") is not None:
        _q, q_note = _flown_charge(session, get_run(session, drape["run"],
                                                    NAME))
    provenance = [q_note] if q_note is not None and q_note in said else []
    return result_notes(provenance, [n for n in (*notes, *said)
                                     if n not in provenance])


# the PE CSV's node column, in words: what a node that carries no value of
# its own is
NODE_WORDS = {"metal": "metal", "trust_ring": "trust ring"}


def _sheet_csv(spec, b, a, bb, pe, metal, ring, lab, axes, electrodes, h,
               plane, cut, species, component, drawn, notes):
    """physics.pe_surface's csv answer: every node of the sheet, the
    horizontal axis outer and the vertical inner as the map lays them out,
    at full precision (coordinates to 12 significant figures, the PE as
    Python writes a float64; empty where no value is drawn), the node's
    kind and, on metal, its electrodes; '#' lines first: the deck, field
    key, weights signature, what is drawn and the notes. Returns data
    (bytes), filename, n_bytes, n_rows and a status line."""
    import csv
    import io

    import numpy as np

    from ion_gym.viz.field_layer import _file_part, csv_head_lines
    names = {r["label"]: "+".join(r["electrodes"])
             for r in electrodes["plateaus"]}
    flip = axes["horizontal"] == "b"
    ha, va = (axes["b"], axes["a"]) if flip else (axes["a"], axes["b"])
    hs, vs = (bb, a) if flip else (a, bb)
    head = [f"ion_gym {NAME}: the potential energy at every node of the "
            f"sheet",
            f"deck: {spec.name}",
            f"field key: {b.field_key}; weights signature: "
            f"{b.weights_signature}",
            drawn,
            "values: the sheet at its nodes, not resampled, at full "
            "precision (the surface sends single precision); a trust-ring "
            "node has no value; a metal node carries its electrode's "
            "plateau, or no value where it has none",
            f"coordinates: {ha['unit']}, named as the map names them; node "
            f"pitch {h:g} {ha['unit']}"]
    head += [f"note: {n}" for n in notes]
    buf = io.StringIO()
    buf.write("".join(f"{t}\n" for t in csv_head_lines(head)))
    w = csv.writer(buf, lineterminator="\n")
    w.writerow([f"{ha['name']} ({ha['unit']})", f"{va['name']} ({va['unit']})",
                f"PE ({_UNITS['pe']})", "node", "electrode"])
    n = 0
    for i in range(len(hs)):
        for j in range(len(vs)):
            k = (j, i) if flip else (i, j)
            v = pe[k]
            kind = ("metal" if metal[k] else "trust_ring" if ring[k]
                    else None)
            w.writerow([f"{hs[i] + 0.0:.12g}", f"{vs[j] + 0.0:.12g}",
                        repr(float(v)) if np.isfinite(v) else "",
                        NODE_WORDS.get(kind, ""),
                        names.get(int(lab[k]), "") if kind == "metal"
                        else ""])
            n += 1
    parts = [spec.name or "deck", "pe", component, species, plane]
    if cut is not None:
        parts.append(f"{cut['axis']}{cut['node']}")
    name = _file_part("_".join(_file_part(p) for p in parts if p)) + ".csv"
    data = buf.getvalue().encode("utf-8")
    return dict(data=data, filename=name, n_bytes=len(data), n_rows=n,
                field_key=b.field_key,
                weights_signature=b.weights_signature,
                status=f"{NAME}: {n:,} nodes as {name}")


def _current_build(session, spec):
    """The session's build, refused unless it was solved for the deck's
    geometry and weighted with its current drive."""
    from ion_gym.engine.pipeline import Stage, signatures
    b = session.build
    if b is None:
        raise CommandRefused(NAME, "no field is solved in this session: run "
                                   "field.solve, then compute again")
    try:
        now = signatures(spec)
    except (ValueError, OSError) as e:
        raise CommandRefused(NAME, f"the deck's field key cannot be "
                                   f"computed: {type(e).__name__}: "
                                   f"{e}") from e
    if b.field_key != now[Stage.SOLVE]:
        raise CommandRefused(NAME, "the solved field is for another geometry "
                                   "(its field key differs from the deck's): "
                                   "run field.solve, then compute again")
    if b.weights_signature != now[Stage.WEIGHTS]:
        raise CommandRefused(NAME, "the drive changed since the field was "
                                   "weighted (DC, drive groups or "
                                   "waveforms): run field.solve, which "
                                   "re-weights the cached field without a "
                                   "new solve, then compute again")
    return b


def _cut(model, plane, cut_node, h, cut_mm=None):
    """The cut a 3-D plane is taken at ({axis, node, n_nodes, position_mm,
    first_mm, last_mm, step_mm, how}), or None on a plane with no normal; a
    cut asked of one refuses. cut_mm, a position, takes the nearest node;
    one outside the nodes takes the nearest edge node and how says so."""
    import math

    import numpy as np

    from ion_gym.viz.viz_core import world_off
    ax = {"xy": 2, "xz": 1, "yz": 0}.get(plane)
    if ax is None or not hasattr(model, "_plane_slice") \
            or np.ndim(getattr(model, "A", None)) != 3:
        if cut_node is not None or cut_mm is not None:
            raise CommandRefused(NAME, f"plane {plane!r} has no normal axis "
                                       f"to cut: a cut needs a 3-D deck")
        return None
    n = int(np.shape(model.A)[ax])
    first = float(world_off(model)[ax])
    last = first + (n - 1) * h
    how = ("requested" if cut_node is not None else
           "auto: the electrode-dense node (the most metal on the normal "
           "axis)")
    if cut_mm is not None:
        # a bool is an int to Python; a position is a number in mm
        if isinstance(cut_mm, bool) or not isinstance(cut_mm, (int, float)) \
                or not math.isfinite(cut_mm):
            raise CommandRefused(NAME, f"cut_mm must be a finite position in "
                                       f"mm, got {cut_mm!r}")
        cut_node = int(min(n - 1, max(0, round((cut_mm - first) / h))))
        how = f"requested at {cut_mm:g} mm, the nearest node"
    note = None
    if cut_mm is not None and not first - 0.5 * h <= cut_mm <= last + 0.5 * h:
        note = (f"the cut asked at {cut_mm:g} mm is outside the solved "
                f"field ({first:g} to {last:g} mm on {'xyz'[ax]}), so it is "
                f"at the nearest edge node")
        how = note
    try:
        _ax, k = model._plane_slice(plane, cut_node)
    except ValueError as e:
        raise CommandRefused(NAME, str(e)) from e
    return dict(axis="xyz"[ax], node=int(k), n_nodes=n,
                position_mm=first + int(k) * h, first_mm=first, last_mm=last,
                step_mm=float(h), how=how, note=note)


def _axes(spec, plane, cut):
    """(deck kind, axes, plane label): the in-plane axes a (first array
    index) and b (second), each with its name, unit, deck axis, path
    channel and whether it is axial, and which one is horizontal (the
    axial one: viz.view_scene's axis table)."""
    from ion_gym.physics.sim_build import build_route
    from ion_gym.viz import view_scene as VS
    route = build_route(spec)
    kind = VS.deck_kind(route.coords, route.field_dims)
    if kind == "rz":
        row = next(v for v in VS.axis_table("rz")["views"] if v.id == "zr")
        ax_a, ax_b = row.h, row.v
    else:
        ax_a, ax_b = (VS.AxisRow(n, n, n, axial=(n == "z"))
                      for n in (plane[0], plane[1]))
    horizontal = "b" if (ax_b.axial and not ax_a.axial) else "a"
    h_name = (ax_b if horizontal == "b" else ax_a).name
    v_name = (ax_a if horizontal == "b" else ax_b).name
    if kind == "rz":
        label = "z–r plane"
    elif cut is None:
        label = f"{h_name}–{v_name} section"
    else:
        label = (f"{h_name}–{v_name} at {cut['axis']} = "
                 f"{cut['position_mm']:g} mm (node {cut['node']})")
    return kind, dict(a=ax_a.as_dict(), b=ax_b.as_dict(),
                      horizontal=horizontal), label


def _drives(spec):
    """([drive group as data, with the phrase the conventions show], any
    group composes as a pseudopotential). The frequency is shown in its
    display form (engine.display.FREQUENCY)."""
    from ion_gym.engine.display import FREQUENCY, shown
    out = []
    for g in spec.geometry.rf_groups:
        f, unit = shown(float(g.frequency_hz), FREQUENCY)
        mode = g.resolved_pe_mode()
        out.append(dict(name=g.name, waveform=g.waveform,
                        amplitude_v=float(g.amplitude_v),
                        frequency_hz=float(g.frequency_hz),
                        phase_deg=float(g.phase_deg), pe_mode=mode,
                        text=(f"{g.name} {float(g.amplitude_v):g} V "
                              f"{g.waveform} at {f:g} {unit}, phase "
                              f"{float(g.phase_deg) + 0.0:g}° ({mode})")))
    return out, any(d["pe_mode"] == "pseudo" for d in out)


def _plateaus(spec, PE, lab, masked, ring, mode, trust_cells, charge, notes):
    """(electrodes block, {label: plateau eV}) under the electrode mode,
    through pe_view.electrode_plateaus. An electrode's label is its basis,
    else its place in the deck (1-based); its DC is the voltage the solver applies (dc_effective)."""
    import numpy as np

    from ion_gym.viz import pe_view as PV
    core = ELECTRODE_MODES[mode]
    names, edc = {}, {}
    for i, el in enumerate(spec.geometry.electrodes):
        L = int(el.basis) if el.basis else i + 1
        names.setdefault(L, []).append(el.name)
        edc[L] = float(spec.dc_effective(el))
    sheet = PE.copy()
    sheet[ring] = np.nan
    plateau, note = ({}, None) if core == "mask" else PV.electrode_plateaus(
        sheet, lab, masked, core, trust_cells, electrode_dc=edc,
        charge=charge)
    if note is not None:
        notes.append(f"electrode heights are RAW DC (q·V), not the measured "
                     f"barrier: {note}")
    how = {"barrier": ("barrier: the median PE on the trusted vacuum within "
                       f"{trust_cells + 1} cells"),
           "dc": "charge times the DC voltage", "mask": None}[core]
    if note is not None:
        how = "charge times the DC voltage (barrier fallback)"
    present = sorted(int(v) for v in np.unique(lab) if v > 0)
    rows = []
    for L in present:
        v = plateau.get(L)
        rows.append(dict(
            label=L, electrodes=names.get(L, []), value_ev=v,
            how=how if v is not None else None,
            note=(None if v is not None or core == "mask" else
                  "no trusted vacuum ring around it: drawn as a hole")))
    unplateaued = [r for r in rows if r["note"]]
    if unplateaued:
        notes.append(f"{len(unplateaued)} electrode(s) have no trusted "
                     f"vacuum ring and are drawn as holes: "
                     f"{', '.join('+'.join(r['electrodes']) for r in unplateaued)}")
    title = {"barrier": "Walls (barrier, eV)",
             "dc": "Plateaus (q·V_DC, eV)", "hole": "Electrodes"}[mode]
    return dict(mode=mode, title=title, plateaus=rows, note=note), plateau


def _at(a, b, i, j, axes):
    return {axes["a"]["name"]: float(a[i]), axes["b"]["name"]: float(b[j])}


def _where(at):
    return ", ".join(f"{k} = {v:g} mm" for k, v in at.items())


def _readouts(a, b, PE, trusted, lab, axes, kind, plateau, electrodes, lo,
              hi, step, levels, ring, metal):
    """The readouts under the sheet, as data with their text."""
    import numpy as np
    out = []
    vals = np.where(trusted, PE, np.nan)
    if kind == "rz":
        # the sheet is mirrored to +-r: read the r >= 0 half, so a
        # position is stated as the radius it is
        vals = np.where((b >= 0.0)[None, :], vals, np.nan)
    i, j = np.unravel_index(int(np.nanargmin(vals)), vals.shape)
    at = _at(a, b, i, j, axes)
    out.append(dict(id="lowest", label="Lowest", value_ev=float(PE[i, j]),
                    at_mm=at, text=f"{PE[i, j]:.4g} eV at {_where(at)}"))
    i, j = np.unravel_index(int(np.nanargmax(vals)), vals.shape)
    at = _at(a, b, i, j, axes)
    out.append(dict(id="highest", label="Highest", value_ev=float(PE[i, j]),
                    at_mm=at, text=f"{PE[i, j]:.4g} eV at {_where(at)}"))
    if kind == "rz":
        j0 = int(np.argmin(np.abs(b)))
        row = vals[:, j0]
        if np.isfinite(row).any():
            imin, imax = int(np.nanargmin(row)), int(np.nanargmax(row))
            zn = axes["a"]["name"]
            out.append(dict(
                id="axis", label="On the axis", value_ev=None, at_mm=None,
                text=(f"from {row[imin]:.4g} eV ({zn} = {a[imin]:g} mm) to "
                      f"{row[imax]:.4g} eV ({zn} = {a[imax]:g} mm)")))
    rows = electrodes["plateaus"]
    if electrodes["mode"] == "hole":
        text = "holes: no plateau"
    else:
        text = " · ".join(f"{'+'.join(r['electrodes'])} "
                          + ("no ring" if r["value_ev"] is None
                             else f"{r['value_ev']:.4g}")
                          for r in rows) or "no electrode on this plane"
    out.append(dict(id="electrodes", label=electrodes["title"],
                    value_ev=None, at_mm=None, text=text))
    n = int(trusted.sum())
    rng = f"{lo:.4g} to {hi:.4g} eV over {n:,} trusted nodes"
    rng += ("; no contour lines (flat)" if step is None else
            f"; {len(levels)} lines every {step:g} eV")
    out.append(dict(id="range", label="Range drawn", value_ev=None,
                    at_mm=None, text=rng))
    out.append(dict(id="not_drawn", label="Not drawn", value_ev=None,
                    at_mm=None,
                    text=f"{int(ring.sum()):,} trust-ring nodes; "
                         f"{int(metal.sum()):,} metal nodes"))
    return out


def _colorscale():
    """The sheet's scale: its kind ('magnitude': a front end paints it in
    the viewer's magnitude scale choice, theme scales.choices, in the mode
    it draws in), the look each theme mode gives the sheet (looks:
    'topo' or 'magnitude', theme pe_sheet; the viewer's
    scales.choices.pe_surface applies where the look is topo) and, for a
    caller without those choices, the default continuous scale (its name
    and [position, '#rrggbb'] stops from 0 to 1)."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex

    from ion_gym.viz import theme
    name = theme.tokens()["scales"]["continuous"]
    cmap = colormaps[name]
    n = SCALE_STOPS - 1
    return dict(kind="magnitude", choices_token="scales.choices.magnitude",
                looks=dict(theme.pe_sheet()["modes"]), looks_token="pe_sheet",
                look_choice_token="scales.choices.pe_surface",
                name=name, stops=[[k / n, to_hex(cmap(k / n))]
                                  for k in range(SCALE_STOPS)])


def _mesh(na, nb, stride, h):
    """The landscape's mesh (drawn in the topo look): lines along the
    drawn nodes every `every` solved nodes (a multiple of the stride), at
    most theme pe_sheet's mesh_lines_max per axis, and its step in mm."""
    from ion_gym.viz import theme
    every = theme.pe_mesh_step(max(na, nb), stride)
    mm = every * h
    return dict(every=every, mm=mm,
                lines_max=theme.pe_sheet()["mesh_lines_max"],
                note=f"grid every {mm:.4g} mm")


def _species_color(n, scheme):
    """The n-th mass color of `scheme`, as view.paths colors a run's masses
    (ascending mass), in every theme mode."""
    from ion_gym.viz import theme
    pal = {m: theme.scheme_colors(scheme, m) for m in theme.MODES}
    k = n % len(pal["light"])
    return dict(token=f"{scheme}.{k}", **{m: pal[m][k] for m in theme.MODES})


def _species_index(run, key):
    """The place of mass `key` among a run's masses (ascending, as
    view.paths orders its series), 0 when the run holds none of it."""
    from ion_gym.viz.viz_core import run_mass_counts
    masses = list(run_mass_counts(run.results))
    return masses.index(key) if key in masses else 0


# ------------------------------------------------------- the drape's color
# A drawing query the PE result issues itself, as the views pane issues the
# view.* queries (it colors the figures and computes nothing of the
# surface), so it is named in that namespace; it lives beside the PE
# surface, whose drape and species colors it shares.
DRAPE_NAME = "view.pe_drape_color"


def _drape_words():
    """The PE drape's words and defaults (theme pe_sheet.drape)."""
    from ion_gym.viz import theme
    return theme.pe_sheet()["drape"]


def drape_statement(color_by, colors, slot, halo, look_choice=None,
                    magnitude=None) -> dict:
    """What the engine says about the PE drape drawn in `colors` ({token,
    <mode>: '#rrggbb'}) for the choice `color_by`: its name, its color and
    the halo's (on or off, its color per mode, width and opacity), the
    line's width, the sheet it is measured against in each mode, the
    contrasts (theme.pe_drape_contrast: on the Map, and on the Landscape at
    each opacity step, bare and with the halo) and per mode and opacity
    step the note the menu shows, with a warning under warn_below. Cheap:
    nothing of the surface is computed."""
    from ion_gym.viz import theme
    dr = _drape_words()
    names = {c["id"]: c["label"] for c in dr["choices"]}
    name = {"ink": f"{names['ink']} (the text ink)",
            "species": f"{names['species']} (the draped mass’s path color)",
            "slot": f"{names['slot']} {slot}",
            "custom": names["custom"]}[color_by]
    floor = float(dr["warn_below"])
    key = "halo" if halo else "bare"
    checks, notes, sheet = {}, {}, {}
    for m in theme.MODES:
        r = theme.pe_drape_contrast(colors[m], m, look_choice, magnitude)
        checks[m] = dict(map=r["map"], landscape=r["landscape"])
        sheet[m] = r["sheet"]
        out = []
        for land in r["landscape"]:
            on_map, on_land = r["map"][key], land[key]
            low = min(on_map, on_land) < floor
            out.append(dict(
                opacity=land["opacity"], warn=low,
                text=(f"{name}, {colors[m]} in {theme.mode_label(m)}. Against "
                      f"{r['sheet']['label']}: {on_map:.2f}:1 or more on the "
                      f"Map, {on_land:.2f}:1 on the Landscape at opacity "
                      f"{land['opacity']:.2f} "
                      f"({'with the halo' if halo else 'no halo'})"
                      + (f": under {floor:g}:1, thin paths will be hard to "
                         f"see on part of the sheet." if low else "."))))
        notes[m] = out
    line = theme.tokens()["line"]
    return dict(
        color_by=color_by, label=name, slot=slot, color=dict(colors),
        halo=dict(on=bool(halo), width_px=line["path_casing_width"],
                  alpha=line["path_casing_alpha"],
                  color=dict(token="field.path_casing",
                             **{m: theme.tokens(m)["colors"]["field"][
                                 "path_casing"] for m in theme.MODES})),
        line_px=line["path_width"], sheet=sheet, checks=checks,
        warn_below=floor, notes=notes)


def _ink_colors():
    """The theme's text ink in every mode, {token, <mode>}."""
    from ion_gym.viz import theme
    return dict(token="text", **{m: theme.tokens(m)["colors"]["text"]
                                 for m in theme.MODES})


def default_drape_statement(drape):
    """physics.pe_surface's statement of the drape's default look (the
    default choice, the halo's default, the default sheet look and
    Magnitude scale): the ink, or the species color of the `drape` drawn
    (None when the default is the species and nothing is draped)."""
    dr = _drape_words()
    choice = dr["default"]
    if choice == "ink":
        colors = _ink_colors()
    elif choice == "species":
        if drape is None or drape.get("color") is None:
            return None
        colors = drape["color"]
    else:
        raise ValueError(f"pe_sheet.drape.default {choice!r}: a default "
                         f"needs no color of its own, so 'ink' or 'species'")
    return drape_statement(choice, colors, None, dr["halo"]["default"])


_DRAPE_WORDS = _drape_words()


@command(DRAPE_NAME, query=True)
@dataclass
class PEDrapeColor:
    """The one color the PE surface's draped paths take on the Map and the
    Landscape (the result's Paths menu), and what it reads like there:
    the color in every theme mode (the text ink; the draped mass's path
    color, as the views color it by mass, from the run and the path
    palette; a slot of the path palette; or a custom color drawn as given
    in every theme), the halo under it (on or off), and its contrast
    against the sheet drawn in each mode (the topo look, or the viewer's
    Magnitude scale) on the Map and on the Landscape at each opacity step,
    bare and with the halo, with the menu's note per mode and step and a
    warning under 3:1 (drape_statement). Cheap: nothing of the surface is
    computed; physics.pe_surface states the default's (drape_color)."""
    color_by: str = field(default=_DRAPE_WORDS["default"], metadata={
        "label": _DRAPE_WORDS["color_label"],
        "choices": tuple(c["id"] for c in _DRAPE_WORDS["choices"]),
        "choice_labels": {c["id"]: c["label"]
                          for c in _DRAPE_WORDS["choices"]},
        "doc": "The drape's color: 'ink' (the theme's text ink), 'species' "
               "(the draped mass's path color: needs species and a run), "
               "'slot' (a slot of the path palette, scheme) or 'custom' "
               "(color, drawn as given in every theme)."})
    slot: int | None = field(default=None, metadata={
        "label": "Slot", "doc": "color_by 'slot': the path palette's slot, "
                                "from 1."})
    color: str | None = field(default=None, metadata={
        "label": "Custom color", "doc": "color_by 'custom': '#rrggbb'."})
    halo: bool = field(default=_DRAPE_WORDS["halo"]["default"], metadata={
        "label": _DRAPE_WORDS["halo"]["label"],
        "doc": _DRAPE_WORDS["halo"]["help"]})
    species: str | None = field(default=None, metadata={
        "label": "Species", "choices_from": "deck_masses",
        "empty": "the deck's one mass", "doc": _SPECIES_DOC})
    drape_run: str | None = field(default=None, metadata={
        "label": "Run", "choices_from": "runs", "doc": _RUN_DOC})
    scheme: str = _scheme_field(_SCHEME_DOC)
    magnitude: str | None = field(default=None, metadata={
        "label": "Magnitude scale",
        "doc": "The viewer's Magnitude scale (theme scales.choices."
               "magnitude), the sheet's colors where the look is the "
               "Magnitude scale. Empty: the default."})
    pe_surface: str | None = field(default=None, metadata={
        "label": "PE surface look",
        "doc": "The viewer's PE surface look where the theme's look is "
               "topo (theme scales.choices.pe_surface: 'topo' or "
               "'magnitude'). Empty: the default."})

    def colors_of(self, session):
        """{token, <mode>} of the color asked for, refused in this
        command's words when it is not one."""
        from ion_gym.engine.runs import get_run, no_active_why
        from ion_gym.viz import theme
        # (argument, the color_by it belongs to)
        for arg, owner in (("slot", "slot"), ("color", "custom")):
            if getattr(self, arg) is not None and self.color_by != owner:
                raise CommandRefused(DRAPE_NAME, f"{arg} applies to color_by "
                                                 f"{owner!r}, not "
                                                 f"{self.color_by!r}")
        if self.color_by == "ink":
            return _ink_colors()
        if self.color_by == "custom":
            if not theme.is_hex(self.color):
                raise CommandRefused(DRAPE_NAME, f"color {self.color!r} is not "
                                                 f"#rrggbb (color_by 'custom' "
                                                 f"takes one)")
            c = self.color.lower()
            return dict(token="custom", **{m: c for m in theme.MODES})
        if self.color_by == "slot":
            pal = {m: theme.scheme_colors(self.scheme, m) for m in theme.MODES}
            n = min(len(p) for p in pal.values())
            if self.slot is None or isinstance(self.slot, bool) \
                    or not 1 <= int(self.slot) <= n:
                raise CommandRefused(DRAPE_NAME, f"slot {self.slot!r} is not "
                                                 f"one of 1 to {n}, the slots "
                                                 f"of the {self.scheme} "
                                                 f"palette")
            k = int(self.slot) - 1
            return dict(token=f"{self.scheme}.{k}",
                        **{m: pal[m][k] for m in theme.MODES})
        if self.color_by == "species":
            spec = session.spec
            if spec is None:
                raise CommandRefused(DRAPE_NAME, "no deck is loaded")
            key = _run_species(spec, self.species, DRAPE_NAME)[0]
            if self.drape_run is None and session.active is None:
                raise CommandRefused(DRAPE_NAME, f"{no_active_why(session)}: "
                                                 f"Species takes the draped "
                                                 f"run's color for its mass")
            r = get_run(session, self.drape_run, DRAPE_NAME)
            return _species_color(_species_index(r, key), self.scheme)
        raise CommandRefused(DRAPE_NAME, f"color_by {self.color_by!r}: one of "
                                         f"{[c['id'] for c in _DRAPE_WORDS['choices']]}")

    def run(self, session):
        from ion_gym.viz import theme
        if self.magnitude is not None \
                and self.magnitude not in theme.scale_choice_ids("magnitude"):
            raise CommandRefused(DRAPE_NAME, f"magnitude {self.magnitude!r}: "
                                             f"one of "
                                             f"{theme.scale_choice_ids('magnitude')}")
        if self.pe_surface is not None \
                and self.pe_surface not in theme.PE_SHEET_LOOKS:
            raise CommandRefused(DRAPE_NAME, f"pe_surface {self.pe_surface!r}: "
                                             f"one of "
                                             f"{list(theme.PE_SHEET_LOOKS)}")
        colors = self.colors_of(session)
        return drape_statement(self.color_by, colors,
                               int(self.slot) if self.color_by == "slot"
                               else None, self.halo, self.pe_surface,
                               self.magnitude)


# ------------------------------------------------------- the deck's clocks
DT_NAME = "physics.dt_limits"
XS_NAME = "physics.cross_sections"

# each clock of step_limits.dt_limits: its row label, its name in the
# recommended line, its name in the over-limit verdict, and what a step
# over its flag does to the flight
CLOCKS = {
    "rf": dict(label="RF period", name="RF period", limit="RF",
               effect="the drive is under-resolved and heats ions "
                      "numerically"),
    "hs": dict(label="Collision time (hard sphere)",
               name="hard-sphere collision time", limit="hard-sphere",
               effect="at most one collision is applied per step, so the "
                      "collision rate is undercounted and ions come out "
                      "too mobile"),
    "sds": dict(label="Damping time (SDS)", name="SDS damping time",
                limit="SDS",
                effect="the mobility relaxation time is not resolved"),
}
# the one line for both gas clocks when the gas is off
GAS_CLOCKS_LABEL = "Collision time and damping time"
VERDICTS = ("within", "above_recommended", "over_flag", "unbounded")
SUGGEST_NOTE = ("the recommended step rounded down to two significant "
                "digits, so a step taken from it clears every limit")
# the setter argument the deck's step and suggest_ns are values of
STEP_SETTER = dict(command="integration.set", argument="dt_ns")
_DT_UNITS = dict(dt_ns="ns", recommended_ns="ns", flag_above_ns="ns",
                 suggest_ns="ns", period_ns="ns", tau_ns="ns",
                 damping_time_ns="ns", mfp_mm="mm", v_mm_us="mm/us",
                 mass_da="Da")
_XS_UNITS = dict(sigma_m2="m^2", ccs_A2="A^2", A_A2="A^2", mass_da="Da",
                 T_k="K", gas_diam_nm="nm")


def _g(x):
    """A number in a sentence: four significant digits."""
    return f"{float(x):.4g}"


def suggest_step_ns(recommended_ns):
    """The recommended step rounded DOWN to two significant digits, never
    above it: rounded from the shortest decimal that reads back as the
    float, so a recommended 0.47 stays 0.47 and 0.4709 gives 0.47."""
    from decimal import ROUND_FLOOR, Decimal
    d = Decimal(repr(float(recommended_ns)))
    if not d.is_finite() or d <= 0:
        raise ValueError(f"a recommended step must be positive and finite, "
                         f"got {recommended_ns!r}")
    q = Decimal(1).scaleb(d.adjusted() - 1)
    return float(d.quantize(q, rounding=ROUND_FLOOR))


def _need_spec(name, session):
    if session.spec is None:
        raise CommandRefused(name, "no deck is loaded")
    return session.spec


def _clock_row(lim, charge, dt, label_mode):
    """One limit of dt_limits as the readout's row: its numbers, label,
    sentence (a gas clock's species named as ion_label names it in
    label_mode) and whether the deck's step is over its flag."""
    from ion_gym.io.sim_spec import (RF_MIN_STEPS_PER_PERIOD,
                                     RF_RECOMMENDED_STEPS_PER_PERIOD)
    from ion_gym.physics.collision3d import HS_DT_PER_COLLISION_TIME
    from ion_gym.physics.ion_envelope import ion_label
    from ion_gym.physics.sds import SDS_DT_PER_DAMPING_TIME
    cid = lim["name"]
    if cid not in CLOCKS:
        raise ValueError(f"no wording for dt limit {cid!r}")
    row = dict(id=cid, label=CLOCKS[cid]["label"])
    if cid == "rf":
        row["period_ns"] = lim["period_ns"]
        sentence = (f"fastest RF period {_g(lim['period_ns'])} ns; "
                    f"{RF_RECOMMENDED_STEPS_PER_PERIOD} steps per period "
                    f"(auto Δt), flagged under {RF_MIN_STEPS_PER_PERIOD}")
    else:
        species = ion_label(lim["mz"], charge, label_mode)
        row.update(mass_da=float(lim["mz"]), charge=charge, species=species)
        if cid == "hs":
            row.update(mfp_mm=lim["mfp_mm"], v_mm_us=lim["v_mm_us"],
                       tau_ns=lim["tau_ns"], speed_from=lim["speed_from"],
                       speed_note=lim["speed_note"])
            sentence = (f"{species}: mean free path {_g(lim['mfp_mm'])} mm "
                        f"at {_g(lim['v_mm_us'])} mm/us "
                        f"({lim['speed_note']}), collision time "
                        f"{_g(lim['tau_ns'])} ns; Δt ≤ "
                        f"1/{HS_DT_PER_COLLISION_TIME:g} of it")
        else:
            row["damping_time_ns"] = lim["damping_time_ns"]
            sentence = (f"{species}: damping time "
                        f"{_g(lim['damping_time_ns'])} ns; Δt ≤ "
                        f"1/{SDS_DT_PER_DAMPING_TIME:g} of it")
    row.update(recommended_ns=lim["recommended_ns"],
               flag_above_ns=lim["flag_above_ns"], sentence=sentence,
               over=dt > lim["flag_above_ns"])
    return row


def _not_in_play(spec, col):
    """The clocks dt_limits did not state, each with why."""
    out = []
    if not spec.active_rf_frequencies():
        out.append(dict(id="rf", label=CLOCKS["rf"]["label"],
                        why="no active RF drive"))
    if col is None:
        out.append(dict(id="gas", label=GAS_CLOCKS_LABEL,
                        why="gas is off: no mean free path, no damping"))
    else:
        model = str(col.model).lower()
        other = {"hs": "sds", "sds": "hs"}[model]
        out.append(dict(id=other, label=CLOCKS[other]["label"],
                        why=f"the collision model is {model}"))
    return out


@command(DT_NAME, query=True)
@dataclass
class DtLimits:
    """The clocks that bound the deck's integration time step
    (physics.step_limits.dt_limits, the numbers behind the step
    advisories), read from the deck alone: nothing is solved or flown.
    Each clock in play (the fastest RF period; the hard-sphere collision
    time or the SDS damping time of the tightest species) gives a
    recommended step and the step above which the deck is flagged, with
    its label, a sentence stating what sets it, whether it governs and
    whether the step is over its flag; the hard-sphere clock times each
    mass at the speed its ions are born with (every birth term added: the
    beam at ke_hi, the drift, the source's thermal bath and the per-axis
    velocity spread), never slower than the gas's thermal speed, and
    names which speed it timed (speed_from, speed_note).
    Returns those limits, the deck's
    step (dt_ns) and the setter argument it is (integration.set dt_ns),
    the verdict on it compared exactly: 'within'
    (at most the recommended step), 'above_recommended' (above it, under
    every flag), 'over_flag' (above a flag: an advisory says so) or
    'unbounded' (no RF drive and no gas), worded; the recommended step and
    the clock that governs it (the smallest); suggest_ns, that step rounded
    down to two significant digits; the clocks not in play with why; and a
    units map. A gas clock's species is named as ion_label names it, in
    label_mode. Refuses in dt_limits' own words a deck whose gas clock
    cannot be evaluated (an invalid cross-section model, no mass)."""
    label_mode: str | None = _label_mode_field()

    def run(self, session):
        from ion_gym.engine.commands.sections import LABELS
        from ion_gym.io.sim_spec import (RF_MIN_STEPS_PER_PERIOD,
                                         RF_RECOMMENDED_STEPS_PER_PERIOD)
        from ion_gym.physics.collision3d import resolve_collisions
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL
        from ion_gym.physics.step_limits import dt_limits
        spec = _need_spec(DT_NAME, session)
        it = spec.integration
        dt = float(it.dt_ns if it.dt_ns is not None
                   else spec.derive_dt_ns())
        try:
            limits = dt_limits(spec)
        except ValueError as e:
            raise CommandRefused(DT_NAME, str(e)) from e
        charge = int(spec.source.charge)
        label_mode = self.label_mode or DEFAULT_ION_LABEL
        rows = [_clock_row(lim, charge, dt, label_mode) for lim in limits]
        off = _not_in_play(spec, resolve_collisions(spec.collisions))
        step = LABELS["integration.set"]["dt_ns"]
        out = dict(dt_ns=dt, setter=dict(STEP_SETTER), title="Δt guidance",
                   limits=rows,
                   columns=dict(clock="Clock and what sets it",
                                recommended_ns="Recommended",
                                flag_above_ns="Flagged above",
                                governs="sets Δt"),
                   not_in_play=off,
                   not_in_play_text=("Not in play: " + "; ".join(
                       f"{o['label']} ({o['why']})" for o in off) + "."
                                     if off else None),
                   units=dict(_DT_UNITS))
        if not rows:
            return dict(out, verdict="unbounded", recommended_ns=None,
                        governs=None, suggest_ns=None, suggest_note=None,
                        recommended_text=None,
                        verdict_text=(f"Nothing bounds the time step on "
                                      f"this deck: no active RF drive and "
                                      f"no gas. {step} {_g(dt)} ns is the "
                                      f"deck's own choice."))
        rec = min(r["recommended_ns"] for r in rows)
        flag = min(r["flag_above_ns"] for r in rows)
        gov = next(r for r in rows if r["recommended_ns"] == rec)
        for r in rows:
            r["governs"] = r is gov
        over = [r for r in rows if r["over"]]
        if dt <= rec:
            verdict = "within"
            text = f"{step} {_g(dt)} ns is within every limit."
        elif not over:
            verdict = "above_recommended"
            rf = (f"{round(gov['period_ns'] / dt)} steps per RF period "
                  f"({RF_RECOMMENDED_STEPS_PER_PERIOD} recommended, flagged "
                  f"under {RF_MIN_STEPS_PER_PERIOD}). "
                  if gov["id"] == "rf" else "")
            text = (f"{step} {_g(dt)} ns is above the recommended "
                    f"{_g(rec)} ns and under the {_g(flag)} ns flag: {rf}"
                    f"No clock's advisory is raised.")
        else:
            verdict = "over_flag"
            worst = min(over, key=lambda r: r["flag_above_ns"])
            text = (f"{step} {_g(dt)} ns is over the "
                    f"{CLOCKS[worst['id']]['limit']} limit, "
                    f"{_g(worst['flag_above_ns'])} ns: "
                    f"{CLOCKS[worst['id']]['effect']}.")
        return dict(out, verdict=verdict, verdict_text=text,
                    recommended_ns=rec, governs=gov["id"],
                    recommended_text=(f"Recommended: {step.lower()} ≤ "
                                      f"{_g(rec)} ns, set by the "
                                      f"{CLOCKS[gov['id']]['name']}."),
                    suggest_ns=suggest_step_ns(rec),
                    suggest_note=SUGGEST_NOTE)


# --------------------------------------------- the cross section flown
@command(XS_NAME, query=True)
@dataclass
class CrossSections:
    """The hard-sphere cross section each of the deck's masses flies, at
    the deck's charge, from the pieces physics.ccs.ion_sigma_m2 is made of
    (the CCS fit, its domain, the fixed value), read from the deck alone:
    nothing is solved or flown. Returns kind 'fit' (the per-ion CCS fit in
    N2: each mass's CCS, its cross section and whether the fit is
    extrapolated there, with the fit's class, coefficients, fitted range,
    scatter and temperature), 'fixed' (the deck's cross section for every
    ion), 'fallback' (the fit does not apply to the deck's gas, so the
    flight flies the deck's cross section, with the reason), 'sds' (the SDS
    model reads no cross section) or 'off' (no gas); each worded, with a
    units map. Each mass is named as ion_label names it, in label_mode.
    Refuses a cross-section model the deck's validation refuses, in its
    words, and a deck that declares no mass."""
    label_mode: str | None = _label_mode_field()

    def run(self, session):
        from ion_gym.engine.commands.sections import LABELS
        from ion_gym.physics import ccs
        from ion_gym.physics.collision3d import resolve_collisions
        from ion_gym.physics.ion_envelope import DEFAULT_ION_LABEL, ion_label
        spec = _need_spec(XS_NAME, session)
        label_mode = self.label_mode or DEFAULT_ION_LABEL
        words = LABELS["gas.set"]
        col = resolve_collisions(spec.collisions)
        out = dict(title="Cross section flown", fit=None, species=[],
                   reason=None, legacy_default=False, foot=None,
                   columns=dict(species="Species", sigma_m2="Flown",
                                ccs_A2="CCS", source="Source"),
                   units=dict(_XS_UNITS))
        if col is None:
            return dict(out, kind="off", reason="gas is off",
                        head="Gas is off: no cross section is flown.")
        model = str(col.model).lower()
        if model == "sds":
            return dict(
                out, kind="sds", reason="the SDS model reads no cross section",
                gas_diam_nm=float(col.gas_diam_nm),
                head=(f"The SDS model reads no cross section; it reads "
                      f"{words['gas_diam_nm']}, {_g(col.gas_diam_nm)} nm."),
                foot=("The mobility each species flies under SDS is in the "
                      "advisories."))
        if model != "hs":
            raise CommandRefused(XS_NAME, f"collision model {col.model!r} is "
                                          f"neither 'hs' nor 'sds'; no cross "
                                          f"section is defined for it")
        charge = int(spec.source.charge)
        errs = ccs.validate_sigma_model(col, charge)
        if errs:
            raise CommandRefused(XS_NAME, "; ".join(errs))
        masses = [float(m) for m in spec.source.mz_list]
        if not masses:
            raise CommandRefused(XS_NAME, "source.mz_list is empty; declare "
                                          "at least one species mass")
        sigma = float(col.sigma_m2)
        sig_word, model_word = words["sigma_m2"], words["sigma_model"]
        # the rule the kernels fly (ccs.flown_sigma), per mass, without the
        # console warnings a flight raises: this command states each case
        flown = []
        for m in masses:
            try:
                flown.append(ccs.flown_sigma(col, m, charge))
            except ccs.CCSModelRefused as e:
                raise CommandRefused(XS_NAME, str(e)) from e
        kind = flown[0].source

        def row(m, f, src):
            return dict(mass_da=m, charge=charge,
                        label=ion_label(m, charge, label_mode),
                        sigma_m2=f.sigma_m2, ccs_A2=f.ccs_A2,
                        extrapolated=f.extrapolated, source=src)

        if kind == "fixed":
            return dict(
                out, kind="fixed",
                species=[row(m, f, "fixed") for m, f in zip(masses, flown)],
                head=(f"Fixed: {sig_word} above, {_g(sigma)} m^2, for every "
                      f"ion."),
                foot=f"The CCS fit is not used ({model_word} fixed).")
        if kind == "fallback":
            reason = flown[0].reason
            legacy = sigma == ccs.LEGACY_FIXED_SIGMA_M2
            return dict(
                out, kind="fallback", reason=reason, legacy_default=legacy,
                species=[row(m, f, "fallback") for m, f in zip(masses, flown)],
                head=(f"The CCS fit does not apply: {reason}. The flight "
                      f"falls back to {sig_word} above, {_g(sigma)} m^2, "
                      f"for every ion."),
                foot=(("This is the legacy default (SIMION's He value for a "
                       "~200 amu ion), not a value the deck chose. "
                       if legacy else "")
                      + f"Set {model_word} to fixed, with a cross section "
                        f"for this gas, to fly one on purpose."))
        cls = str(col.ccs_fit_class)
        rows = [row(m, f, "EXTRAPOLATED" if f.extrapolated else "fit")
                for m, f in zip(masses, flown)]
        fit = flown[0].row
        lo, hi = fit["mz_min"], fit["mz_max"]
        return dict(
            out, kind="fit", species=rows,
            fit=dict(fit_class=cls, gas=ccs.CCS_FIT_GAS, A_A2=fit["A_A2"],
                     B=fit["B"], mz_min=lo, mz_max=hi, n=fit["n"],
                     scatter=fit["resid_sd_frac"], T_k=float(col.T_k)),
            head=(f"From the CCS fit in {ccs.CCS_FIT_GAS}, class {cls}: "
                  f"CCS = {fit['A_A2']:.3f} × (m/z)^{fit['B']:.4f}, fitted "
                  f"m/z {lo:.0f} to {hi:.0f}, scatter "
                  f"{100 * fit['resid_sd_frac']:.1f} %, room-temperature "
                  f"data used at {float(col.T_k):g} K."),
            foot=(("Extrapolated: outside the fitted m/z "
                   f"{lo:.0f} to {hi:.0f}, where nothing bounds the error. "
                   if any(r["extrapolated"] for r in rows) else "")
                  + f"{sig_word} above ({_g(sigma)} m^2) is not flown under "
                    f"the fit. Flown = CCS × {ccs.A2_TO_M2:g} m^2 per A^2: "
                    f"for a hard "
                    f"sphere the momentum-transfer cross section is the "
                    f"geometric one."))
