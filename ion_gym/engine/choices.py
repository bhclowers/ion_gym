"""Dynamic value sets: the names a command argument may take that come
from the loaded deck or the session (an electrode, a drive group, a
stored run), so a front end can offer them instead of a free-text box.

An argument names its source in field metadata
(metadata={"choices_from": "electrodes"}); for a list argument the source
applies to each item. The registry refuses a source not in SOURCES, puts
it in schema() as "choices_from" and in json_schema() as the keyword
"x-choices-from". Values are not checked when the arguments are built:
the commands themselves refuse a bad name, as before. Each function here
reads the SAME data the command that refuses reads, so a value offered is
a value accepted.

values(session) computes every source: {source: {"values": [str, ...],
"why": None | str}}. An empty or unavailable source has values [] and a
plain reason in why ("no deck is loaded", "no stored run"). A source that
describes each value adds a list parallel to values: masses carries
"counts", the active run's ions at each mass, and "mode_labels", one such
list per display mode ({"mass": [...], "m/z": [...]}, ion_label); deck_masses
carries "labels", each of the deck's masses as m/z with its mass and
charge.

Imports only the standard library at module level: the registry imports
SOURCES, and registering the commands must stay cheap.
"""
from __future__ import annotations

NO_DECK = "no deck is loaded"
NO_RUN = "no stored run"


def _need_spec(session):
    return getattr(session, "spec", None)


def _electrodes(session):
    # drive.set_dc and electrode.assign refuse a name not in
    # spec.geometry.electrodes
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    names = [e.name for e in spec.geometry.electrodes]
    return names, None if names else "the deck declares no electrode"


def _drive_groups(session):
    # drive.set_group / drive.remove_group read spec.geometry.rf_groups
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    names = [g.name for g in spec.geometry.rf_groups]
    return names, None if names else "the deck declares no RF drive group"


def _dc_groups(session):
    # drive.set_dc_group / drive.remove_dc_group read geometry.dc_groups
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    names = [g.name for g in spec.geometry.dc_groups]
    return names, None if names else "the deck declares no DC ladder"


def _stations(session):
    # station.remove reads spec.stations
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    names = [s.name for s in (spec.stations or [])]
    return names, None if names else "the deck declares no station"


def _impact_surfaces(session):
    # analysis.impact's station names an impact surface: a declared
    # station or an enabled boundary face, labelled as
    # physics.stations.impact_hits labels it (stats.enabled_planes)
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    from ion_gym.physics.stats import enabled_planes
    names = ([s.name for s in (spec.stations or [])]
             + [lbl for lbl, _ax, _v in enabled_planes(spec)])
    return names, None if names else ("the deck declares no station and "
                                      "enables no boundary face")


def _runs(session):
    # engine.runs.get_run refuses a name not in session.runs
    names = list(getattr(session, "runs", None) or {})
    return names, None if names else NO_RUN


def _active_run(session):
    runs = getattr(session, "runs", None) or {}
    key = getattr(session, "active", None)
    if key is None or key not in runs:
        return None
    return runs[key]


def _channels(session):
    # analysis.plot's x and y: the active run's recorded columns (the deck's
    # column names when the run carries none, as analysis.plot reads them)
    # plus the channels viz_core.analysis_extract derives
    r = _active_run(session)
    if r is None:
        return [], NO_RUN
    spec = _need_spec(session)
    if r.cols is None and spec is None:
        return [], (f"run {r.name!r} has no recorded column names and "
                    f"{NO_DECK}")
    from ion_gym.viz.viz_core import ANALYSIS_DERIVED
    cols = list(r.cols) if r.cols is not None else list(spec.column_names())
    return cols + [c for c in ANALYSIS_DERIVED if c not in cols], None


def _mass_labels(session, r, keys):
    # each mass key named in every display mode (ion_envelope.ion_label,
    # with the charge the run flew, analysis._flown_charge, as the analyses
    # name it), so a front end relabels its pickers without asking again.
    # A run that records no deck, with no deck loaded, has no charge: its
    # masses are named alone, and m/z says it needs the charge.
    from ion_gym.engine.commands.analysis import _flown_charge
    from ion_gym.physics.ion_envelope import ION_LABEL_MODES, ion_label
    if not keys:
        return {mode: [] for mode in ION_LABEL_MODES}
    known = ((r.provenance or {}).get("spec") is not None
             or _need_spec(session) is not None)
    charge = _flown_charge(session, r)[0] if known else None
    out = {}
    for mode in ION_LABEL_MODES:
        labels = []
        for k in keys:
            try:
                labels.append(ion_label(float(k), charge, mode))
            except ValueError as e:
                labels.append(f"{k} Da ({e})")
        out[mode] = labels
    return out


def _masses(session):
    # analysis.plot / .thermal / .hotspots `masses`: the mass keys
    # (viz_core.mz_key) of the active run's ions with a recorded mass, in
    # ascending mass, each with its ion count (viz_core.run_mass_counts,
    # the count analysis.thermal chooses by) and its label in each display
    # mode ({mode: [label, ...]}, _mass_labels)
    r = _active_run(session)
    if r is None:
        return [], NO_RUN, {"counts": [], "mode_labels": _mass_labels(
            session, None, [])}
    from ion_gym.viz.viz_core import run_mass_counts
    counts = run_mass_counts(r.results)
    names = list(counts)
    return names, None if names else (f"run {r.name!r} carries no per-ion "
                                      f"mass"), {
        "counts": [counts[k] for k in names],
        "mode_labels": _mass_labels(session, r, names)}


def _deck_masses(session):
    # physics.pe_surface's species: the mass keys (viz_core.mz_key) of the
    # deck's source.mz_list, in deck order, each with its label
    # (ion_envelope.ion_label_both: m/z with the mass and the deck's one
    # charge)
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK, {"labels": []}
    from ion_gym.physics.ion_envelope import ion_label_both
    from ion_gym.viz.viz_core import mz_key
    keys, labels = [], []
    for m in spec.source.mz_list:
        k = mz_key(m)
        if k in keys:
            continue
        keys.append(k)
        try:
            labels.append(ion_label_both(float(m), int(spec.source.charge)))
        except (TypeError, ValueError) as e:
            labels.append(f"{k} Da ({e})")
    return keys, None if keys else "the deck lists no mass", {
        "labels": labels}


def _recordable_channels(session):
    # integration.record_channels: SimSpec.validate refuses a name not in
    # OPTIONAL_CHANNELS, and a radial channel on a deck with no axis
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    from ion_gym.io.sim_spec import OPTIONAL_CHANNELS, RADIAL_CHANNELS
    radial_ok = spec.radial_frame() is not None
    return [c for c in OPTIONAL_CHANNELS
            if radial_ok or c not in RADIAL_CHANNELS], None


def _cache_keys(session):
    # cache.export / cache.remove name an entry of the disk field cache
    from ion_gym.io import fa_cache
    try:
        inv = fa_cache.entries()
    except OSError as e:
        # not swallowed: the reason is the answer's `why`
        return [], f"the field cache is unreadable: {type(e).__name__}: {e}"
    names = [e["key"] for e in inv]
    return names, None if names else "the field cache is empty"


def _travelling_waves(session):
    # drive.retune_tw / drive.reverse_tw name a wave by its group prefix,
    # the waves drive.list_tw lists (commands.drive.tw_ladders, is_wave)
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    from ion_gym.engine.commands.drive import is_wave, tw_ladders
    names = [t["prefix"] for t in tw_ladders(spec) if is_wave(t)]
    return names, None if names else ("the deck has no traveling wave "
                                      "(RF groups named <prefix><integer>)")


def _deck_sections(session):
    # deck.show refuses a section not among the deck's top-level keys
    spec = _need_spec(session)
    if spec is None:
        return [], NO_DECK
    return list(spec.to_dict()), None


def _stages(session):
    # assembly.select and assembly.solve refuse a name not among the open
    # assembly's stages (engine.assembly.check_stage)
    a = getattr(session, "assembly", None)
    if a is None:
        return [], "no assembly is loaded"
    return list(a.names), None


# THE closed set of sources, in the order deck.choices lists them
SOURCES = {
    "electrodes": _electrodes,
    "drive_groups": _drive_groups,
    "dc_groups": _dc_groups,
    "travelling_waves": _travelling_waves,
    "stations": _stations,
    "impact_surfaces": _impact_surfaces,
    "runs": _runs,
    "channels": _channels,
    "masses": _masses,
    "deck_masses": _deck_masses,
    "recordable_channels": _recordable_channels,
    "cache_keys": _cache_keys,
    "deck_sections": _deck_sections,
    "stages": _stages,
}


def source_values(session, source: str):
    """(values, why, extra) of one source; KeyError naming the sources for
    an unknown one. extra is {} or, for a source that describes each value
    (masses: counts), lists parallel to values."""
    try:
        fn = SOURCES[source]
    except KeyError:
        raise KeyError(f"no choice source {source!r}; the sources are "
                       f"{list(SOURCES)}") from None
    got = fn(session)
    vals, why = got[0], got[1]
    extra = got[2] if len(got) == 3 else {}
    for k, v in extra.items():
        # a list parallel to values, or one such list per display mode
        for sub, lst in (v.items() if isinstance(v, dict) else [(None, v)]):
            if len(lst) != len(vals):
                what = k if sub is None else f"{k}[{sub!r}]"
                raise ValueError(f"choice source {source!r}: {what} has "
                                 f"{len(lst)} entries for {len(vals)} "
                                 f"values")
    return [str(v) for v in vals], why, extra


def values(session) -> dict:
    """Every source's values and, when empty, why; a source that
    describes each value adds those lists (masses: counts)."""
    out = {}
    for name in SOURCES:
        vals, why, extra = source_values(session, name)
        out[name] = {"values": vals, "why": why, **extra}
    return out
