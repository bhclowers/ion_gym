"""What a loaded instrument supports, derived from declared spec
attributes in one place.

A front end enables or disables a control from these answers (and shows
the reason), never by branching on a deck's name.
"""
from __future__ import annotations

# where a person sets an ion source, in every front end's words
SET_SOURCE_WHERE = "Ions › Source, or with source.set"


def source_note(spec):
    """What a source form shows while the deck's ion source is not set
    (SourceSpec.unset_reason), else None."""
    why = spec.source.unset_reason()
    if why is None:
        return None
    return (f"{why[0].upper()}{why[1:]}. The fields hold the source's "
            f"placeholder values, not the deck's choice; a flight is refused "
            f"until the source is set here (Apply, with or without a "
            f"change), or with source.set.")


SOURCE_APPLY_AS_SHOWN = ("sets the ion source as shown (source.set with the "
                         "values shown): no value changes, and the source "
                         "is set")


def source_apply(spec):
    """While the deck's ion source is not set, what a source form's Apply
    does with nothing changed (SOURCE_APPLY_AS_SHOWN), else None."""
    return None if spec.source.is_set else SOURCE_APPLY_AS_SHOWN


def fly_refusal(spec):
    """fly.run's refusal of this deck before anything is built, else None:
    a source that is not set (SourceSpec.unset_reason), with where to set
    it."""
    why = spec.source.unset_reason()
    if why is None:
        return None
    return f"{why}. Set it in {SET_SOURCE_WHERE}, before flying."


def capabilities(spec) -> dict:
    """Plain data describing what `spec` supports:

    route         the builder build_run will dispatch to (build_route)
    field_dims    2 or 3: is the solved potential a function of z
    coords        'xyz' or 'rz' (declared symmetry coordinates)
    has_volume    a full 3-D solve (volume slices and 3-D views apply)
    has_grids     any electrode declared as a grid
    rf            any RF drive acts (positive frequency and amplitude)
    drive_groups  how many drive groups are declared
    gas           the collision model in use, or None in vacuum
    stations      how many stations (detect/record planes) are declared
    source_set    whether the deck states its ion source (SourceSpec.is_set)
    source_note   while it does not, what a source form shows (source_note),
                  else None
    source_apply  while it does not, what a source form's Apply does with
                  nothing changed (source_apply), else None
    fly_why     why fly.run refuses this deck before anything is built
                  (fly_refusal), else None: a Fly control's disabled reason
    """
    from ion_gym.physics.sim_build import SOLID_3D_BUILDERS, build_route
    route = build_route(spec)
    g = spec.geometry
    c = spec.collisions
    gas_on = c is not None and bool(getattr(c, "enabled", False))
    return dict(
        route=route.builder,
        field_dims=route.field_dims,
        coords=route.coords,
        has_volume=route.builder in SOLID_3D_BUILDERS,
        has_grids=any(bool(getattr(e, "is_grid", False))
                      for e in g.electrodes),
        rf=bool(spec.active_rf_frequencies()),
        drive_groups=len(g.rf_groups or []),
        gas=(str(c.model).lower() if gas_on else None),
        stations=len(spec.stations or []),
        source_set=bool(spec.source.is_set),
        source_note=source_note(spec),
        source_apply=source_apply(spec),
        fly_why=fly_refusal(spec),
    )
