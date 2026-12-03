"""The phase space of a packet in one transverse plane: each ion's position
q against its angle q' to the direction of travel, with a declared beam
envelope's ellipse over the points (physics.beam_spec.envelope_ellipse).

The angle of an ion is its transverse velocity over its speed along the
axis, so it is measured against the direction of travel whichever way the
beam travels along the axis (beam_spec.derive_declaration's reading of a
packet, and generate_packet's construction inverted), in mrad. Figures are Plotly,
light, with the ion_gym template pinned by the caller; a front end
recolors the frame for its theme.
"""
from __future__ import annotations

import numpy as np

# The ellipse drawn: this many sigma of the declared plane (the two-sigma
# contour holds about 86 % of a gaussian packet's ions).
ELLIPSE_SIGMA = 2.0
# The series' places in the color scheme: the points, the ellipse.
POINTS_SLOT, ELLIPSE_SLOT = 0, 1

_AXES = ("x", "y", "z")


def plane_points(rows, axis: str, plane: str):
    """(q in mm, q' in mrad) of every row [x,y,z,vx,vy,vz,...] in `plane`,
    for a beam travelling along `axis` in either direction: q' is the
    angle against the direction of travel (transverse velocity over the
    speed along the axis). Refuses a plane on the axis and a row with no
    velocity along it (its angle is undefined)."""
    if axis not in _AXES or plane not in _AXES or plane == axis:
        raise ValueError(f"phase space: plane {plane!r} is not transverse "
                         f"to axis {axis!r}")
    a = np.asarray(rows, dtype=float)
    if a.ndim != 2 or a.shape[1] < 6:
        raise ValueError(f"phase space needs rows of [x,y,z,vx,vy,vz,...]; "
                         f"got shape {a.shape}")
    i, k = _AXES.index(plane), _AXES.index(axis)
    v_ax = a[:, 3 + k]
    if np.any(v_ax == 0):
        raise ValueError(f"{int(np.sum(v_ax == 0))} ion(s) have no velocity "
                         f"along {axis!r}; their angle is undefined")
    return a[:, i], a[:, 3 + i] / np.abs(v_ax) * 1.0e3


def phase_figure(q_mm, qp_mrad, ellipse, *, plane: str, colors,
                 points_label: str, ellipse_label: str | None):
    """One plane's figure: the points, and the ellipse (q, q') when given,
    dashed. colors: the scheme's series colors. No legend inside the
    figure (the result names each series and its color)."""
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=np.asarray(q_mm, float), y=np.asarray(qp_mrad, float),
        mode="markers", name=points_label,
        marker=dict(size=5, color=colors[POINTS_SLOT], opacity=0.55),
        hovertemplate=(f"{plane} %{{x:.3f}} mm<br>{plane}′ %{{y:.2f}} mrad"
                       f"<extra></extra>")))
    if ellipse is not None:
        eq, eqp = ellipse
        fig.add_trace(go.Scatter(
            x=np.asarray(eq, float), y=np.asarray(eqp, float), mode="lines",
            name=ellipse_label, hoverinfo="skip",
            line=dict(color=colors[ELLIPSE_SLOT], dash="dash", width=1.6)))
    fig.update_layout(showlegend=False,
                      xaxis=dict(title=dict(text=f"{plane} (mm)")),
                      yaxis=dict(title=dict(text=f"{plane}′ (mrad)")))
    return fig
