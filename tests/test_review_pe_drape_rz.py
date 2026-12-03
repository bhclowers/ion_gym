"""pe_view.pe_figure_3d drapes an r-z path on the mirrored sheet at its
signed radius, sign(y) * sqrt(y^2 + z^2) (view_scene.rz_signed_radius,
the rule the engine's landscape drape uses), and breaks it where the
path goes round the axis.

Toy surface: a precomputed bowl on a z-r grid (no model, no solve) and
two hand-written paths. An ion at y = 0, z = 3 mm sits 3 mm off the
axis; it used to be drawn on the axis (the raw y).
"""
from types import SimpleNamespace

import numpy as np

from ion_gym.io.sim_spec import BASE_CHANNELS
from ion_gym.viz.pe_view import pe_figure_3d


def _path(x, y, z):
    n = len(x)
    cols = {"t": np.linspace(0.0, 1.0, n), "x": x, "y": y, "z": z,
            "vx": np.zeros(n), "vy": np.zeros(n), "vz": np.zeros(n)}
    traj = np.column_stack([cols[c] for c in BASE_CHANNELS])
    return SimpleNamespace(traj=traj, summary={"kind": 2})


def test_rz_paths_drape_at_the_signed_radius():
    a = np.linspace(0.0, 10.0, 51)                # axial, mm
    b = np.linspace(-5.0, 5.0, 51)                # signed radius, mm
    pe = np.broadcast_to(b[None, :] ** 2, (a.size, b.size)).copy()
    ele = np.zeros(pe.shape, np.int16)
    n = 20
    off_plane = _path(np.linspace(1.0, 9.0, n), np.zeros(n), np.full(n, 3.0))
    th = np.linspace(0.0, np.pi, n)               # half a turn round the axis
    orbit = _path(np.linspace(1.0, 9.0, n), 3.0 * np.cos(th),
                  3.0 * np.sin(th))
    fig = pe_figure_3d(surface=(a, b, pe, ele), plane="rz", h_mm=0.2,
                       results=[off_plane, orbit])
    drapes = [t for t in fig.data
              if t.type == "scatter3d" and t.mode == "lines"]
    assert len(drapes) == 2
    np.testing.assert_allclose(np.asarray(drapes[0].y, float), 3.0)
    ys = np.asarray(drapes[1].y, float)
    assert np.isnan(ys).sum() == 1                # one break, at the side change
    np.testing.assert_allclose(np.abs(ys[np.isfinite(ys)]), 3.0)
