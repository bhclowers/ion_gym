"""
Review phase 4 regressions: the field at an open grid edge (M11), the
fab clearance crossing test (M14), the planar-carpet gap and the
template's symmetry (M15), and the brick-bond first tile (m5).

M11: at an open edge the solvers apply an even reflection
(ghost = the first interior node), so the field NORMAL to the edge is 0
there and the field ALONG the edge is the central difference. The planar
gradient zeroed both components on all four edge rows (a parallel-plate
field read 0 on the open edge columns); the r-z and 3-D gradients took a
one-sided normal difference there. A node the solve held fixed keeps the
one-sided normal difference.

M14: two crossing bars (a "+") short two nets, but neither puts a vertex
inside the other, so clearance reported a 1.5 mm gap.

M15: the planar carpet added the two board thicknesses to the channel
height a second time (a 2.0 mm gap was built 2.4 mm), and a candidate
without a y mirror built on a mirrored template kept the template's
mirror and its plane.

m5: a brick-bond offset no wider than the gap emitted an inverted first
tile.

Toy inputs only: nothing shipped is solved or flown.
"""
import numpy as np
import pytest

from ion_gym.io.sim_spec import (CollisionSpec, ElectrodeSpec, GeometrySpec,
                                 IntegrationSpec, RFGroupSpec, ShapeSpec,
                                 SimSpec, SourceSpec, SymmetrySpec)

V_TOP = 100.0


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("ION_GYM_CACHE", str(tmp_path))


def _rect(x, y, w, h):
    return ShapeSpec("rect", {"x_mm": x, "y_mm": y, "width_mm": w,
                              "height_mm": h})


def _deck(coords, width, height, electrodes, depth=0.0, h=0.25,
          x0=None, y0=None):
    geo = GeometrySpec(width_mm=width, height_mm=height, depth_mm=depth,
                       mm_per_gu=h, symmetry=SymmetrySpec(coords=coords),
                       electrodes=electrodes)
    src = SourceSpec(distribution="point", n_ions=1,
                     x0_mm=width / 2 if x0 is None else x0,
                     y0_mm=height / 2 if y0 is None else y0,
                     z0_mm=depth / 2, direction=[1.0, 0.0, 0.0], ke_lo=0.0,
                     ke_hi=0.0, mz_list=[100.0], tob_span_us=0.0, seed=1)
    return SimSpec(geometry=geo, name=f"edge_{coords}", source=src,
                   collisions=CollisionSpec(enabled=False),
                   integration=IntegrationSpec(dt_ns=1.0, t_max_us=0.01,
                                               rec_every=1))


def _build(spec):
    from ion_gym.physics.sim_build import build_run
    return build_run(spec)[0]


# ------------------------------------------------------------ M11 planar
def test_planar_parallel_plate_field_reaches_the_open_edge():
    """Plates along y = 0 and y = 6 spanning x; the x edges are open, so
    the solved field is uniform. Ey (along the x edges) on the edge
    columns equals the interior value; Ex (normal to them) is 0."""
    h = 0.5
    model = _build(_deck("xyz", 10.0, 6.0, [
        ElectrodeSpec(name="bottom", dc=0.0, shapes=[_rect(0, 0, 10, 0.5)]),
        ElectrodeSpec(name="top", dc=V_TOP, shapes=[_rect(0, 5.5, 10, 0.5)]),
    ], h=h))
    ey, ex = np.asarray(model.EyA), np.asarray(model.ExA)
    free = slice(2, 11)                          # rows y = 1 .. 5 mm
    want = -V_TOP / 5.0 * 1e3                    # V/m over the 5 mm gap
    mid = ey.shape[0] // 2
    assert np.allclose(ey[mid, free], want, rtol=1e-9)
    for edge in (0, -1):
        assert np.allclose(ey[edge, free], ey[mid, free], rtol=1e-9), \
            ey[edge, free]
        assert np.all(ex[edge, free] == 0.0), ex[edge, free]


def test_planar_gradient_keeps_one_sided_normal_at_a_fixed_edge_node():
    from ion_gym.physics.build_planar import _grad2d
    h = 0.5
    y = np.arange(9) * h
    phi = np.tile(-4.0 * y, (7, 1))              # Ey = +4 V/mm everywhere
    fixed = np.zeros(phi.shape, bool)
    fixed[:, 0] = True                           # a plate along y = 0
    ex, ey = _grad2d(phi, h, fixed=fixed)
    assert np.allclose(ey[:, 0], 4e3)            # Dirichlet: one-sided
    assert np.all(ey[:, -1] == 0.0)              # open: zero normal
    assert np.allclose(ey[0, 1:-1], 4e3)         # along the x edge: central
    assert np.all(ex == 0.0)


def test_planar_plates_on_the_edge_rows_keep_their_one_sided_field():
    """One-node plates ON the y edge rows (the lower one a grid): those
    nodes are fixed, so Ey there is the one-sided difference (the uniform
    field), not 0; the open x edges still carry Ey along them and Ex = 0."""
    h = 0.5
    model = _build(_deck("xyz", 10.0, 6.0, [
        ElectrodeSpec(name="bottom", dc=0.0, is_grid=True,
                      shapes=[_rect(0, 0, 10, 0.1)]),
        ElectrodeSpec(name="top", dc=V_TOP, shapes=[_rect(0, 5.9, 10, 0.1)]),
    ], h=h))
    ey, ex = np.asarray(model.EyA), np.asarray(model.ExA)
    want = -V_TOP / 6.0 * 1e3                    # V/m over the 6 mm gap
    assert np.allclose(ey[:, 0], want, rtol=1e-9), ey[:, 0]
    assert np.allclose(ey[:, -1], want, rtol=1e-9), ey[:, -1]
    for edge in (0, -1):
        assert np.allclose(ey[edge, 1:-1], want, rtol=1e-9)
        assert np.all(ex[edge, 1:-1] == 0.0)


def test_stl2d_grounded_frame_keeps_its_one_sided_normal_field(tmp_path):
    """The toy planar STL quadrupole solves with a grounded border frame
    (its rods do not span the domain): the frame is fixed, so the field
    normal to each edge is the one-sided difference there, in every drive
    channel."""
    from ion_gym.physics.sim_build import build_route
    from tests.support import toy_decks
    path = toy_decks.write("planar_stl_rf", tmp_path / "deck")
    spec = SimSpec.from_json(str(path))
    assert build_route(spec).builder == "stl2d"
    model = _build(spec)
    h = model.mm_per_gu
    assert len(model.chan_phi) > 0
    for P, Ex, Ey in zip(model.chan_phi, model.ExK, model.EyK):
        P = np.asarray(P, float)
        one_sided = {
            "x_lo": (Ex[0, :], -(P[1, :] - P[0, :]) / h * 1e3),
            "x_hi": (Ex[-1, :], -(P[-1, :] - P[-2, :]) / h * 1e3),
            "y_lo": (Ey[:, 0], -(P[:, 1] - P[:, 0]) / h * 1e3),
            "y_hi": (Ey[:, -1], -(P[:, -1] - P[:, -2]) / h * 1e3)}
        for face, (got, want) in one_sided.items():
            assert np.abs(want).max() > 0.0, face
            assert np.allclose(got, want, rtol=1e-12, atol=0.0), face


# ------------------------------------------------------------ M11 r-z
def test_rz_open_edges_carry_zero_normal_field():
    """A full-radius plate at z = 0 against a half-radius one at z = 10:
    the field bends toward the open r_max edge and the open part of the
    z = 10 end. Normal field 0 at their free nodes; Ez along r_max is the
    central difference."""
    h = 0.25
    model = _build(_deck("rz", 10.0, 4.0, [
        ElectrodeSpec(name="left", dc=V_TOP, shapes=[_rect(0, 0, 0.5, 4.0)]),
        ElectrodeSpec(name="right", dc=0.0, shapes=[_rect(9.5, 0, 0.5, 2.0)]),
    ], h=h, y0=0.0))
    A = np.asarray(model.A, float)               # (nz, nr), r >= 0
    ele = np.asarray(model.ele) != 0
    ez, eu = np.asarray(model.EzA), np.asarray(model.EuA)   # (nz, 2nr-1)
    nz, nr = A.shape
    free_r = ~ele[:, -1]                         # free nodes on r_max
    assert free_r.sum() > 10
    for col in (0, -1):                          # -r_max and +r_max
        assert np.all(eu[free_r, col] == 0.0), eu[free_r, col]
    inner = np.zeros(nz, bool)
    inner[1:-1] = True
    sel = free_r & inner
    central = -(A[2:, -1] - A[:-2, -1]) / (2 * h) * 1e3
    assert np.allclose(ez[sel, -1], central[sel[1:-1]], rtol=1e-12)
    free_end = ~ele[-1, :]                       # open part of z = 10
    assert free_end.sum() > 3
    assert np.all(ez[-1, nr - 1:][free_end] == 0.0), ez[-1, nr - 1:]


def test_rz_grid_ring_at_r_max_keeps_its_one_sided_field():
    """A grid ring one node thick ON r_max (fixed in the solve, absent
    from the hit mask): Er there is the one-sided difference into the
    grid; the free r_max nodes carry Er = 0."""
    h = 0.25
    model = _build(_deck("rz", 10.0, 4.0, [
        ElectrodeSpec(name="left", dc=V_TOP, shapes=[_rect(0, 0, 0.5, 4.0)]),
        ElectrodeSpec(name="ring", dc=0.0, is_grid=True,
                      shapes=[_rect(4.0, 3.95, 2.0, 0.1)]),
    ], h=h, x0=8.0, y0=0.0))
    A = np.asarray(model.A, float)
    eu = np.asarray(model.EuA)
    assert not (np.asarray(model.ele) == 2).any()      # transparent grid
    ring = np.zeros(A.shape[0], bool)
    ring[int(round(4.0 / h)):int(round(6.0 / h)) + 1] = True
    want = -(A[:, -1] - A[:, -2]) / h * 1e3
    assert np.abs(want[ring]).max() > 0.0
    assert np.allclose(eu[ring, -1], want[ring], rtol=1e-12, atol=0.0)
    free = ~ring
    free[:3] = False                                   # the left plate
    assert np.all(eu[free, -1] == 0.0), eu[free, -1]


# ------------------------------------------------------------ M11 3-D
def test_3d_open_faces_carry_zero_normal_field():
    """A plate along the top against one under half the bottom, extruded
    through the depth: the x and z faces and the open half of y = 0 are
    open. Normal field 0 at their free nodes; the field along an x face
    is the central difference."""
    h = 0.25
    model = _build(_deck("xyz", 6.0, 4.0, [
        ElectrodeSpec(name="top", dc=V_TOP, shapes=[_rect(0, 3.5, 6.0, 0.5)]),
        ElectrodeSpec(name="bottom", dc=0.0, shapes=[_rect(0, 0, 3.0, 0.5)]),
    ], depth=3.0, h=h))
    f = model.fly_fields
    ex, ey, ez = (np.asarray(f[k], float) for k in ("EAx", "EAy", "EAz"))
    metal = np.asarray(model.ele) != 0
    for edge in (0, -1):
        assert np.all(ex[edge][~metal[edge]] == 0.0)
        assert np.all(ez[:, :, edge][~metal[:, :, edge]] == 0.0)
    assert (~metal[:, 0, :]).sum() > 10
    assert np.all(ey[:, 0, :][~metal[:, 0, :]] == 0.0)
    A = np.asarray(model.A)
    want = -np.gradient(A, h, axis=1)[0]         # central along y
    face = ~metal[0]
    face[0, :] = face[-1, :] = False             # y edges of the face
    face[:, 0] = face[:, -1] = False             # z edges of the face
    assert face.sum() > 10
    assert np.allclose(ey[0][face], want[face], rtol=1e-6, atol=1e-9)


def test_3d_display_field_follows_the_open_face_rule():
    """The 3-D |E| maps (efield_magnitude, field_surface) follow the
    flight's edge rule on a model solved with open faces: a uniform field
    along x reads 0 on the x faces' free nodes and keeps its one-sided
    value at a fixed node; a closed-form field (open_faces False) keeps
    the one-sided value everywhere."""
    from ion_gym.physics.build_stl3d import Stl3DModel
    h, shape = 0.5, (6, 5, 4)
    x = np.arange(shape[0]) * h
    A = np.broadcast_to((10.0 * x)[:, None, None], shape).copy()  # 10 V/mm
    B = np.zeros(shape)
    ele = np.zeros(shape, np.int16)
    ele[-1, 2, :] = 1                         # one fixed row on the x_hi face
    model = Stl3DModel(A, B, ele, h, 0.0, 0.0, off_mm=[0, 0, 0],
                       open_faces=True)
    emag = model.efield_magnitude()
    assert np.allclose(emag[1:-1, :], 10.0)
    assert np.all(emag[0, :] == 0.0)
    assert emag[-1, 2] == pytest.approx(10.0)
    assert np.all(np.delete(emag[-1, :], 2) == 0.0)
    _a, _b, e_lo, _ = model.field_surface(plane="yz", index=0)
    assert np.all(e_lo == 0.0)
    _a, _b, e_hi, _ = model.field_surface(plane="yz", index=shape[0] - 1)
    assert np.allclose(e_hi[2, :], 10.0)
    assert np.all(np.delete(e_hi, 2, axis=0) == 0.0)
    closed = Stl3DModel(A, B, ele, h, 0.0, 0.0, off_mm=[0, 0, 0])
    assert np.allclose(closed.efield_magnitude(), 10.0)


# ------------------------------------------------------------ M14
def _bar(x0, x1, z0, z1, net):
    from ion_gym.physics.fab_copper import Contour, CopperShape, Line
    p = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
    segs = tuple(Line(p[k], p[(k + 1) % 4]) for k in range(4))
    return CopperShape(net=net, boards=("bottom",), contour=Contour(segs),
                       kind="pad")


def test_clearance_refuses_crossing_copper():
    from ion_gym.physics.fab_copper import clearance
    shapes = [_bar(-2, 2, -0.5, 0.5, "a"), _bar(-0.5, 0.5, -2, 2, "b")]
    with pytest.raises(ValueError, match="crosses") as err:
        clearance(shapes, "bottom")
    msg = str(err.value)
    assert "pad 0 (net 'a')" in msg and "pad 1 (net 'b')" in msg, msg
    # disjoint bars still measure their gap
    ok = clearance([_bar(-2, 2, -0.5, 0.5, "a"),
                    _bar(-2, 2, 0.7, 1.7, "b")], "bottom")
    assert ok["min_mm"] == pytest.approx(0.2)


# ------------------------------------------------------------ M15
def _template(symmetry=None):
    geo = GeometrySpec(width_mm=1.0, height_mm=1.0, mm_per_gu=0.05,
                       symmetry=symmetry or SymmetrySpec(coords="xyz"),
                       electrodes=[ElectrodeSpec(
                           name="proto", shapes=[_rect(0, 0, 0.5, 0.5)])],
                       rf_groups=[RFGroupSpec(name="proto",
                                              frequency_hz=1e6,
                                              amplitude_v=1.0)])
    src = SourceSpec(distribution="point", n_ions=1, x0_mm=0.5, y0_mm=0.5,
                     mz_list=[100.0])
    return SimSpec(geometry=geo, name="template", source=src)


def _board_faces(spec):
    """(top face of the lower board, bottom face of the upper board), mm."""
    rects = [s.params for el in spec.geometry.electrodes for s in el.shapes]
    mid = 0.5 * spec.geometry.height_mm
    lower = max(r["y_mm"] + r["height_mm"] for r in rects if r["y_mm"] < mid)
    upper = min(r["y_mm"] for r in rects if r["y_mm"] > mid)
    return lower, upper


def test_planar_carpet_clear_gap_is_the_surface_gap():
    from ion_gym.physics.cell_board import PlanarCarpetSpace, build_spec
    S = PlanarCarpetSpace()
    x = [8.0, 2.0, 0.5, 0.5, 0.0, 100.0, 1.0e6]
    spec = build_spec(S.to_param(x), _template())
    lower, upper = _board_faces(spec)
    assert upper - lower == pytest.approx(2.0, abs=1e-12)
    assert lower == pytest.approx(S.board_thick_mm, abs=1e-12)
    assert S.surface_gap_mm(x) == pytest.approx(upper - lower, abs=1e-12)


def test_unmirrored_candidate_drops_the_template_mirror():
    from ion_gym.physics.cell_board import (build_spec, five_wire_analog,
                                            mirrored_five_wire_analog)
    mirrored = build_spec(mirrored_five_wire_analog(), _template())
    assert mirrored.geometry.symmetry.planes["y"] == "mirror"
    assert "y" in mirrored.geometry.symmetry.plane_mm
    spec = build_spec(five_wire_analog(), mirrored)
    sym = spec.geometry.symmetry
    assert all(v == "none" for v in sym.planes.values()), sym.planes
    assert sym.plane_mm == {}


# ------------------------------------------------------------ m5
def test_offset_within_the_gap_emits_no_inverted_tile():
    from ion_gym.physics.mosaic import _tile_edges
    tiles = _tile_edges(10.0, tile_mm=1.0, gap_mm=0.3, offset_mm=0.26)
    assert all(hi > lo for lo, hi in tiles), tiles[:2]
    assert tiles[0] == (0.26, 1.26)
