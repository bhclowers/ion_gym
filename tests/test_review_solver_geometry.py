"""
The solver and geometry defects of the code review's solver batch, one
regression test per defect, on toy inputs only: hand-built grids of a few
hundred nodes, a toy scene, and the toy quadrupole's STL box meshes
(tests/support/toy_decks) made thin. Nothing here solves or flies a
shipped deck.

  * B5  the Shortley-Weller residual carries its factor 2
  * B6  the ghost leg at an open outer edge takes the interior leg's theta
  * B7  point-to-triangle distance is the exact closest point
  * B8  the shape-tier mirror proof: rotation, polygon order, z on 2-D
  * M12 an extrusion range is checked in the deck frame (origin_mm)
  * M13 the 2-D STL slab: centering, is_grid, key, no border basis
  * m4  a notin primitive keeps the nodes on its faces as metal
  * m6  stable slab mode basis; a folded link to metal takes the node's eps
  * m8  the coarse error equation drops a size-1 axis from its centre
  * the residual and error kernels guard a size-1 axis
"""
import json

import numpy as np
import pytest

from ion_gym.io.sim_spec import (ElectrodeSpec, ShapeSpec, SimSpec,
                                 SymmetrySpec)
from tests.support import toy_decks


# ---------------------------------------------------------------- B5
def test_b5_shortley_weller_residual_is_the_operator():
    """At theta = 1 both stencils are the 7-point Laplacian, so the two
    residuals agree; Shortley-Weller's was half of it."""
    from ion_gym.physics.multigrid3d import _residual
    phi = np.zeros((5, 5, 5))
    phi[2, 2, 2] = 1.0
    fixed = np.zeros(phi.shape, bool)
    th = np.ones((6,) + phi.shape, np.float32)
    r_gl, r_sw = np.empty_like(phi), np.empty_like(phi)
    _residual(phi, fixed, th, True, r_gl)
    _residual(phi, fixed, th, False, r_sw)
    assert r_gl[2, 2, 2] == -6.0
    np.testing.assert_allclose(r_sw, r_gl, rtol=0, atol=1e-12)


# ---------------------------------------------------------------- B6
def _edge_scene():
    """10 x 5 x 5 nodes at 1 gu, no mirror: a box whose high-x face is at
    x = 8.8 (node 9 vacuum, node 8 metal) and one whose low-x face is at
    x = 0.3 (node 0 vacuum, node 1 metal)."""
    from ion_gym.physics.scene3d import (Box3D, Electrode, GeomScene,
                                         GridSpec, Shape)
    return GeomScene(GridSpec(nx=10, ny=5, nz=5, mm_per_gu=1.0), [
        Electrode(1, "hi", [Shape(within=[Box3D(6.0, 1.0, 1.0,
                                                8.8, 3.0, 3.0)])]),
        Electrode(2, "lo", [Shape(within=[Box3D(0.3, 1.0, 1.0,
                                                2.0, 3.0, 3.0)])])])


def test_b6_open_edge_ghost_leg_takes_the_interior_theta():
    from ion_gym.physics.rasterize3d import rasterize
    from ion_gym.physics.solver3d import fractions_from_scene
    sc = _edge_scene()
    metal = rasterize(sc) > 0
    th = fractions_from_scene(sc, metal)
    assert th[0, 9, 2, 2] == pytest.approx(0.2, abs=1e-6)     # -x leg
    assert th[1, 9, 2, 2] == th[0, 9, 2, 2]                    # its ghost
    assert th[1, 0, 2, 2] == pytest.approx(0.3, abs=1e-6)     # +x leg
    assert th[0, 0, 2, 2] == th[1, 0, 2, 2]
    # a declared low mirror keeps the theta its own probe measured
    thm = fractions_from_scene(sc, metal, mirror=(True, False, False))
    assert thm[0, 0, 2, 2] == pytest.approx(0.3, abs=1e-6)    # x = -0.3
    assert thm[1, 9, 2, 2] == thm[0, 9, 2, 2]


# ---------------------------------------------------------------- B7
def test_b7_distance_is_to_the_exact_closest_point():
    import trimesh
    from ion_gym.physics.voxelize import _dist_to_tris
    thin = np.array([[[0, 0, 0], [1, 0, 0], [2, 0.1, 0]]], float)
    assert _dist_to_tris(thin, np.array([[0.5, -0.1, 0.0]]))[0] == \
        pytest.approx(0.1, abs=1e-12)
    right = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], float)
    assert _dist_to_tris(right, np.array([[1.0, 0.5, 0.0]]))[0] == \
        pytest.approx(np.sqrt(2) / 4, abs=1e-12)
    # every Voronoi region, against trimesh's closest point, pair by pair
    rng = np.random.default_rng(1)
    tris = rng.normal(size=(300, 3, 3))
    pts = rng.normal(size=(300, 3)) * 2.0
    ref = np.linalg.norm(
        pts - trimesh.triangles.closest_point(tris, pts), axis=1)
    got = np.array([_dist_to_tris(tris[i:i + 1], pts[i:i + 1])[0]
                    for i in range(len(pts))])
    np.testing.assert_allclose(got, ref, rtol=0, atol=1e-9)
    # and over the soup: the least of those
    assert _dist_to_tris(tris, pts[:1])[0] == pytest.approx(
        np.linalg.norm(pts[0] - trimesh.triangles.closest_point(
            tris, np.repeat(pts[:1], len(tris), 0)), axis=1).min(), abs=1e-9)


# ---------------------------------------------------------------- B8
def _mirror_x():
    return SymmetrySpec(coords="xyz",
                        planes={"x": "mirror", "y": "none", "z": "none"})


def _rect(x, y, w, h, rot=None):
    p = dict(x_mm=x, y_mm=y, width_mm=w, height_mm=h)
    if rot is not None:
        p["rotation_deg"] = rot
    return ShapeSpec("rect", p)


def test_b8_shape_tier_mirror_proof():
    from ion_gym.physics.symmetry import verify_symmetry_shapes
    ext = {"x": 10.0, "y": 10.0}
    sym = _mirror_x()
    # a rotated rect centered on the plane is not its own mirror image
    tilted = [ElectrodeSpec(name="t", shapes=[_rect(4.0, 4.0, 2.0, 1.0, 30)])]
    assert not verify_symmetry_shapes(sym, tilted, ext)[0]
    # a rect at +30 and its image at -30 are a mirror pair
    pair = [ElectrodeSpec(name="p", shapes=[_rect(1.0, 4.0, 2.0, 1.0, 30),
                                            _rect(7.0, 4.0, 2.0, 1.0, -30)])]
    assert verify_symmetry_shapes(sym, pair, ext)[0]
    # 180 degrees is the same rect as none
    assert verify_symmetry_shapes(
        sym, [ElectrodeSpec(name="r", shapes=[_rect(4.0, 4.0, 2.0, 1.0,
                                                     180)])], ext)[0]
    # a mirror-symmetric trapezoid, whichever way its ring winds
    trap = [ElectrodeSpec(name="q", shapes=[ShapeSpec(
        "polygon", dict(points_mm=[[2, 0], [8, 0], [6, 4], [4, 4]]))])]
    assert verify_symmetry_shapes(sym, trap, ext)[0]
    skew = [ElectrodeSpec(name="q", shapes=[ShapeSpec(
        "polygon", dict(points_mm=[[2, 0], [8, 0], [6.5, 4], [4, 4]]))])]
    assert not verify_symmetry_shapes(sym, skew, ext)[0]
    # z on the 2-D routes: their field is invariant in z
    symz = SymmetrySpec(coords="xyz",
                        planes={"x": "none", "y": "none", "z": "mirror"})
    lopsided = [ElectrodeSpec(name="y", shapes=[_rect(1.0, 1.0, 2.0, 1.0)])]
    ok, rep = verify_symmetry_shapes(symz, lopsided, ext)
    assert ok and rep[0][0] == "z" and rep[0][2]


# ---------------------------------------------------------------- M12
def test_m12_extrude_bounds_are_checked_in_the_deck_frame():
    """The toy quadrupole's signed frame: nodes span x in [-5, 5] mm."""
    from ion_gym.physics.build_shapes3d import _shape_volume
    h = toy_decks.PITCH_MM
    org = toy_decks.QUAD_ORIGIN_MM
    coords = (np.arange(21) * h + org[0], np.arange(21) * h + org[1],
              np.arange(13) * h)
    ext = (10.0, 10.0, toy_decks.XYZ_DEPTH_MM)
    # x-extruded: the cross-section's x/y params are (y, z)
    rect = ShapeSpec("rect", dict(x_mm=-4.8, y_mm=1.0, width_mm=0.4,
                                  height_mm=1.0,
                                  extrude=dict(axis="x", lo_mm=-4.0,
                                               hi_mm=-1.0)))
    v = _shape_volume(rect, coords, (False, False, False), ext,
                      el_name="bar", shape_pos=0)
    xs = coords[0][v.any(axis=(1, 2))]
    assert xs.min() == -4.0 and xs.max() == -1.0
    far = ShapeSpec("rect", dict(rect.params, extrude=dict(
        axis="x", lo_mm=5.5, hi_mm=7.0)))
    with pytest.raises(ValueError, match=r"span \[-5, 5\] mm"):
        _shape_volume(far, coords, (False, False, False), ext,
                      el_name="bar", shape_pos=0)


# ---------------------------------------------------------------- M13
THIN_MM = 0.1           # a fifth of a cell at the toy's 0.5 mm pitch


def _thin_stl_deck(folder, grid_rod=None):
    """The toy planar STL quadrupole with its box rods cut to THIN_MM in
    z; grid_rod (a name) is declared is_grid."""
    path = toy_decks.write("planar_stl_rf", folder)
    d = json.loads(path.read_text(encoding="utf-8"))
    g = d["geometry"]
    cx, cy = toy_decks.QUAD_CENTRE_MM
    a = toy_decks.QUAD_BOX_HALF_MM
    import hashlib
    for el, (name, (sx, sy), _grp) in zip(g["electrodes"],
                                           toy_decks.QUAD_RODS):
        x = cx + sx * toy_decks.QUAD_ROD_OFFSET_MM
        y = cy + sy * toy_decks.QUAD_ROD_OFFSET_MM
        text = toy_decks._box_stl(name, (x - a, y - a, 0.0),
                                  (x + a, y + a, THIN_MM))
        (folder / el["stl"]).write_text(text, encoding="utf-8")
        g["stl_manifest"][el["stl"]] = hashlib.sha256(
            text.encode("utf-8")).hexdigest()
        el["is_grid"] = name == grid_rod
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return SimSpec.from_json(str(path))


def test_m13_stl_slab_centering_is_grid_and_border(tmp_path):
    from ion_gym.physics import build_stl
    spec = _thin_stl_deck(tmp_path / "a")
    masks = build_stl.stl_masks_2d(spec)            # refused when empty
    assert all(m.any() for m in masks.values())
    # is_grid is key material, stays out of ele, and the border frame is
    # a boundary whose own basis is not solved
    grid = _thin_stl_deck(tmp_path / "b", grid_rod="rod_px")
    assert (build_stl._stl_geom_signature(spec, True)
            != build_stl._stl_geom_signature(grid, True))
    build_stl.clear_memory_cache()
    bases, m2, ele, _b, _nx, _ny, _gb = build_stl._stl_bases(
        grid, ground_border=True, verbose=False)
    build_stl.clear_memory_cache()
    assert m2[1].any() and not (ele == 1).any()
    assert all((ele[m2[i]] == i).all() for i in (2, 3, 4))
    assert sorted(bases) == [1, 2, 3, 4]


# ---------------------------------------------------------------- m4
def test_m4_nodes_on_a_hole_face_stay_metal():
    from ion_gym.physics.rasterize3d import rasterize
    from ion_gym.physics.scene3d import (Box3D, Electrode, GeomScene,
                                         GridSpec, Shape)
    from ion_gym.physics.solver3d import inside_scene_pts
    sc = GeomScene(GridSpec(nx=10, ny=10, nz=10, mm_per_gu=1.0), [
        Electrode(1, "block", [Shape(within=[Box3D(0, 0, 0, 9, 9, 9)],
                                     notin=[Box3D(3, 3, 3, 6, 6, 6)])])])
    lab = rasterize(sc)
    assert lab[3, 5, 5] == 1 and lab[4, 5, 5] == 0
    nodes = np.argwhere(np.ones(lab.shape, bool)).astype(float)
    inside = inside_scene_pts(sc, nodes).reshape(lab.shape)
    np.testing.assert_array_equal(lab > 0, inside)


# ---------------------------------------------------------------- m6
def test_m6_slab_basis_and_folded_link_eps():
    from ion_gym.physics.slab_field import SlabFieldSpec, SlabMode
    from ion_gym.physics.solver2d import assemble_laplace
    sf = SlabFieldSpec(gap_mm=2.0, board_t_mm=0.5, width_mm=4.0,
                       depth_mm=4.0, h_mm=0.1)
    x = z = np.linspace(-2.0, 2.0, 9)
    y = np.linspace(-1.5, 1.5, 31)        # past the boards: clamped
    # k g/2 = 1000: cosh overflows past about 710
    short = SlabMode(kx_rad_mm=1000.0, kz_rad_mm=0.0, top_v=1.0,
                     bottom_v=0.0, x_profile="cos", z_profile="cos")
    b = sf.mode_basis(short, x, y, z)
    assert np.all(np.isfinite(b))
    # on the top board the potential is the top plate's mode, X(x) Z(z)
    np.testing.assert_allclose(b[:, -1, :], np.cos(1000.0 * x)[:, None]
                               * np.ones(len(z))[None, :], rtol=0,
                               atol=1e-12)
    long = SlabMode(kx_rad_mm=1.3, kz_rad_mm=0.4, top_v=2.0, bottom_v=-1.0)
    k = np.hypot(1.3, 0.4)                # the half gap is 1 mm
    yc = np.clip(y, -1.0, 1.0)
    prof = (0.5 * np.cosh(k * yc) / np.cosh(k) + 1.5 * np.sinh(k * yc)
            / np.sinh(k))
    np.testing.assert_allclose(
        sf.mode_basis(long, x, y, z)[0, :, 0],
        np.cos(1.3 * x[0]) * prof * np.cos(0.4 * z[0]), rtol=1e-12,
        atol=1e-12)
    # a folded link whose mirror node is metal takes the free node's eps
    fixed = np.zeros((5, 5), bool)
    fixed[1, 2] = True
    eps = np.ones(fixed.shape)
    edges = ("z0", "z1", "u0", "u1")
    A1, _ = assemble_laplace(fixed, 0.1, "planar", edges, eps=eps)
    eps[1, 2] = 10.0                                # inside the metal
    A2, _ = assemble_laplace(fixed, 0.1, "planar", edges, eps=eps)
    assert abs(A1 - A2).max() == 0.0


# ---------------------------------------------------------------- m8
def test_m8_coarse_error_sweep_at_nz1_is_undamped():
    """One Gauss-Seidel update of a lone free node at nz = 1 solves its
    5-point equation exactly (sum of 4 neighbours - 4 e = f)."""
    from ion_gym.physics.multigrid3d import _residual_rhs, _sweep_rhs
    e = np.zeros((3, 3, 1))
    fixed = np.ones(e.shape, bool)
    fixed[1, 1, 0] = False
    f = np.zeros(e.shape)
    f[1, 1, 0] = -4.0
    _sweep_rhs(e, fixed, f, 1.0, 0)
    assert e[1, 1, 0] == 1.0
    r = np.empty_like(e)
    _residual_rhs(e, fixed, f, r)
    assert r[1, 1, 0] == 0.0


# ------------------------------------------------- size-1 axis guard
def test_residual_and_error_kernels_guard_a_size1_axis():
    """u = y is harmonic; at nz = 1 the interior residual is zero. The
    kernels read u[i, j, 1] (the next row) there."""
    from ion_gym.physics.solver3d import _err_sweep, residual_field
    u = np.repeat(np.arange(7.0)[None, :], 7, axis=0)[:, :, None]
    fixed = np.zeros(u.shape, bool)
    th = np.ones((6,) + u.shape, np.float32)
    r = residual_field(u, fixed, th)
    assert np.abs(r[1:-1, 1:-1, 0]).max() < 1e-12
    e = u.copy()
    _err_sweep(e, fixed, th, np.zeros_like(u), 1.0, 0)
    np.testing.assert_allclose(e[1:-1, 1:-1, 0], u[1:-1, 1:-1, 0],
                               rtol=0, atol=1e-12)
