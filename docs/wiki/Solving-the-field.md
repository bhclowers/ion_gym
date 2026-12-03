<!-- Generated from the ion_gym user manual, the STL walkthrough and the shipped decks and notebooks. Edits made here are overwritten. -->

# 5. Solving the field

Why a grid at all? Between the electrodes the potential obeys Laplace's equation, and for any realistic electrode shape that boundary-value problem has no closed-form solution — the geometry IS the problem. The classical response is to replace the continuous domain with a regular lattice of sample points, write the equation as a relation between each point and its neighbors (each node is the average of its neighbors — the discrete statement that a harmonic function has no interior extrema), and solve that system of equations: directly, or by relaxing until the lattice stops changing (section 5.2 says which route does which). Everything downstream inherits the choice: the pitch of that lattice is the resolution of the physics, which is why the specification declares it explicitly instead of inferring it.

## 5.1 Per-electrode bases and superposition

The field is not solved once for a set of voltages. Instead, Laplace's equation is solved once per electrode, with that electrode at a reference potential and every other electrode grounded. Each solution is stored normalized to unit electrode potential, giving a dimensionless response function — the fraction of that electrode's voltage seen at each point.

The field for any set of voltages is then the weighted sum of these bases. This has a consequence worth exploiting: changing a voltage is not a re-solve. Sweeping a lens voltage, retuning a stack, or optimizing a set of potentials re-weights bases that are already in memory, which is essentially free. Changing the geometry or the grid pitch is a re-solve, because the bases themselves depend on those.

Because a solve is expensive and a geometry is often reused, solved bases are cached on disk under a key derived from everything that affects them — the geometry, the pitch, the declared symmetry, and the mesh hashes. Any change to those produces a different key and a fresh solve.

## 5.2 The solvers

Laplace's equation is discretized on the uniform grid. The planar and r-z routes solve the discretized equation directly, by a sparse LU factorization: one factorization per geometry, then one back-substitution per electrode basis. The answer is exact to rounding, with no iteration and no tolerance: notebook V01 solves a linear field of 10 V this way with errors below 1e-12 V. The 3-D routes, and a planar deck whose electrodes come from STL files, relax the equation iteratively instead. The relaxation is Gauss-Seidel, the unaccelerated case of the successive over-relaxation (SOR) scheme analyzed by Young **\[3\]**, applied in a red-black ordering so that each half-sweep is independent and can be executed in parallel.

Relaxation alone converges slowly on large grids because it removes short-wavelength error (components of the residual that vary over a few grid cells) quickly and long-wavelength error (components that vary over a large fraction of the domain) very slowly. The multigrid solver addresses this by working on a hierarchy of coarser grids, where the long-wavelength error is short-wavelength — the multi-level idea introduced by Brandt **\[2\]**. Each V-cycle relaxes on the finest grid, solves for the remaining smooth error on the coarser grids, adds that correction back, and relaxes on the finest grid again. The coarse grids only supply the correction: the relaxation on the finest grid uses that grid's own stencil and boundaries, so the accepted answer is a solution of the fine-grid equations, the field the ions fly through.

Convergence is tested against a declared tolerance on the largest change one whole cycle makes to the potential (watch the terminal console during a large solve to see this in action). If the cycles stop improving, or reach their cap, before meeting the tolerance, the solver raises an error. It does not return the unconverged field. This is deliberate: an unconverged field that looks plausible is far more dangerous than a failed solve, because nothing downstream can detect it.

### Routes at a glance

Which solver, field method and integrator a deck gets follows from its route, which the build reads from the deck (`sim_build.build_route`: the coordinates, the depth and whether the electrodes come from STL files). The table is generated from the same code, asked of one shipped deck per route.

| Route | Builder | Solver | Field from the potential | Integrator (vacuum, HS) | Integrator (SDS) | Asked of |
|---|---|---|---|---|---|---|
| planar (x-y) | `planar` | LU | plain gradient (fixed) | velocity Verlet | SDS exponential relaxation, midpoint field | `quadrupole_analytic_rods_2d.json` |
| planar from STL meshes | `stl2d` | multigrid | plain gradient (fixed) | velocity Verlet | SDS exponential relaxation, midpoint field | `quadrupole_stl_rods_transport.json` |
| r-z (axisymmetric) | `rz` | LU | electrode-aware (fixed) | velocity Verlet | SDS exponential relaxation, midpoint field | `cdms_elit_gated_rz.json` |
| 3-D | `stl3d`, `scene3d`, `shapes3d` | multigrid | switchable: `geometry.field_method`, default `electrode_aware` | Runge-Kutta, fourth order | SDS exponential relaxation, midpoint field | `quadrupole_stl_rods_full_3-d.json`, `hexapole_native_3d.json` |

