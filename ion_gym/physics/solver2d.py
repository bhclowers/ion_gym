"""
ion_gym.solver2d
----------------
2-D finite-difference Laplace solver on a uniform grid, supporting BOTH
symmetries 2-D field grids use:

    symmetry="planar"      : phi_zz + phi_uu = 0
    symmetry="cylindrical" : phi_zz + phi_rr + (1/r) phi_r = 0   (u = r >= 0)

Performance-fork ancestor of the solve in anamorphic_lens_sim.py; structured
so assembly can later be jitted and the solved array memmapped without
changing the interface.

Grid: phi shape (nz, nu); Z axis 0, U axis 1. Cylindrical grids start at the
axis: U[0] == 0.

Stencils (spacing h both directions):
  planar interior : centre -4, all four neighbours 1
  cyl interior    : centre -4, z-nbrs 1, r+ (1 + h/2r), r- (1 - h/2r)
  cyl axis (r=0)  : L'Hopital: lap = phi_zz + 2 phi_rr, phi_r(0)=0
                    -> centre -6, z-nbrs 1, first off-axis node 4
Open edges: Neumann mirror — a missing neighbour's coefficient folds onto the
opposite (existing) neighbour, which puts the zero-gradient plane ON the
edge node (second order; the 3-D solvers' open-edge rule too).

Interior walls (active mask): nodes outside `active` are not part of the
problem. A free node whose neighbour is outside the domain is treated
exactly like a node on an open grid edge with the 'mirror' rule (the
coefficient folds onto the opposite neighbour), so the wall is a
zero-normal-gradient boundary of any shape, staircased on the grid. A
domain one node wide along an axis has no mirror neighbour and is
refused. Inactive nodes solve to 0 and carry no potential.

Dielectrics (eps): an optional (nz, nu) array of relative permittivity per
node turns the operator into div(eps grad phi) = 0. Each stencil link is
weighted by the harmonic mean of the permittivities of the two nodes it
joins (the series value for an interface halfway between them, exact for
layers whose interfaces fall between nodes), and the centre is minus the
sum of the links, so with eps None the stencil is the historical one bit
for bit. capacitance_matrix uses the same link weights to read the charge
on each conductor (discrete Gauss law), so solve and charge are consistent.
"""

import numpy as np
from scipy.sparse import coo_matrix


def assemble_laplace(fixed, h, symmetry="planar",
                     neumann_edges=("z0", "z1", "u0", "u1"),
                     edge_ghost="mirror", active=None, eps=None):
    """edge_ghost: discrete treatment of the missing neighbour at open edges.
      'mirror' (default): phi_ghost = phi_inner (fold onto the OPPOSITE
                 neighbour) -- the standard second-order symmetric
                 Neumann, with the zero-gradient plane ON the edge node.
                 The 3-D solvers use it at open edges, so a full-depth
                 extrusion solves to the planar field; it is also the
                 even-reflection a symmetry FOLD plane requires (on a
                 discretely symmetric problem phi(plane-1) ==
                 phi(plane+1) != phi(plane)).
      'ghost_linear': phi_ghost = phi_edge (fold onto the CENTRE node),
                 which puts the zero-gradient plane half a node OUTSIDE
                 the domain: first order (against an exact solution the
                 error halves, not quarters, with h). It was the open-edge
                 default until the routes were made consistent; kept by
                 name for comparisons with fields solved that way. At a
                 fold plane it halves the transverse second difference
                 (measured 38 V on a real MRT median plane).
    The two differ at the edge at O(h); interior stencils are identical.

    active: None (every node is in the problem, the historical
    behaviour) or an (nz, nu) bool mask of the nodes in the problem.
    Inactive nodes get identity rows and a zero right-hand side; a free
    node next to one folds that coefficient onto its opposite neighbour
    (the 'mirror' Neumann rule, whatever edge_ghost says for the grid
    edges). A fixed node must be active.

    edge_ghost may be a single kind (applied to every open edge) or a
    mapping {edge: kind} naming a kind PER open edge. Unnamed edges
    default to 'mirror'; unknown edge names or kinds refuse loudly.

    eps: None (uniform medium, the historical stencil) or an (nz, nu)
    array of relative permittivity, finite and > 0 at every active node.
    A link's weight is the harmonic mean of eps at its two ends; a link
    to a fixed (metal) node takes the free node's own eps (eps is not
    read inside metal); a link folded at an open edge or a wall uses the
    mirror node's eps (the ghost is the mirror's image), or the free
    node's own when the mirror node is fixed. The centre is minus the sum of the
    links. With 'ghost_linear' edges the folded link lands on the centre
    and cancels, as it does without eps."""
    _KINDS = ("ghost_linear", "mirror")
    _EDGES = ("z0", "z1", "u0", "u1")
    if isinstance(edge_ghost, str):
        if edge_ghost not in _KINDS:
            raise ValueError(f"edge_ghost must be one of {_KINDS} or a "
                             f"{{edge: kind}} mapping, got {edge_ghost!r}")
        ghost_of = dict.fromkeys(_EDGES, edge_ghost)
    else:
        bad_e = [e for e in edge_ghost if e not in _EDGES]
        bad_k = [k for k in edge_ghost.values() if k not in _KINDS]
        if bad_e or bad_k:
            raise ValueError(
                f"edge_ghost mapping: unknown edge(s) {bad_e} / "
                f"kind(s) {bad_k}; edges are {_EDGES}, kinds {_KINDS}")
        ghost_of = dict.fromkeys(_EDGES, "mirror")
        ghost_of.update(edge_ghost)
    nz, nu = fixed.shape
    if active is not None:
        active = np.asarray(active)
        if active.shape != fixed.shape or active.dtype != bool:
            raise ValueError(f"active must be a bool mask of shape {fixed.shape}, "
                             f"got {active.dtype} {active.shape}")
        if np.any(fixed & ~active):
            raise ValueError(f"{int(np.sum(fixed & ~active))} fixed node(s) lie "
                             f"outside the active domain")
    if eps is not None:
        eps = np.asarray(eps, dtype=float)
        if eps.shape != fixed.shape:
            raise ValueError(f"eps must have shape {fixed.shape}, got {eps.shape}")
        chk = eps if active is None else eps[active]
        if not np.all(np.isfinite(chk)) or np.any(chk <= 0.0):
            raise ValueError(f"eps must be finite and > 0 at every active node "
                             f"(min {np.nanmin(chk):g}, non-finite "
                             f"{int(np.sum(~np.isfinite(chk)))})")
    if symmetry == "cylindrical" and "u0" in neumann_edges:
        neumann_edges = tuple(e for e in neumann_edges if e != "u0")

    idx = np.arange(nz * nu).reshape(nz, nu)
    rows, cols, data = [], [], []

    fn = idx[fixed]
    rows.append(fn); cols.append(fn); data.append(np.ones(fn.size))

    if active is not None:
        off = idx[~active]
        rows.append(off); cols.append(off); data.append(np.ones(off.size))
        fi, fj = np.where(~fixed & active)
    else:
        fi, fj = np.where(~fixed)
    k = idx[fi, fj]
    axis = (fj == 0) if symmetry == "cylindrical" else np.zeros(k.size, bool)

    # per-node neighbour coefficients
    if symmetry == "cylindrical":
        r = fj * h
        safe_r = np.where(fj == 0, 1.0, r)
        c_up = np.where(axis, 4.0, 1.0 + h / (2.0 * safe_r))   # u+ (r+)
        c_dn = np.where(axis, 0.0, 1.0 - h / (2.0 * safe_r))   # u- (r-)
        centre = np.where(axis, -6.0, -4.0)
    else:
        c_up = np.ones(k.size); c_dn = np.ones(k.size)
        centre = np.full(k.size, -4.0)
    c_zm = np.ones(k.size); c_zp = np.ones(k.size)
    if eps is not None:
        e0 = eps[fi, fj]
        def face(ti, tj, mi, mj):
            # eps of the node across the link: the target when it is in the
            # grid and active, else the mirror (edge or wall fold)
            ok = (ti >= 0) & (ti < nz) & (tj >= 0) & (tj < nu)
            ci, cj = np.where(ok, ti, 0), np.where(ok, tj, 0)
            if active is not None:
                ok = ok & active[ci, cj]
            mi_c = np.clip(mi, 0, nz - 1); mj_c = np.clip(mj, 0, nu - 1)
            en = np.where(ok, eps[ci, cj], eps[mi_c, mj_c])
            # a link to a fixed (metal) node lies wholly in this node's
            # medium: the metal has no permittivity of its own. A folded
            # link's far end is the mirror node, so the same holds when
            # that mirror node is metal.
            metal = np.where(ok, fixed[ci, cj], fixed[mi_c, mj_c])
            en = np.where(metal, e0, en)
            return 2.0 * e0 * en / (e0 + en)
        c_zm = c_zm * face(fi - 1, fj, fi + 1, fj)
        c_zp = c_zp * face(fi + 1, fj, fi - 1, fj)
        c_dn = c_dn * face(fi, fj - 1, fi, fj + 1)
        c_up = c_up * face(fi, fj + 1, fi, fj - 1)
        centre = -(c_zm + c_zp + c_dn + c_up)

    rows.append(k); cols.append(k); data.append(centre)

    def link(coef, exists, tgt_i, tgt_j, mirror_i, mirror_j, edge):
        """Add coef to (tgt) where neighbour exists; fold onto (mirror) where
        it does not (Neumann), erroring if the edge isn't declared open.
        With an active mask, a neighbour outside the domain is a wall:
        always folded onto the mirror, which must itself be in the grid
        and active."""
        in_grid = exists
        if active is not None:
            ti = np.where(exists, tgt_i, 0)
            tj = np.where(exists, tgt_j, 0)
            wall = exists & ~active[ti, tj] & (coef != 0.0)
            exists = exists & ~wall
            if wall.any():
                mi, mj = mirror_i[wall], mirror_j[wall]
                ok = (mi >= 0) & (mi < nz) & (mj >= 0) & (mj < nu)
                ok[ok] = active[mi[ok], mj[ok]]
                if not ok.all():
                    b = np.nonzero(~ok)[0][0]
                    raise ValueError(
                        f"free node ({fi[wall][b]}, {fj[wall][b]}) has a wall "
                        f"on side {edge} and no active node opposite: the "
                        f"domain is one node wide there")
                rows.append(k[wall]); cols.append(idx[mi, mj]); data.append(coef[wall])
        e = exists & (coef != 0.0)
        if e.any():
            rows.append(k[e]); cols.append(idx[tgt_i[e], tgt_j[e]]); data.append(coef[e])
        m = (~in_grid) & (coef != 0.0)        # off the grid: the edge rule
        if m.any():
            if edge not in neumann_edges:
                raise ValueError(f"free node with missing neighbour on closed edge {edge}")
            if ghost_of[edge] == "mirror":
                rows.append(k[m]); cols.append(idx[mirror_i[m], mirror_j[m]]); data.append(coef[m])
            else:
                rows.append(k[m]); cols.append(k[m]); data.append(coef[m])

    link(c_zm, fi > 0,      fi - 1, fj, fi + 1, fj, "z0")
    link(c_zp, fi < nz - 1, fi + 1, fj, fi - 1, fj, "z1")
    link(c_dn, fj > 0,      fi, fj - 1, fi, fj + 1, "u0")
    link(c_up, fj < nu - 1, fi, fj + 1, fi, fj - 1, "u1")

    N = nz * nu
    A = coo_matrix((np.concatenate(data),
                    (np.concatenate(rows).astype(int), np.concatenate(cols).astype(int))),
                   shape=(N, N)).tocsr()
    return A, fn


def laplace_factor(fixed, h, symmetry="planar",
                   neumann_edges=("z0", "z1", "u0", "u1"),
                   edge_ghost="mirror", dtype=np.float64, active=None,
                   eps=None):
    """FACTOR-ONCE path:
    assemble and LU-factorize the Laplace system for a given metal mask
    ONCE, returning solve_rhs(val) that back-substitutes per Dirichlet
    value set. Every electrode basis of one geometry shares this matrix
    (identical stencil + fixed mask; only the boundary VALUES differ),
    so k bases cost one factorization + k triangular solves instead of
    k full solves. dtype=float32 is the declared reduced-precision
    option (screen maps only; certified paths stay float64). active: the
    domain mask of assemble_laplace (None = the whole grid). eps: the
    relative permittivity per node of assemble_laplace (None = uniform)."""
    import time
    from scipy.sparse.linalg import splu
    t0 = time.perf_counter()
    A, fn = assemble_laplace(fixed, h, symmetry, neumann_edges,
                             edge_ghost, active=active, eps=eps)
    nz, nu = fixed.shape
    lu = splu(A.astype(dtype).tocsc())
    t_factor = time.perf_counter() - t0
    pending = [True]          # the first back-solve completes the record

    def solve_rhs(val):
        t1 = time.perf_counter()
        b = np.zeros(nz * nu, dtype=dtype)
        b[fn] = np.asarray(val, dtype)[fixed]
        phi = lu.solve(b).reshape(nz, nu).astype(np.float64)
        if pending:
            # THIS MACHINE'S LU RATE for the solve-cost quote:
            # the one LU door records every factorisation it performs.
            pending.clear()
            from ion_gym.physics.sizing import record_solve
            record_solve("lu", nz * nu, factor_s=t_factor,
                         back_s=time.perf_counter() - t1)
        return phi
    return solve_rhs


def solve_laplace(fixed, val, h, symmetry="planar",
                  neumann_edges=("z0", "z1", "u0", "u1"),
                  edge_ghost="mirror", active=None, eps=None):
    """Single-RHS wrapper over the factored path (same system as
    always; behaviour unchanged for existing callers).

    Arguments (units in brackets; [-] is dimensionless):
      fixed          [-]   (nz, nu) bool: Dirichlet (metal) nodes
      val            [V]   (nz, nu) potentials, read where fixed
      h              [mm]  node spacing, the same on both axes (only
                           ratios of h enter the stencil; callers pass mm)
      symmetry       [-]   "planar" or "cylindrical" (u is the radius)
      neumann_edges  [-]   open edges among ("z0", "z1", "u0", "u1"),
                           zero normal field there
      edge_ghost     [-]   "mirror" or "ghost_linear", or {edge: kind}
                           (see assemble_laplace)
      active         [-]   None, or (nz, nu) bool: the nodes in the
                           problem; the domain boundary inside the grid
                           is a mirror-Neumann wall (see assemble_laplace)
      eps            [-]   None, or (nz, nu) relative permittivity per
                           node (see assemble_laplace)"""
    return laplace_factor(fixed, h, symmetry, neumann_edges,
                          edge_ghost, active=active, eps=eps)(val)


EPS0_PF_PER_MM = 8.8541878128e-3      # vacuum permittivity, pF/mm


def capacitance_matrix(labels, h, *, eps=None,
                       neumann_edges=("z0", "z1", "u0", "u1"),
                       edge_ghost="mirror", active=None):
    """Maxwell capacitance matrix per unit length of a PLANAR 2-D cross
    section (conductors infinitely long normal to the grid).

    labels [-]  (nz, nu) int: 0 for dielectric (free) nodes, k > 0 for the
                nodes of conductor k. Each conductor is held at 1 V in turn,
                the others at 0 V, on the factor-once path (one LU, one
                back-solve per conductor).
    h      [mm] node spacing (it cancels in 2-D; kept for the record and
                the solve-time ledger).
    eps    [-]  relative permittivity per node, as in assemble_laplace
                (None = vacuum everywhere).
    neumann_edges, edge_ghost, active: as in assemble_laplace. Open edges
                carry no charge (zero normal field there).

    The charge on conductor i is the discrete Gauss sum over every link
    from one of its nodes to a free neighbour, eps0 * w_link * (V_i -
    phi_neighbour), with w_link the same weight the operator uses, so the
    charges are those of the solved discrete field, not a separate
    contour estimate. A link whose free node lies on a mirror boundary
    (an open edge with the 'mirror' rule, or a wall of `active`) counts
    half, since the zero-gradient plane passes through that node; with
    'ghost_linear' the plane lies half a node outside and the link counts
    whole.

    Returns (ids, C): ids the sorted conductor labels, C [pF/mm] with
    C[i, j] the charge on ids[i] per volt on ids[j] (C[i, i] > 0, C[i, j]
    <= 0 off the diagonal). With every edge open the rows sum to zero
    (no charge leaves the box); the diagonal is then each conductor's
    capacitance to all the others.

    Refuses: a cylindrical problem (a per-length matrix needs planar
    symmetry), no conductors, two different conductors on neighbouring
    nodes (shorted), a conductor node outside `active`."""
    labels = np.asarray(labels)
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"labels must be integers, got {labels.dtype}")
    if np.any(labels < 0):
        raise ValueError("labels must be >= 0 (0 = dielectric)")
    fixed = labels > 0
    ids = np.unique(labels[fixed])
    if ids.size == 0:
        raise ValueError("capacitance_matrix: no conductor nodes (labels > 0)")
    nz, nu = labels.shape
    if active is not None and np.any(fixed & ~np.asarray(active)):
        raise ValueError("capacitance_matrix: conductor nodes outside the active mask")
    # shorted conductors: different labels on 4-neighbours
    for a_, b_ in ((labels[1:, :], labels[:-1, :]), (labels[:, 1:], labels[:, :-1])):
        bad = (a_ > 0) & (b_ > 0) & (a_ != b_)
        if bad.any():
            i, j = np.argwhere(bad)[0]
            raise ValueError(f"conductors {int(a_[i, j])} and {int(b_[i, j])} touch "
                             f"(neighbouring nodes near index ({i}, {j})); they would "
                             f"be one conductor")
    e = np.ones(labels.shape) if eps is None else np.asarray(eps, float)
    solve = laplace_factor(fixed, h, "planar", neumann_edges, edge_ghost,
                           active=active, eps=eps)
    act = np.ones(labels.shape, bool) if active is None else np.asarray(active)
    free = ~fixed & act
    ghost_of = (dict.fromkeys(("z0", "z1", "u0", "u1"), edge_ghost)
                if isinstance(edge_ghost, str)
                else {**dict.fromkeys(("z0", "z1", "u0", "u1"), "mirror"), **edge_ghost})

    def half_width(ti, tj, axis):
        # a link's control face spans one node along the transverse axis;
        # where the free node sits on a mirror boundary (open edge with the
        # 'mirror' rule, or a wall) only half of it is in the problem --
        # the zero-gradient plane runs through the node itself
        w = np.ones(ti.size)
        for step, lo_edge, hi_edge in ((-1, "z0" if axis == 0 else "u0", None),
                                       (+1, None, "z1" if axis == 0 else "u1")):
            ni = ti + (step if axis == 0 else 0)
            nj = tj + (step if axis == 1 else 0)
            off = (ni < 0) | (ni >= nz) | (nj < 0) | (nj >= nu)
            edge = lo_edge or hi_edge
            mirror_off = off & (ghost_of[edge] == "mirror")
            wall = ~off
            wall[~off] = ~act[ni[~off], nj[~off]]
            w = np.where(mirror_off | wall, 0.5 * w, w)
        return w

    # links metal -> free neighbour: weight = the free node's eps (the rule
    # assemble_laplace applies to links touching metal) times the share of
    # the control face inside the problem
    links = []
    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        mi, mj = np.nonzero(fixed)
        ti, tj = mi + di, mj + dj
        ok = (ti >= 0) & (ti < nz) & (tj >= 0) & (tj < nu)
        mi, mj, ti, tj = mi[ok], mj[ok], ti[ok], tj[ok]
        ok = free[ti, tj]
        mi, mj, ti, tj = mi[ok], mj[ok], ti[ok], tj[ok]
        share = half_width(ti, tj, axis=1 if di else 0)
        links.append((labels[mi, mj], ti, tj, e[ti, tj] * share))
    C = np.zeros((ids.size, ids.size))
    for j, cid in enumerate(ids):
        val = (labels == cid).astype(float)
        phi = solve(val)
        q = np.zeros(ids.size)
        for lab, ti, tj, w in links:
            v_c = (lab == cid).astype(float)
            np.add.at(q, np.searchsorted(ids, lab), w * (v_c - phi[ti, tj]))
        C[:, j] = EPS0_PF_PER_MM * q
    return ids, C


# ---------------------------------------------------------------------------
def cylinder_einzel(voltages, bore_r, thick, egap, lead, r_max, h):
    """Coaxial cylinder-electrode stack (node-centred einzel). Metal fills
    bore_r..r_max in each electrode's z-band. Returns Z, R, fixed, val, bands."""
    n = len(voltages)
    Lz = 2 * lead + n * thick + (n - 1) * egap
    # THE counting function: the stack length is DERIVED from the
    # declared lead/thick/egap, and if those do not compose to an
    # integer number of cells at this pitch the grid would silently
    # cover a different stack — refuse with the conforming neighbours
    # instead of rounding the discrepancy away.
    from ion_gym.io.lattice import gu_nodes
    nz = gu_nodes(Lz, h, axis="z", what="einzel stack length")
    nr = gu_nodes(r_max, h, axis="r", what="radial extent")
    Z = np.linspace(0.0, Lz, nz)
    R = np.linspace(0.0, r_max, nr)
    fixed = np.zeros((nz, nr), bool)
    val = np.zeros((nz, nr))
    z, bands = lead, []
    for V in voltages:
        zi = (Z >= z - 1e-9) & (Z <= z + thick + 1e-9)
        m = np.outer(zi, R >= bore_r - 1e-9)
        fixed |= m; val[m] = V
        bands.append((z, z + thick))
        z += thick + egap
    fixed[0, :] = True;  val[0, :] = voltages[0]
    fixed[-1, :] = True; val[-1, :] = voltages[-1]
    return Z, R, fixed, val, bands
