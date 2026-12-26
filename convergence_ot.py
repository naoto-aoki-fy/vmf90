"""MultiScaleOT sparse Sinkhorn for the convergence plots."""

import math

import numpy as np


def check_sinkhorn(code, operation):
    if code != 0:
        reason = {30101: "iteration limit", 30102: "non-finite scaling",
                  30103: "non-finite residual", 30201: "dual absorption limit"}.get(code, "solver error")
        raise RuntimeError(f"MultiScaleOT {operation}: {reason} (code {code})")


def squared_cost_transform(points, sites, potentials):
    """Compute min_j (||points - sites[j]||² - potentials[j]) by nearest neighbor search."""
    from scipy.spatial import cKDTree

    # The extra squared coordinate adds max(potentials) - potentials[j].
    # Its common offset across all sites preserves the minimizer.
    lifted_sites = np.column_stack((sites, np.sqrt(potentials.max() - potentials)))
    queries = np.column_stack((points, np.zeros(points.shape[0])))
    _, nearest = cKDTree(lifted_sites).query(queries)
    displacement = points - sites[nearest]
    return np.einsum("ij,ij->i", displacement, displacement) - potentials[nearest]


def refine_duals(solver, source, target, layer, large_cloud):
    use_kd_tree = large_cloud and max(source.getNPoints(layer), target.getNPoints(layer)) >= 10_000
    solver.setSafeCTransform(not use_kd_tree)
    check_sinkhorn(solver.refineDuals(layer), "dual refinement")
    if use_kd_tree:
        points_a, points_b = source.getPoints(layer), target.getPoints(layer)
        alpha = squared_cost_transform(points_a, points_b, target.getDual(layer))
        beta = squared_cost_transform(points_b, points_a, alpha)
        source.setDual(alpha, layer)
        target.setDual(beta, layer)


def coarse_transfers(setup, layer):
    """Reuse the target's adaptive tree to precondition fine-grid dual updates."""
    from scipy.sparse import csr_matrix

    transfers = []
    for level in range(layer, 0, -1):
        parents = setup.getParents(level)
        size = setup.getNPoints(level - 1)
        transfers.append(csr_matrix((np.ones(parents.size), parents, np.arange(parents.size + 1)),
                                    shape=(parents.size, size)))
        if size < 160:
            break
    return transfers


def multigrid_preconditioner(matrix, transfers):
    """One symmetric V-cycle with damped Jacobi smoothing."""
    from scipy.linalg import cho_factor, cho_solve

    if not transfers:
        factor = cho_factor(matrix.toarray())
        return lambda rhs: cho_solve(factor, rhs)
    diagonal = (2.0 / 3.0) / matrix.diagonal()
    prolong = transfers[0]
    restrict = prolong.T.tocsr()
    solve_coarse = multigrid_preconditioner((restrict @ matrix @ prolong).tocsr(), transfers[1:])

    def apply(rhs):
        update = diagonal * rhs
        update += diagonal * (rhs - matrix @ update)
        update += prolong @ solve_coarse(restrict @ (rhs - matrix @ update))
        for _ in range(2):
            update += diagonal * (rhs - matrix @ update)
        return update

    return apply


def dual_correction(solver, source, target, layer, transfers, weights_a, weights_b, marginal_a):
    """Accelerate slow Sinkhorn scaling with a damped step on the same sparse kernel."""
    from scipy.sparse import csr_matrix, diags
    from scipy.sparse.linalg import LinearOperator, cg

    data, columns, offsets = solver.getKernelCSRDataTuple()
    row_counts = np.diff(offsets)
    rows = np.repeat(np.arange(weights_a.size, dtype=columns.dtype), row_counts)
    row_scale = weights_a / marginal_a
    data *= (solver.getU() * row_scale)[rows] * solver.getV()[columns]
    marginal_b = np.bincount(columns, data, minlength=weights_b.size)
    gradient = marginal_b - weights_b
    large_support = max(weights_a.size, weights_b.size) >= 65_536

    # With row sums fixed, the dual Hessian is a graph Laplacian on the
    # columns. Construct it from the sparse coupling and regularize its nullspace.
    scaled = csr_matrix((data / np.sqrt(weights_a[rows]), columns, offsets),
                        shape=(weights_a.size, weights_b.size))
    if row_counts.max() > 1024:
        # A wide kernel row would create a dense block in the Schur complement.
        transpose = scaled.T.tocsr()
        diagonal = (1.0 + 1e-8) * marginal_b
        hessian = LinearOperator((weights_b.size, weights_b.size), dtype=np.float64,
                                 matvec=lambda v: diagonal * v - transpose @ (scaled @ v))

        def apply(rhs):
            return rhs / diagonal
    else:
        adjacency = (scaled.T @ scaled).tocsr()
        adjacency.setdiag(0.0)
        adjacency.eliminate_zeros()
        degree = np.asarray(adjacency.sum(axis=1)).ravel()
        damping = min(1e-3, 1e-3 * float(np.abs(gradient).sum()))
        diagonal = degree * (1 + damping) + 1e-10 * marginal_b
        if large_support:
            # Increase damping where a large imbalance makes the local quadratic
            # model unreliable. This permits larger steps in better balanced regions.
            diagonal += 0.03 * np.abs(gradient)
        hessian = diags(diagonal) - adjacency
        try:
            apply = multigrid_preconditioner(hessian, transfers)
        except np.linalg.LinAlgError:
            return False
    preconditioner = LinearOperator(hessian.shape, matvec=apply, dtype=np.float64)
    direction, _ = cg(hessian, -gradient, M=preconditioner, rtol=0.15, maxiter=90)
    direction -= np.median(direction)
    update_limit = 80.0 if large_support else 32.0
    np.clip(direction, -update_limit, update_limit, out=direction)
    derivative = np.einsum("i,i->", gradient, direction)
    if not derivative < 0.0:
        return False

    # Backtrack on the row-normalized dual objective with the current support.
    # After accepting, MultiScaleOT rebuilds the kernel from the updated duals.
    for attempt in range(20):
        step = 0.5**attempt
        shift = step * direction[columns]
        row_max = np.maximum.reduceat(shift, offsets[:-1])
        adjusted = data * np.exp(shift - row_max[rows])
        row_shift = row_max + np.log(np.add.reduceat(adjusted, offsets[:-1]) / weights_a)
        objective = np.einsum("i,i->", weights_a, row_shift) - step * np.einsum("i,i->", weights_b, direction)
        if objective < 0.1 * step * derivative:
            epsilon = solver.getEps()
            check_sinkhorn(solver.absorb(), "dual absorption")
            source.setDual(source.getDual(layer) + epsilon * (np.log(row_scale) - row_shift), layer)
            target.setDual(target.getDual(layer) + epsilon * step * direction, layer)
            check_sinkhorn(solver.generateKernel(), "kernel regeneration")
            return True
    return False


def balance(solver, source, target, layer, epsilon, mass_tol, transfers):
    check_sinkhorn(solver.changeEps(epsilon), "epsilon change")
    if not transfers:
        solver.errorGoal = 0.8 * mass_tol
        check_sinkhorn(solver.solveSingle(), "Sinkhorn scaling")
        check_sinkhorn(solver.generateKernel(), "kernel regeneration")
        return

    weights_a, weights_b = source.getMeasure(layer), target.getMeasure(layer)
    check_sinkhorn(solver.generateKernel(), "kernel generation")
    for _ in range(120):
        check_sinkhorn(solver.iterate(20), "Sinkhorn scaling")
        marginal_a, marginal_b = solver.getMarginalX(), solver.getMarginalY()
        if (np.abs(marginal_a - weights_a).sum() <= 0.9 * mass_tol
                and np.abs(marginal_b - weights_b).sum() <= 0.9 * mass_tol):
            return
        corrected = dual_correction(solver, source, target, layer, transfers, weights_a, weights_b, marginal_a)
        if not corrected and solver.checkAbsorb(1000.0) == 1:
            check_sinkhorn(solver.absorb(), "dual absorption")
            check_sinkhorn(solver.generateKernel(), "kernel regeneration")


def sinkhorn_stages(a_points, a_weights, b_points, b_weights, spacing, epsilon, mass_tol, max_stages):
    """Yield the transport cost and worst L¹ marginal residual at each finest-grid epsilon."""
    import MultiScaleOT as ot

    # The Python bindings borrow native pointers, so retain these objects and arrays.
    extent = max(math.hypot(*np.ptp(points, axis=0)) for points in (a_points, b_points))
    depth = max(1, math.ceil(math.log2(min(4096.0, max(1.0, extent / spacing)))) - 2)
    a = ot.TMultiScaleSetup(a_points, a_weights, depth, childMode=ot.childModeTree)
    b = ot.TMultiScaleSetup(b_points, b_weights, depth, childMode=ot.childModeTree)
    # Recompute centers and radii from occupied descendants to tighten the
    # native hierarchical searches. The finest positions are the same buffers.
    check_sinkhorn(a.updatePositions(a_points), "source hierarchy recentering")
    check_sinkhorn(b.updatePositions(b_points), "reference hierarchy recentering")
    cost = ot.THierarchicalCostFunctionProvider_SquaredEuclidean(a, b)
    schedule = ot.TEpsScalingHandler()
    check_sinkhorn(schedule.setupGeometricMultiLayerB(depth + 1, epsilon, 4.0, 1, 0), "schedule setup")
    settings = ot.TSinkhornSolverParameters(innerIterations=10, truncation_thresh=1e-10)
    solver = ot.TSinkhornSolverStandard(schedule, 0, depth, 0.8 * mass_tol, a, b, cost, settings)
    check_sinkhorn(solver.initialize(), "initialization")
    solver.setSafeMode(True)
    solver.setFixDuals(True)
    large_cloud = max(a_weights.size, b_weights.size) >= 200_000

    for layer in range(depth):
        check_sinkhorn(solver.changeLayer(layer), "hierarchy change")
        if layer:
            refine_duals(solver, a, b, layer, large_cloud)
        transfers = coarse_transfers(b, layer) if b.getNPoints(layer) >= 256 else []
        coarse_epsilon = 2.0 * epsilon * 4**(depth - layer)
        if layer == 0:
            distance = math.dist(a.getPoints(0)[0], b.getPoints(0)[0])
            coarse_epsilon = max(coarse_epsilon, (distance / 2.0) ** 2)
        balance(solver, a, b, layer, coarse_epsilon, 2e-3, transfers)
        check_sinkhorn(solver.absorb(), "dual absorption")

    # Project the coarse duals to feasible fine-grid potentials before building
    # the first kernel at h²/4, where a direct interpolation can overflow.
    check_sinkhorn(solver.changeLayer(depth), "hierarchy change")
    refine_duals(solver, a, b, depth, large_cloud)
    transfers = coarse_transfers(b, depth) if b.getNPoints(depth) >= 256 else []
    for _ in range(max_stages):
        balance(solver, a, b, depth, epsilon, mass_tol, transfers)
        residual_a = float(np.abs(solver.getMarginalX() - a_weights).sum())
        residual_b = float(np.abs(solver.getMarginalY() - b_weights).sum())
        yield float(solver.getScoreTransportCost()), float(np.maximum(residual_a, residual_b))
        check_sinkhorn(solver.absorb(), "dual absorption")
        epsilon *= 0.5
