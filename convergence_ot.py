"""Semi-discrete optimal transport on the angular circle times momentum."""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Sites:
    theta: np.ndarray
    p: np.ndarray
    mass: np.ndarray

    def embedded(self):
        return np.column_stack((np.cos(self.theta), np.sin(self.theta), self.p))


@dataclass(frozen=True)
class SDOTResult:
    lower: float
    upper: float
    residual: float
    potentials: np.ndarray
    status: str = ""


def subdivide(edges, divisions):
    """Split the actual intervals, preserving the original boundaries."""
    # Below this scale, a subdivision next to an endpoint cannot be resolved.
    widths = np.diff(edges)
    resolution = np.maximum(np.abs(np.spacing(edges[:-1])), np.abs(np.spacing(edges[1:])))
    if divisions > np.iinfo(np.intp).max // widths.size:
        raise MemoryError("refined grid exceeds the addressable array size")
    if np.any(widths / divisions < resolution):
        raise FloatingPointError("cell subdivisions are below floating-point resolution")
    fractions = np.arange(divisions, dtype=float) / divisions
    cuts = (edges[:-1, None] + widths[:, None] * fractions).ravel()
    cuts = np.append(cuts, edges[-1])
    if not np.all(np.diff(cuts) > 0):
        raise FloatingPointError("cell subdivisions have coincident boundaries")
    return cuts


def midpoint(edges):
    return edges[:-1] + np.diff(edges) / 2


def excluded_mass_bound(density, dp, dt, keep):
    """Bound the excluded fraction of the original reference mass."""
    density, dp, dt = np.broadcast_arrays(density, dp, dt)
    excluded = ~keep
    with np.errstate(under="ignore"):
        lost = np.nextafter(density[excluded] * dp[excluded], np.inf)
        lost = np.nextafter(lost * dt[excluded], np.inf)
        kept = np.nextafter(density[keep] * dp[keep], 0.0)
        kept = np.nextafter(kept * dt[keep], 0.0)
    lost_upper = math.nextafter(math.fsum(lost), math.inf)
    kept_lower = math.nextafter(math.fsum(kept), 0.0)
    # The original total is at least the unnormalized retained mass.
    if kept_lower == 0:
        return 1.0
    return min(1.0, math.nextafter(lost_upper / kept_lower, math.inf))


def reference_sites(theta_edges, p_edges, density, divisions):
    """Return center and vertex sites, discretization error, and excluded-mass bound."""
    if not np.isfinite(density).all() or np.any(density < 0):
        raise FloatingPointError("invalid reference density")
    theta = subdivide(theta_edges, divisions)
    p = subdivide(p_edges, divisions)
    dt, dp = np.diff(theta), np.diff(p)
    # Expand only occupied cells, including when most of the reference is zero.
    rows, cols = np.nonzero(density)
    offsets = np.arange(divisions)
    j = (rows[:, None] * divisions + offsets)[:, :, None]
    i = (cols[:, None] * divisions + offsets)[:, None, :]
    cell_density = density[rows, cols, None, None]
    with np.errstate(under="ignore"):
        masses = cell_density * dp[j] * dt[i]
        total = float(masses.sum())
        if not math.isfinite(total) or total <= 0:
            raise FloatingPointError("invalid reference subcell mass total")
        # Use the same normalized mass for both placements, even when a
        # positive subcell mass would round to zero at each of its vertices.
        masses /= total
        corner_mass = masses / 4
        keep = corner_mass > 0
        excluded_bound = 0.0
        if not np.all(keep):
            if not np.any(keep):
                raise FloatingPointError("no representable reference subcell mass")
            excluded_bound = excluded_mass_bound(cell_density, dp[j], dt[i], keep)
            j, i = (a[keep] for a in np.broadcast_arrays(j, i))
            masses = masses[keep]
            masses /= masses.sum()
            corner_mass = masses / 4
    error = float(np.sum(masses * (dp[j] ** 2 + dt[i] ** 2)) / 12)
    theta_center, p_center = midpoint(theta), midpoint(p)
    if (np.any(theta_center <= theta[:-1]) or np.any(theta_center >= theta[1:])
            or np.any(p_center <= p[:-1]) or np.any(p_center >= p[1:])):
        raise FloatingPointError("subcell centers are below floating-point resolution")
    j, i = (a.ravel() for a in np.broadcast_arrays(j, i))
    center = Sites(theta_center[i], p_center[j], masses.ravel())

    n_theta = dt.size
    if p.size > np.iinfo(np.intp).max // n_theta:
        raise MemoryError("refined vertex indices exceed the addressable array size")
    next_i = (i + 1) % n_theta
    corners = np.concatenate((j * n_theta + i, j * n_theta + next_i,
                              (j + 1) * n_theta + i, (j + 1) * n_theta + next_i))
    indices, inverse = np.unique(corners, return_inverse=True)
    vertex_mass = np.bincount(inverse, weights=np.tile(corner_mass.ravel(), 4))
    vertex = Sites(theta[indices % n_theta], p[indices // n_theta], vertex_mass)
    return center, vertex, error, excluded_bound


def clip_polygon(polygon, offset, slope_theta, slope_p):
    """Intersect a unit-cell polygon with one affine Laguerre half-plane."""
    clipped = []
    x0, y0 = polygon[-1]
    v0 = offset + slope_theta * x0 + slope_p * y0
    for x1, y1 in polygon:
        v1 = offset + slope_theta * x1 + slope_p * y1
        if (v0 < 0 < v1) or (v1 < 0 < v0):
            fraction = v0 / (v0 - v1)
            clipped.append((x0 + fraction * (x1 - x0), y0 + fraction * (y1 - y0)))
        if v1 <= 0:
            clipped.append((x1, y1))
        x0, y0, v0 = x1, y1, v1
    return clipped


UNIT_CELL = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
EPS = np.finfo(float).eps


def polygon_integrals(polygon, left, right, p_offset, dp):
    """Integrate area and cost via first and second moments of a triangle fan."""
    x0, y0 = polygon[0]
    p0 = p_offset + dp * y0
    area = cost = 0.0
    x1, y1 = polygon[1]
    p1 = p_offset + dp * y1
    for x2, y2 in polygon[2:]:
        triangle = ((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2
        x_mean = (x0 + x1 + x2) / 3
        p2 = p_offset + dp * y2
        p_square_mean = (p0*p0 + p1*p1 + p2*p2 + p0*p1 + p0*p2 + p1*p2) / 6
        cost += triangle * (left * (1 - x_mean) + right * x_mean + p_square_mean)
        area += triangle
        x1, y1, p1 = x2, y2, p2
    return area, cost


def cell_integrals(left, right, p_offset, dp, potentials):
    """Find each site's intersection with one interpolation/density rectangle."""
    # The common quadratic in momentum cancels in comparisons. Using local
    # coordinates keeps the half-planes and moment computations well scaled.
    base = p_offset**2 - potentials
    slope_p = 2 * dp * p_offset
    offset = base + left
    right_offset = base + right
    vertices = np.stack((offset, right_offset, offset + slope_p, right_offset + slope_p))
    # If one competitor wins at all four corners, it wins throughout the cell.
    winners = np.unique(vertices.argmin(axis=1))
    if winners.size == 1:
        winner = winners[0]
        cost = (left[winner] + right[winner]) / 2 + (p_offset[winner] + dp/2)**2 + dp**2/12
        return [(winner, 1.0, cost)]
    # Remove sites dominated on this rectangle by any corner winner. Leave a
    # roundoff margin in this screening step, then clip all remaining candidates.
    keep = np.ones(offset.size, dtype=bool)
    for winner in winners:
        margin = 8 * EPS * (np.abs(vertices) + np.abs(vertices[:, winner, None]))
        keep &= ~np.all(vertices > vertices[:, winner, None] + margin, axis=0)
    indices = np.flatnonzero(keep)
    planes = list(zip(indices.tolist(), offset[keep].tolist(),
                      (right - left)[keep].tolist(), slope_p[keep].tolist()))
    pieces = []
    for site, a, b, c in planes:
        polygon = UNIT_CELL
        for other, u, v, w in planes:
            if other == site:
                continue
            if a == u and b == v and c == w:
                if other < site:
                    break
                continue
            polygon = clip_polygon(polygon, a - u, b - v, c - w)
            if len(polygon) < 3:
                break
        else:
            area, cost = polygon_integrals(polygon, left[site], right[site], p_offset[site], dp)
            if area > 0:
                pieces.append((site, area, cost))
    geometric_mass = math.fsum(piece[1] for piece in pieces)
    if abs(geometric_mass - 1) > 64 * EPS * max(1, len(planes)):
        raise FloatingPointError("Laguerre polygons do not partition a density cell")
    return pieces


class LaguerreIntegral:
    """Evaluate the interpolated SDOT dual and its marginal residual."""

    def __init__(self, theta, p, density, sites, error_budget):
        self.sites = sites
        self.strips = []
        max_width = min(math.pi / 2, math.sqrt(6 * error_budget))
        widths = np.diff(theta)
        self.error = 0.0
        p_widths = np.diff(p)
        for i in np.flatnonzero(density.any(axis=0)):
            j = np.flatnonzero(density[:, i])
            subdivisions = math.ceil(widths[i] / max_width)
            cuts = subdivide(theta[i:i + 2], subdivisions)
            momentum_mass = density[j, i] * p_widths[j]
            widths_j = np.diff(cuts)
            self.error += float(momentum_mass.sum() * np.sum(widths_j**3) / 6)
            self.strips.append((cuts, p[j], p_widths[j], momentum_mass))
        # Reference sites can share a momentum coordinate. On each angular
        # interval, discard sites dominated by another site at the same p.
        self.order = np.argsort(sites.p, kind="stable")
        ordered_p = sites.p[self.order]
        self.group_starts = np.r_[0, np.flatnonzero(np.diff(ordered_p)) + 1]
        self.group_sizes = np.diff(np.r_[self.group_starts, ordered_p.size])

    def __call__(self, potentials):
        if not np.isfinite(potentials).all():
            raise FloatingPointError("non-finite SDOT potentials")
        theta, p = self.sites.theta[self.order], self.sites.p[self.order]
        psi = potentials[self.order]
        mass = np.zeros_like(potentials)
        cost = 0.0
        for cuts, p_lower, dp, momentum_mass in self.strips:
            left = 4 * np.sin((cuts[0] - theta) / 2)**2
            for a, b in zip(cuts[:-1], cuts[1:]):
                right = 4 * np.sin((b - theta) / 2)**2
                endpoints = (left - psi, right - psi)
                dominated = np.zeros(theta.size, dtype=bool)
                indices = np.arange(theta.size)
                for adjusted in endpoints:
                    minima = np.repeat(np.minimum.reduceat(adjusted, self.group_starts), self.group_sizes)
                    winners = np.where(adjusted == minima, indices, theta.size)
                    winners = np.repeat(np.minimum.reduceat(winners, self.group_starts), self.group_sizes)
                    above = np.ones(theta.size, dtype=bool)
                    for angular, values in zip((left, right), endpoints):
                        margin = 16 * EPS * (np.abs(angular) + np.abs(psi))
                        above &= values - values[winners] > margin + margin[winners]
                    dominated |= above
                candidates = np.flatnonzero(~dominated)
                for pl, width, m in zip(p_lower, dp, momentum_mass):
                    cell_mass = m * (b - a)
                    pieces = cell_integrals(left[candidates], right[candidates], pl - p[candidates],
                                            width, psi[candidates])
                    for site, area, value in pieces:
                        mass[self.order[candidates[site]]] += cell_mass * area
                        cost += cell_mass * value
                left = right
        difference = self.sites.mass - mass
        if abs(float(difference.sum())) > 128 * EPS * max(1, math.sqrt(len(mass))):
            raise FloatingPointError("integrated mass differs from the target total")
        return cost, difference


def solve_sdot(theta, p, density, sites, diameter_squared, budget, previous=None):
    """Bound the exact squared SDOT value by an integrated dual and repaired plan."""
    from scipy.optimize import minimize
    from scipy.spatial import cKDTree

    integral = LaguerreIntegral(theta, p, density, sites, budget / 2)
    residual_goal = budget / (2 * diameter_squared)

    potentials = np.zeros_like(sites.mass)
    if previous is not None:
        old_sites, old_potentials = previous
        _, nearest = cKDTree(old_sites.embedded()).query(sites.embedded())
        potentials = old_potentials[nearest].copy()

    class Balanced(Exception):
        pass

    best = None

    def objective(potentials):
        nonlocal best
        cost, gradient = integral(potentials)
        # Either excess or deficit integrates to TV for equal total masses.
        residual = max(float(gradient.clip(min=0).sum()), float(-gradient.clip(max=0).sum()))
        dual = cost + float(gradient @ potentials)
        lower = max(0.0, dual - integral.error)
        upper = cost + integral.error + diameter_squared * residual
        if not (math.isfinite(dual) and math.isfinite(upper) and 0 <= cost and lower <= upper):
            raise FloatingPointError("invalid SDOT cost or interval")
        if best is None or upper - lower < best.upper - best.lower or residual <= residual_goal:
            best = SDOTResult(lower, upper, residual, potentials.copy())
        if residual <= residual_goal:
            raise Balanced
        return -dual, -gradient

    potentials -= potentials[0]
    try:
        result = minimize(objective, potentials, method="L-BFGS-B", jac=True,
                          options={"ftol": 0.0, "gtol": residual_goal / sites.mass.size,
                                   "maxiter": np.iinfo(np.int32).max, "maxfun": np.iinfo(np.int32).max,
                                   "maxls": 40})
    except Balanced:
        return best
    return SDOTResult(best.lower, best.upper, best.residual, best.potentials,
                      f"L-BFGS stopped before reaching the SDOT mass-residual budget ({result.message})")
