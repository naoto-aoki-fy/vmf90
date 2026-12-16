"""Discrete waterbags and paired, constrained random density perturbations."""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial.legendre import legvander

MASTER_SEED = 20261216
STREAMS = {"pilot": 0, "main": 1, "statistics": 2}
MX, ENERGY = 0.95, 0.65
KINETIC = ENERGY - (1 - MX**2) / 2
TARGETS = {"mass": 1., "momentum": 0., "en_kin": KINETIC, "Mx": MX, "My": 0., "energy": ENERGY}
TOLERANCE = 1e-10


def angular_width():
    left, right = 0., np.pi
    for _ in range(54):
        mid = (left + right) / 2
        if np.sinc(mid / np.pi) > MX:
            left = mid
        else:
            right = mid
    return (left + right) / 2


A, B = angular_width(), np.sqrt(6 * KINETIC)


def stream(name, *indices):
    sequence = np.random.SeedSequence(MASTER_SEED, spawn_key=(STREAMS[name], *indices))
    return np.random.Generator(np.random.PCG64(sequence))


@dataclass(frozen=True)
class Grid:
    nx: int
    nv: int
    pmax: float

    @cached_property
    def theta(self):
        return -np.pi + self.dx * np.arange(self.nx)

    @cached_property
    def p(self):
        return -self.pmax + self.dp * np.arange(self.nv)

    @property
    def dx(self):
        return (2 * np.pi) / self.nx

    @property
    def dp(self):
        return (2 * self.pmax) / (self.nv - 1)

    @property
    def cell(self):
        return self.dx * self.dp

    @cached_property
    def ix(self):
        return np.flatnonzero(abs(self.theta) < A)

    @cached_property
    def ip(self):
        return np.flatnonzero(abs(self.p) < B)

    @property
    def support(self):
        return np.ix_(self.ip, self.ix)


def moments(grid, f):
    mass = np.sum(f) * grid.cell
    rho, momentum_density = f.sum(axis=0), f.sum(axis=1)
    kinetic = np.dot(momentum_density, grid.p**2) * grid.cell / 2
    mx = np.dot(rho, np.cos(grid.theta)) * grid.cell
    my = np.dot(rho, np.sin(grid.theta)) * grid.cell
    return dict(mass=float(mass), momentum=float(np.dot(momentum_density, grid.p) * grid.cell),
                en_kin=float(kinetic), Mx=float(mx), My=float(my),
                energy=float(kinetic + (1 - mx**2 - my**2) / 2),
                I2=float(np.sum(f**2) * grid.cell), I3=float(np.sum(f**3) * grid.cell))


def verify(observables):
    errors = {key: abs(float(observables[key]) - value) for key, value in TARGETS.items()}
    if any(not np.isfinite(error) or error > TOLERANCE for error in errors.values()):
        raise ValueError(f"Initial constraint errors: {errors}")
    return errors


def edge_weights(values, target):
    """Give both edge points one common weight and hold each interior weight at one."""
    if len(values) < 3:
        raise ValueError("Too few interior grid sites for moment correction")
    weight = (target * (len(values) - 2) - values[1:-1].sum()) / (
        values[0] + values[-1] - 2 * target
    )
    if not np.isfinite(weight) or weight <= 0:
        raise ValueError(f"Invalid edge weight {weight}")
    weights = np.ones_like(values)
    weights[[0, -1]] = weight
    return weights


class Reference:
    def __init__(self, grid):
        self.grid = grid
        theta, p = grid.theta[grid.ix], grid.p[grid.ip]
        wx = edge_weights(np.cos(theta), MX)
        wp = edge_weights(p**2 / 2, KINETIC)
        uncorrected = np.zeros((grid.nv, grid.nx))
        uncorrected[grid.support] = 1 / (len(theta) * len(p) * grid.cell)
        self.f = np.zeros_like(uncorrected)
        self.f[grid.support] = wp[:, None] * wx / (wp.sum() * wx.sum() * grid.cell)
        self.correction = {
            "uncorrected_normalized": moments(grid, uncorrected),
            "uncorrected_continuum_height_mass": len(theta) * len(p) * grid.cell / (4 * A * B),
            "corrected": moments(grid, self.f),
            "angular_edge_weight": float(wx[0]), "momentum_edge_weight": float(wp[0]),
            "L1_change": float(np.sum(abs(self.f - uncorrected)) * grid.cell),
        }
        verify(self.correction["corrected"])
        angle, momentum = np.meshgrid(theta, p)
        constraints = np.column_stack([
            np.ones(angle.size), momentum.ravel(), momentum.ravel()**2,
            np.cos(angle).ravel(), np.sin(angle).ravel(),
        ])
        self.sqrt_weights = np.sqrt(self.f[grid.support].ravel() * grid.cell)
        self.q, r = np.linalg.qr(constraints * self.sqrt_weights[:, None])
        if np.linalg.matrix_rank(r) != len(TARGETS) - 1:
            raise ValueError("Moment constraints are rank deficient")

    def basis(self, modes):
        x = legvander(self.grid.theta[self.grid.ix] / A, max(m for m, _ in modes))
        y = legvander(self.grid.p[self.grid.ip] / B, max(n for _, n in modes))
        return np.array([(y[:, n, None] * x[:, m] * np.sqrt((2*m + 1)*(2*n + 1))).ravel()
                         for m, n in modes]).T

    def project(self, basis, coefficients):
        weighted = self.sqrt_weights * (basis @ coefficients)
        projected = weighted - self.q @ (self.q.T @ weighted)
        normalized = projected / np.linalg.norm(projected)
        return normalized / self.sqrt_weights

    def density(self, epsilon, pattern=None):
        f = self.f.copy()
        if pattern is not None:
            f[self.grid.support] *= 1 + epsilon * pattern.reshape(len(self.grid.ip), len(self.grid.ix))
        observables = moments(self.grid, f)
        verify(observables)
        if np.any(f < 0):
            raise ValueError("Negative initial density")
        return f, observables


def modes_for(limit):
    return [(m, degree - m) for degree in range(1, limit + 1) for m in range(degree + 1)]


def seed_table(phase, count, limit, grids, max_amplitude):
    """Accept a candidate only when it is valid on every grid in the study."""
    references = [Reference(grid) for grid in grids]
    modes = modes_for(limit)
    bases = [reference.basis(modes) for reference in references]
    accepted, rejected = [], []
    for seed in range(count):
        random = stream(phase, limit, seed)
        for attempt in range(1000):
            coefficients = random.standard_normal(len(modes))
            minima = [float(ref.project(basis, coefficients).min()) for ref, basis in zip(references, bases)]
            if min(minima) * max_amplitude >= -1:
                accepted.append(dict(seed=seed, attempt=attempt, coefficients=coefficients.tolist()))
                break
            rejected.append(dict(seed=seed, attempt=attempt, minima=minima))
        else:
            raise ValueError(f"No nonnegative candidate for {phase} seed {seed}")
    return dict(phase=phase, limit=limit, max_amplitude=max_amplitude, master_seed=MASTER_SEED,
                modes=modes, accepted=accepted, rejected=rejected)


def make_initial(path, grid, epsilon, modes, coefficients):
    reference = Reference(grid)
    details = dict(correction=reference.correction)
    if epsilon:
        basis = reference.basis(modes)
        pattern = reference.project(basis, np.asarray(coefficients))
        weighted_basis = basis * reference.sqrt_weights[:, None]
        actual = epsilon * pattern
        details.update(
            max_relative_deviation=float(max(abs(actual))),
            effective_rms=float(np.linalg.norm(actual * reference.sqrt_weights)),
            coefficients=coefficients,
            weighted_mode_overlaps_before=(
                weighted_basis.T @ (weighted_basis @ coefficients)).tolist(),
            weighted_mode_overlaps_after=(weighted_basis.T @ (reference.sqrt_weights * pattern)).tolist(),
        )
    else:
        pattern = None
        details.update(max_relative_deviation=0., effective_rms=0.)
    f, details["observables"] = reference.density(epsilon, pattern)
    with h5py.File(Path(path), "w") as h5:
        h5.create_dataset("/f", data=f, dtype="float64")
    return details
