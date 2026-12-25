"""Stream HMF observables from a waterbag initial condition."""

import argparse
from itertools import count
import math
import time

import numpy as np

from hmf import HMF


def add_sampling_argument(parser):
    parser.add_argument(
        "--sampling", choices=("cell-average", "point"), default="cell-average",
        help="use cell overlap by default (cell-average). Use point for the previous "
             "grid-point classification",
    )


def wbic_half_widths(e, m0, p_max):
    """Return the angular and momentum half-widths of the waterbag."""
    if not 0.0 <= m0 <= 1.0:
        raise ValueError("--m0 must be in [0, 1]")
    if not math.isfinite(e):
        raise ValueError("--e must be finite")
    kinetic = e - (1.0 - m0**2) / 2.0
    if kinetic < 0.0:
        raise ValueError("--e is below the minimum energy for --m0")
    b = math.sqrt(6.0 * kinetic)
    if b > p_max:
        raise ValueError("the waterbag exceeds the momentum domain (--p-max)")

    if m0 == 0.0:
        return math.pi, b
    if m0 == 1.0:
        return 0.0, b

    lo, hi = 0.0, math.pi
    for _ in range(53):
        mid = (lo + hi) / 2.0
        sinc = math.sin(mid) / mid
        if sinc == m0:
            return mid, b
        if sinc > m0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0, b


def cell_edges(count, spacing, half_domain, *, periodic=False):
    """Return cell edges within the domain, cutting the seam cell in two."""
    segments = count + int(periodic)
    interior = (np.arange(1, segments) - segments / 2) * spacing
    return np.concatenate(([-half_domain], interior, [half_domain]))


def cell_occupancy(edges, half_width, spacing):
    """Return the fraction of a full grid spacing occupied in each interval."""
    lower, upper = edges[:-1], edges[1:]
    if half_width == 0.0:
        # The zero-width limit shares its mass across any cells touching the origin.
        contains_origin = (lower <= 0.0) & (upper >= 0.0)
        return contains_origin / np.count_nonzero(contains_origin)
    overlap = np.minimum(upper, half_width) - np.maximum(lower, -half_width)
    return np.maximum(overlap, 0.0) / spacing


def set_waterbag(sim, a, b, *, sampling="cell-average"):
    """Initialize and normalize the waterbag on the solver grid."""
    theta, p = sim.grid()
    if sampling == "point":
        in_theta = np.abs(theta) <= a
        in_p = np.abs(p) <= b
        if not in_theta.any() or not in_p.any():
            raise ValueError("the waterbag contains no grid points")
        f = in_p[:, None] & in_theta
    elif sampling == "cell-average":
        p_max = -p[0]
        dtheta = math.tau / theta.size
        dp = 2.0 * p_max / (p.size - 1)
        theta_fraction = cell_occupancy(
            cell_edges(theta.size, dtheta, math.pi, periodic=True), a, dtheta,
        )
        # The two pieces at the ends belong to the same periodic cell.
        theta_fraction[0] += theta_fraction[-1]
        p_fraction = cell_occupancy(cell_edges(p.size, dp, p_max), b, dp)
        f = np.outer(p_fraction, theta_fraction[:-1])
    else:
        raise ValueError("sampling must be 'cell-average' or 'point'")
    sim.set_f(f, normalization="auto")


def update_angles(mx, my, angle, unwrapped):
    """Measure magnetization and track its angle through the principal branch cut."""
    magnetization = math.hypot(mx, my)
    if magnetization <= 1e-12:
        return magnetization, angle, unwrapped
    current = math.atan2(my, mx)
    unwrapped += math.remainder(current - angle, math.tau)
    return magnetization, current, unwrapped


def observations(sim, output_steps):
    """Yield the initial row and each output step from an initialized solver."""
    start = time.perf_counter()
    angle = unwrapped = 0.0
    for step in count():
        emit = step % output_steps == 0
        if emit:
            obs = sim.observables()
            mx, my = obs.mx, obs.my
        else:
            mx, my = sim.get_magnetization()
        magnetization, angle, unwrapped = update_angles(mx, my, angle, unwrapped)
        if emit:
            yield (obs.time, time.perf_counter() - start, obs.energy,
                   magnetization, angle, unwrapped)
        sim.advance()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-theta", type=int, required=True, help="number of angular grid points")
    parser.add_argument("--n-p", type=int, required=True, help="number of momentum grid points")
    parser.add_argument("--p-max", type=float, required=True, help="momentum domain half-width")
    parser.add_argument("--e", type=float, required=True, help="initial energy")
    parser.add_argument("--m0", type=float, required=True, help="initial magnetization")
    parser.add_argument("--dt", type=float, required=True, help="integration time step")
    parser.add_argument("--output-steps", type=int, required=True, help="steps between output rows")
    add_sampling_argument(parser)
    args = parser.parse_args(argv)

    try:
        if args.n_theta < 2 or args.n_p < 2:
            raise ValueError("--n-theta and --n-p must each be at least 2")
        if not math.isfinite(args.p_max) or args.p_max <= 0.0:
            raise ValueError("--p-max must be finite and positive")
        if not math.isfinite(args.dt) or args.dt <= 0.0:
            raise ValueError("--dt must be finite and positive")
        if args.output_steps < 1:
            raise ValueError("--output-steps must be positive")
        a, b = wbic_half_widths(args.e, args.m0, args.p_max)

        with HMF(args.n_theta, args.n_p, args.p_max, args.dt, n_steps=1) as sim:
            set_waterbag(sim, a, b, sampling=args.sampling)
            print("time", "wall_time_s", "energy", "magnetization", "angle_rad",
                  "angle_unwrapped_rad", sep="\t", flush=True)
            for row in observations(sim, args.output_steps):
                print(*row, sep="\t", flush=True)
    except ValueError as error:
        parser.error(str(error))
    except KeyboardInterrupt:
        return


if __name__ == "__main__":
    main()
