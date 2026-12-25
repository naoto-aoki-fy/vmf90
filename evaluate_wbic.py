"""Measure the initial WBIC error against the continuous waterbag."""

import argparse
import csv
from decimal import Decimal, InvalidOperation, Overflow, ROUND_HALF_UP, getcontext
import math
from pathlib import Path
import tempfile
from typing import NamedTuple


ENERGY = 0.65
MAGNETIZATION = 0.95
LAMBDA = 1
TSV_COLUMNS = (
    "vary", "n_theta", "n_p", "p_max", "dtheta", "dp", "w2_theta", "w2_p", "w2",
)


class Rectangle(NamedTuple):
    center_theta: float
    half_width_theta: float
    center_p: float
    half_width_p: float
    density: float


def parse_grid_counts(value):
    """Parse one argument containing one or more integer grid counts."""
    try:
        return [int(count) for count in value.split(",")]
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from error


def geometric_terms(start, stop, ratio_text):
    """Yield the unrounded Decimal terms within an inclusive geometric range."""
    try:
        ratio = Decimal(ratio_text)
    except InvalidOperation as error:
        raise ValueError("range RATIO must be finite and positive") from error
    if not ratio.is_finite() or ratio <= 0:
        raise ValueError("range RATIO must be finite and positive")
    if ratio == 1:
        raise ValueError("range RATIO must not equal 1")
    if start < stop and ratio < 1:
        raise ValueError("range RATIO must be greater than 1 for an ascending range")
    if start > stop and ratio > 1:
        raise ValueError("range RATIO must be less than 1 for a descending range")

    lower, upper = sorted((start, stop))
    term = Decimal(start)
    ratio_digits = len(ratio.as_tuple().digits)
    context = getcontext().copy()
    context.prec = len(term.as_tuple().digits)
    context.traps[Overflow] = False  # An overflowing term is beyond the range.
    while lower <= term <= upper:
        yield term
        # Allow enough digits for an exact product before checking the bounds.
        context.prec += ratio_digits
        term = context.multiply(term, ratio)


def geometric_candidates(start, stop, ratio_text):
    """Expand a geometric range of grid counts."""
    if start < 2 or stop < 1:
        raise ValueError("geometric range START must be at least 2 and STOP must be positive")
    return [
        int(term.to_integral_value(rounding=ROUND_HALF_UP))
        for term in geometric_terms(start, stop, ratio_text)
    ]


def grid_candidates(values, bounds, *, geometric=False):
    """Expand an inclusive range or return the explicit list."""
    if bounds is None:
        return values
    try:
        start, stop = map(int, bounds[:2])
    except ValueError as error:
        raise ValueError("range START and STOP must be integers") from error
    if geometric:
        return geometric_candidates(start, stop, bounds[2])
    try:
        step = int(bounds[2])
    except ValueError as error:
        raise ValueError("range STEP must be an integer") from error
    if step == 0 or (stop - start) * step < 0:
        raise ValueError("range STEP must be nonzero and point from START toward STOP")
    return range(start, stop + (1 if step > 0 else -1), step)


def evaluation_conditions(n_theta, n_p):
    """Yield the shared baseline followed by one-at-a-time variations."""
    theta_counts = dict.fromkeys(reversed(n_theta))
    p_counts = dict.fromkeys(reversed(n_p))
    if min(theta_counts) < 2 or min(p_counts) < 2:
        raise ValueError("--n-theta and --n-p candidates must each be at least 2")

    theta_iter = iter(theta_counts)
    p_iter = iter(p_counts)
    base_theta, base_p = next(theta_iter), next(p_iter)
    yield "baseline", base_theta, base_p
    for count in theta_iter:
        yield "n-theta", count, base_p
    for count in p_iter:
        yield "n-p", base_theta, count


def cell_rectangle(f, p_max):
    """Reconstruct and normalize the uniform rectangle on the solver grid."""
    import numpy as np

    density = float(f.max())
    if not math.isfinite(density) or density <= 0.0 or f.min() < 0.0:
        raise ValueError("WBIC density must be finite, nonnegative, and nonempty")
    occupied = f > 0.0
    theta_indices = np.flatnonzero(occupied.any(axis=0))
    p_indices = np.flatnonzero(occupied.any(axis=1))
    cell_count = int(np.count_nonzero(occupied))
    if cell_count != len(theta_indices) * len(p_indices):
        raise ValueError("WBIC support must be rectangular")
    if np.count_nonzero(f == density) != cell_count:
        raise ValueError("WBIC density must be constant on its support")
    if int(p_indices[-1]) - int(p_indices[0]) + 1 != len(p_indices):
        raise ValueError("WBIC momentum support must be contiguous")

    n_p, n_theta = f.shape
    dtheta = math.tau / n_theta
    dp = (2.0 * p_max) / (n_p - 1)
    half_width_theta = len(theta_indices) * (dtheta / 2.0)
    if len(theta_indices) == n_theta:
        center_theta = 0.0
    else:
        # The sole gap in the occupied cyclic indices separates the two ends.
        gaps = np.diff(theta_indices, append=theta_indices[0] + n_theta)
        cuts = np.flatnonzero(gaps > 1)
        if len(cuts) != 1:
            raise ValueError("WBIC angular support must be contiguous on the circle")
        cut = int(cuts[0])
        first = int(theta_indices[(cut + 1) % len(theta_indices)])
        last = int(theta_indices[cut])
        if last < first:
            last += n_theta
        # Compute the midpoint in cell units to preserve exact symmetry.
        center_theta = math.remainder((first + last - n_theta) * (dtheta / 2.0), math.tau)

    lower_p = max(-p_max, (int(p_indices[0]) - n_p / 2.0) * dp)
    upper_p = min(p_max, (int(p_indices[-1]) + 1 - n_p / 2.0) * dp)
    center_p = (lower_p + upper_p) / 2.0
    half_width_p = (upper_p - lower_p) / 2.0
    # The constant original density cancels when dividing by the clipped mass.
    normalized_density = 1.0 / (4.0 * half_width_theta * half_width_p)
    return Rectangle(center_theta, half_width_theta, center_p, half_width_p, normalized_density)


def angular_mean_cost(center, delta):
    """Average the angular cost for displacement center + delta*t, t in [-1, 1]."""
    if abs(delta) < 0.1:
        x2 = delta * delta
        # Evaluate 1 - sinc(delta) directly near zero.
        one_minus_sinc = x2 * (
            1 / 6 - x2 * (1 / 120 - x2 * (1 / 5040 - x2 * (1 / 362880 - x2 / 39916800)))
        )
    else:
        one_minus_sinc = 1.0 - math.sin(delta) / delta
    # 2 * (1 - cos(center)) is also ill-conditioned near zero.
    return 4.0 * math.sin(center / 2.0)**2 + 2.0 * math.cos(center) * one_minus_sinc


def wasserstein_distances(rectangle, a, b):
    """Return the angular, momentum, and combined W2 distances."""
    w2_theta = math.sqrt(angular_mean_cost(rectangle.center_theta, rectangle.half_width_theta - a))
    w2_p = math.hypot(rectangle.center_p, (rectangle.half_width_p - b) / math.sqrt(3.0))
    return w2_theta, w2_p, math.hypot(w2_theta, math.sqrt(LAMBDA) * w2_p)


def marginal_distance(edges, masses, half_width, *, angular=False):
    """Integrate the displacement cost over the marginal's inverse CDF."""
    occupied = masses > 0.0
    probabilities = masses[occupied] / masses.sum()
    lower, upper = edges[:-1][occupied], edges[1:][occupied]
    # Each occupied cell maps its CDF interval linearly onto its full width.
    # The reference inverse CDF is half_width * (2*u - 1).
    u_mid = probabilities.cumsum() - probabilities / 2.0
    centers = (lower + upper) / 2.0 - half_width * (2.0 * u_mid - 1.0)
    deltas = (upper - lower) / 2.0 - half_width * probabilities
    if angular:
        cost = math.fsum(
            weight * angular_mean_cost(center, delta)
            for weight, center, delta in zip(probabilities, centers, deltas)
        )
    else:
        cost = probabilities @ (centers**2 + deltas**2 / 3.0)
    return math.sqrt(cost)


def cell_average_distances(rho, phi, p_max, a, b):
    """Reconstruct piecewise-constant marginals from the solver's cell masses."""
    import numpy as np

    from run_wbic import cell_edges

    dtheta = math.tau / rho.size
    dp = 2.0 * p_max / (phi.size - 1)
    theta_edges = cell_edges(rho.size, dtheta, math.pi, periodic=True)
    p_edges = cell_edges(phi.size, dp, p_max)
    # Split the periodic cell at -pi across both ends of the angular domain.
    seam = rho[0] / 2.0
    theta_masses = np.concatenate(([seam], rho[1:], [seam])) * dtheta
    # Momentum endpoint cells are half as wide but still carry phi[j] * dp.
    w2_theta = marginal_distance(theta_edges, theta_masses, a, angular=True)
    w2_p = marginal_distance(p_edges, phi * dp, b)
    return w2_theta, w2_p, math.hypot(w2_theta, math.sqrt(LAMBDA) * w2_p)


def evaluate_condition(n_theta, n_p, p_max, a, b, *, sampling="cell-average"):
    """Generate and inspect one initial distribution without advancing it."""
    from hmf import HMF
    from run_wbic import set_waterbag

    # The solver requires a positive time step even for initialization only.
    with HMF(n_theta, n_p, p_max, dt=1.0, n_steps=1) as sim:
        set_waterbag(sim, a, b, sampling=sampling)
        if sampling == "point":
            distances = wasserstein_distances(cell_rectangle(sim.get_f(), p_max), a, b)
        else:
            distances = cell_average_distances(sim.get_rho(), sim.get_phi(), p_max, a, b)
    return (
        n_theta, n_p, p_max, math.tau / n_theta, 2.0 * p_max / (n_p - 1),
        *distances,
    )


def write_results(output, rows):
    """Replace the destination only after writing a complete TSV."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            writer.writerow(TSV_COLUMNS)
            writer.writerows(rows)
        temporary_path.replace(output)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv=None):
    from hmf import HMFError
    from run_wbic import add_sampling_argument, wbic_half_widths

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Grid count examples:
  --n-theta 8,16,32
  --n-theta-range 8 32 8
  --n-theta-range 8 64 2 --n-theta-geometric
  --n-p-range 64 8 0.5 --n-p-geometric
  --n-p-range 8 61 1.5 --n-p-geometric
""",
    )
    for direction in ("theta", "p"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--n-{direction}", type=parse_grid_counts, metavar="N[,N,...]",
                           help="comma-separated grid counts, with the baseline last")
        group.add_argument(f"--n-{direction}-range", nargs=3,
                           metavar=("START", "STOP", "STEP_OR_RATIO"),
                           help="inclusive grid count range, with an integer step by default")
        parser.add_argument(f"--n-{direction}-geometric", action="store_true",
                            help=f"use a geometric ratio for --n-{direction}-range")
    parser.add_argument("--p-max", type=float, required=True, help="momentum domain half-width")
    add_sampling_argument(parser)
    parser.add_argument(
        "--output", type=Path,
        help="destination TSV file (default: evaluate_cell_average.csv or evaluate_point.csv)",
    )
    args = parser.parse_args(argv)
    if args.n_theta_geometric and args.n_theta_range is None:
        parser.error("--n-theta-geometric requires --n-theta-range")
    if args.n_p_geometric and args.n_p_range is None:
        parser.error("--n-p-geometric requires --n-p-range")

    try:
        if not math.isfinite(args.p_max) or args.p_max <= 0.0:
            raise ValueError("--p-max must be finite and positive")
        theta_counts = grid_candidates(args.n_theta, args.n_theta_range, geometric=args.n_theta_geometric)
        p_counts = grid_candidates(args.n_p, args.n_p_range, geometric=args.n_p_geometric)
        a, b = wbic_half_widths(ENERGY, MAGNETIZATION, args.p_max)
        rows = []
        for vary, n_theta, n_p in evaluation_conditions(theta_counts, p_counts):
            try:
                result = evaluate_condition(n_theta, n_p, args.p_max, a, b, sampling=args.sampling)
            except (ValueError, HMFError, MemoryError, FloatingPointError) as error:
                raise ValueError(f"N_theta={n_theta}, N_p={n_p}: {error}") from error
            rows.append((vary, *result))
        output = args.output or Path(f"evaluate_{args.sampling.replace('-', '_')}.csv")
        write_results(output, rows)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
