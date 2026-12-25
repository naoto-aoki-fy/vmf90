"""Measure the initial WBIC error against the continuous waterbag."""

import argparse
import csv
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


def grid_candidates(values, bounds):
    """Expand an inclusive range or return the explicit list."""
    if bounds is None:
        return values
    start, stop, step = bounds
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


def wasserstein_distances(rectangle, a, b):
    """Return the angular, momentum, and combined W2 distances."""
    center = rectangle.center_theta
    delta = rectangle.half_width_theta - a
    if abs(delta) < 0.1:
        x2 = delta * delta
        # Evaluate 1 - sinc(delta) directly near zero.
        one_minus_sinc = x2 * (
            1 / 6 - x2 * (1 / 120 - x2 * (1 / 5040 - x2 * (1 / 362880 - x2 / 39916800)))
        )
    else:
        one_minus_sinc = 1.0 - math.sin(delta) / delta
    # 2 * (1 - cos(center)) is also ill-conditioned near zero.
    w2_theta = math.sqrt(4.0 * math.sin(center / 2.0)**2
                         + 2.0 * math.cos(center) * one_minus_sinc)
    w2_p = math.hypot(rectangle.center_p, (rectangle.half_width_p - b) / math.sqrt(3.0))
    return w2_theta, w2_p, math.hypot(w2_theta, math.sqrt(LAMBDA) * w2_p)


def evaluate_condition(n_theta, n_p, p_max, a, b):
    """Generate and inspect one initial distribution without advancing it."""
    from hmf import HMF
    from run_wbic import set_waterbag

    # The solver requires a positive time step even for initialization only.
    with HMF(n_theta, n_p, p_max, dt=1.0, n_steps=1) as sim:
        set_waterbag(sim, a, b)
        f = sim.get_f()
    rectangle = cell_rectangle(f, p_max)
    return (
        n_theta, n_p, p_max, math.tau / n_theta, 2.0 * p_max / (n_p - 1),
        *wasserstein_distances(rectangle, a, b),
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
    from run_wbic import wbic_half_widths

    parser = argparse.ArgumentParser(description=__doc__)
    for direction in ("theta", "p"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--n-{direction}", type=int, nargs="+", metavar="N",
                           help="grid counts, with the baseline last")
        group.add_argument(f"--n-{direction}-range", type=int, nargs=3,
                           metavar=("START", "STOP", "STEP"),
                           help="inclusive grid count range, with the baseline last")
    parser.add_argument("--p-max", type=float, required=True, help="momentum domain half-width")
    parser.add_argument("--output", type=Path, required=True, help="destination TSV file")
    args = parser.parse_args(argv)

    try:
        if not math.isfinite(args.p_max) or args.p_max <= 0.0:
            raise ValueError("--p-max must be finite and positive")
        a, b = wbic_half_widths(ENERGY, MAGNETIZATION, args.p_max)
        theta_counts = grid_candidates(args.n_theta, args.n_theta_range)
        p_counts = grid_candidates(args.n_p, args.n_p_range)
        rows = []
        for vary, n_theta, n_p in evaluation_conditions(theta_counts, p_counts):
            try:
                result = evaluate_condition(n_theta, n_p, args.p_max, a, b)
            except (ValueError, HMFError, MemoryError, FloatingPointError) as error:
                raise ValueError(f"N_theta={n_theta}, N_p={n_p}: {error}") from error
            rows.append((vary, *result))
        write_results(args.output, rows)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
