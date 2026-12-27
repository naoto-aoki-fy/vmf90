"""Compare evolved WBIC distributions with accuracy-bounded joint W2 distances."""

import argparse
import csv
from dataclasses import dataclass
from fractions import Fraction
import math
from pathlib import Path
import shutil
import subprocess
from time import perf_counter

import numpy as np

from convergence_ot import EPS, reference_sites, solve_sdot
from plot_wbic import render_chart
from run_convergence import GRID_COUNTS, MANIFEST, MANIFEST_COLUMNS, SERIES, log, write_tsv
from run_wbic import cell_edges


DEFAULT_OT_RTOL = 0.05
PLOTS = {
    "dt": ("dt", "Time step Δt"),
    "n_theta": ("theta", "Angular grid points Nθ"),
    "n_p": ("p", "Momentum grid points Nₚ"),
    "p_max": ("pmax", "Momentum half-domain pₘₐₓ"),
}
RESULT_COLUMNS = (
    *MANIFEST_COLUMNS, "reference_file", "is_reference", "w2", "w2_lower", "w2_upper",
    "relative_error_bound", "uncorrected_mass", "negative_mass", "center_cost_lower",
    "center_cost_upper", "vertex_cost_lower", "vertex_cost_upper", "ot_refine", "ot_stages",
    "interval_ot_refine", "mass_residual", "solve_seconds", "ot_rtol", "converged", "status",
)


@dataclass(frozen=True)
class Grid:
    n_theta: int
    n_p: int
    p_max: float

    @property
    def dtheta(self):
        return math.tau / self.n_theta

    @property
    def dp(self):
        return 2.0 * self.p_max / (self.n_p - 1)

    @property
    def theta_edges(self):
        # Keep the seam cell whole by starting the period at its left edge.
        cuts = cell_edges(self.n_theta, self.dtheta, math.pi, periodic=True)[1:-1]
        return np.r_[cuts[-1] - math.tau, cuts]

    @property
    def p_edges(self):
        return cell_edges(self.n_p, self.dp, self.p_max)


@dataclass
class Distribution:
    grid: Grid
    theta: np.ndarray
    p: np.ndarray
    heights: np.ndarray
    density: np.ndarray
    uncorrected_mass: float
    negative_mass: float


class ComparisonError(ValueError):
    """An input distribution could not be loaded for comparison."""


def read_manifest(directory):
    with (directory / MANIFEST).open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if not set(MANIFEST_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("input is missing convergence manifest columns")
        series = {name: [] for name in SERIES}
        files = set()
        for row in reader:
            if any(row.get(name) is None for name in MANIFEST_COLUMNS):
                raise ValueError(f"incomplete manifest line {reader.line_num}")
            filename = row["file"]
            memberships = row["series"].split(",")
            if Path(filename).name != filename or not filename or filename in files:
                raise ValueError(f"invalid or duplicate NPZ filename on manifest line {reader.line_num}")
            if len(set(memberships)) != len(memberships) or not set(memberships) <= series.keys():
                raise ValueError(f"invalid series on manifest line {reader.line_num}")
            files.add(filename)
            for name in SERIES:
                row[name] = int(row[name]) if name in GRID_COUNTS else float(row[name])
                if row[name] <= 0 or (name not in GRID_COUNTS and not math.isfinite(row[name])):
                    raise ValueError(f"invalid {name} on manifest line {reader.line_num}")
            if min(row["n_theta"], row["n_p"]) < 2:
                raise ValueError(f"invalid grid on manifest line {reader.line_num}")
            for name in memberships:
                series[name].append(row)
    if any(not rows for rows in series.values()):
        raise ValueError("manifest must contain all four convergence series")
    return series


def reconstruct(f, grid):
    """Preserve the solver sample masses while reconstructing cell densities."""
    f = np.asarray(f, dtype=np.float64)
    if f.shape != (grid.n_p, grid.n_theta) or not np.isfinite(f).all():
        raise ValueError("the saved distribution must be finite and match the manifest grid")
    cell_scale = grid.dtheta * grid.dp
    heights = np.maximum(f, 0.0)
    peak = heights.max()
    if peak <= 0:
        raise ValueError("the distribution must have positive clipped mass")
    with np.errstate(over="raise", invalid="raise"):
        total = float(f.sum()) * cell_scale
        negative = float(np.maximum(-f, 0.0).sum()) * cell_scale
    if not math.isfinite(total) or not math.isfinite(negative):
        raise FloatingPointError("distribution mass diagnostics are outside the floating-point range")
    _, exponent = math.frexp(peak)
    np.ldexp(heights, -exponent, out=heights)
    if np.any((f > 0) & (heights == 0)):
        raise FloatingPointError("density underflow during reconstruction")
    heights[[0, -1]] *= 2.0
    theta, p = grid.theta_edges, grid.p_edges
    dt, dp = np.diff(theta), np.diff(p)
    if not (np.all(dt > 0) and np.all(dp > 0)):
        raise FloatingPointError("invalid continuous grid spacing")
    integral = float((heights @ dt) @ dp)
    if not math.isfinite(integral) or integral <= 0:
        raise FloatingPointError("invalid density normalization")
    density = heights / integral
    if not np.isfinite(density).all() or np.any((heights > 0) & (density == 0)):
        raise FloatingPointError("density outside the floating-point range")
    return Distribution(grid, theta, p, heights, density, total, negative)


def load_distribution(directory, row):
    grid = Grid(row["n_theta"], row["n_p"], row["p_max"])
    try:
        with np.load(directory / row["file"], allow_pickle=False) as data:
            return reconstruct(data["f"], grid)
    except (OSError, ValueError, KeyError) as error:
        raise ComparisonError(f'{row["file"]}: {error}') from error


def partition_indices(a, b):
    """Locate each common interval in both partitions, using exact grid edges."""
    cuts = sorted(set(a) | set(b))
    # An index outside the original partition refers to a zero-density cell.
    maps = []
    for edges in (a, b):
        index = 0
        for cut in cuts[:-1]:
            while index < len(edges) and cut >= edges[index]:
                index += 1
            maps.append(index - 1 if index < len(edges) else -1)
    count = len(cuts) - 1
    return np.array(maps[:count]), np.array(maps[count:])


def identical(source, reference):
    if source is reference:
        return True
    a, b = source.heights, reference.heights
    if source.grid != reference.grid:
        # Express theta in units of pi on the common [-pi, pi] period and p
        # in units of its saved endpoint. Exact edges avoid spurious slivers.
        def angular(grid):
            n = grid.n_theta
            return [-1, *(Fraction(2*i + 1 - n, n) for i in range(n)), 1]

        def momentum(grid):
            n = grid.n_p - 1
            extent = Fraction(grid.p_max)
            return [-extent, *(extent * Fraction(2*i + 1 - n, n) for i in range(n)), extent]

        ia, ib = partition_indices(angular(source.grid), angular(reference.grid))
        ja, jb = partition_indices(momentum(source.grid), momentum(reference.grid))
        a = np.pad(a, ((0, 1), (0, 0)))[np.ix_(ja, ia % a.shape[1])]
        b = np.pad(b, ((0, 1), (0, 0)))[np.ix_(jb, ib % b.shape[1])]

    a_peak, b_peak = float(a.max()), float(b.max())
    if a_peak == b_peak:
        return np.array_equal(a, b)
    if not np.array_equal(a * b_peak, b * a_peak):
        return False
    # Verify proportionality exactly when rounded cross products agree.
    ratio = Fraction(a_peak) / Fraction(b_peak)
    pairs = np.unique(np.column_stack((a.ravel(), b.ravel())), axis=0)
    return all(Fraction(float(x)) == ratio * Fraction(float(y)) for x, y in pairs)


def failure_reason(error):
    if isinstance(error, MemoryError):
        return f"out of memory: {error}" if str(error) else "out of memory"
    return f"SDOT error: {error}"


def transport(source, reference, rtol=DEFAULT_OT_RTOL, *, refinement=1, on_progress=None):
    """Refine the reference grid until the continuous-distance interval suffices."""
    started = perf_counter()
    result = dict(w2=None, ot_rtol=rtol, ot_stages=0, converged=False)
    previous_center = previous_vertex = None
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if identical(source, reference):
                return dict(result, w2=0.0, w2_lower=0.0, w2_upper=0.0, relative_error_bound=0.0,
                            mass_residual=0.0, converged=True, status="identical distributions",
                            solve_seconds=perf_counter() - started)
            span = max(source.p[-1], reference.p[-1]) - min(source.p[0], reference.p[0])
            diameter_squared = 4 + span**2
            while True:
                stage_started = perf_counter()
                result.update(ot_stages=result["ot_stages"] + 1, ot_refine=refinement)
                centers, vertices, correction, excluded_bound = reference_sites(
                    reference.theta, reference.p, reference.density, refinement)
                budget = correction / 4
                if not math.isfinite(budget) or budget <= EPS * diameter_squared:
                    raise FloatingPointError("SDOT error budget is below floating-point resolution")
                args = source.theta, source.p, source.density
                center = solve_sdot(*args, centers, diameter_squared, budget, previous_center)
                vertex = solve_sdot(*args, vertices, diameter_squared, budget, previous_vertex)
                for interval in (center, vertex):
                    if not (0 <= interval.lower <= interval.upper < math.inf
                            and 0 <= interval.residual < math.inf):
                        raise FloatingPointError("invalid SDOT cost interval or mass residual")

                lower_squared = vertex.lower - 2 * correction
                upper_squared = center.upper + correction
                if excluded_bound > 0:
                    span_upper = math.nextafter(span, math.inf)
                    span_squared_upper = math.nextafter(span_upper * span_upper, math.inf)
                    diameter_squared_upper = math.nextafter(4 + span_squared_upper, math.inf)
                    excluded_cost = math.nextafter(diameter_squared_upper * excluded_bound, math.inf)
                    lower_squared = math.nextafter(lower_squared, -math.inf) - excluded_cost
                    upper_squared = math.nextafter(upper_squared, math.inf) + excluded_cost
                    lower_squared = math.nextafter(lower_squared, -math.inf)
                    upper_squared = math.nextafter(upper_squared, math.inf)
                lower = math.sqrt(max(0, lower_squared))
                upper = math.sqrt(upper_squared)
                if excluded_bound > 0:
                    lower = math.nextafter(lower, 0.0)
                    upper = math.nextafter(upper, math.inf)
                if not (0 <= lower <= upper < math.inf and upper > 0):
                    raise FloatingPointError("invalid continuous-distance interval")
                relative = (upper - lower) / (upper + lower)
                result.update(w2_lower=lower, w2_upper=upper, relative_error_bound=relative,
                              center_cost_lower=center.lower, center_cost_upper=center.upper,
                              vertex_cost_lower=vertex.lower, vertex_cost_upper=vertex.upper,
                              interval_ot_refine=refinement, mass_residual=max(center.residual, vertex.residual))
                if on_progress is not None:
                    on_progress(f'[STAGE] {result["ot_stages"]} subdivisions={refinement} '
                                f'W₂∈[{lower:.9g}, {upper:.9g}] relative_error_bound={relative:.6g} '
                                f'elapsed={perf_counter() - stage_started:.1f}s')
                if lower > 0 and relative <= rtol:
                    estimate = 2 * lower / (1 + lower / upper)
                    result.update(w2=estimate, converged=True, status="converged")
                    break
                for placement, interval in (("center", center), ("vertex", vertex)):
                    if interval.status:
                        raise FloatingPointError(f"{placement} placement: {interval.status}")
                previous_center = centers, center.potentials
                previous_vertex = vertices, vertex.potentials
                refinement *= 2
    except (ImportError, MemoryError, RuntimeError, ValueError, FloatingPointError, OverflowError) as error:
        result["status"] = failure_reason(error)
    return dict(result, solve_seconds=perf_counter() - started)


def evaluate_series(directory, series, rows, refinement, rtol=DEFAULT_OT_RTOL, *,
                    on_progress=None, offset=0, total=None):
    """Yield comparisons in parameter order, optionally reporting progress across series."""
    reference_row = (min if series == "dt" else max)(rows, key=lambda row: row[series])
    if on_progress is not None:
        total = offset + len(rows) if total is None else total
        on_progress(f'[SERIES] series={series} baseline={reference_row["file"]}')
    reference = None
    reference_failure = None
    try:
        reference = load_distribution(directory, reference_row)
    except (MemoryError, FloatingPointError, OverflowError) as error:
        reference_failure = failure_reason(error)
    for index, row in enumerate(sorted(rows, key=lambda row: row[series]), offset + 1):
        if on_progress is not None:
            on_progress(f'[START] comparison={index}/{total} series={series} {series}={row[series]} file={row["file"]}')
        started = perf_counter()
        is_reference = row is reference_row
        source = None
        try:
            source = reference if is_reference else load_distribution(directory, row)
            if reference_failure:
                result = dict(w2=None, ot_rtol=rtol, ot_stages=0, converged=False,
                              solve_seconds=0.0, status=reference_failure)
            else:
                result = transport(source, reference, rtol, refinement=refinement, on_progress=on_progress)
        except (MemoryError, FloatingPointError, OverflowError) as error:
            result = dict(w2=None, ot_rtol=rtol, ot_stages=0, converged=False,
                          solve_seconds=perf_counter() - started, status=failure_reason(error))
        metadata = {name: row[name] for name in MANIFEST_COLUMNS}
        metadata.update(series=series, reference_file=reference_row["file"], is_reference=is_reference)
        if source is not None:
            metadata.update(uncorrected_mass=source.uncorrected_mass, negative_mass=source.negative_mass)
        if on_progress is not None:
            if result["converged"]:
                skipped = " (identical distributions)" if result["ot_stages"] == 0 else ""
                on_progress(f'[DONE] completed={index}/{total} W₂≈{result["w2"]:.9g} '
                            f'elapsed={perf_counter() - started:.1f}s{skipped}')
            else:
                on_progress(f'[ERROR] series={series} file={row["file"]}: {result["status"]}')
        yield dict(metadata, **result)


def plot_series(prefix, converter, series, rows):
    suffix, x_label = PLOTS[series]
    log_y = not any(row.get("w2") == 0.0 and not row["is_reference"] for row in rows)
    plotted = [row for row in rows if row.get("w2") is not None and (not log_y or not row["is_reference"])]
    points = [(row[series], row["w2"]) for row in plotted]
    intervals = [(row["w2_lower"], row["w2_upper"]) for row in plotted]
    reference = next(row for row in rows if row["is_reference"])
    label = (f'Reference {reference[series]:g}  ·  t = {reference["t_eval"]}'
             f'  ·  e = {reference["e"]}  ·  M₀ = {reference["m0"]}')
    chart = render_chart("WBIC time evolution convergence", x_label, "W₂ distance", label, points, log_y,
                         x_values=[row[series] for row in rows], intervals=intervals)
    svg = chart.encode("utf-8")
    png = subprocess.run([converter], input=svg, stdout=subprocess.PIPE, check=True).stdout
    svg_path = Path(f"{prefix}_{suffix}.svg")
    png_path = Path(f"{prefix}_{suffix}.png")
    svg_path.write_bytes(svg)
    png_path.write_bytes(png)
    return svg_path, png_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="directory produced by run_convergence.py")
    parser.add_argument("--output", type=Path, required=True, help="prefix for the TSV, SVG and PNG files")
    parser.add_argument("--ot-refine", type=int, default=1,
                        help="initial subdivisions per reference cell and axis (default: %(default)s)")
    parser.add_argument("--ot-rtol", type=float, default=DEFAULT_OT_RTOL,
                        help="maximum relative error with respect to the true W2 (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.ot_refine < 1:
        parser.error("--ot-refine must be a positive integer")
    if not 0 < args.ot_rtol < 1:
        parser.error("--ot-rtol must be finite and strictly between 0 and 1")
    started = perf_counter()
    try:
        converter = shutil.which("rsvg-convert")
        if converter is None:
            raise ValueError("rsvg-convert is required to write PNG files")
        series_rows = read_manifest(args.input)
        total = sum(len(rows) for rows in series_rows.values())
        log(f"Running {len(series_rows)} series with {total} comparisons "
            f"(initial subdivisions={args.ot_refine}, OT relative tolerance={args.ot_rtol:g})")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results = []
        failed = 0
        for series, rows in series_rows.items():
            comparisons = []
            for row in evaluate_series(args.input, series, rows, args.ot_refine, args.ot_rtol,
                                       on_progress=log, offset=len(results), total=total):
                comparisons.append(row)
                if not row["converged"]:
                    failed += 1
            results.extend(comparisons)
            svg_path, png_path = plot_series(args.output, converter, series, comparisons)
            log(f"[PLOT] Saved SVG {svg_path} and PNG {png_path}")
        tsv_path = Path(f"{args.output}.tsv")
        write_tsv(tsv_path, RESULT_COLUMNS, results)
        log(f"Processed {len(results)}/{total} comparisons with {failed} failures "
            f"in {perf_counter() - started:.1f}s. TSV: {tsv_path}")
    except ComparisonError as error:
        log(f"[ERROR] {error}")
        parser.exit(2)
    except (ValueError, OSError, csv.Error, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    if failed:
        parser.exit(1)


if __name__ == "__main__":
    main()
