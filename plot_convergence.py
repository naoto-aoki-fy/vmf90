"""Compare evolved WBIC distributions with approximate joint W2 distances."""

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

from convergence_ot import sinkhorn_stages
from plot_wbic import render_chart
from run_convergence import GRID_COUNTS, MANIFEST, MANIFEST_COLUMNS, SERIES, log, write_tsv
from run_wbic import cell_edges


DEFAULT_OT_RTOL = 0.05
MAX_OT_STAGES = 8
PLOTS = {
    "dt": ("dt", "Time step Δt"),
    "n_theta": ("theta", "Angular grid points Nθ"),
    "n_p": ("p", "Momentum grid points Nₚ"),
    "p_max": ("pmax", "Momentum half-domain pₘₐₓ"),
}
RESULT_COLUMNS = (
    *MANIFEST_COLUMNS, "reference_file", "is_reference", "w2", "uncorrected_mass",
    "negative_mass", "ot_n_theta", "ot_n_p", "ot_grid_points", "ot_refine",
    "source_points", "reference_points", "source_points_after_pruning", "reference_points_after_pruning",
    "solve_seconds", "ot_rtol", "ot_epsilon", "ot_stages", "relative_change", "mass_residual",
    "pruning_error_bound", "last_estimate", "converged", "status",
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
        return cell_edges(self.n_theta, self.dtheta, math.pi, periodic=True)

    @property
    def p_edges(self):
        return cell_edges(self.n_p, self.dp, self.p_max)


@dataclass
class Cloud:
    points: np.ndarray
    weights: np.ndarray
    uncorrected_mass: float
    negative_mass: float
    cell_indices: np.ndarray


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


def series_grid(rows, refinement):
    """Cover the full domain with spacings no coarser than the series minima."""
    p_max = max(row["p_max"] for row in rows)
    domain = Fraction(str(p_max))
    intervals = max((row["n_p"] - 1) * domain / Fraction(str(row["p_max"])) for row in rows)
    return Grid(max(row["n_theta"] for row in rows) * refinement,
                math.ceil(intervals) * refinement + 1, p_max)


def transfer_axis(density, source_edges, target_edges):
    """Average the source density within each target cell along axis 0."""
    if np.array_equal(source_edges, target_edges):
        return density
    # The merged partition splits each overlap into one interval. Every interval
    # lies entirely inside one source cell and one target cell.
    cuts = np.union1d(source_edges, target_edges)
    cuts = cuts[(cuts >= source_edges[0]) & (cuts <= source_edges[-1])]
    source = np.searchsorted(source_edges, cuts[:-1], side="right") - 1
    target = np.searchsorted(target_edges, cuts[:-1], side="right") - 1
    fractions = np.diff(cuts) / np.diff(target_edges)[target]
    values = density[source]
    average = np.zeros((target_edges.size - 1, density.shape[1]), dtype=np.float64)
    np.add.at(average, target, values * fractions[:, None])

    # An average lies within the range of its contributors. Enforce this also
    # at roundoff so a constant density maps to that exact constant.
    lower = np.full_like(average, np.inf)
    upper = np.zeros_like(average)
    np.minimum.at(lower, target, values)
    np.maximum.at(upper, target, values)
    inside = (target_edges[:-1] >= source_edges[0]) & (target_edges[1:] <= source_edges[-1])
    lower[~inside] = 0.0  # Zero density outside the source domain.
    return np.clip(average, lower, upper)


def transfer_mass(masses, source, target):
    """Transfer solver weights, up to the common ratio of source to target cell areas."""
    if source == target:
        return masses
    density = masses.copy()
    density[[0, -1]] *= 2.0  # The same cell mass is carried over half the momentum width.
    theta_source, theta_target = source.theta_edges, target.theta_edges
    if not np.array_equal(theta_source, theta_target):
        split = np.concatenate((density, density[:, :1]), axis=1)
        merged = transfer_axis(split.T, theta_source, theta_target).T
        merged[:, 0] = (merged[:, 0] + merged[:, -1]) / 2.0
        density = merged[:, :-1]
    transferred = transfer_axis(density, source.p_edges, target.p_edges)
    transferred[[0, -1]] *= 0.5
    return transferred


def point_cloud(f, source, target):
    """Record raw diagnostics, then reconstruct and transfer the clipped cell masses."""
    f = np.asarray(f, dtype=np.float64)
    if f.shape != (source.n_p, source.n_theta) or not np.isfinite(f).all():
        raise ValueError("the saved distribution must be finite and match the manifest grid")
    cell_scale = source.dtheta * source.dp
    total = float(f.sum()) * cell_scale
    negative = float(np.maximum(-f, 0.0).sum()) * cell_scale
    masses = np.maximum(f, 0.0)
    peak = masses.max()
    if peak <= 0 or not math.isfinite(total) or not math.isfinite(negative):
        raise ValueError("the distribution must have finite diagnostics and positive clipped mass")
    # Keep densities in range before reconstruction without rounding each mass
    # through an extra division. The global scale cancels in normalization.
    _, exponent = math.frexp(peak)
    np.ldexp(masses, -exponent, out=masses)
    moved = transfer_mass(masses, source, target)
    j, i = np.nonzero(moved > 0.0)
    theta = -math.pi + i * target.dtheta
    p = -target.p_max + j * target.dp
    p[j == target.n_p - 1] = target.p_max
    points = np.column_stack((np.cos(theta), np.sin(theta), p))
    weights = moved[j, i]
    weights /= weights.sum()
    positive = weights > 0.0
    indices = j * target.n_theta + i
    if not positive.all():
        points, weights, indices = points[positive], weights[positive], indices[positive]
    return Cloud(points, weights, total, negative, indices)


def load_cloud(directory, row, grid):
    source = Grid(row["n_theta"], row["n_p"], row["p_max"])
    try:
        with np.load(directory / row["file"], allow_pickle=False) as data:
            return point_cloud(data["f"], source, grid)
    except (OSError, ValueError, KeyError) as error:
        raise ComparisonError(f'{row["file"]}: {error}') from error


def prune_cloud(cloud, budget):
    """Drop the longest ascending prefix of masses within the budget."""
    order = np.argsort(cloud.weights, kind="stable")
    cumulative = np.cumsum(cloud.weights[order])
    count = min(int(np.searchsorted(cumulative, budget, side="right")), order.size - 1)
    keep = np.ones(order.size, dtype=bool)
    # Confirm the sum with accurate rounding at the pruning boundary.
    removed = math.fsum(cloud.weights[order[:count]])
    while removed > budget:
        count -= 1
        removed = math.fsum(cloud.weights[order[:count]])
    keep[order[:count]] = False
    weights = cloud.weights[keep]
    return cloud.points[keep], weights / weights.sum(), removed


def transport(source, reference, grid, rtol=DEFAULT_OT_RTOL, *, on_progress=None):
    """Estimate W2 and retain diagnostics for comparisons that do not converge."""
    started = perf_counter()
    result = dict(
        w2=None, ot_rtol=rtol, ot_stages=0, pruning_error_bound=0.0,
        source_points_after_pruning=source.weights.size,
        reference_points_after_pruning=reference.weights.size,
    )
    if source is reference:
        tv = 0.0
    else:
        difference = np.zeros(grid.n_theta * grid.n_p)
        difference[source.cell_indices] = source.weights
        difference[reference.cell_indices] -= reference.weights
        tv = float(np.abs(difference, out=difference).sum()) / 2.0
        del difference
    if tv == 0:
        return dict(result, w2=0.0, last_estimate=0.0, mass_residual=0.0, converged=True,
                    solve_seconds=perf_counter() - started, status="identical distributions")

    spacing = min(2.0 * math.sin(math.pi / grid.n_theta), grid.dp)
    diameter = math.hypot(2.0, 2.0 * grid.p_max)
    epsilon = (spacing / 2.0) ** 2
    if not (epsilon > 0 and diameter <= math.sqrt(np.finfo(np.float64).max)):
        return dict(result, converged=False, status="invalid grid scale for transport",
                    solve_seconds=perf_counter() - started)
    lower_bound = spacing * math.sqrt(tv)
    budget = (0.05 * rtol * lower_bound / diameter) ** 2
    a_points, a_weights, removed_a = prune_cloud(source, budget)
    b_points, b_weights, removed_b = prune_cloud(reference, budget)
    result.update(source_points_after_pruning=a_weights.size, reference_points_after_pruning=b_weights.size,
                  pruning_error_bound=diameter * (math.sqrt(removed_a) + math.sqrt(removed_b)))
    if on_progress is not None:
        on_progress(f"[SOLVE] Sparse Sinkhorn with source_points={source.weights.size}→{a_weights.size} "
                    f"reference_points={reference.weights.size}→{b_weights.size}")

    mass_tol = min(1e-6, 0.01 * rtol)
    stages = sinkhorn_stages(a_points, a_weights, b_points, b_weights, spacing, epsilon, mass_tol, MAX_OT_STAGES)
    result.update(converged=False, status=f"relative tolerance not reached in {MAX_OT_STAGES} stages")
    previous = None
    for stage in range(1, MAX_OT_STAGES + 1):
        stage_started = perf_counter()
        estimate = change = residual = None
        result.update(ot_stages=stage, ot_epsilon=epsilon)
        try:
            cost, residual = next(stages)
            if not (math.isfinite(cost) and cost > 0.0):
                raise RuntimeError("invalid transport cost")
            estimate = math.sqrt(cost)
            if previous is not None:
                change = abs(estimate - previous) / estimate
            if not (math.isfinite(residual) and residual <= mass_tol):
                raise RuntimeError(f"marginal L1 residual exceeds {mass_tol:.6g}")
            result["last_estimate"] = estimate
        except (ImportError, RuntimeError, ValueError, FloatingPointError) as error:
            result["status"] = f"solve error: {error}"
        finally:
            result.update(relative_change=change, mass_residual=residual)
            if on_progress is not None:
                w2_text = "unavailable" if estimate is None else f"{estimate:.9g}"
                change_text = "unavailable" if change is None else f"{change:.6g}"
                on_progress(f"[STAGE] {stage}/{MAX_OT_STAGES} epsilon={epsilon:.9g} W₂≈{w2_text} "
                            f"relative_change={change_text} elapsed={perf_counter() - stage_started:.1f}s")
        if result["status"].startswith("solve error:"):
            break
        if change is not None and change <= rtol:
            result.update(w2=estimate, converged=True, status="converged")
            break
        previous = estimate
        epsilon *= 0.5
    return dict(result, solve_seconds=perf_counter() - started)


def evaluate_series(directory, series, rows, refinement, rtol=DEFAULT_OT_RTOL, *,
                    on_progress=None, offset=0, total=None):
    """Yield comparisons in parameter order, optionally reporting progress across series."""
    grid = series_grid(rows, refinement)
    reference_row = (min if series == "dt" else max)(rows, key=lambda row: row[series])
    if on_progress is not None:
        total = offset + len(rows) if total is None else total
        on_progress(f'[SERIES] series={series} grid={grid.n_theta}x{grid.n_p} baseline={reference_row["file"]}')
    reference = load_cloud(directory, reference_row, grid)
    for index, row in enumerate(sorted(rows, key=lambda row: row[series]), offset + 1):
        if on_progress is not None:
            on_progress(f'[START] comparison={index}/{total} series={series} {series}={row[series]} file={row["file"]}')
            started = perf_counter()
        is_reference = row is reference_row
        source = reference if is_reference else load_cloud(directory, row, grid)
        result = transport(source, reference, grid, rtol, on_progress=on_progress)
        metadata = {name: row[name] for name in MANIFEST_COLUMNS}
        metadata.update(series=series, reference_file=reference_row["file"], is_reference=is_reference,
                        uncorrected_mass=source.uncorrected_mass, negative_mass=source.negative_mass,
                        ot_n_theta=grid.n_theta, ot_n_p=grid.n_p, ot_grid_points=grid.n_theta * grid.n_p,
                        ot_refine=refinement, source_points=source.weights.size,
                        reference_points=reference.weights.size)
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
    points = [(row[series], row["w2"]) for row in rows
              if row.get("w2") is not None and (not log_y or not row["is_reference"])]
    reference = next(row for row in rows if row["is_reference"])
    label = (f'Reference {reference[series]:g}  ·  t = {reference["t_eval"]}'
             f'  ·  e = {reference["e"]}  ·  M₀ = {reference["m0"]}')
    chart = render_chart("WBIC time evolution convergence", x_label, "W₂ approximation", label, points, log_y,
                         x_values=[row[series] for row in rows])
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
    parser.add_argument("--ot-refine", type=int, default=1, help="evaluation grid refinement (default: %(default)s)")
    parser.add_argument("--ot-rtol", type=float, default=DEFAULT_OT_RTOL,
                        help="target relative change of W2 estimates (default: %(default)s)")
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
            f"(grid refinement={args.ot_refine}, OT relative tolerance={args.ot_rtol:g})")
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
