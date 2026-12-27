"""Plot angular and momentum WBIC convergence from an evaluation TSV."""

import argparse
import csv
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import NamedTuple
from xml.sax.saxutils import escape

from evaluate_wbic import ENERGY, LAMBDA, MAGNETIZATION, TSV_COLUMNS


class Row(NamedTuple):
    vary: str
    n_theta: int
    n_p: int
    p_max: float
    w2_theta: float
    w2_p: float


def read_results(path):
    """Read and check the baseline and the two one-at-a-time sweeps."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t", strict=True)
        if not set(TSV_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("input is missing WBIC TSV columns")
        rows = []
        for record in reader:
            try:
                row = Row(record["vary"], int(record["n_theta"]), int(record["n_p"]),
                          float(record["p_max"]), float(record["w2_theta"]), float(record["w2_p"]))
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid WBIC values on line {reader.line_num}") from error
            if (row.vary not in {"baseline", "n-theta", "n-p"}
                    or min(row.n_theta, row.n_p) < 2
                    or not math.isfinite(row.p_max) or row.p_max <= 0.0
                    or any(not math.isfinite(w) or w < 0.0 for w in (row.w2_theta, row.w2_p))):
                raise ValueError(f"invalid WBIC condition on line {reader.line_num}")
            rows.append(row)

    baselines = [row for row in rows if row.vary == "baseline"]
    if len(baselines) != 1:
        raise ValueError("input must contain one baseline condition")
    baseline = baselines[0]
    seen = set()
    for row in rows:
        if (row.p_max != baseline.p_max
                or (row.vary == "n-theta" and row.n_p != baseline.n_p)
                or (row.vary == "n-p" and row.n_theta != baseline.n_theta)):
            raise ValueError("input conditions do not match the fixed baseline parameters")
        condition = (row.n_theta, row.n_p)
        if condition in seen:
            raise ValueError("input contains duplicate grid conditions")
        seen.add(condition)
    return baseline, rows


def x_ticks(positions):
    """Keep endpoint labels and leave space between labels for sampled counts."""
    counts = list(positions)
    ticks = [counts[0]]
    last_x = positions[counts[-1]]
    for count in counts[1:-1]:
        x = positions[count]
        if x - positions[ticks[-1]] >= 92 and last_x - x >= 92:
            ticks.append(count)
    if len(counts) > 1:
        ticks.append(counts[-1])
    return ticks


def render_svg(title, direction, fixed_parameter, points, log_y):
    """Render a marginal WBIC convergence chart."""
    subscript = 'font-size="70%" baseline-shift="sub"'
    parameters = f"{fixed_parameter}  ·  e = {ENERGY}  ·  M₀ = {MAGNETIZATION}  ·  λ = {LAMBDA}"
    return render_chart(title, f"N<tspan {subscript}>{direction}</tspan>",
                        f"W<tspan {subscript}>2,{direction}</tspan>",
                        parameters, points, log_y)


def render_chart(title, x_label, y_label, parameters, points, log_y, *, x_values=None, intervals=None):
    """Render a chart from sorted parameter and distance pairs with optional bounds."""
    width, height = 820, 510
    left, right, top, bottom = 122, 780, 106, 422
    if x_values is None:
        x_values = [count for count, _ in points]
    x_min, x_max = math.log10(x_values[0]), math.log10(x_values[-1])
    x_padding = (x_max - x_min) * 0.04 or 0.15
    x_min -= x_padding
    x_max += x_padding
    xs = {count: left + (right - left) * (math.log10(count) - x_min) / (x_max - x_min)
          for count in x_values}

    extents = [distance for _, distance in points]
    if intervals is not None:
        extents = [bound for pair in intervals for bound in pair]
    if log_y:
        scale_y = math.log10
        levels = [scale_y(distance) for distance in extents]
        low, high = (min(levels), max(levels)) if levels else (-1.0, 1.0)
        y_padding = max((high - low) * 0.06, 0.12)
        y_min, y_max = low - y_padding, high + y_padding
        if high - low >= 2.0:
            # Label whole decades when the data cover several orders of magnitude.
            step = math.ceil((y_max - y_min) / 6)
            first = math.ceil(y_min / step) * step
            levels = range(first, math.floor(y_max) + 1, step)
        else:
            levels = [y_min + (y_max - y_min) * i / 6 for i in range(1, 6)]
        y_ticks = [(level, f"{10.0**level:.3g}") for level in levels]
    else:
        # Scale by the maximum first to keep the coordinates well-conditioned.
        maximum = max(extents, default=0.0) or 1.0

        def scale_y(distance):
            return distance / maximum

        y_min, y_max = 0.0, 1.08
        y_ticks = [(i / 4, f"{(i / 4) * maximum:.3g}") for i in range(5)]

    def y_position(value):
        return bottom - (bottom - top) * (value - y_min) / (y_max - y_min)

    x_grid = []
    for count in x_ticks(xs):
        x = xs[count]
        x_grid.append(f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}"/>')
        x_grid.append(f'<text x="{x:.2f}" y="{bottom + 26}" text-anchor="middle">{count}</text>')
    y_grid = []
    for level, label in y_ticks:
        y = y_position(level)
        y_grid.append(f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}"/>')
        y_grid.append(f'<text x="{left - 13}" y="{y:.2f}" text-anchor="end" dy="0.35em">{label}</text>')

    coordinates = [(xs[count], y_position(scale_y(distance))) for count, distance in points]
    segments = " ".join(f"{x:.2f},{y:.2f}" for x, y in coordinates)
    markers = "\n".join(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.5"/>' for x, y in coordinates)
    bars = []
    if intervals is not None:
        for (x, _), (lower, upper) in zip(coordinates, intervals):
            y0, y1 = y_position(scale_y(upper)), y_position(scale_y(lower))
            bars.append(f'<path class="error-bar" data-w2-lower="{lower:.17g}" data-w2-upper="{upper:.17g}" '
                        f'd="M {x:.2f} {y0:.2f} V {y1:.2f} '
                        f'M {x-5:.2f} {y0:.2f} h 10 M {x-5:.2f} {y1:.2f} h 10"/>')
    scale = "logarithmic" if log_y else "linear"
    empty = (f'<text x="{(left + right) / 2}" y="{(top + bottom) / 2}" text-anchor="middle">'
             'No verified non-reference distances to plot</text>') if not points else ""
    svg_title = escape(title)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"
     viewBox="0 0 {width} {height}" role="img" aria-labelledby="title description">
  <title id="title">{svg_title}</title>
  <desc id="description">Sweep parameter on a logarithmic axis and W₂ distance on a {scale} axis.</desc>
  <style>
    text {{ font-family: sans-serif; fill: #172638; }}
    .grid line {{ stroke: #e0e7ed; }}
    .grid text {{ font-size: 14px; fill: #405365; }}
    .axis-label {{ font-size: 18px; }}
  </style>
  <rect width="{width}" height="{height}" fill="#ffffff"/>
  <text x="{left}" y="45" font-size="27" font-weight="bold">{svg_title}</text>
  <text x="{left}" y="73" font-size="15" xml:space="preserve">{escape(parameters)}</text>
  <g class="grid" data-x-scale="logarithmic" data-y-scale="{scale}">
    {"".join(x_grid)}
    {"".join(y_grid)}
  </g>
  <path d="M {left} {top} V {bottom} H {right}" fill="none" stroke="#657887"/>
  <text class="axis-label" x="{(left + right) / 2}" y="484" text-anchor="middle">{x_label}</text>
  <text class="axis-label" transform="translate(30 {(top + bottom) / 2}) rotate(-90)"
        text-anchor="middle">{y_label}</text>
  {empty}
  <polyline points="{segments}" fill="none" stroke="#176c78" stroke-width="2"
            stroke-linejoin="round"/>
  <g fill="none" stroke="#176c78" stroke-width="1.5">
    {"".join(bars)}
  </g>
  <g fill="#176c78" stroke="#ffffff" stroke-width="1">
    {markers}
  </g>
</svg>
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="TSV produced by evaluate_wbic.py")
    parser.add_argument("--output", type=Path, required=True, help="prefix for the SVG and PNG files")
    args = parser.parse_args(argv)

    try:
        baseline, rows = read_results(args.input)
        converter = shutil.which("rsvg-convert")
        if converter is None:
            raise ValueError("rsvg-convert is required to write PNG files")
        plots = (
            ("theta", "θ", "Angular WBIC convergence", f"Nₚ = {baseline.n_p}",
             [(row.n_theta, row.w2_theta) for row in rows if row.vary in ("baseline", "n-theta")]),
            ("p", "p", "Momentum WBIC convergence", f"Nθ = {baseline.n_theta}",
             [(row.n_p, row.w2_p) for row in rows if row.vary in ("baseline", "n-p")]),
        )
        for suffix, direction, title, fixed, points in plots:
            log_y = all(distance > 0.0 for _, distance in points)
            if not log_y:
                print(f"{title} uses a linear vertical axis because a W₂ distance is zero.",
                      file=sys.stderr)
            svg = render_svg(title, direction, f"{fixed}  ·  pₘₐₓ = {baseline.p_max}",
                             sorted(points), log_y).encode("utf-8")
            png = subprocess.run([converter], input=svg, stdout=subprocess.PIPE, check=True).stdout
            Path(f"{args.output}_{suffix}.svg").write_bytes(svg)
            Path(f"{args.output}_{suffix}.png").write_bytes(png)
    except (ValueError, OSError, csv.Error, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
