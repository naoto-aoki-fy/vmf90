"""Render experiment figures as standalone SVGs using NumPy and the standard library."""

import argparse
from html import escape
from pathlib import Path

import h5py
import numpy as np

from .analysis import (baseline_for, coarse_frame, complete_main_ensemble, deviations,
                       kde, load_runs, moving_rms)
from .initial import Reference
from .run import HERE, INTERVAL, read_json

COLORS = ("#2166ac", "#d6604d", "#137b62", "#8c4da4", "#926100", "#34495e")


class Figure:
    def __init__(self, title, width, height):
        self.width, self.height = width, height
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
                      'role="img">', f"<title>{escape(title)}</title>",
                      '<rect width="100%" height="100%" fill="white"/>',
                      '<g font-family="system-ui, sans-serif" fill="#172b3d" font-size="12">']
        self.text(24, 30, title, size=19, bold=True)

    def text(self, x, y, value, size=12, bold=False, anchor="start", color="#172b3d"):
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
                          f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color="#b7c3ca", width=1):
        self.items.append(f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" '
                          f'stroke-width="{width}"/>')

    def rect(self, x, y, width, height, color, opacity=1):
        self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                          f'fill="{color}" opacity="{opacity}"/>')

    def circle(self, x, y, color, radius=2.5, opacity=1):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}" opacity="{opacity}"/>')

    def path(self, coords, color, width=1.5, opacity=1, fill="none"):
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in coords)
        self.items.append(f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" '
                          f'opacity="{opacity}" fill="{fill}"/>')

    def legend(self, x, y, labels, colors=COLORS, row=18):
        for i, (label, color) in enumerate(zip(labels, colors)):
            self.line(x, y+i*row-4, x+15, y+i*row-4, color, 2)
            self.text(x+21, y+i*row, label, size=11)

    def save(self, path):
        path.write_text("\n".join([*self.items, "</g>", "</svg>", ""]), encoding="utf-8")


def tick_labels(values):
    values = list(values)
    for precision in range(3, 12):
        labels = [f"{value:.{precision}g}" for value in values]
        if len(set(labels)) == len(labels):
            return labels
    return [str(value) for value in values]


class Axis:
    def __init__(self, fig, rect, xlim, ylim, xlabel, ylabel, title="", log_x=False, log_y=False,
                 x_ticks=None, y_ticks=None):
        self.fig = fig
        self.x, self.y, self.w, self.h = rect
        self.xlim, self.ylim = np.asarray(xlim), np.asarray(ylim)
        self.log_x, self.log_y = log_x, log_y
        if self.ylim[0] == self.ylim[1]:
            self.ylim = self.ylim + [-.001, .001]
        if x_ticks is None:
            x_ticks = np.geomspace(*xlim, 5) if log_x else np.linspace(*xlim, 5)
        if y_ticks is None:
            y_ticks = np.geomspace(*self.ylim, 5) if log_y else np.linspace(*self.ylim, 5)
        x, y, w, h = rect
        fig.text(x, y-9, ylabel, size=11)
        fig.text(x+w/2, y-26, title, anchor="middle", bold=True)
        for value, label in zip(x_ticks, tick_labels(x_ticks)):
            px, _ = self.point(value, self.ylim[0])
            fig.line(px, y, px, y+h, "#e8edf1")
            fig.text(px, y+h+16, label, size=10, anchor="middle")
        for value, label in zip(y_ticks, tick_labels(y_ticks)):
            _, py = self.point(self.xlim[0], value)
            fig.line(x, py, x+w, py, "#e8edf1")
            fig.text(x-7, py+3, label, size=10, anchor="end")
        fig.line(x, y, x, y+h)
        fig.line(x, y+h, x+w, y+h)
        fig.text(x+w/2, y+h+34, xlabel, size=11, anchor="middle")

    def point(self, x, y):
        tx, ty = (np.log if self.log_x else np.asarray), (np.log if self.log_y else np.asarray)
        xmin, xmax = tx(self.xlim)
        ymin, ymax = ty(self.ylim)
        xx = self.x + self.w * (tx(x)-xmin)/(xmax-xmin)
        yy = self.y + self.h * (1-(ty(y)-ymin)/(ymax-ymin))
        return xx, yy

    def line(self, x, y, color=COLORS[0], width=1.5, opacity=1):
        self.fig.path(zip(*self.point(np.asarray(x), np.asarray(y))), color, width, opacity)

    def band(self, x, lo, hi, color, opacity=.17):
        p1 = list(zip(*self.point(x, lo)))
        p2 = list(zip(*self.point(x[::-1], hi[::-1])))
        self.fig.path(p1+p2+[p1[0]], "none", 0., opacity, color)

    def scatter(self, x, y, color=COLORS[0], radius=2.6, opacity=1):
        for px, py in zip(*self.point(np.asarray(x), np.asarray(y))):
            self.fig.circle(px, py, color, radius, opacity)


def heatmap(fig, rect, array, axes, scale, diverging=False, title=""):
    x, y, w, h = rect
    cols, rows = array.shape[1], array.shape[0]
    norm = np.clip(array/scale, -1 if diverging else 0, 1)
    rgb0 = np.array([248, 250, 253])
    red, blue = np.array([176, 55, 44]), np.array([24, 88, 150])
    cells = {}
    dx, dy = w / cols, h / rows
    for row in range(rows):
        for col in range(cols):
            val = norm[row, col]
            color = (1-abs(val))*rgb0 + abs(val)*(red if val < 0 else blue)
            key = "#" + "".join(f"{round(value):02x}" for value in color)
            point = f"M{x+col*dx:.2f},{y+h-(row+1)*dy:.2f}"
            cells.setdefault(key, []).append(f"{point}h{dx+.08:.2f}v{dy+.08:.2f}h-{dx+.08:.2f}z")
    for color, paths in cells.items():
        fig.items.append(f'<path fill="{color}" d="{"".join(paths)}"/>')
    theta, p = axes
    fig.text(x+w/2, y-10, title, anchor="middle", bold=True)
    fig.text(x, y-2, f"p = {p[-1]:.2g}", size=10)
    fig.text(x-7, y+h, f"{p[0]:.2g}", size=10, anchor="end")
    fig.text(x, y+h+15, f"{theta[0]:.2g}", size=10)
    fig.text(x+w, y+h+15, f"{theta[-1]:.2g}", size=10, anchor="end")
    fig.text(x+w/2, y+h+15, "θ", size=11, anchor="middle")


def initial_figure(out, run):
    fig = Figure("Initial waterbag and constrained density perturbation", 930, 338)
    ref = Reference(run.grid)
    theta, p = run.grid.theta[run.grid.ix], run.grid.p[run.grid.ip]
    f = ref.f[run.grid.support]
    with h5py.File(run.path / "initial.h5") as source:
        varied = source["f"][:][run.grid.support]
    indices = np.linspace(0, len(p)-1, min(len(p), 100)).round().astype(int)
    panels = [
        (f, f.max(), False, "Corrected reference f₀"),
        (varied/f-1, max(.01, abs(varied/f-1).max()), True, "Relative seed perturbation εg"),
        (f-1/(f.size*run.grid.cell), abs(f-1/(f.size*run.grid.cell)).max(), True, "Edge-weight correction Δf₀"),
    ]
    for i, (values, scale, diverging, title) in enumerate(panels):
        heatmap(fig, (58+i*296, 85, 243, 186), values[indices], (theta, p), scale, diverging, title)
        fig.text(58+i*296, 309, f"Color scale {'±' if diverging else '0 to '}{scale:.3g}", size=11)
    fig.text(58, 327, f"Seed {run.meta['seed']}, ε={run.meta['epsilon']:g}. Density vanishes outside the waterbag.", size=11)
    fig.save(out / "01_initial.svg")


def baseline_figure(out, runs):
    fig = Figure("Baseline relaxation and numerical conservation", 1050, 568)
    total = max(run.end for run in runs)
    main = runs[0]
    ax = Axis(fig, (75, 88, 760, 166), (0, total), (0, 1), "Time", "|M|", "Unperturbed runs")
    for run, color in zip(runs, COLORS):
        ax.line(run.t, run.m, color, 1.15, .88)
    fig.legend(852, 103, [f"{r.meta['grid']}, Δt {r.meta['dt']:g}, t≤{r.end}" for r in runs])
    n = len(main.t)
    sign = {key: np.maximum(abs(main.values[key]-main.values[key][0]), 1e-17)
            for key in ("mass", "momentum", "energy")}
    upper = max(1e-3, max(float(np.max(series)) for series in sign.values()))
    ax = Axis(fig, (75, 338, 385, 166), (0, total), (1e-17, upper), "Time", "Absolute error",
              "Conserved quantities on main grid", log_y=True,
              y_ticks=[1e-16, 1e-12, 1e-8, 1e-4])
    for series, color in zip(sign.values(), COLORS):
        ax.line(main.t, series, color, 1.)
    fig.legend(89, 355, list(sign))
    ratios = [main.values[key]/main.values[key][0] for key in ("I2", "I3")]
    ax = Axis(fig, (567, 338, 391, 166), (0, total), (0, 1.02), "Time", "Ratio to t = 0",
              "Casimir diagnostics on main grid")
    for v, color in zip(ratios, COLORS):
        ax.line(main.t, v[:n], color)
    fig.legend(839, 360, ["I₂", "I₃"])
    fig.save(out / "02_baseline.svg")


def amplitude_figure(out, runs, trials, end):
    eps = sorted(trials, reverse=True)
    fig = Figure("Magnetization trajectories by initial perturbation amplitude", 1060, 730)
    for i, e in enumerate(eps):
        col, row = i%2, i//2
        ax = Axis(fig, (74+col*509, 90+row*210, 421, 139), (0, end), (0, 1), "Time", "|M|",
                  f"ε = {e:.1g}   ·   {len(trials[e])} seeds")
        reference = baseline_for(trials[e][0], runs)
        time = reference.t[reference.t <= end]
        drawn = np.unique(np.r_[np.arange(min(100, len(time))), np.arange(100, len(time), 5), len(time)-1])
        values = []
        for r in trials[e]:
            m = r.m[:len(time)]
            ax.line(time[drawn], m[drawn], COLORS[0], .7, .23)
            values.append(m)
        m = np.stack(values)
        ax.band(time, *np.percentile(m, [10, 90], axis=0), COLORS[0], .21)
        ax.line(time, np.median(m, axis=0), COLORS[0], 1.7)
        ax.line(time, reference.m[:len(time)], "#253749", 1.1, .75)
    fig.text(74, 713, "Blue median and 10th–90th percentiles. Dark line is the matched unperturbed baseline.", size=11)
    fig.save(out / "03_ensemble.svg")


def long_trajectory_figure(out, runs, ensemble, primary):
    groups = {}
    for run in ensemble:
        if run.end > primary[1]:
            groups.setdefault(run.meta["epsilon"], []).append(run)
    if not groups:
        return
    fig = Figure("Long-time evolution of selected paired seeds", 1000, 58+220*len(groups))
    for index, (epsilon, group) in enumerate(sorted(groups.items(), reverse=True)):
        baseline = baseline_for(group[0], runs)
        horizon = min(baseline.end, *(run.end for run in group))
        if horizon <= primary[1]:
            continue
        indices = slice(round(primary[0] / INTERVAL), round(horizon / INTERVAL) + 1)
        t, reference = baseline.t[indices], baseline.m[indices]
        values = [run.m[indices] for run in group]
        upper = max(float(reference.max()), *(float(value.max()) for value in values))
        axis = Axis(fig, (78, 94+220*index, 686, 137), (primary[0], horizon), (0, 1.1*upper),
                    "Time", "|M|", f"ε = {epsilon:.3g}")
        axis.line([primary[1], primary[1]], [0, 1.1*upper], "#8595a1", 1.)
        axis.line(t, reference, "#253749", 1.2)
        for value, color in zip(values, COLORS):
            axis.line(t, value, color, 1.2)
        fig.legend(789, 114+220*index,
                   ["Unperturbed baseline", *[f"Seed {run.meta['seed']}" for run in group]],
                   ("#253749", *COLORS))
    fig.save(out / "08b_long_time.svg")


def distribution_figure(out, summary, trials, window):
    records = {r["name"]: r for r in summary if (r["start"], r["end"]) == window}
    groups = [[records[r.path.name] for r in trials[e]] for e in sorted(trials, reverse=True)]
    pooled = [point["mean"] for group in groups for point in group]
    margin = .03 * (max(pooled)-min(pooled)) + 1e-10
    xlim = min(pooled)-margin, max(pooled)+margin
    fig = Figure(f"Sample distributions of time-averaged magnetization, t = {window[0]}–{window[1]}", 1070, 765)
    for i, (e, group) in enumerate(zip(sorted(trials, reverse=True), groups)):
        x0, y0 = 75+(i%2)*512, 90+(i//2)*215
        values = np.array([p["mean"] for p in group])
        from_min, from_max = min(values), max(values)
        spread = max(from_max-from_min, 1e-13)
        x = np.linspace(from_min-.12*spread, from_max+.12*spread, 384)
        densities = [kde(values, x, bandwidth) for bandwidth in (.6, 1., 1.4)]
        hist, edges = np.histogram(values, bins="sturges", density=True)
        height = max(hist.max(), max(d.max() for d in densities))*1.22
        ax = Axis(fig, (x0, y0, 195, 138), (x[0], x[-1]), (0, height), "Mean |M|", "Density",
                  f"ε = {e:.1g}")
        for density, color in zip(densities, COLORS):
            ax.line(x, density, color, 1.15)
        for j, value in enumerate(hist):
            xp, yp = ax.point(edges[j], 0)
            xq, yq = ax.point(edges[j+1], value)
            fig.rect(xp, yq, xq-xp, yp-yq, "#9eabc0", .25)
        marker = np.array([p["steady"] for p in group], dtype=bool)
        ax.scatter(values[marker], np.full(marker.sum(), .025*height), "#103747", 2)
        ax.scatter(values[~marker], np.full((~marker).sum(), .065*height), "#be5528", 2)
        ax = Axis(fig, (x0+232, y0, 194, 138), xlim, (0, 1), "Mean |M| (common scale)", "ECDF")
        points = np.sort(values)
        xx = np.r_[xlim[0], np.repeat(points, 2), xlim[-1]]
        yy = np.repeat(np.arange(len(points)+1)/len(points), 2)
        ax.line(xx, yy, COLORS[0])
    fig.text(75, 733, "KDE bandwidth multipliers 0.6 (blue), 1 (red) and 1.4 (green). "
             "Orange marks samples failing the window steadiness criteria.", size=11)
    fig.save(out / "04_distribution.svg")


def scaling_figure(out, table, primary):
    fig = Figure("Inter-seed spread versus weighted RMS perturbation amplitude", 980, 367)
    rows = sorted([r for r in table if (r["start"], r["end"]) == primary], key=lambda r: r["epsilon"])
    epsilon = np.array([r["epsilon"] for r in rows])
    for i, (key, name) in enumerate((("sd", "Standard deviation"), ("variance", "Variance"))):
        values = np.array([r[key] for r in rows])
        lower = np.array([r[key+"_lo"] for r in rows])
        upper = np.array([r[key+"_hi"] for r in rows])
        floor = max(min(values)*.2, 1e-30)
        ax = Axis(fig, (80+i*465, 93, 360, 185), (epsilon.min()*.75, epsilon.max()/ .75),
                  (floor, max(upper)*2), "Perturbation RMS ε", name, name, log_x=True, log_y=True,
                  x_ticks=epsilon)
        ax.band(epsilon, np.maximum(lower, floor), upper, COLORS[0])
        ax.line(epsilon, values)
        ax.scatter(epsilon, values)
    fig.text(80, 332, f"Window t = {primary[0]}–{primary[1]}. Shading shows paired-seed 95% bootstrap intervals.")
    fig.text(80, 349, "Descriptive estimates include amplitudes that fail the numerical convergence screen.")
    fig.save(out / "05_scaling.svg")


def divergence_figure(out, runs, trials, km, observed, fits, end):
    fig = Figure("Baseline deviations and confirmed macroscopic divergence", 1050, 722)
    ax = Axis(fig, (75, 97, 415, 260), (5, end), (1e-10, .8), "Time", "Moving RMS of |M| − |M₀|",
              "Median by amplitude", log_y=True, y_ticks=[1e-9, 1e-7, 1e-5, 1e-3, .1])
    ax.line([5, end], [.01, .01], "#37404c", 1)
    eps = sorted(trials, reverse=True)
    for e, color in zip(eps, COLORS):
        group = trials[e]
        base = baseline_for(group[0], runs)
        values = []
        for run in group:
            t, scalar, _ = deviations(run, base)
            subset = t <= end
            times, rolling = moving_rms(t[subset], scalar[subset])
            values.append(rolling)
        ax.line(times, np.maximum(1e-10, np.median(values, axis=0)), color)
    ax = Axis(fig, (593, 97, 380, 260), (0, end), (0, 1), "Time", "Non-divergence probability",
              "Kaplan–Meier, threshold 0.01")
    for e, color in zip(eps, COLORS):
        points = [row for row in km if row["epsilon"] == e and row["threshold"] == .01]
        if not points:
            continue
        xx, yy = [0], [1.]
        for row in points:
            xx.extend([row["time"], row["time"]])
            yy.extend([yy[-1], row["survival"]])
        xx.append(end)
        yy.append(yy[-1])
        ax.line(xx, yy, color, 1.2)
        censors = [row for row in points if row["censored"]]
        ax.scatter([r["time"] for r in censors], [r["survival"] for r in censors], color, 2)
    fig.legend(75, 413, [f"ε = {e:.1g}" for e in eps[:3]])
    fig.legend(231, 413, [f"ε = {e:.1g}" for e in eps[3:]], COLORS[3:])
    fig.text(594, 414, "Dots mark right censoring. The 5-unit hold interval", size=11)
    fig.text(594, 430, "ends at the observation limit for censored runs.", size=11)
    limits = min(eps)*.75, max(eps)/.75
    ax = Axis(fig, (75, 498, 897, 146), limits, (0, end), "Perturbation RMS ε",
              "Time", "Observed and censored divergence times, threshold 0.01", log_x=True,
              x_ticks=sorted(eps))
    for e, color in zip(eps, COLORS):
        names = {run.path.name for run in trials[e]}
        points = [row for row in observed if row["name"] in names and row["threshold"] == .01]
        for point in points:
            if point["event"] and point["tau"] <= end-5:
                ax.scatter([e], [point["tau"]], color, 2, .45)
        censored = sum(row["censored"] for row in km if row["epsilon"] == e and row["threshold"] == .01)
        if censored:
            px, py = ax.point(e, end-5)
            fig.line(px-3, py+3, px+3, py-3, color, 2)
            fig.text(px+6, py+3, f"{censored:g}", size=10, color=color)
    fit = fits.get("0.01", {})
    grid = np.geomspace(min(eps), max(eps), 200)
    for model, color in (("logarithmic", "#243440"), ("power", "#895d40")):
        if model in fit and fit[model]["optimizer_converged"]:
            params = fit[model]
            times = (params["A"]+params["B"]*np.log(1/grid) if model == "logarithmic"
                     else params["C"]*grid**(-params["gamma"]))
            visible = (times >= 0) & (times <= end)
            ax.line(grid[visible], times[visible], color, 1.35)
    if "logarithmic" in fit:
        fig.legend(91, 531, [f'{kind.capitalize()} median (AIC {fit[kind]["AIC"]:.1f})'
                             for kind in ("logarithmic", "power")], ["#243440", "#895d40"])
    fig.text(75, 699, "Slashes mark censoring at the analysis horizon. The adjacent value is the count.", size=11)
    fig.save(out / "06_divergence.svg")


def convergence_figure(out, pairs, screens, primary):
    fig = Figure("Resolution, time-step and momentum-domain checks", 1060, 486)
    chosen = [r for r in pairs if (r["start"], r["end"]) in ((200, 300), primary)]
    groups = ("grid", "step", "domain")
    for i, kind in enumerate(groups):
        items = [r for r in chosen if r["kind"] == kind]
        if not items:
            continue
        x0 = 79+339*i
        magnitudes = [r["baseline_mean_difference"] if not r["epsilon"] else abs(r["response_difference"])
                      for r in items]
        high = max(.008, max(magnitudes)*1.25)
        ax = Axis(fig, (x0, 87, 253, 140), (.45, len(items)+.55), (1e-12, high),
                  "Paired comparisons", "Absolute mean difference", kind.capitalize(), log_y=True, x_ticks=[])
        ax.scatter(np.arange(1, len(items)+1), np.maximum(1e-12, magnitudes), COLORS[i])
        ax.line([.45, len(items)+.55], [.005, .005], "#61747f", 1)
        fig.text(x0, 255, f"{len(items)} matched comparisons", size=10)
    screened = [r for r in screens if (r["start"], r["end"]) == primary and r["ratio"] is not None]
    if screened:
        epsilon = np.array([r["epsilon"] for r in screened])
        ratios = [r["ratio"] for r in screened]
        limits = epsilon.min()*.75, epsilon.max()/ .75
        upper = max(.4, max(ratios)*1.1)
        ax = Axis(fig, (79, 322, 931, 103), limits, (0, upper), "Perturbation RMS ε",
                  "RMS paired grid difference / seed SD", f"Main-window screen, t = {primary[0]}–{primary[1]}",
                  log_x=True, x_ticks=np.sort(epsilon))
        ax.scatter(epsilon, ratios, "#9d5426", 4)
        ax.line(limits, [.3, .3], "#61747f", 1)
    fig.save(out / "07_convergence.svg")


def phase_figure(out, runs, main, primary, end):
    base = [r for r in runs if r.meta["role"] == "main_baseline" and r.end >= end]
    if not base or not main:
        return
    base = max(base, key=lambda r: r.end)
    selected = sorted([r for r in main if r.meta["epsilon"] == max(m.meta["epsilon"] for m in main)],
                      key=lambda r: np.mean(r.m[round(primary[0]/.2):round(primary[1]/.2)+1]))
    tracks = [base, selected[0], selected[-1]]
    frames = [next(f for time, f in r.snapshots() if time == end) for r in tracks]
    fig = Figure(f"Phase-space and momentum distributions at t = {end}", 1090, 641)
    names = ["Unperturbed reference", f"Low window mean, seed {tracks[1].meta['seed']}",
             f"High window mean, seed {tracks[2].meta['seed']}"]
    profiles = []
    scale = max(.05, max(coarse_frame(r, frame)[0].max() for r, frame in zip(tracks, frames)))
    for i, (run, frame, name) in enumerate(zip(tracks, frames, names)):
        coarse, theta, p = coarse_frame(run, frame)
        heatmap(fig, (60+354*i, 84, 302, 243), coarse, (theta, p), scale, False, name)
        profiles.append(frame.sum(axis=1)*run.grid.dx)
    fig.text(60, 365, f"Common density scale 0 to {scale:.3g}. Signed densities remain available in the CSV.", size=11)
    xmax = max(r.grid.pmax for r in tracks)
    ax = Axis(fig, (75, 424, 402, 151), (-xmax, xmax), (-.01, max(p.max() for p in profiles)*1.15),
              "Momentum p", "Marginal density", "Momentum distribution")
    for run, value, color in zip(tracks, profiles, COLORS):
        ax.line(run.grid.p, value, color)
    spectra = []
    for run in tracks:
        value = run.m[round(primary[0]/.2):round(primary[1]/.2)+1]
        taper = np.hanning(len(value))
        frequency = np.fft.rfftfreq(len(value), .2)
        band = (frequency > 0) & (frequency <= .5)
        spectra.append((frequency[band], .4 * abs(np.fft.rfft((value-value.mean())*taper)[band])**2
                        / np.dot(taper, taper)))
    ax = Axis(fig, (600, 424, 390, 151), (0, .5), (1e-10, max(max(p) for _, p in spectra)*4),
              "Frequency", "Power per unit frequency", f"Spectrum from t = {primary[0]}–{primary[1]}", log_y=True)
    for (frequency, power), color in zip(spectra, COLORS):
        ax.line(frequency, np.maximum(1e-10, power), color)
    fig.legend(793, 441, names)
    fig.save(out / "08_phase_space.svg")


def modality_figure(out, inference, primary):
    values = inference["modality"].get(f"{primary[0]}-{primary[1]}", {})
    candidates = [(float(e), v) for e, v in values.items()
                  if v.get("bic_improvement", 0) >= 10 and len(v["mixture_maxima"]) >= 2
                  and all(len(p) >= 2 for p in v["KDE_maxima"].values())
                  and v.get("bootstrap_bic_support", 0) >= .8 and
                  v.get("bootstrap_multiple_kde_maxima", 0) >= .8]
    if not candidates:
        return
    fig = Figure("Candidate mixture peak distances and component weights", 950, 286)
    cap = max(max(item["peak_distances"]) for _, item in candidates)*1.2
    ax = Axis(fig, (85, 85, 365, 137), (0, len(candidates)+1), (0, cap), "Candidate amplitude index",
              "Density peak separation", "Distances", x_ticks=[])
    for i, (_, row) in enumerate(candidates, 1):
        ax.scatter([i]*len(row["peak_distances"]), row["peak_distances"])
    ax = Axis(fig, (543, 85, 365, 137), (0, len(candidates)+1), (0, 1), "Candidate amplitude index",
              "Mixture weight", "Weights with 95% paired bootstrap intervals", x_ticks=[])
    for i, (e, row) in enumerate(candidates, 1):
        for j, (weight, (lo, hi)) in enumerate(zip(row["weights"], row["weight_ci"])):
            x = i + (j-1)*.1
            ax.line([x, x], [lo, hi], COLORS[j])
            ax.scatter([x], [weight], COLORS[j])
        fig.text(543+365*i/(len(candidates)+1), 238, f"{e:.1g}", anchor="middle")
    fig.save(out / "09_mixture_candidates.svg")


def plot(raw, results, configs):
    import csv

    out = results / "figures"
    out.mkdir(exist_ok=True)
    runs = load_runs(raw)
    settings = read_json(configs / "main.json")
    primary = settings["qss_start"], settings["end"]
    end = settings["end"]
    trials = {}
    ensemble = complete_main_ensemble(runs, settings)
    for run in ensemble:
        trials.setdefault(run.meta["epsilon"], []).append(run)
    if not trials:
        raise ValueError("Main ensemble is missing")

    def table(name, numeric, binary=()):
        path = results / f"{name}.csv"
        if not path.exists():
            return []
        with path.open(newline="", encoding="utf-8") as data:
            return [{**row, **{key: float(row[key]) if row[key] else None for key in numeric},
                     **{key: row[key] == "True" for key in binary}} for row in csv.DictReader(data)]

    baseline_keys = ((settings["grid"], settings["dt"]), ("fine", settings["dt"]), ("coarse", .1),
                     ("medium", .1), ("fine", .025), ("medium", .025))
    selected = []
    for grid, dt in dict.fromkeys(baseline_keys):
        matches = [r for r in runs if not r.meta["epsilon"] and r.meta["grid"] == grid and r.meta["dt"] == dt]
        if matches:
            selected.append(max(matches, key=lambda run: (run.end, run.meta["role"] == "main_baseline")))
    highest = max(trials)
    initial_figure(out, trials[highest][0])
    baseline_figure(out, selected)
    amplitude_figure(out, runs, trials, end)
    qss = table("qss", ("start", "end", "mean"), ("steady",))
    distribution_figure(out, qss, trials, primary)
    scaling_figure(out, table("spread", ("start", "end", "epsilon", "sd", "sd_lo", "sd_hi",
                                        "variance", "variance_lo", "variance_hi")), primary)
    inference = read_json(results / "inference.json")
    divergence_figure(out, runs, trials,
                      table("kaplan_meier", ("epsilon", "threshold", "time", "survival", "censored")),
                      table("divergence", ("threshold", "tau"), ("event",)),
                      inference["divergence_fits"], end)
    convergence_figure(out, table("convergence", ("start", "end", "epsilon", "baseline_mean_difference",
                                                 "response_difference")),
                       table("numerical_screen", ("start", "end", "epsilon", "ratio")), primary)
    phase_figure(out, runs, ensemble, primary, end)
    long_trajectory_figure(out, runs, ensemble, primary)
    modality_figure(out, inference, primary)


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "raw")
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--configs", type=Path, default=HERE / "configs")
    args = parser.parse_args()
    plot(args.raw, args.results, args.configs)


if __name__ == "__main__":
    cli()
