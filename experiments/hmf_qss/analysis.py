"""NumPy-only diagnostics for the HMF QSS experiment."""

import argparse
import csv
from dataclasses import dataclass
from itertools import combinations
import math
from pathlib import Path

import h5py
import numpy as np

from .initial import Grid, TARGETS, stream
from .run import HERE, INTERVAL, read_json, rows, write_json

FIXED_TIMES = (10, 30, 100, 200, 300, 600)
THRESHOLDS = (.005, .01, .02)
BOOTSTRAPS = 2000


@dataclass
class Run:
    path: Path
    settings: dict
    status: dict
    values: dict

    @property
    def meta(self):
        return self.settings["case"]

    @property
    def grid(self):
        return Grid(**self.settings["dimensions"])

    @property
    def t(self):
        return INTERVAL * np.arange(len(self.values["Mx"]))

    @property
    def m(self):
        return np.hypot(self.values["Mx"], self.values["My"])

    @property
    def end(self):
        return self.status["segments"][-1]["end"]

    def snapshots(self):
        for i, segment in enumerate(self.status["segments"]):
            with h5py.File(self.path / segment["path"]) as h5:
                for step, frame in zip(h5["fields/f/step"][i > 0:], h5["fields/f/value"][i > 0:]):
                    yield segment["start"] + step * INTERVAL, frame[:, :self.grid.nx]


def load_runs(root):
    runs = []
    for path in sorted(Path(root).glob("*/status.json")):
        status = read_json(path)
        if not status["segments"]:
            continue
        series = []
        for index, segment in enumerate(status["segments"]):
            with h5py.File(path.parent / segment["path"]) as h5:
                series.append({key: value[bool(index):] for key, value in rows(h5).items()})
        values = {key: np.concatenate([item[key] for item in series]) for key in series[0]}
        runs.append(Run(path.parent, read_json(path.parent / "settings.json"), status, values))
    return runs


def mean(value, t):
    return float(np.trapz(value, t, axis=-1) / (t[-1] - t[0]))


def window_stats(t, m, start, end):
    inside = (t >= start - 1e-9) & (t <= end + 1e-9)
    time, value = t[inside], m[inside]
    if len(time) < 3 or abs(time[0] - start) > 1e-8 or abs(time[-1] - end) > 1e-8:
        raise ValueError(f"Window [{start}, {end}] is not covered")
    midpoint = (start + end) / 2
    center = time - midpoint
    average = mean(value, time)
    half = time <= midpoint + 1e-9
    second = time >= midpoint - 1e-9
    if not np.any(half & second):
        at_midpoint = np.interp(midpoint, time, value)
        half_mean = mean(np.r_[value[half], at_midpoint], np.r_[time[half], midpoint])
        second_mean = mean(np.r_[at_midpoint, value[second]], np.r_[midpoint, time[second]])
    else:
        half_mean, second_mean = mean(value[half], time[half]), mean(value[second], time[second])
    half_difference = second_mean - half_mean
    trend = mean(center * (value - average), time) * (end - start) / mean(center**2, time)
    oscillations = float(np.sqrt(mean((value - average)**2, time)))
    taper = np.hanning(len(value))
    power = abs(np.fft.rfft(taper * (value - average)))**2
    frequencies = np.fft.rfftfreq(len(value), INTERVAL)
    return dict(mean=average, temporal_sd=oscillations, half_difference=half_difference,
                trend_change=trend, steady=bool(abs(half_difference) <= .005 and abs(trend) <= .005),
                peak_frequency=float(frequencies[1 + np.argmax(power[1:])]))


def baseline_for(run, runs):
    candidates = [other for other in runs if not other.meta["epsilon"]
                  and other.grid == run.grid and other.meta["dt"] == run.meta["dt"]]
    if not candidates:
        raise ValueError(f"No matched baseline for {run.path.name}")
    return max(candidates, key=lambda item: item.end)


def deviations(run, baseline):
    count = min(len(run.t), len(baseline.t))
    components = [run.values[key][:count] - baseline.values[key][:count] for key in ("Mx", "My")]
    return run.t[:count], run.m[:count] - baseline.m[:count], np.hypot(*components)


def moving_rms(t, delta, width=5):
    """Trailing, trapezoid-integrated RMS, timestamped at the right edge."""
    n = round(width / INTERVAL)
    squares = delta**2
    integrated = np.r_[0., np.cumsum((squares[1:] + squares[:-1]) * .5 * INTERVAL)]
    return t[n:], np.sqrt(np.maximum(0., (integrated[n:] - integrated[:-n]) / width))


def divergence(t, delta, threshold=.01, hold=5):
    times, rms = moving_rms(t, delta)
    samples = round(hold / INTERVAL) + 1
    if len(rms) >= samples:
        windows = np.convolve((rms > threshold).astype(np.int32), np.ones(samples, dtype=int), "valid")
        qualifying = np.flatnonzero(windows == samples)
        if len(qualifying):
            return float(times[qualifying[0]]), True
    # Onset during the final hold interval cannot be confirmed.
    return float(max(0, t[-1] - hold)), False


def kaplan_meier(times, events):
    times, events = np.asarray(times), np.asarray(events, dtype=bool)
    survival, greenwood = 1., 0.
    records = [(0., len(times), 0, 0, survival, 0.)]
    for t in np.unique(times):
        at_risk = int(np.count_nonzero(times >= t))
        occurred = int(np.count_nonzero((times == t) & events))
        censored = int(np.count_nonzero((times == t) & ~events))
        survival *= (at_risk - occurred) / at_risk
        if occurred and at_risk > occurred:
            greenwood += occurred / (at_risk * (at_risk - occurred))
        records.append((float(t), at_risk, occurred, censored, survival, survival * np.sqrt(greenwood)))
    return records


def log_survival_normal(z):
    # erfc is accurate for finite arguments. The tail expansion avoids underflow.
    z = np.asarray(z)
    out = np.empty_like(z)
    tail = z > 24
    out[~tail] = [math.log(.5 * math.erfc(v / math.sqrt(2))) for v in z[~tail]]
    far = z[tail]
    inverse = 1 / far**2
    out[tail] = (-far**2 / 2 - np.log(far) - .5 * np.log(2*np.pi)
                 + np.log1p(-inverse + 3*inverse**2 - 15*inverse**3))
    return out


def minimize_simplex(objective, start, step):
    """Nelder–Mead on three transformed parameters of a censored time model."""
    origin = np.asarray(start, dtype=float)
    simplex = np.vstack([origin, origin + np.diag(step)])
    scores = np.array([objective(value) for value in simplex])
    for iteration in range(700):
        order = np.argsort(scores)
        simplex, scores = simplex[order], scores[order]
        if np.max(abs(simplex[1:] - simplex[0])) < 1e-7:
            break
        center = simplex[:-1].mean(axis=0)
        reflected = 2 * center - simplex[-1]
        score = objective(reflected)
        if score < scores[0]:
            expanded = 3 * center - 2 * simplex[-1]
            expanded_score = objective(expanded)
            if expanded_score < score:
                reflected, score = expanded, expanded_score
        elif score >= scores[-2]:
            anchor = reflected if score < scores[-1] else simplex[-1]
            contracted = (center + anchor) / 2
            contracted_score = objective(contracted)
            if contracted_score >= min(score, scores[-1]):
                simplex[1:] = (simplex[1:] + simplex[0]) / 2
                scores[1:] = [objective(value) for value in simplex[1:]]
                continue
            reflected, score = contracted, contracted_score
        simplex[-1], scores[-1] = reflected, score
    best = np.argmin(scores)
    return simplex[best], float(scores[best]), iteration < 699


def censored_fits(epsilon, observed, event):
    epsilon, observed, event = map(np.asarray, (epsilon, observed, event))
    if len(np.unique(epsilon[event])) < 2 or event.sum() < 4:
        return {"events": int(event.sum()), "reason": "Fewer than four events or only one event amplitude"}
    x = np.log(1 / epsilon)
    x0 = x.min()
    centered = x - x0
    log_time = np.log(observed)
    output = {"events": int(event.sum()), "censored": int((~event).sum())}
    for model in ("logarithmic", "power"):
        # The logarithmic-model slope has units of time, while gamma is dimensionless.
        slope_limit = 100*observed.max() if model == "logarithmic" else 30.

        def loss(parameters):
            intercept, slope, scatter = parameters
            if not -15 < scatter < 5 or not -25 < intercept < 30 or abs(slope) > slope_limit:
                return 1e100
            sigma = np.exp(scatter)
            if model == "logarithmic":
                prediction = np.exp(intercept) + slope * centered
                if np.any(prediction <= 0):
                    return 1e100
                log_median = np.log(prediction)
            else:
                log_median = intercept + slope * centered
            z = (log_time - log_median) / sigma
            return float(np.sum(.5*z[event]**2 + scatter + log_time[event] + .5*np.log(2*np.pi))
                         - np.sum(log_survival_normal(z[~event])))

        starting = [np.median(log_time[event]), .25, -1.]
        fits = [minimize_simplex(loss, [starting[0], slope, starting[2]], (.3, .3, .3))
                for slope in (-.1, 0., .3, 2.)]
        parameters, score, converged = min(fits, key=lambda x: x[1])
        intercept, slope, scatter = parameters
        output[model] = dict(
            A=float(np.exp(intercept) - slope*x0) if model == "logarithmic" else None,
            B=float(slope) if model == "logarithmic" else None,
            C=float(np.exp(intercept - slope*x0)) if model == "power" else None,
            gamma=float(slope) if model == "power" else None, log_scatter=float(np.exp(scatter)),
            log_likelihood=-score, AIC=6+2*score, optimizer_converged=bool(converged),
        )
    return output


def ci(values):
    return np.percentile(values, [2.5, 97.5], axis=0)


def sd_summary(matrix, amplitudes, rng):
    """Resample common seed indices jointly for all amplitudes."""
    seeds = matrix.shape[0]
    if seeds < 2:
        raise ValueError("At least two common seeds are required")
    boot = matrix[rng.integers(0, seeds, size=(BOOTSTRAPS, seeds)), :]
    sd = matrix.std(axis=0, ddof=1)
    boot_sd = boot.std(axis=1, ddof=1)
    low, high = ci(boot_sd)
    variance_lo, variance_hi = ci(boot_sd**2)
    quartiles = np.percentile(matrix, [25, 75], axis=0)
    iqlo, iqhi = ci(np.diff(np.percentile(boot, [25, 75], axis=1), axis=0)[0])
    estimates = [
        dict(epsilon=e, n=seeds, sd=float(s), sd_lo=float(l), sd_hi=float(h), variance=float(s*s),
             variance_lo=float(vl), variance_hi=float(vh), iqr=float(q), iqr_lo=float(ql), iqr_hi=float(qh))
        for e, s, l, h, vl, vh, q, ql, qh in zip(amplitudes, sd, low, high, variance_lo, variance_hi,
                                                np.diff(quartiles, axis=0)[0], iqlo, iqhi)
    ]
    return estimates, sd, boot_sd


def scale_fit(amplitudes, sd, boot_sd):
    x = np.log(np.asarray(amplitudes))
    if len(x) < 2 or np.any(sd <= 0):
        return {}
    normalized = (x - x.mean()) / np.sum((x - x.mean())**2)
    usable = np.all(boot_sd > 0, axis=1)
    intervals = ci(np.log(boot_sd[usable]) @ normalized)
    local = np.diff(np.log(sd)) / np.diff(x)
    local_intervals = ci(np.diff(np.log(boot_sd[usable]), axis=1) / np.diff(x))
    estimate = float(normalized @ np.log(sd))
    return dict(sd_exponent=estimate, sd_ci=intervals.tolist(), variance_exponent=2*estimate,
                variance_ci=(2*intervals).tolist(), local_exponents=local.tolist(),
                local_ci=local_intervals.T.tolist(), nondegenerate_bootstraps=int(usable.sum()))


def gaussian_mixtures(samples, n_components):
    """Batch EM with deterministic starts, each row an independent sample."""
    y = np.atleast_2d(samples)
    center = y.mean(axis=1)
    scale = np.maximum(1e-15, y.std(axis=1))
    x = ((y-center[:, None]) / scale[:, None])[:, :, None]
    k, n = n_components, y.shape[1]
    if k == 1:
        log_likelihood = -.5 * (x[:, :, 0]**2).sum(axis=1) - n*np.log(scale*np.sqrt(2*np.pi))
        return np.ones((len(y), 1)), center[:, None], scale[:, None], 2*np.log(n) - 2*log_likelihood
    # Apply a common standardized component SD floor to prevent singular likelihoods.
    best = np.full(len(y), -np.inf)
    best_weight, best_mean, best_sd = [np.empty((len(y), k)) for _ in range(3)]
    for spread in (.5, .8, .96):
        levels = np.linspace((1 - spread) / 2, (1 + spread) / 2, k)
        means = np.quantile(x[:, :, 0], levels, axis=1).T
        variance = np.full_like(means, .7)
        weights = np.full_like(means, 1/k)
        last = np.full(len(x), -np.inf)
        for _ in range(180):
            centered = x - means[:, None, :]
            log_probability = (np.log(weights[:, None, :]) - .5 * (
                np.log(2*np.pi*variance[:, None, :]) + centered**2 / variance[:, None, :]))
            maximum = log_probability.max(axis=2, keepdims=True)
            q = np.exp(log_probability - maximum)
            totals = q.sum(axis=2, keepdims=True)
            likelihood = (np.log(totals) + maximum).sum(axis=(1, 2))
            if np.max(abs(likelihood - last)) < 1e-7:
                break
            last = likelihood
            responsibility = q / totals
            mass = np.maximum(1e-12, responsibility.sum(axis=1))
            updated_mean = (responsibility*x).sum(axis=1) / mass
            variance = np.maximum(.05**2, (
                (responsibility*(x-updated_mean[:, None, :])**2).sum(axis=1) / mass))
            means = updated_mean
            weights = mass / mass.sum(axis=1, keepdims=True)
        improved = likelihood > best
        order = np.argsort(means[improved], axis=1)
        best[improved] = likelihood[improved]
        best_weight[improved] = np.take_along_axis(weights[improved], order, axis=1)
        best_mean[improved] = np.take_along_axis(means[improved], order, axis=1)
        best_sd[improved] = np.take_along_axis(np.sqrt(variance[improved]), order, axis=1)
    return (best_weight, best_mean*scale[:, None]+center[:, None], best_sd*scale[:, None],
            (3*k-1)*np.log(n) - 2*(best-n*np.log(scale)))


def kde(samples, x, factor):
    bandwidth = max(1e-15, np.std(samples, ddof=1) * len(samples)**(-.2) * factor)
    z = (x[:, None] - samples) / bandwidth
    return np.mean(np.exp(-.5*z**2), axis=1) / (bandwidth*np.sqrt(2*np.pi))


def density_peaks(x, density):
    where = np.flatnonzero((density[1:-1] > density[:-2]) & (density[1:-1] >= density[2:])) + 1
    return x[where]


def modality(sample, boot_index=None):
    x = np.linspace(sample.min() - np.std(sample), sample.max() + np.std(sample), 512)
    maxima = {str(bandwidth): density_peaks(x, kde(sample, x, bandwidth)).tolist()
              for bandwidth in (.6, 1., 1.4)}
    result = {"n": len(sample), "KDE_maxima": maxima}
    if len(sample) < 32:
        return result
    fits = [gaussian_mixtures(sample, k) for k in (1, 2, 3)]
    bics = [float(fit[3][0]) for fit in fits]
    best = int(np.argmin(bics))
    weights, centers, sd, _ = fits[best]
    mixture_density = np.sum(weights[0] * np.exp(-.5 * ((x[:, None]-centers[0])/sd[0])**2)
                             / (sd[0] * np.sqrt(2*np.pi)), axis=1)
    peaks = density_peaks(x, mixture_density)
    result.update(BIC=bics, bic_improvement=bics[0]-bics[best], components=best+1,
                  weights=weights[0].tolist(), fitted_centers=centers[0].tolist(),
                  mixture_maxima=peaks.tolist(), peak_distances=np.diff(peaks).tolist())
    if best and bics[0]-bics[best] >= 10 and boot_index is not None:
        samples = sample[boot_index]
        all_weights, improvements = [], []
        for batch in np.array_split(samples, 20):
            fit = gaussian_mixtures(batch, best+1)
            all_weights.extend(fit[0])
            improvements.extend(gaussian_mixtures(batch, 1)[3] - fit[3])
        kde_reproducible = np.mean([len(density_peaks(x, kde(draw, x, 1.))) > 1 for draw in samples])
        result.update(weight_ci=ci(all_weights).T.tolist(),
                      bootstrap_bic_support=float(np.mean(np.asarray(improvements) >= 10)),
                      bootstrap_multiple_kde_maxima=float(kde_reproducible))
    return result


def csv_table(path, records):
    if not records:
        return
    columns = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as table:
        writer = csv.DictWriter(table, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def paired_convergence(reference, comparison, runs, windows):
    ref_base, other_base = baseline_for(reference, runs), baseline_for(comparison, runs)
    records = []
    for start, end in windows:
        if end > min(reference.end, comparison.end, ref_base.end, other_base.end):
            continue
        ref = window_stats(reference.t, reference.m, start, end)["mean"]
        other = window_stats(comparison.t, comparison.m, start, end)["mean"]
        base_ref = window_stats(ref_base.t, ref_base.m, start, end)["mean"]
        base_other = window_stats(other_base.t, other_base.m, start, end)["mean"]
        selection = slice(round(start / INTERVAL), round(end / INTERVAL)+1)
        times = reference.t[selection]
        scalar = (comparison.m[selection] - other_base.m[selection]
                  - reference.m[selection] + ref_base.m[selection])
        vector = [(comparison.values[key][selection] - other_base.values[key][selection]
                   - reference.values[key][selection] + ref_base.values[key][selection])
                  for key in ("Mx", "My")]
        records.append(dict(reference=reference.path.name, comparison=comparison.path.name,
                            kind="grid" if reference.grid.nx != comparison.grid.nx else (
                                "domain" if reference.grid.pmax != comparison.grid.pmax else "step"),
                            epsilon=reference.meta["epsilon"], seed=reference.meta["seed"],
                            start=start, end=end, reference_mean=ref, comparison_mean=other,
                            absolute_mean_difference=abs(other-ref), baseline_mean_difference=abs(base_other-base_ref),
                            response_difference=(other-base_other)-(ref-base_ref),
                            response_trajectory_rms=np.sqrt(mean(scalar**2, times)),
                            vector_response_trajectory_rms=np.sqrt(mean(np.sum(np.square(vector), axis=0), times))))
    return records


def convergence(runs, windows):
    paired = {}
    for run in runs:
        key = tuple(run.meta[k] for k in ("phase", "seed", "epsilon", "limit"))
        paired.setdefault(key, []).append(run)
    records = []
    for group in paired.values():
        candidates = {}
        for run in sorted(group, key=lambda item: item.end):
            candidates[run.grid, run.meta["dt"]] = run
        for reference, comparison in combinations(candidates.values(), 2):
            changes = sum([reference.grid.nx != comparison.grid.nx,
                           reference.grid.pmax != comparison.grid.pmax,
                           reference.meta["dt"] != comparison.meta["dt"]])
            if changes == 1:
                records.extend(paired_convergence(reference, comparison, runs, windows))
    return records


def run_diagnostics(run):
    f_stats = []
    for t, f in run.snapshots():
        near = abs(run.grid.p) >= run.grid.pmax - .25 - 1e-12
        f_stats.append(dict(name=run.path.name, time=t,
                            negative_mass=float(-np.minimum(f, 0).sum() * run.grid.cell),
                            boundary_abs_mass=float(abs(f[near]).sum() * run.grid.cell)))
    results = {f"max_{key}_error": float(abs(run.values[key] - run.values[key][0]).max())
               for key in ("mass", "momentum", "energy")}
    for key in ("I2", "I3"):
        relative = run.values[key] / run.values[key][0] - 1
        results[f"{key}_relative_end"] = float(relative[-1])
        results[f"{key}_relative_max_abs"] = float(abs(relative).max())
    results.update(max_negative_mass=max(item["negative_mass"] for item in f_stats),
                   max_boundary_abs_mass=max(item["boundary_abs_mass"] for item in f_stats),
                   max_solver_zero_error=max(run.status["segments"][0]["errors"].values()))
    return results, f_stats


def matched_matrix(group, values):
    amplitudes = sorted({r.meta["epsilon"] for r in group}, reverse=True)
    observations = {(r.meta["seed"], r.meta["epsilon"]): values[r.path.name] for r in group}
    common = sorted(set.intersection(*[{s for s, a in observations if a == epsilon}
                                       for epsilon in amplitudes]))
    return amplitudes, common, np.array([[observations[s, a] for a in amplitudes] for s in common])


def complete_main_ensemble(runs, config):
    """Keep seeds that reached the analysis horizon at every planned amplitude."""
    eligible = [run for run in runs if run.meta["role"] == "main" and run.end >= config["end"]]
    amplitudes_by_seed = {}
    for run in eligible:
        amplitudes_by_seed.setdefault(run.meta["seed"], set()).add(run.meta["epsilon"])
    amplitudes = set(config["amplitudes"])
    common = {seed for seed, available in amplitudes_by_seed.items() if amplitudes <= available}
    return [run for run in eligible if run.meta["seed"] in common and run.meta["epsilon"] in amplitudes]


def numerical_screen(records, sd_rows, start, end):
    result = []
    for stats in sd_rows:
        pairs = [r["response_difference"] for r in records if r["kind"] == "grid"
                 and r["start"] == start and r["end"] == end and r["epsilon"] == stats["epsilon"]]
        rms = float(np.sqrt(np.mean(np.square(pairs)))) if pairs else None
        sd = stats["sd"]
        result.append(dict(epsilon=stats["epsilon"], matched_resolution_pairs=len(pairs),
                           response_difference_rms=rms,
                           ratio=rms / sd if pairs and sd else None,
                           usable_for_scaling=bool(len(pairs) >= 2 and sd and rms <= .3 * sd)))
    return result


def make_windows(main):
    t, end = main["qss_start"], main["end"]
    windows = [(t, end), (200, 300), (200, end), (300, end), (400, end),
               (t, 800), (600, 800), (t, 1200), (800, 1200)]
    return list(dict.fromkeys((a, b) for a, b in windows if a < b))


def coarse_frame(run, frame):
    theta_edges = np.linspace(-np.pi, np.pi, 65)
    p_edges = np.linspace(-run.grid.pmax, run.grid.pmax, 65)
    theta, p = np.meshgrid(run.grid.theta, run.grid.p)
    summed = np.histogram2d(p.ravel(), theta.ravel(), [p_edges, theta_edges], weights=frame.ravel())[0]
    count = np.histogram2d(p.ravel(), theta.ravel(), [p_edges, theta_edges])[0]
    return summed / np.maximum(1, count), theta_edges, p_edges


def representative_data(runs, out, primary, main):
    records, momentum, structure, fields = [], [], [], {}
    epsilon = max((r.meta["epsilon"] for r in main), default=0.)
    high_amplitude = sorted([r for r in main if r.meta["epsilon"] == epsilon],
                            key=lambda r: window_stats(r.t, r.m, *primary)["mean"])
    extremes = {high_amplitude[0].path.name, high_amplitude[-1].path.name} if high_amplitude else set()
    extreme_patterns = {(r.meta["seed"], r.meta["epsilon"]) for r in high_amplitude if r.path.name in extremes}
    for run in runs:
        endpoints = {0, 300, 600, 800, 1200, run.end}
        if (run.meta["role"] not in ("main_baseline", "resolution", "long", "mode")
                and run.path.name not in extremes and run.end <= primary[1]):
            continue
        if (run.meta["role"] == "resolution" and run.meta["seed"] > 1 and
                (run.meta["seed"], run.meta["epsilon"]) not in extreme_patterns):
            continue
        # Fixed representative runs can have more than one stored endpoint.
        for t, frame in run.snapshots():
            if t not in endpoints:
                continue
            coarse, theta, p = coarse_frame(run, frame)
            marginal = frame.sum(axis=1)*run.grid.dx
            if run.path.name in extremes or run.meta["role"] == "main_baseline":
                fields.setdefault(t, []).append((run, coarse, marginal))
            records.extend(dict(name=run.path.name, time=t, theta=(x0+x1)/2, p=(p0+p1)/2,
                                density=round(float(value), 9))
                           for k, (p0, p1) in enumerate(zip(p, p[1:]))
                           for (x0, x1), value in zip(zip(theta, theta[1:]), coarse[k]))
            momentum.extend(dict(name=run.path.name, time=t, p=float(p), marginal=float(v))
                            for p, v in zip(run.grid.p, marginal))
    for t, items in fields.items():
        for (left, f_left, p_left), (right, f_right, p_right) in combinations(items, 2):
            if left.grid == right.grid:
                coarse_cell = 2*np.pi*2*left.grid.pmax / (64*64)
                structure.append(dict(time=t, left=left.path.name, right=right.path.name,
                                      phase_L1=float(abs(f_left-f_right).sum()*coarse_cell),
                                      momentum_L1=float(abs(p_left-p_right).sum()*left.grid.dp)))
    if records:
        # The long-format grid is large and repetitive. Fix the gzip timestamp for reproducibility.
        import gzip
        import io
        with (out / "phase_space.csv.gz").open("wb") as output:
            with gzip.GzipFile(fileobj=output, mode="wb", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as table:
                    writer = csv.DictWriter(table, fieldnames=list(records[0]), lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(records)
        csv_table(out / "momentum.csv", momentum)
    csv_table(out / "distribution_distances.csv", structure)


def analyze(raw, out, configs, pilot_only=False):
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(raw)
    if not runs:
        raise ValueError("No verified segments to analyze")
    main = {"qss_start": 200, "end": 300} if pilot_only else read_json(configs / "main.json")
    windows = make_windows(main)
    primary = main["qss_start"], main["end"]
    rng = stream("statistics")
    qss, blocks, inventories, snapshots, fixed, events, conservation = [], [], [], [], [], [], []
    initial_records, segment_records = {}, []
    for run in runs:
        details = read_json(run.path / "initial.json")
        initial_records[run.path.name] = details
        for record in run.status["attempts"]:
            segment_records.append({"name": run.path.name, **record})
        errors, frame_records = run_diagnostics(run)
        snapshots.extend(frame_records)
        spent = sum(a["elapsed"] for a in run.status["attempts"])
        inventories.append(dict(**run.meta, nx=run.grid.nx, nv=run.grid.nv, pmax=run.grid.pmax,
                                completed_to=run.end, status=run.status["status"], attempts=len(run.status["attempts"]),
                                elapsed_seconds=spent, output_bytes=sum(r["bytes"] for r in run.status["segments"]),
                                max_generation_error=max(abs(details["observables"][key] - target)
                                                         for key, target in TARGETS.items()), **errors))
        if run.meta["role"].endswith("baseline"):
            conservation.extend(dict(name=run.path.name, time=float(t), **{key: float(value[i])
                                     for key, value in run.values.items()}) for i, t in enumerate(run.t))
        for start, end in windows:
            if end <= run.end:
                qss.append(dict(name=run.path.name, start=start, end=end,
                                **window_stats(run.t, run.m, start, end)))
        for start in range(0, run.end, 50):
            if start + 50 <= run.end:
                blocks.append(dict(name=run.path.name, start=start, end=start+50,
                                   **window_stats(run.t, run.m, start, start+50)))
        if run.meta["epsilon"]:
            baseline = baseline_for(run, runs)
            t, scalar, vector = deviations(run, baseline)
            for instant in FIXED_TIMES:
                if instant <= t[-1]:
                    index = round(instant / INTERVAL)
                    fixed.append(dict(name=run.path.name, time=instant, M=run.m[index],
                                      difference=scalar[index], vector_difference=vector[index]))
            for threshold in THRESHOLDS:
                tau, event = divergence(t, scalar, threshold)
                events.append(dict(name=run.path.name, threshold=threshold, tau=tau, event=event))
    first = min(record["started"] for record in segment_records)
    last = max(record["started"] + record["elapsed"] for record in segment_records)
    conv = convergence(runs, windows)
    main_runs = [] if pilot_only else complete_main_ensemble(runs, main)
    by_name = {r.path.name: r for r in main_runs}
    summary = dict(cases=len(runs), completed=sum(r.status["status"] == "complete" for r in runs),
                   verified_segments=sum(len(r.status["segments"]) for r in runs),
                   attempts=len(segment_records), solver_windows_seconds=last-first,
                   sum_elapsed_seconds=sum(x["elapsed_seconds"] for x in inventories),
                   first_solver_start=first, last_solver_end=last, primary_window=list(primary),
                   solver_sha256=sorted({r.settings["solver_sha256"] for r in runs}),
                   main_verified_through_horizon=sum(r.meta["role"] == "main" and r.end >= main["end"]
                                                      for r in runs) if not pilot_only else 0)
    bootstrap_rows, fixed_summary, km, traces, distances, spectra = [], [], [], [], [], []
    fits, modes, scale, screen = {}, {}, {}, []
    if main_runs:
        t = INTERVAL * np.arange(round(main["end"]/INTERVAL) + 1)
        baseline = baseline_for(main_runs[0], runs)
        for epsilon in sorted({r.meta["epsilon"] for r in main_runs}, reverse=True):
            group = [r for r in main_runs if r.meta["epsilon"] == epsilon]
            data = np.array([r.m[:len(t)] for r in group])
            scalar, vector = map(np.asarray, zip(*[tuple(v[:len(t)] for v in deviations(r, baseline)[1:])
                                                   for r in group]))
            rms_scalar = np.sqrt(np.mean(scalar**2, axis=0))
            rms_vector = np.sqrt(np.mean(vector**2, axis=0))
            quantiles = np.percentile(data, [10, 50, 90], axis=0)
            traces.extend(dict(epsilon=epsilon, time=float(x), baseline=float(base), lo=float(lo),
                               median=float(mid), hi=float(hi), sd=float(sd), scalar_rms=float(ds),
                               vector_rms=float(dv))
                          for x, base, lo, mid, hi, sd, ds, dv in zip(
                              t, baseline.m, *quantiles, data.std(axis=0, ddof=1), rms_scalar, rms_vector))
            for threshold in THRESHOLDS:
                times, occurred = zip(*[divergence(t, row[:len(t)], threshold) for row in scalar])
                km.extend(dict(epsilon=epsilon, threshold=threshold, time=x, at_risk=n, events=d,
                               censored=c, survival=s, greenwood_se=se)
                          for x, n, d, c, s, se in kaplan_meier(times, occurred))
                distances.extend(dict(epsilon=epsilon, threshold=threshold, tau=tau, event=event)
                                 for tau, event in zip(times, occurred))
        for threshold in THRESHOLDS:
            group = [r for r in distances if r["threshold"] == threshold]
            fits[str(threshold)] = censored_fits([r["epsilon"] for r in group],
                                                [r["tau"] for r in group], [r["event"] for r in group])
        for instant in FIXED_TIMES:
            points = {row["name"]: row for row in fixed if row["time"] == instant and row["name"] in by_name}
            if not points:
                continue
            group = [run for run in main_runs if run.path.name in points]
            arrays = [matched_matrix(group, {name: row[key] for name, row in points.items()})
                      for key in ("M", "difference", "vector_difference")]
            amplitudes, common, _ = arrays[0]
            if len(common) < 2:
                continue
            index = rng.integers(0, len(common), size=(BOOTSTRAPS, len(common)))
            estimates = []
            for name, (_, _, matrix) in zip(("variance", "scalar_rms", "vector_rms"), arrays):
                if name == "variance":
                    value = matrix.var(axis=0, ddof=1)
                    bootstrap = matrix[index].var(axis=1, ddof=1)
                else:
                    value = np.sqrt(np.mean(matrix**2, axis=0))
                    bootstrap = np.sqrt(np.mean(matrix[index]**2, axis=1))
                lo, hi = ci(bootstrap)
                estimates.append({name: value, name+"_lo": lo, name+"_hi": hi})
            for j, epsilon in enumerate(amplitudes):
                fixed_summary.append(dict(epsilon=epsilon, time=instant, n=len(common),
                                          **{k: v[j] for result in estimates for k, v in result.items()}))
        for window in windows:
            points = {p["name"]: p["mean"] for p in qss if (p["start"], p["end"]) == window}
            group = [r for r in main_runs if r.path.name in points]
            if not group:
                continue
            amplitudes, common, sample = matched_matrix(group, points)
            if len(common) < 2:
                continue
            estimates, sd, boot_sd = sd_summary(sample, amplitudes, rng)
            bootstrap_rows.extend(dict(start=window[0], end=window[1], **row) for row in estimates)
            key = f"{window[0]}-{window[1]}"
            comparison = [row for row in conv if row["reference"] in by_name or row["comparison"] in by_name]
            checked = numerical_screen(comparison, estimates, *window)
            eligible = np.array([row["usable_for_scaling"] for row in checked])
            screen.extend(dict(start=window[0], end=window[1], **row) for row in checked)
            scale[key] = dict(descriptive=scale_fit(amplitudes, sd, boot_sd))
            scale[key]["resolution_screened"] = scale_fit(np.array(amplitudes)[eligible], sd[eligible],
                                                           boot_sd[:, eligible])
            index = rng.integers(0, len(common), size=(BOOTSTRAPS, len(common))) if window == primary else None
            modes[key] = {str(epsilon): modality(sample[:, i], index) for i, epsilon in enumerate(amplitudes)}
        amplitudes, common, _ = matched_matrix(main_runs, {r.path.name: 0 for r in main_runs})
        summary.update(main_cases=len(main_runs), main_amplitudes=amplitudes, common_seeds=common)

    for run in runs:
        representative = run.meta["role"] in ("main_baseline", "resolution", "long", "mode") or run.end > primary[1]
        if not representative or run.end < primary[1]:
            continue
        mask = (run.t >= primary[0]) & (run.t <= primary[1])
        value = run.m[mask]
        taper = np.hanning(len(value))
        frequency = np.fft.rfftfreq(len(value), INTERVAL)
        power = abs(np.fft.rfft((value-value.mean())*taper))**2
        power *= 2*INTERVAL/np.dot(taper, taper)
        spectra.extend(dict(name=run.path.name, frequency=float(f), power=float(p))
                       for f, p in zip(frequency, power) if 0 < f <= .5)

    modes_by_amplitude = {}
    primary_points = {row["name"]: row for row in qss if (row["start"], row["end"]) == primary}
    for run in runs:
        if (run.meta["role"] == "mode" or run.path.name in by_name) and run.path.name in primary_points:
            key = run.meta["limit"], run.meta["epsilon"]
            modes_by_amplitude.setdefault(key, []).append(primary_points[run.path.name])
    mode_comparison = []
    for (limit, epsilon), group in sorted(modes_by_amplitude.items()):
        if not any(key[0] != limit and key[1] == epsilon for key in modes_by_amplitude):
            continue
        values = [item["mean"] for item in group]
        mode_comparison.append(dict(limit=limit, epsilon=epsilon, n=len(values),
                                    mean=np.mean(values), sd=np.std(values, ddof=1) if len(values)>1 else None,
                                    steady=sum(item["steady"] for item in group),
                                    mean_temporal_sd=np.mean([item["temporal_sd"] for item in group])))
    tables = dict(runs=inventories, qss=qss, blocks=blocks, conservation=conservation, snapshots=snapshots,
                  fixed_samples=fixed, fixed_summary=fixed_summary, divergence=events, kaplan_meier=km,
                  convergence=conv, spread=bootstrap_rows, numerical_screen=screen, spectra=spectra,
                  mode_comparison=mode_comparison)
    # Figures use the unrounded series. The aggregate time series is retained at unit intervals.
    csv_table(out / "trajectories.csv", [row for row in traces if abs(row["time"]-round(row["time"])) < 1e-8])
    for name, records in tables.items():
        csv_table(out / f"{name}.csv", records)
    write_json(out / "summary.json", summary)
    write_json(out / "initial.json", initial_records)
    write_json(out / "execution.json", segment_records)
    write_json(out / "inference.json", dict(scaling=scale, modality=modes, divergence_fits=fits))
    if not pilot_only:
        representative_data(runs, out, primary, main_runs)
    return runs, tables, traces


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=HERE / "raw")
    parser.add_argument("--configs", type=Path, default=HERE / "configs")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    analyze(args.raw, args.out, args.configs, args.pilot)


if __name__ == "__main__":
    cli()
