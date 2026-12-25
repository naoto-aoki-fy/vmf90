"""Run WBIC time evolution sweeps and save the distributions."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass, replace
from decimal import Decimal, DecimalException, ROUND_HALF_UP
from fractions import Fraction
import math
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

import numpy as np

from evaluate_wbic import ENERGY, MAGNETIZATION, geometric_terms
from hmf import HMF
from run_wbic import add_sampling_argument, set_waterbag, wbic_half_widths


SERIES = ("dt", "n_theta", "n_p", "p_max")
GRID_COUNTS = {"n_theta", "n_p"}
MANIFEST = "manifest.tsv"
MANIFEST_COLUMNS = (
    "file", "series", *SERIES, "dtheta", "dp", "e", "m0", "sampling", "t_eval", "time",
    "n_steps", "initial_mass", "initial_energy", "initial_magnetization",
    "final_mass", "final_energy", "final_magnetization",
)


class JobError(RuntimeError):
    """A computation or save failed and has already been logged."""


@dataclass(frozen=True)
class Condition:
    dt: float
    n_theta: int
    n_p: int
    p_max: float

    @property
    def dtheta(self):
        return math.tau / self.n_theta

    @property
    def dp(self):
        return 2.0 * self.p_max / (self.n_p - 1)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for parameter in SERIES:
        name = parameter.replace("_", "-")
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--{name}", metavar="VALUE[,VALUE,...]", help="explicit candidate list")
        group.add_argument(f"--{name}-geometric", nargs=3, metavar=("START", "STOP", "RATIO"),
                           help="geometric candidate sequence")
        parser.add_argument(f"--base-{name}", metavar="VALUE", help="override the last candidate")
    parser.add_argument("--e", type=float, default=ENERGY, help="initial energy (default: %(default)s)")
    parser.add_argument("--m0", type=float, default=MAGNETIZATION,
                        help="initial magnetization (default: %(default)s)")
    parser.add_argument("--t-eval", type=float, default=1.0, help="evaluation time (default: %(default)s)")
    add_sampling_argument(parser)
    parser.add_argument("--output", type=Path, required=True, help="directory for the NPZ files and manifest")
    parser.add_argument("-j", "--jobs", type=int, default=1, metavar="N",
                        help="maximum concurrent jobs (default: %(default)s)")
    parser.add_argument("--progress-interval", type=float, default=30, metavar="SECONDS",
                        help="seconds between intermediate progress updates, 0 disables them "
                             "(default: %(default)s)")
    return parser


def positive_decimal(text):
    value = Decimal(text)
    if not value.is_finite() or value <= 0:
        raise ValueError("expected a finite positive value")
    return value


def parameter_candidates(args, parameter):
    """Read one candidate specification and its baseline before float conversion."""
    count = parameter in GRID_COUNTS
    parse_value = int if count else positive_decimal
    explicit = getattr(args, parameter)
    bounds = getattr(args, f"{parameter}_geometric")
    baseline = getattr(args, f"base_{parameter}")
    name = parameter.replace("_", "-")
    try:
        if explicit is not None:
            values = [parse_value(text) for text in explicit.split(",")]
        else:
            start, stop = map(positive_decimal, bounds[:2])
            terms = geometric_terms(start, stop, bounds[2])
            values = ([int(term.to_integral_value(rounding=ROUND_HALF_UP)) for term in terms]
                      if count else list(terms))
        base = values[-1] if baseline is None else parse_value(baseline)
    except (ValueError, DecimalException) as error:
        raise ValueError(f"--{name}: {error}") from error
    unique = dict.fromkeys(values)
    if base not in unique:
        raise ValueError(f"--base-{name} must be one of the generated --{name} candidates")
    if count:
        return list(unique), base

    # Two distinct decimal terms may map to the same solver input. Keep the
    # exact baseline representative for the momentum coupling calculation.
    solver_values = {}
    for value in unique:
        numeric = float(value)
        if not 0.0 < numeric < math.inf:
            raise ValueError(f"--{name} candidates must be finite and positive in float64")
        solver_values.setdefault(numeric, value)
    solver_values[float(base)] = base
    return list(solver_values.values()), base


def calculation_conditions(args):
    """Map each distinct solver condition to all of its series memberships."""
    candidates = {}
    baseline = {}
    for parameter in SERIES:
        candidates[parameter], baseline[parameter] = parameter_candidates(args, parameter)

    base = Condition(float(baseline["dt"]), baseline["n_theta"], baseline["n_p"],
                     float(baseline["p_max"]))
    conditions = {base: set(SERIES)}
    for parameter, values in candidates.items():
        for value in values:
            if parameter == "p_max":
                intervals = (base.n_p - 1) * Fraction(value) / Fraction(baseline["p_max"])
                coupled_n_p = 1 + math.floor(intervals + Fraction(1, 2))
                condition = replace(base, p_max=float(value), n_p=coupled_n_p)
            else:
                solver_value = value if parameter in GRID_COUNTS else float(value)
                condition = replace(base, **{parameter: solver_value})
            conditions.setdefault(condition, set()).add(parameter)
    return conditions


def time_steps(t_eval, dt):
    ratio = t_eval / dt
    if math.isfinite(ratio) and ratio < 2**63:
        steps = round(ratio)
        if (steps > 0 or t_eval == 0.0) and abs(ratio - steps) <= min(4 * math.ulp(ratio), 0.25):
            return steps
    raise ValueError(f"t_eval / dt must be an integer step count (t_eval={t_eval}, dt={dt})")


def validate_conditions(conditions, args):
    """Check every condition before creating any solver or writing any output."""
    if not math.isfinite(args.t_eval) or args.t_eval < 0.0:
        raise ValueError("--t-eval must be finite and nonnegative")

    prepared = {}
    errors = []
    max_count = np.iinfo(np.intc).max - 1
    max_cells = sys.maxsize // np.dtype(np.float64).itemsize
    for condition in conditions:
        dt, n_theta, n_p, p_max = (getattr(condition, name) for name in SERIES)
        try:
            if not (2 <= n_theta <= max_count and 2 <= n_p <= max_count):
                raise ValueError(f"N_theta and N_p must be between 2 and {max_count}")
            if (n_theta + 1) * n_p > max_cells:
                raise ValueError("the solver grid is too large to address")
            if not 0.0 < p_max <= math.sqrt(sys.float_info.max) or condition.dp / 6 == 0.0:
                raise ValueError("p_max must be finite and positive with representable momentum spacing")
            if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(dt * p_max):
                raise ValueError("dt must be finite and positive with a finite dt*p_max")
            steps = time_steps(args.t_eval, dt)
            a, b = wbic_half_widths(args.e, args.m0, p_max)
            if args.sampling == "point":
                # Use the solver's coordinate formula at the two grid points nearest zero.
                theta_min = min(abs(-math.pi + i * condition.dtheta)
                                for i in ((n_theta - 1) // 2, n_theta // 2))
                p_min = min(abs(-p_max + j * condition.dp)
                            for j in ((n_p - 1) // 2, n_p // 2))
                if a < theta_min or b < p_min:
                    raise ValueError("the waterbag contains no grid points")
            prepared[condition] = (steps, a, b)
        except ValueError as error:
            errors.append(f"{condition}: {error}")
    if errors:
        raise ValueError("\n".join(errors))
    return prepared


def evolve(condition, prepared, args, on_step=None):
    """Initialize and advance by separate one-step calls, matching run_wbic.py."""
    n_steps, a, b = prepared
    with HMF(condition.n_theta, condition.n_p, condition.p_max, condition.dt, n_steps=1) as sim:
        set_waterbag(sim, a, b, sampling=args.sampling)
        initial = sim.observables()
        for step in range(1, n_steps + 1):
            sim.advance()
            if on_step is not None:
                on_step(step)
        final = sim.observables()
        theta, p = sim.grid()
        f = sim.get_f()
    metadata = {name: getattr(condition, name) for name in (*SERIES, "dtheta", "dp")}
    metadata.update(e=args.e, m0=args.m0, sampling=args.sampling, t_eval=args.t_eval,
                    time=final.time, n_steps=n_steps)
    for phase, obs in (("initial", initial), ("final", final)):
        metadata.update({f"{phase}_mass": obs.mass, f"{phase}_energy": obs.energy,
                         f"{phase}_magnetization": math.hypot(obs.mx, obs.my)})
    return metadata, f, theta, p


def log(message):
    print(message, file=sys.stderr, flush=True)


def run_jobs(conditions, prepared, args):
    jobs = list(enumerate(conditions, 1))
    total = len(jobs)
    workers = min(args.jobs, total)
    completed = 0
    failed = False
    lock = Lock()
    job_label = "job" if total == 1 else "jobs"
    worker_label = "worker" if workers == 1 else "workers"
    log(f"Running {total} {job_label} with {workers} {worker_label}")

    def run_job(index, condition):
        nonlocal completed, failed
        job = f"job={index}/{total}"
        steps = prepared[condition][0]
        details = " ".join(f"{name}={getattr(condition, name)}" for name in SERIES)
        with lock:
            # A worker can take another future before the main thread cancels it.
            if failed:
                return
            started = last_update = perf_counter()
            log(f"[START] {job} {details} steps={steps}")

        def report_progress(step):
            nonlocal last_update
            now = perf_counter()
            if now - last_update >= args.progress_interval:
                with lock:
                    log(f"[PROGRESS] {job} step={step}/{steps} ({step / steps:.1%}) "
                        f"elapsed={now - started:.1f}s")
                last_update = now

        filename = f"condition_{index:04d}.npz"
        try:
            on_step = report_progress if args.progress_interval else None
            metadata, f, theta, p = evolve(condition, prepared[condition], args, on_step)
            np.savez_compressed(args.output / filename, f=f, theta=theta, p=p, **metadata)
        except Exception as error:
            with lock:
                failed = True
                log(f"[ERROR] {job} {details} steps={steps} {type(error).__name__}: {error}")
            raise JobError from error

        with lock:
            completed += 1
            log(f"[DONE] {job} completed={completed}/{total} "
                f"elapsed={perf_counter() - started:.1f}s file={filename}")
        memberships = ",".join(name for name in SERIES if name in conditions[condition])
        return dict(file=filename, series=memberships, **metadata)

    if workers == 1:
        return [run_job(index, condition) for index, condition in jobs]

    rows = [None] * total
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(run_job, index, condition): index - 1 for index, condition in jobs}
        try:
            for future in as_completed(futures):
                rows[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return rows


def write_tsv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = make_parser()
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    if not math.isfinite(args.progress_interval) or args.progress_interval < 0:
        parser.error("--progress-interval must be finite and nonnegative")
    try:
        conditions = calculation_conditions(args)
        prepared = validate_conditions(conditions, args)
        args.output.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        rows = run_jobs(conditions, prepared, args)
        write_tsv(args.output / MANIFEST, MANIFEST_COLUMNS, rows)
        log(f"Completed {len(rows)}/{len(rows)} jobs in {perf_counter() - started:.1f}s")
    except JobError:
        raise SystemExit(1) from None
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
