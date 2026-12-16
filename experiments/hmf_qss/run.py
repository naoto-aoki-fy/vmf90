"""Run the unchanged vmf90 HMF executable with verified, resumable checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import h5py
import numpy as np

from .initial import Grid, TARGETS, TOLERANCE, make_initial, seed_table, verify

HERE = Path(__file__).resolve().parent
OBSERVABLES = (*TARGETS, "en_int", "I2", "I3")
INTERVAL = .2


@dataclass(frozen=True)
class Case:
    name: str
    role: str
    grid: str
    dt: float
    end: int
    phase: str = ""
    epsilon: float = 0.
    seed: int = -1
    limit: int = 6
    chunk: int = 50
    snapshot_interval: int = 10


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(h5):
    return {key: h5[f"observables/{key}/value"][:] for key in OBSERVABLES}


def validate_segment(path, grid, n_top, snapshots, source, first):
    with h5py.File(path) as h5, h5py.File(source) as initial:
        values = rows(h5)
        t = h5["observables/mass/time"][:]
        f = h5["fields/f/value"]
        reference = initial["/f"][:] if first else initial["fields/f/value"][-1, :, :grid.nx]
        np.testing.assert_array_equal(f[0, :, :grid.nx], reference)
        np.testing.assert_array_equal(f[0, :, grid.nx], reference[:, 0])
        np.testing.assert_allclose(t, INTERVAL * np.arange(n_top + 1), atol=2e-9, rtol=0)
        field_time = h5["fields/f/time"][:]
        step = np.arange(snapshots + 1) * (n_top // snapshots)
        np.testing.assert_array_equal(h5["fields/f/step"][:], step)
        np.testing.assert_allclose(field_time, t[step], atol=2e-9, rtol=0)
        if not all(len(value) == len(t) and np.all(np.isfinite(value)) for value in values.values()):
            raise ValueError("Missing or nonfinite observables")
        if not np.all(np.isfinite(f[-1])):
            raise ValueError("Nonfinite checkpoint")
        if first:
            if h5["parameters/IC_normalization"][()] != b"check":
                raise ValueError("Expected validation without renormalization")
            return verify({k: v[0] for k, v in values.items()})
        differences = {k: float(abs(v[0] - initial[f"observables/{k}/value"][-1]))
                       for k, v in values.items()}
        if max(differences.values()) > TOLERANCE:
            raise ValueError(f"Checkpoint discontinuity: {differences}")
        return differences


def execute(case, grid, table, root, solver, solver_hash, deadline):
    work = root / case.name
    work.mkdir(exist_ok=True)
    with (work / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return execute_locked(case, grid, table, work, solver, solver_hash, deadline)


def execute_locked(case, grid, table, work, solver, solver_hash, deadline):
    if case.chunk < 1 or case.snapshot_interval < 1 or case.end < 1:
        raise ValueError("Duration, checkpoint period, and snapshot interval must be positive")
    if case.chunk % case.snapshot_interval or case.end % case.snapshot_interval:
        raise ValueError("Checkpoint period and duration must be multiples of snapshot interval")
    n_steps = round(INTERVAL / case.dt)
    if n_steps < 1 or not math.isclose(n_steps * case.dt, INTERVAL):
        raise ValueError("Time step must divide the observable interval")
    repack = shutil.which("h5repack")
    modes = [] if table is None else [list(mode) for mode in table["modes"]]
    coefficients = [] if table is None else table["accepted"][case.seed]["coefficients"]
    settings = dict(case=asdict(case), dimensions=asdict(grid), solver_sha256=solver_hash,
                    modes=modes, coefficients=coefficients)
    # End time can be extended at a checkpoint without changing the trajectory.
    settings["case"].pop("end")
    config = work / "settings.json"
    initial = work / "initial.h5"
    if config.exists():
        if read_json(config) != settings:
            raise ValueError(f"Run settings differ in {work}")
    else:
        details = make_initial(initial, grid, case.epsilon, modes, coefficients)
        write_json(work / "initial.json", details)
        write_json(config, settings)
    state = work / "status.json"
    outcome = read_json(state) if state.exists() else dict(segments=[], attempts=[])
    known = {attempt["path"] for attempt in outcome["attempts"]}
    for orphan in work.glob("*-*-*/HMF_in"):
        # Recover attempt records from interrupted invocations predating the running journal.
        first, last, _ = map(int, orphan.parent.name.split("-"))
        relative = str(orphan.with_name("hmf.h5").relative_to(work))
        if relative not in known:
            outcome["attempts"].append(dict(start=first, end=last, path=relative,
                                            started=orphan.stat().st_mtime, status="running"))
    for attempt in outcome["attempts"]:
        if attempt["status"] == "running":
            prefix = (work / attempt["path"]).parent
            latest = max((file.stat().st_mtime for file in prefix.iterdir()), default=attempt["started"])
            attempt.update(status="interrupted", elapsed=max(0., latest - attempt["started"]),
                           error="Invocation ended before verification; elapsed time is a lower bound")
    outcome.update(status="running", target=case.end)
    write_json(state, outcome)
    previous = initial.resolve()
    position = 0
    for segment in outcome["segments"]:
        if segment["start"] != position:
            raise ValueError(f"Checkpoint gap in {work}")
        current = (work / segment["path"]).resolve()
        validate_segment(current, grid, round((segment["end"] - position) / INTERVAL),
                         (segment["end"] - position) // case.snapshot_interval, previous, position == 0)
        previous = current
        position = segment["end"]
    if position > case.end:
        raise ValueError("Requested end precedes verified checkpoints")
    while position < case.end:
        remaining = deadline - time.time()
        if remaining <= 0:
            break
        endpoint = min(position + case.chunk, case.end)
        attempt = len(outcome["attempts"])
        folder = work / f"{position:04d}-{endpoint:04d}-{attempt:03d}"
        while folder.exists():
            attempt += 1
            folder = work / f"{position:04d}-{endpoint:04d}-{attempt:03d}"
        folder.mkdir()
        n_top = round((endpoint - position) / INTERVAL)
        n_images = (endpoint - position) // case.snapshot_interval
        options = dict(model="HMF", Nx=grid.nx, Nv=grid.nv, vmax=grid.pmax, DT=case.dt,
                       n_steps=n_steps, n_top=n_top, n_images=n_images, Nedf=0, Hfield=0,
                       n_pmoments=0, n_hmoments=0, IC="from_snapshot" if position else "from_file",
                       IC_file=os.path.relpath(previous, folder), IC_dataset="/f", IC_step=-1,
                       IC_normalization="none" if position else "check")
        (folder / "HMF_in").write_text("".join(f"{k} = {v}\n" for k, v in options.items()))
        current = folder / "hmf.h5"
        started = time.time()
        record = dict(start=position, end=endpoint, path=str(current.relative_to(work)),
                      started=started, status="running", elapsed=0.)
        outcome["attempts"].append(record)
        write_json(state, outcome)
        try:
            with (folder / "solver.log").open("w") as log:
                subprocess.run([str(solver)], cwd=folder, stdout=log, stderr=subprocess.STDOUT,
                               timeout=remaining, check=True)
                # The solver allocates 128 frames in its first HDF5 chunk.
                if repack:
                    compact = folder / "compact.h5"
                    subprocess.run([repack, "-l", "CONTI", str(current), str(compact)],
                                   stdout=log, stderr=subprocess.STDOUT,
                                   timeout=max(.001, deadline - time.time()), check=True)
                    compact.replace(current)
            record["errors"] = validate_segment(current, grid, n_top, n_images, previous, position == 0)
        except (subprocess.SubprocessError, OSError, ValueError, AssertionError) as error:
            record.update(status="failed", error=str(error), elapsed=time.time() - started)
            outcome.update(status="paused" if isinstance(error, subprocess.TimeoutExpired) else "failed")
            write_json(state, outcome)
            return outcome
        record.update(status="verified", elapsed=time.time() - started, bytes=current.stat().st_size)
        outcome["segments"].append(record)
        write_json(state, outcome)
        previous = current.resolve()
        position = endpoint
    outcome.update(status="complete" if position == case.end else "paused")
    write_json(state, outcome)
    return outcome


def pilot_plan(config):
    end, amplitudes = config["end"], config["amplitudes"]
    cases = [Case(f"pilot-base-{grid}-{dt:g}", "pilot_baseline", grid, dt, end)
             for grid, dt in config["baseline"]]
    cases = [Case(**{**asdict(case), "end": config.get("extended_baselines", {}).get(case.name, end)})
             for case in cases]
    for seed in range(config["count"]):
        for epsilon in amplitudes:
            for grid in config["paired_grids"]:
                cases.append(Case(f"pilot-{grid}-s{seed}-e{epsilon:g}", "pilot", grid,
                                  config["dt"], end, "pilot", epsilon, seed))
    for grid, dt in config["extra"]:
        for epsilon in (amplitudes[0], amplitudes[-1]):
            cases.append(Case(f"pilot-{grid}-{dt:g}-s0-e{epsilon:g}", "pilot_convergence",
                              grid, dt, end, "pilot", epsilon, 0))
    return cases


def main_plan(config):
    grid, dt, end = (config[key] for key in ("grid", "dt", "end"))
    chunk, snapshots = (config[key] for key in ("chunk", "snapshot_interval"))
    cases = [Case("main-base", "main_baseline", grid, dt, end, chunk=chunk,
                  snapshot_interval=snapshots)]
    cases.extend(Case(f"main-s{seed:03d}-a{index}", "main", grid, dt, end, "main",
                      epsilon, seed, chunk=chunk, snapshot_interval=snapshots)
                 for seed in range(config["count"])
                 for index, epsilon in enumerate(config["amplitudes"]))
    return cases


def parallel(cases, configuration, seeds, root, solver, workers, deadline):
    if not 1 <= workers <= 4:
        raise ValueError("The experiment allows at most four solver processes")
    root.mkdir(parents=True, exist_ok=True)
    binary_hash = hashlib.sha256(solver.read_bytes()).hexdigest()

    def run(case):
        if time.time() >= deadline:
            return False
        table = seeds[f"{case.phase}-{case.limit}"] if case.epsilon else None
        result = execute(case, Grid(*configuration[case.grid]), table, root, solver, binary_hash, deadline)
        seconds = sum(segment["elapsed"] for segment in result["attempts"])
        print(f"{case.name}: {result['status']} ({seconds:.1f} s)", flush=True)
        return result["status"] == "complete"

    # A root lock prevents independent invocations from exceeding the process ceiling.
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return all(list(executor.map(run, cases)))


def prepare_pilot(config):
    grids = [Grid(*values) for values in config["grids"].values()]
    amplitudes = config["amplitudes"]
    seeds = seed_table("pilot", config["count"], 6, grids, max(amplitudes))
    rejected = len(seeds["rejected"])
    if rejected / (config["count"] + rejected) > .05:
        old = seeds
        config["amplitudes"] = np.geomspace(.05, min(amplitudes), len(amplitudes)).tolist()
        seeds = seed_table("pilot", config["count"], 6, grids, .05)
        seeds["screen_before_reset"] = old
    return {"pilot-6": seeds}


def budget_clock(path, phase, now):
    budget = read_json(path) if path.exists() else {"start": now}
    paused_at = budget.pop("paused_at", None)
    if paused_at is not None:
        idle = max(0., now - paused_at)
        for key in ("start", "pilot", "main", "followup"):
            if key in budget:
                budget[key] += idle
        budget.setdefault("pauses", []).append({"start": paused_at, "end": now})
    budget.setdefault(phase, now)
    write_json(path, budget)
    return budget


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", choices=["pilot", "main", "followup"])
    parser.add_argument("--configs", type=Path, default=HERE / "configs")
    parser.add_argument("--raw", type=Path, default=HERE / "raw")
    parser.add_argument("--solver", type=Path, default=HERE.parent.parent / "build/vmf90_hmf")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--select", help="Run only case names containing this text")
    parser.add_argument("--end", type=int, help="Stop a benchmark at an earlier checkpoint")
    args = parser.parse_args()
    config = read_json(args.configs / f"{args.plan}.json")
    if args.plan == "pilot":
        seeds = prepare_pilot(config)
        cases = pilot_plan(config)
    elif args.plan == "main":
        seeds = read_json(args.configs / "seeds.json")
        cases = main_plan(config)
    else:
        seeds = read_json(args.configs / "seeds.json")
        cases = [Case(**case) for case in config["cases"]]
    if args.select:
        cases = [case for case in cases if args.select in case.name]
    if not cases:
        parser.error("No cases selected")
    if args.end is not None:
        cases = [Case(**{**asdict(case), "end": min(args.end, case.end)}) for case in cases]
    args.raw.mkdir(parents=True, exist_ok=True)
    budget = budget_clock(args.raw / "budget.json", args.plan, time.time())
    durations = {"pilot": 5400, "main": 16200, "followup": 5400}
    deadline = min(budget["start"] + config["deadline_seconds"],
                   budget[args.plan] + durations[args.plan], time.time() + (args.seconds or 28800))
    return 0 if parallel(cases, config["grids"], seeds, args.raw, args.solver.resolve(),
                         args.workers, deadline) else 1


if __name__ == "__main__":
    raise SystemExit(cli())
