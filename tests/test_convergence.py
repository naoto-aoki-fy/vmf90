import contextlib
import csv
import importlib.util
import io
import math
from pathlib import Path
import re
import shutil
import tempfile
from threading import Barrier, Event, Lock
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from hmf import HMF
import plot_convergence as plot
import run_convergence as run
from run_wbic import observations, set_waterbag, wbic_half_widths


BASE = ["--dt", ".05", "--n-theta", "16", "--n-p", "17", "--p-max", "4"]
SWEEP = ["--dt", ".1,.05,.025,.0125", *BASE[2:]]
MIXED = [
    "--dt-geometric", ".1", ".0125", ".5",
    "--n-theta-geometric", "80", "320", "2",
    "--n-p", "129,257,513",
    "--p-max-geometric", "2", "8", "2",
    "--base-dt", ".05", "--base-n-theta", "160",
    "--base-n-p", "257", "--base-p-max", "4",
]
HAS_DEBLAIS = importlib.util.find_spec("deblais") is not None


def read_tsv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


class RunConvergenceTest(unittest.TestCase):
    def test_mixed_conditions_and_independent_momentum_coupling(self):
        args = run.make_parser().parse_args([*MIXED, "--output", "results"])
        conditions = run.calculation_conditions(args)
        self.assertEqual(len(conditions), 10)
        self.assertEqual(conditions[run.Condition(.05, 160, 257, 4)], set(run.SERIES))
        self.assertEqual(
            {condition.p_max: condition.n_p for condition, series in conditions.items() if "p_max" in series},
            {2: 129, 4: 257, 8: 513},
        )
        args.n_p = "4,6"
        args.base_n_p = "4"
        conditions = run.calculation_conditions(args)
        # 1 + half-up(3*2/4) = 3, independently of the Np-only candidates.
        self.assertIn(run.Condition(.05, 160, 3, 2), conditions)

    def test_geometric_rounding_endpoints_and_last_baseline(self):
        args = run.make_parser().parse_args([
            "--dt", ".1,.05,.1", "--n-theta-geometric", "8", "61", "1.5",
            "--n-p-geometric", "25", "3", ".5", "--p-max-geometric", "2", "5", "2",
            "--output", "results",
        ])
        counts = run.parameter_candidates(args, "n_theta")[0]
        self.assertEqual(list(counts), [8, 12, 18, 27, 41, 61])
        self.assertEqual(list(run.parameter_candidates(args, "n_p")[0]), [25, 13, 6, 3])
        self.assertEqual(list(run.parameter_candidates(args, "p_max")[0]), [2, 4])
        self.assertEqual(next(iter(run.calculation_conditions(args))).dt, .1)
        args.n_theta_geometric = ["8", "9", "1.01"]
        self.assertEqual(list(run.parameter_candidates(args, "n_theta")[0]), [8, 9])

    def test_rejects_invalid_candidates_before_any_run(self):
        for arguments, expected in [
            ([*BASE, "--dt-geometric", ".1", ".05", ".5"], "not allowed"),
            ([*BASE, "--base-dt", ".1"], "must be one of the generated"),
            (["--dt-geometric", ".05", ".1", ".5", *BASE[2:]], "greater than 1"),
            (["--dt-geometric", ".1", ".05", "2", *BASE[2:]], "less than 1"),
            (["--dt-geometric", ".1", ".04", ".7", *BASE[2:]], "dt=0.07"),
            ([*BASE[:-1], "1,4"], "exceeds the momentum domain"),
            ([*BASE[:-1], ".5,4"], "momentum domain"),
            ([*BASE[:2], "--n-theta", "1,16", *BASE[4:]], "must be between"),
            ([*BASE, "--e", "nan"], "--e must be finite"),
            ([*BASE, "--sampling", "point", "--n-p", "2"], "contains no grid points"),
        ]:
            with self.subTest(arguments=arguments), tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "output"
                stderr = io.StringIO()
                with (patch.object(run, "evolve") as evolve, contextlib.redirect_stderr(stderr),
                      self.assertRaises(SystemExit)):
                    run.main([*arguments, "--output", str(target), "--jobs", "4"])
                evolve.assert_not_called()
                self.assertIn(expected, stderr.getvalue())
                self.assertFalse(target.exists())

    def test_saved_fields_match_existing_runner_at_zero_and_after_evolution(self):
        for time, steps in [(0, 0), (.2, 4)]:
            with self.subTest(time=time), tempfile.TemporaryDirectory() as directory:
                output = Path(directory)
                run.main([*BASE, "--output", directory, "--t-eval", str(time)])
                rows = read_tsv(output / run.MANIFEST)
                self.assertEqual(len(rows), 1)
                row = rows[0]
                self.assertEqual(row["series"], ",".join(run.SERIES))
                with (HMF(16, 17, 4, .05, 1) as sim,
                      np.load(output / row["file"], allow_pickle=False) as saved):
                    set_waterbag(sim, *wbic_half_widths(.65, .95, 4))
                    initial = sim.observables()
                    trajectory = observations(sim, 1)
                    for _ in range(steps + 1):
                        observed = next(trajectory)
                    self.assertAlmostEqual(saved["time"].item(), time)
                    self.assertEqual(saved["n_steps"].item(), steps)
                    self.assertEqual(saved["initial_mass"].item(), initial.mass)
                    self.assertEqual(saved["final_energy"].item(), observed[2])
                    self.assertEqual(saved["final_magnetization"].item(), observed[3])
                    self.assertEqual(saved["final_mass"].item(), sim.observables().mass)
                    np.testing.assert_array_equal(saved["f"], sim.get_f())
                    for name, expected in zip(("theta", "p"), sim.grid()):
                        np.testing.assert_array_equal(saved[name], expected)

    def test_parallel_output_matches_sequential_in_job_order(self):
        evolve = run.evolve
        first_two = Barrier(2, timeout=5)
        third_started = Event()
        lock = Lock()
        active = peak = 0

        def coordinated_evolve(condition, prepared, args, on_step):
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if condition.dt in (.0125, .1):
                    first_two.wait()
                if condition.dt == .0125:
                    self.assertTrue(third_started.wait(timeout=5))
                if condition.dt == .05:
                    third_started.set()
                return evolve(condition, prepared, args, on_step)
            finally:
                with lock:
                    active -= 1

        with tempfile.TemporaryDirectory() as directory:
            sequential = Path(directory) / "sequential"
            parallel = Path(directory) / "parallel"
            with (patch.object(run, "ThreadPoolExecutor") as executor,
                  contextlib.redirect_stderr(io.StringIO()) as sequential_log):
                run.main([*SWEEP, "--output", str(sequential), "--t-eval", ".1"])
            executor.assert_not_called()
            with (patch.object(run, "evolve", side_effect=coordinated_evolve),
                  contextlib.redirect_stderr(io.StringIO()) as parallel_log):
                run.main([*SWEEP, "--output", str(parallel), "--t-eval", ".1", "-j", "2"])

            self.assertEqual(peak, 2)
            self.assertIn("Running 4 jobs with 1 worker", sequential_log.getvalue())
            logs = parallel_log.getvalue().splitlines()
            self.assertEqual(logs[0], "Running 4 jobs with 2 workers")
            done = [line for line in logs if line.startswith("[DONE]")]
            self.assertEqual(len(done), 4)
            self.assertRegex(done[0], r"^\[DONE\] job=2/4 completed=1/4 .* file=condition_0002\.npz$")
            for count, line in enumerate(done, 1):
                self.assertIn(f"completed={count}/4", line)
            self.assertRegex(logs[-1], r"^Completed 4/4 jobs in \d+\.\d+s$")

            filenames = [f"condition_{index:04d}.npz" for index in range(1, 5)]
            self.assertEqual(sorted(path.name for path in parallel.glob("*.npz")), filenames)
            self.assertEqual(sorted(path.name for path in sequential.glob("*.npz")), filenames)
            self.assertEqual([row["file"] for row in read_tsv(parallel / run.MANIFEST)], filenames)
            self.assertEqual((parallel / run.MANIFEST).read_bytes(), (sequential / run.MANIFEST).read_bytes())
            for filename in filenames:
                with (np.load(sequential / filename, allow_pickle=False) as expected,
                      np.load(parallel / filename, allow_pickle=False) as actual):
                    self.assertEqual(actual.files, expected.files)
                    for field in actual.files:
                        np.testing.assert_array_equal(actual[field], expected[field])

    def test_progress_uses_completed_steps_and_can_be_disabled(self):
        advance = HMF.advance
        progress = [
            "[PROGRESS] job=1/1 step=2/4 (50.0%) elapsed=10.2s",
            "[PROGRESS] job=1/1 step=4/4 (100.0%) elapsed=20.5s",
        ]
        for interval, expected_progress in [(10, progress), (0, [])]:
            with self.subTest(interval=interval), tempfile.TemporaryDirectory() as directory:
                elapsed = 0
                step_times = iter([4, 10.25, 18, 20.5])

                def advance_with_time(sim):
                    nonlocal elapsed
                    advance(sim)
                    elapsed = next(step_times)

                with (patch.object(HMF, "advance", advance_with_time),
                      patch.object(run, "perf_counter", side_effect=lambda: elapsed),
                      contextlib.redirect_stderr(io.StringIO()) as stderr):
                    run.main([*BASE, "--output", directory, "--t-eval", ".2",
                              "--progress-interval", str(interval)])
                self.assertEqual(stderr.getvalue().splitlines(), [
                    "Running 1 job with 1 worker",
                    "[START] job=1/1 dt=0.05 n_theta=16 n_p=17 p_max=4.0 steps=4",
                    *expected_progress,
                    "[DONE] job=1/1 completed=1/1 elapsed=20.5s file=condition_0001.npz",
                    "Completed 1/1 jobs in 20.5s",
                ])

    def test_zero_steps_and_worker_count_capped_by_jobs(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(HMF, "advance", autospec=True) as advance,
              contextlib.redirect_stderr(io.StringIO()) as stderr):
            run.main([*SWEEP, "--output", directory, "--t-eval", "0", "--jobs", "10",
                      "--progress-interval", "0.001"])
            rows = read_tsv(Path(directory) / run.MANIFEST)
        advance.assert_not_called()
        self.assertEqual([row["n_steps"] for row in rows], ["0"] * 4)
        self.assertIn("Running 4 jobs with 4 workers", stderr.getvalue())
        self.assertEqual(stderr.getvalue().count("steps=0"), 4)
        self.assertEqual(stderr.getvalue().count("[DONE]"), 4)
        self.assertNotIn("[PROGRESS]", stderr.getvalue())

    def test_invalid_execution_options(self):
        args = run.make_parser().parse_args([*BASE, "--output", "results"])
        self.assertEqual((args.jobs, args.progress_interval), (1, 30))
        for option, values in [("--jobs", ("0", "-2", "1.5", "nan")),
                               ("--progress-interval", ("-1", "nan", "inf", "invalid"))]:
            for value in values:
                with self.subTest(option=option, value=value), tempfile.TemporaryDirectory() as directory:
                    target = Path(directory) / "output"
                    with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit):
                        run.main([*BASE, "--output", str(target), option, value])
                    self.assertIn(option, stderr.getvalue().splitlines()[-1])
                    self.assertFalse(target.exists())

    def test_failed_job_stops_pending_work_and_does_not_write_manifest(self):
        save = np.savez_compressed
        log = run.log

        for workers in (1, 2):
            saving = Barrier(workers, timeout=5)
            failed = Event()

            def save_with_failure(path, **data):
                saving.wait()
                if path.name == "condition_0001.npz":
                    raise OSError("simulated save failure")
                self.assertTrue(failed.wait(timeout=5))
                save(path, **data)

            def notify_failure(message):
                log(message)
                if message.startswith("[ERROR]"):
                    failed.set()

            with self.subTest(workers=workers), tempfile.TemporaryDirectory() as directory:
                manifest = Path(directory) / run.MANIFEST
                if workers == 2:
                    manifest.write_bytes(b"previous manifest\n")
                with (patch.object(np, "savez_compressed", side_effect=save_with_failure),
                      patch.object(run, "log", side_effect=notify_failure),
                      contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error):
                    run.main([*SWEEP, "--output", directory, "--jobs", str(workers)])
                self.assertNotEqual(error.exception.code, 0)
                logs = stderr.getvalue()
                self.assertEqual(logs.count("[START]"), workers)
                self.assertEqual(logs.count("[DONE]"), workers - 1)
                self.assertIn("[ERROR] job=1/4 dt=0.0125 n_theta=16 n_p=17 p_max=4.0 steps=80 "
                              "OSError: simulated save failure", logs)
                self.assertNotIn("Completed", logs)
                if workers == 2:
                    self.assertEqual(manifest.read_bytes(), b"previous manifest\n")
                else:
                    self.assertFalse(manifest.exists())


class RemapTest(unittest.TestCase):
    def test_series_grid_refinement_and_noninteger_spacing_ratio(self):
        rows = [dict(n_theta=8, n_p=5, p_max=2), dict(n_theta=12, n_p=6, p_max=3.1)]
        self.assertEqual(plot.series_grid(rows, 1), plot.Grid(12, 8, 3.1))
        self.assertEqual(plot.series_grid(rows, 2), plot.Grid(24, 15, 3.1))

    def test_uniform_density_matches_on_different_grids_and_refinements(self):
        def uniform(grid):
            f = np.full((grid.n_p, grid.n_theta), 0.3)
            f[[0, -1]] *= 0.5
            return f

        coarse, fine = plot.Grid(4, 3, 2), plot.Grid(6, 5, 2)
        for target in (fine, plot.Grid(12, 9, 2)):
            a = plot.point_cloud(uniform(coarse), coarse, target)
            b = plot.point_cloud(uniform(fine), fine, target)
            np.testing.assert_array_equal(a.points, b.points)
            np.testing.assert_array_equal(a.weights, b.weights)

    def test_overlap_wraps_seam_and_preserves_endpoint_mass(self):
        source = plot.Grid(4, 3, 1)
        target = plot.Grid(8, 9, 2)
        f = np.zeros((3, 4))
        f[0, 0] = 1
        f[2, 1] = -0.25
        cloud = plot.point_cloud(f, source, target)
        # The support is theta ∈ [-pi, -3pi/4] ∪ [3pi/4, pi] and p ∈ [-1, -.5].
        self.assertEqual(cloud.weights.size, 6)
        np.testing.assert_allclose(cloud.weights, [1 / 4, 1 / 8, 1 / 8] * 2)
        np.testing.assert_array_equal(cloud.points[:, 2], [-1] * 3 + [-.5] * 3)
        self.assertAlmostEqual(cloud.uncorrected_mass, .75 * source.dtheta * source.dp)
        self.assertAlmostEqual(cloud.negative_mass, .25 * source.dtheta * source.dp)
        self.assertEqual(cloud.points.dtype, np.float64)
        self.assertEqual(cloud.weights.dtype, np.float64)


@unittest.skipUnless(HAS_DEBLAIS, "deblais is unavailable")
class TransportTest(unittest.TestCase):
    @staticmethod
    def cloud(theta, p):
        theta = np.asarray(theta)
        points = np.column_stack((np.cos(theta), np.sin(theta), p))
        return plot.Cloud(points, np.full(theta.size, 1.0 / theta.size), 1.0, 0.0)

    def assert_certified_distance(self, source, target, expected):
        result = plot.transport(source, target)
        self.assertTrue(result["optimal"], result)
        self.assertAlmostEqual(result["w2"], expected)
        self.assertLessEqual(result["mass_residual"], plot.VERIFY_TOL)

    def test_self_distance_symmetry_periodic_seam_and_analytic_cases(self):
        source = self.cloud([0], [0])
        self.assert_certified_distance(source, source, 0)
        self.assert_certified_distance(source, self.cloud([0], [2]), 2)
        a = self.cloud([-math.pi + .1], [0])
        b = self.cloud([math.pi - .1], [0])
        for first, second in [(a, b), (b, a)]:
            self.assert_certified_distance(first, second, 2 * math.sin(.1))

    def test_same_marginals_different_correlations(self):
        a = self.cloud([0, math.pi], [-1, 1])
        b = self.cloud([0, math.pi], [1, -1])
        self.assert_certified_distance(a, b, 2)

    def test_uncertified_cost_is_not_reported(self):
        import deblais

        source = self.cloud([0], [0])
        target = self.cloud([0], [2])
        check = deblais.certify
        with patch.object(deblais, "certify", wraps=check) as certify:
            with patch.object(deblais.Certificate, "optimal", return_value=False):
                result = plot.transport(source, target)
        self.assertTrue(certify.call_args.kwargs["all_pairs"])
        self.assertFalse(result["optimal"])
        self.assertIsNone(result["w2"])

    @unittest.skipUnless(shutil.which("rsvg-convert"), "rsvg-convert is unavailable")
    def test_cli_reference_selection_and_plot_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            prefix = root / "convergence"
            run.main(["--dt", ".05,.1", "--n-theta", "8,16", "--n-p", "9,17",
                      "--p-max", "2,4", "--output", str(results), "--t-eval", "0"])
            with (contextlib.redirect_stderr(io.StringIO()) as stderr,
                  contextlib.redirect_stdout(io.StringIO()) as stdout):
                plot.main([str(results), "--output", str(prefix), "--ot-refine", "2"])
            tsv_path = prefix.with_suffix(".tsv")
            rows = read_tsv(tsv_path)
            self.assertEqual(len(rows), 8)
            self.assertEqual(stdout.getvalue(), "")
            logs = iter(stderr.getvalue().splitlines())
            self.assertEqual(next(logs), "Running 4 series with 8 comparisons (grid refinement=2)")
            references = {row["series"]: row for row in rows if row["is_reference"] == "True"}
            self.assertEqual(float(references["dt"]["dt"]), .05)
            self.assertEqual(int(references["n_theta"]["n_theta"]), 16)
            self.assertEqual(int(references["n_p"]["n_p"]), 17)
            self.assertEqual(float(references["p_max"]["p_max"]), 4)
            self.assertTrue(all(float(row["w2"]) == 0 for row in references.values()))
            self.assertTrue(all(int(row["ot_grid_points"]) == 32 * 33 for row in rows))
            namespace = "{http://www.w3.org/2000/svg}"
            completed = 0
            for series, (suffix, _) in plot.PLOTS.items():
                self.assertEqual(next(logs),
                                 f'[SERIES] series={series} grid=32x33 baseline={references[series]["file"]}')
                for row in (row for row in rows if row["series"] == series):
                    completed += 1
                    self.assertEqual(next(logs), f'[START] comparison={completed}/8 series={series} '
                                                 f'{series}={row[series]} file={row["file"]}')
                    if row["is_reference"] == "True":
                        self.assertRegex(next(logs), rf"^\[DONE\] completed={completed}/8 W₂=0 elapsed=\d+\.\d+s "
                                                     r"\(baseline identity, solve and verification skipped\)$")
                    else:
                        self.assertEqual(next(logs), "[SOLVE] Starting optimal transport solve with "
                                                     f'target_points={row["source_points"]} '
                                                     f'baseline_points={row["reference_points"]}')
                        self.assertRegex(next(logs), r"^\[VERIFY\] Starting optimality verification after solve=\d+\.\d+s$")
                        self.assertRegex(next(logs), rf"^\[DONE\] completed={completed}/8 W₂=\S+ elapsed=\d+\.\d+s$")
                svg_path = Path(f"{prefix}_{suffix}.svg")
                png_path = Path(f"{prefix}_{suffix}.png")
                self.assertEqual(next(logs), f"[PLOT] Saved SVG {svg_path} and PNG {png_path}")
                svg = ET.parse(svg_path)
                grid = svg.find(f'{namespace}g[@class="grid"]')
                self.assertEqual(grid.get("data-x-scale"), "logarithmic")
                self.assertEqual(grid.get("data-y-scale"), "linear" if series == "dt" else "logarithmic")
                self.assertEqual(len(svg.findall(f".//{namespace}circle")), 2 if series == "dt" else 1)
                self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertRegex(next(logs), r"^Processed 8/8 comparisons with 0 failures in \d+\.\d+s\. TSV: "
                                         rf"{re.escape(str(tsv_path))}$")
            self.assertEqual(list(logs), [])

    @unittest.skipUnless(shutil.which("rsvg-convert"), "rsvg-convert is unavailable")
    def test_cli_reports_comparison_failures_before_starting_next_comparison(self):
        import deblais

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            results = root / "results"
            prefix = root / "convergence"
            with contextlib.redirect_stderr(io.StringIO()):
                run.main([*SWEEP, "--output", str(results), "--t-eval", "0"])
            solve = deblais.solve
            certify = deblais.certify
            stderr = io.StringIO()
            files_by_dt = {float(row["dt"]): row["file"] for row in read_tsv(results / run.MANIFEST)}
            solve_failure = f"[ERROR] series=dt file={files_by_dt[.025]}: solve error: simulated solve failure"
            verify_failure = (f"[ERROR] series=dt file={files_by_dt[.05]}: verification error: "
                              "simulated verification failure")

            def solve_with_failure(*args, **kwargs):
                logs = stderr.getvalue().splitlines()
                self.assertTrue(logs[-1].startswith("[SOLVE]"))
                if "comparison=2/7" in logs[-2]:
                    raise RuntimeError("simulated solve failure")
                self.assertIn(solve_failure, logs)
                if "comparison=4/7" in logs[-2]:
                    self.assertIn(verify_failure, logs)
                return solve(*args, **kwargs)

            def certify_with_failure(*args, **kwargs):
                logs = stderr.getvalue().splitlines()
                self.assertTrue(logs[-1].startswith("[VERIFY]"))
                if "comparison=3/7" in logs[-3]:
                    raise RuntimeError("simulated verification failure")
                return certify(*args, **kwargs)

            with (patch.object(deblais, "solve", side_effect=solve_with_failure),
                  patch.object(deblais, "certify", side_effect=certify_with_failure),
                  contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()) as stdout,
                  self.assertRaises(SystemExit) as error):
                plot.main([str(results), "--output", str(prefix)])
            self.assertEqual(error.exception.code, 1)
            self.assertEqual(stdout.getvalue(), "")
            logs = stderr.getvalue().splitlines()
            self.assertEqual([line for line in logs if line.startswith("[ERROR]")], [solve_failure, verify_failure])
            self.assertEqual(sum(line.startswith("[START]") for line in logs), 7)
            self.assertEqual(sum(line.startswith("[SOLVE]") for line in logs), 3)
            self.assertEqual(sum(line.startswith("[VERIFY]") for line in logs), 2)
            self.assertEqual(sum(line.startswith("[DONE]") for line in logs), 5)
            self.assertTrue(any(line.startswith("[DONE] completed=7/7 ") for line in logs))
            tsv_path = prefix.with_suffix(".tsv")
            self.assertRegex(logs[-1], r"^Processed 7/7 comparisons with 2 failures in \d+\.\d+s\. TSV: "
                                       rf"{re.escape(str(tsv_path))}$")
            rows = read_tsv(tsv_path)
            self.assertEqual(len(rows), 7)
            self.assertEqual([row["status"] for row in rows if row["optimal"] == "False"],
                             ["solve error: simulated solve failure", "verification error: simulated verification failure"])

    @unittest.skipUnless(shutil.which("rsvg-convert"), "rsvg-convert is unavailable")
    def test_cli_reports_missing_comparison_file_once_and_preserves_fatal_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prefix = root / "convergence"
            with contextlib.redirect_stderr(io.StringIO()):
                run.main([*SWEEP, "--output", directory, "--t-eval", "0"])
            missing = root / next(row["file"] for row in read_tsv(root / run.MANIFEST) if float(row["dt"]) == .025)
            missing.unlink()
            with (contextlib.redirect_stderr(io.StringIO()) as stderr,
                  contextlib.redirect_stdout(io.StringIO()) as stdout, self.assertRaises(SystemExit) as error):
                plot.main([directory, "--output", str(prefix)])
            self.assertEqual(error.exception.code, 2)
            self.assertEqual(stdout.getvalue(), "")
            logs = stderr.getvalue().splitlines()
            self.assertEqual(logs[-2], f"[START] comparison=2/7 series=dt dt=0.025 file={missing.name}")
            self.assertTrue(logs[-1].startswith(f"[ERROR] {missing.name}: "))
            self.assertIn("No such file or directory", logs[-1])
            self.assertEqual(sum(line.startswith("[ERROR]") for line in logs), 1)
            self.assertFalse(prefix.with_suffix(".tsv").exists())


if __name__ == "__main__":
    unittest.main()
