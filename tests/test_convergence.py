import contextlib
import csv
from fractions import Fraction
import importlib.util
import io
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Barrier, Event, Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import convergence_ot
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
requires_scipy = unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is unavailable")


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


def distribution(grid, cells):
    f = np.zeros((grid.n_p, grid.n_theta))
    for j, i, weight in cells:
        f[j, i] = weight
    return plot.reconstruct(f, grid)


class ReconstructionTest(unittest.TestCase):
    def test_proportional_uniform_density_on_different_grids(self):
        def uniform(grid, value):
            f = np.full((grid.n_p, grid.n_theta), value)
            f[[0, -1]] *= 0.5
            return plot.reconstruct(f, grid)

        source = uniform(plot.Grid(4, 3, 2), 0.3)
        target = uniform(plot.Grid(6, 5, 2), 0.7)
        with patch.object(plot, "solve_sdot") as solver:
            result = plot.transport(source, target)
        solver.assert_not_called()
        self.assertTrue(result["converged"])
        self.assertEqual(result["ot_stages"], 0)
        self.assertEqual((result["w2_lower"], result["w2"], result["w2_upper"]), (0, 0, 0))

    def test_common_partition_with_zero_extension_and_nonuniform_density(self):
        source = np.tile([[1.0], [1.0], [2.0]], (1, 4))
        target = np.tile([[0.0], [4.0], [2.0], [2.0], [8.0], [0.0]], (1, 6))
        a = plot.reconstruct(source, plot.Grid(4, 3, 1))
        b = plot.reconstruct(target, plot.Grid(6, 6, 1.25))
        self.assertTrue(plot.identical(a, b))
        target[3, 0] = np.nextafter(2.0, 3.0)
        self.assertFalse(plot.identical(a, plot.reconstruct(target, b.grid)))

    def test_periodic_vertices_clipping_and_half_width_momentum_cells(self):
        grid = plot.Grid(4, 3, 1)
        d = distribution(grid, [(0, i, 1) for i in range(4)] + [(2, 1, -0.25)])
        center, vertex, correction, excluded = convergence_ot.reference_sites(d.theta, d.p, d.density, 2)
        self.assertAlmostEqual(d.uncorrected_mass, 3.75 * grid.dtheta * grid.dp)
        self.assertAlmostEqual(d.negative_mass, .25 * grid.dtheta * grid.dp)
        self.assertEqual(center.mass.size, 2 * 8)
        self.assertEqual(vertex.mass.size, 3 * 8)
        np.testing.assert_allclose(center.mass, 1/16)
        np.testing.assert_allclose(center.p.reshape(4, 2, 2)[0, :, 0], [-.875, -.625])
        np.testing.assert_allclose(vertex.mass.reshape(3, 8)[:, 0], [1/32, 1/16, 1/32])
        self.assertEqual(np.count_nonzero(vertex.theta == d.theta[0]), 3)
        self.assertTrue(np.all(vertex.theta < d.theta[-1]))
        self.assertAlmostEqual(correction, ((grid.dtheta/2)**2 + (.5/2)**2) / 12)
        self.assertEqual(excluded, 0)

    def test_reference_excludes_underflowing_subcells_from_both_placements(self):
        tiny = math.ulp(0.0)
        theta = np.array([0., .5, 1.5, 2.5, 3.5, 5.5, 6.])
        p = np.array([0., 1.])
        density = np.array([[tiny, tiny, 16*tiny, 48*tiny, 8., 0.]])
        # The first three masses vanish during multiplication, normalization,
        # and division among vertices, respectively. The fourth is retained.
        center, vertex, correction, excluded = convergence_ot.reference_sites(theta, p, density, 1)
        np.testing.assert_array_equal(center.theta, [3., 4.5])
        np.testing.assert_array_equal(center.mass, [3*tiny, 1.])
        np.testing.assert_array_equal(vertex.theta, [2.5, 3.5, 5.5, 2.5, 3.5, 5.5])
        self.assertTrue(np.all(vertex.mass > 0))
        self.assertAlmostEqual(float(center.mass.sum()), 1.)
        self.assertAlmostEqual(float(vertex.mass.sum()), 1.)
        self.assertEqual(correction, 5/12)
        exact_masses = [Fraction(float(value)) * Fraction(float(width))
                        for value, width in zip(density[0], np.diff(theta))]
        self.assertGreaterEqual(Fraction(excluded), sum(exact_masses[:3]) / sum(exact_masses))
        self.assertLess(excluded, 4*tiny)

    def test_reference_rejects_invalid_density_or_loss_of_all_mass(self):
        theta = np.array([0., .5, 1.])
        p = np.array([0., 1.])
        for value in (-math.ulp(0.0), math.nan, math.inf):
            with self.subTest(value=value), self.assertRaisesRegex(FloatingPointError, "invalid reference density"):
                convergence_ot.reference_sites(theta, p, np.array([[value, 1.]]), 1)
        for value in (0., math.ulp(0.0)):
            with self.subTest(value=value), self.assertRaisesRegex(FloatingPointError, "mass total"):
                convergence_ot.reference_sites(theta, p, np.array([[value, 0.]]), 1)


class TransportTest(unittest.TestCase):
    grid = plot.Grid(8, 9, 2)

    def assert_distance(self, source, target, expected, rtol=0.01, **kwargs):
        result = plot.transport(source, target, rtol, **kwargs)
        self.assertTrue(result["converged"], result)
        lo, hi, estimate = (result[k] for k in ("w2_lower", "w2_upper", "w2"))
        self.assertLessEqual(lo, expected)
        self.assertGreaterEqual(hi, expected)
        self.assertAlmostEqual(estimate, 2 * lo * hi / (lo + hi))
        self.assertAlmostEqual(result["relative_error_bound"], (hi - lo) / (hi + lo))
        self.assertLessEqual(abs(estimate - expected) / expected, result["relative_error_bound"])
        self.assertLessEqual(result["relative_error_bound"], rtol)
        return result

    def test_identical_distributions_on_same_grid_skip_solver(self):
        cells = [(0, 0, 1), (3, 2, 2)]
        a, b = (distribution(self.grid, cells) for _ in range(2))
        with patch.object(plot, "solve_sdot") as solver:
            result = plot.transport(a, b)
        solver.assert_not_called()
        self.assertEqual(result["w2"], 0)
        self.assertEqual(result["ot_stages"], 0)

    @requires_scipy
    def test_periodic_seam_and_momentum_translation(self):
        a = distribution(self.grid, [(0, 0, 1)])
        b = distribution(self.grid, [(8, 0, 1)])
        c = distribution(self.grid, [(0, 7, 1)])
        self.assert_distance(a, b, 3.75)
        self.assert_distance(a, c, 2 * math.sin(math.pi / 8))

    @requires_scipy
    def test_equal_marginals_with_different_correlations(self):
        grid = plot.Grid(8, 9, 6)
        a = distribution(grid, [(2, 0, 1), (6, 4, 1)])
        b = distribution(grid, [(6, 0, 1), (2, 4, 1)])
        # The momentum strips are too far apart to exchange mass optimally.
        # Within each strip the cost is concave around the antipodal angle,
        # and the optimal coupling reflects angles about the cell centers.
        value = math.sqrt(2 + 2 * math.sin(grid.dtheta) / grid.dtheta)
        self.assert_distance(a, b, value)
        self.assert_distance(b, a, value)

    @requires_scipy
    def test_matching_sdot_values_require_a_discretization_correction(self):
        a = distribution(self.grid, [(0, 0, 1)])
        b = distribution(self.grid, [(8, 0, 1)])
        exact = 3.75
        first = self.assert_distance(a, b, exact)
        width = self.grid.dtheta / 2
        # At refinement 1 both comparisons have the same exact squared SDOT
        # cost. In each coordinate, offsets from the assigned center and
        # offsets from the optimally assigned endpoints have the same cost.
        sdot = exact**2 + 2*(1 - math.sin(width)/width) + (self.grid.dp/2)**2/12
        for placement in ("center", "vertex"):
            self.assertLess(first[f"{placement}_cost_lower"], sdot)
            self.assertGreater(first[f"{placement}_cost_upper"], sdot)
            self.assertGreater(first[f"{placement}_cost_lower"], exact**2)
        self.assertEqual(first["ot_stages"], 1)
        self.assertGreater(abs(math.sqrt(sdot) - exact) / exact, .001)
        refined = self.assert_distance(a, b, exact, .001)
        self.assertGreater(refined["ot_stages"], 1)
        self.assertEqual(refined["ot_refine"], 2**(refined["ot_stages"] - 1))

    @requires_scipy
    def test_momentum_translation_with_tiny_reference_mass(self):
        tiny = 2 * math.ulp(0.0)
        source = distribution(self.grid, [(1, 0, 1.), (1, 2, tiny)])
        target = distribution(self.grid, [(7, 0, 1.), (7, 2, tiny)])
        _, _, _, excluded = convergence_ot.reference_sites(target.theta, target.p, target.density, 1)
        self.assertGreater(excluded, 0)
        # Translation in momentum attains the lower bound from the mean shift.
        result = self.assert_distance(source, target, 3., .001)
        self.assertGreater(result["ot_stages"], 1)

    def test_excluded_mass_widens_interval_before_relative_error_check(self):
        source = distribution(self.grid, [(0, 0, 1.)])
        target = distribution(self.grid, [(8, 0, 1.)])
        center, vertex, _, _ = convergence_ot.reference_sites(target.theta, target.p, target.density, 1)
        correction = .125
        sdot = convergence_ot.SDOTResult(14., 16., 0., np.zeros(1), "simulated termination")
        lower = math.sqrt(sdot.lower - 2 * correction)
        upper = math.sqrt(sdot.upper + correction)
        for excluded in (0., math.ulp(0.0), .025):
            with (self.subTest(excluded=excluded),
                  patch.object(plot, "reference_sites", return_value=(center, vertex, correction, excluded)),
                  patch.object(plot, "solve_sdot", return_value=sdot)):
                result = plot.transport(source, target, .05)
                lo, hi = result["w2_lower"], result["w2_upper"]
                if excluded == 0:
                    self.assertEqual((lo, hi), (lower, upper))
                else:
                    penalty = 20 * excluded  # D² = 4 + (2 - (-2))²
                    self.assertLess(lo, math.sqrt(sdot.lower - 2 * correction - penalty))
                    self.assertGreater(hi, math.sqrt(sdot.upper + correction + penalty))
                    self.assertAlmostEqual(lo, math.sqrt(sdot.lower - 2 * correction - penalty))
                    self.assertAlmostEqual(hi, math.sqrt(sdot.upper + correction + penalty))
                self.assertEqual(result["relative_error_bound"], (hi - lo) / (hi + lo))
                self.assertEqual(result["converged"], excluded < .025)

    def test_diagonal_laguerre_cells_integrate_linear_and_quadratic_costs(self):
        pieces = convergence_ot.cell_integrals(np.array([0., 1.]), np.array([1., 0.]),
                                               np.array([0., -1.]), 1., np.zeros(2))
        np.testing.assert_allclose(pieces, [(0, .5, .25), (1, .5, .25)])

    @requires_scipy
    def test_residual_correction_bounds_unbalanced_cost(self):
        theta = np.array([-.5, .5])
        p = np.array([0., 1.])
        sites = convergence_ot.Sites(np.zeros(2), p, np.array([.25, .75]))

        def stalled(fun, x, **_):
            fun(x)
            return SimpleNamespace(message="simulated termination")

        with patch("scipy.optimize.minimize", side_effect=stalled):
            result = convergence_ot.solve_sdot(theta, p, np.ones((1, 1)), sites, 5, .01)
        exact = 2 - 4*math.sin(.5) + (.25**3 + .75**3) / 3
        self.assertAlmostEqual(result.residual, .25)
        self.assertLessEqual(result.lower, exact)
        self.assertGreaterEqual(result.upper, exact)
        self.assertGreaterEqual(result.upper - result.lower, 5 * result.residual)
        self.assertIn("mass-residual", result.status)

    def test_more_than_eight_refinements_and_warm_starts(self):
        a = distribution(self.grid, [(0, 0, 1)])
        b = distribution(self.grid, [(8, 0, 1)])
        center, vertex, _, _ = convergence_ot.reference_sites(b.theta, b.p, b.density, 1)
        previous = {}
        subdivisions = []

        def discretize(theta, p, density, refinement):
            np.testing.assert_array_equal(theta, b.theta)
            np.testing.assert_array_equal(p, b.p)
            np.testing.assert_array_equal(density, b.density)
            subdivisions.append(refinement)
            return center, vertex, 1 / refinement**2, 0.

        def solve(theta, p, density, sites, diameter_squared, budget, warm):
            np.testing.assert_array_equal(theta, a.theta)
            np.testing.assert_array_equal(p, a.p)
            np.testing.assert_array_equal(density, a.density)
            self.assertEqual(budget, 1 / (4 * subdivisions[-1]**2))
            key = id(sites)
            self.assertIs(warm[0] if warm else None, sites if key in previous else None)
            self.assertIs(warm[1] if warm else None, previous.get(key))
            potentials = np.full(sites.mass.shape, subdivisions[-1])
            previous[key] = potentials
            return convergence_ot.SDOTResult(3.75**2, 3.75**2, 0, potentials)

        with (patch.object(plot, "reference_sites", side_effect=discretize),
              patch.object(plot, "solve_sdot", side_effect=solve)):
            result = self.assert_distance(a, b, 3.75, 1e-7, refinement=2)
        self.assertGreater(result["ot_stages"], 8)
        self.assertEqual(subdivisions, [2**i for i in range(1, result["ot_stages"] + 1)])
        self.assertEqual(result["interval_ot_refine"], subdivisions[-1])

    @requires_scipy
    def test_numerical_anomalies_preserve_last_valid_interval(self):
        a = distribution(self.grid, [(0, 0, 1)])
        b = distribution(self.grid, [(8, 0, 1)])
        first = self.assert_distance(a, b, 3.75)
        solve = convergence_ot.solve_sdot
        for failure, text in (
            (MemoryError(), "out of memory"),
            (FloatingPointError("coincident boundaries"), "coincident boundaries"),
            (convergence_ot.SDOTResult(math.nan, 1, 0, np.zeros(1)), "invalid SDOT cost interval"),
        ):
            with self.subTest(failure=text):
                def fail_after_first(*args):
                    if solver.call_count <= 2:
                        return solve(*args)
                    if isinstance(failure, Exception):
                        raise failure
                    return failure

                with patch.object(plot, "solve_sdot", side_effect=fail_after_first) as solver:
                    result = plot.transport(a, b, .001)
                self.assertFalse(result["converged"])
                self.assertIsNone(result["w2"])
                self.assertEqual(result["ot_refine"], 2)
                self.assertEqual(result["interval_ot_refine"], 1)
                self.assertEqual(result["ot_stages"], 2)
                self.assertEqual(result["w2_lower"], first["w2_lower"])
                self.assertEqual(result["w2_upper"], first["w2_upper"])
                self.assertIn(text, result["status"])

    def test_subdivision_precision_limit(self):
        with self.assertRaisesRegex(FloatingPointError, "floating-point resolution"):
            convergence_ot.subdivide(np.array([1., np.nextafter(1., 2.)]), 2)

    def test_invalid_relative_tolerance(self):
        for value in ("0", "-0.1", "1", "2", "nan", "inf"):
            with self.subTest(value=value), contextlib.redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as error:
                    plot.main(["input", "--output", "output", f"--ot-rtol={value}"])
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--ot-rtol must be finite", stderr.getvalue())


@unittest.skipUnless(shutil.which("rsvg-convert"), "rsvg-convert is unavailable")
class PlotConvergenceTest(unittest.TestCase):
    namespace = "{http://www.w3.org/2000/svg}"

    def make_sweep(self, directory):
        baseline = dict(dt=.05, n_theta=8, n_p=9, p_max=2., t_eval=0, e=.6, m0=.2)
        rows = []
        for series, value in zip(plot.SERIES, (.1, 4, 5, 1.)):
            for role in ("reference", "comparison"):
                row = dict.fromkeys(run.MANIFEST_COLUMNS, 0)
                row.update(baseline, series=series, file=f"{series}_{role}.npz")
                is_reference = role == "reference"
                if not is_reference:
                    row[series] = value
                f = np.zeros((row["n_p"], row["n_theta"]))
                f[0 if is_reference else -1, 0] = 1
                np.savez(directory / row["file"], f=f)
                rows.append(row)
        run.write_tsv(directory / run.MANIFEST, run.MANIFEST_COLUMNS, rows)

    def assert_plots_match_tsv(self, rows, prefix):
        for series, (suffix, _) in plot.PLOTS.items():
            svg_path = Path(f"{prefix}_{suffix}.svg")
            png_path = Path(f"{prefix}_{suffix}.png")
            svg = ET.parse(svg_path)
            plotted = [row for row in rows if row["series"] == series and row["w2"]
                       and row["is_reference"] == "False"]
            grid = svg.find(f'{self.namespace}g[@class="grid"]')
            self.assertEqual(grid.get("data-x-scale"), "logarithmic")
            self.assertEqual(grid.get("data-y-scale"), "logarithmic")
            self.assertEqual(len(svg.findall(f".//{self.namespace}circle")), len(plotted))
            self.assertEqual(len(svg.findall(f'.//{self.namespace}path[@class="error-bar"]')), len(plotted))
            for bar, marker, row in zip(svg.findall(f'.//{self.namespace}path[@class="error-bar"]'),
                                        svg.findall(f".//{self.namespace}circle"), plotted):
                self.assertEqual(float(bar.get("data-w2-lower")), float(row["w2_lower"]))
                self.assertEqual(float(bar.get("data-w2-upper")), float(row["w2_upper"]))
                _, x, y_upper, _, y_lower, *_ = bar.get("d").split()
                self.assertEqual(x, marker.get("cx"))
                self.assertLess(float(y_upper), float(marker.get("cy")))
                self.assertGreater(float(y_lower), float(marker.get("cy")))
            self.assertTrue(png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            # The PNG is produced from the very same geometry and scales.
            rendered = subprocess.check_output(["rsvg-convert"], input=svg_path.read_bytes())
            self.assertEqual(rendered, png_path.read_bytes())

    @requires_scipy
    def test_cli_reference_selection_and_error_bars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_sweep(root)
            prefix = root / "convergence"
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                plot.main([directory, "--output", str(prefix), "--ot-refine", "2"])
            rows = read_tsv(prefix.with_suffix(".tsv"))
            self.assertEqual(len(rows), 8)
            references = {row["series"]: row for row in rows if row["is_reference"] == "True"}
            self.assertEqual(float(references["dt"]["dt"]), .05)
            self.assertEqual(int(references["n_theta"]["n_theta"]), 8)
            self.assertEqual(int(references["n_p"]["n_p"]), 9)
            self.assertEqual(float(references["p_max"]["p_max"]), 2)
            self.assertTrue(all(float(row["w2"]) == 0 for row in references.values()))
            for row in rows:
                self.assertEqual(row["reference_file"], references[row["series"]]["file"])
                if row["is_reference"] == "False":
                    self.assertEqual(int(row["ot_refine"]), 2)
                    self.assertLessEqual(float(row["relative_error_bound"]), .05)
                    self.assertGreater(float(row["solve_seconds"]), 0)
            self.assertIn("[STAGE] 1 subdivisions=2", stderr.getvalue())
            self.assertIn("Processed 8/8 comparisons with 0 failures", stderr.getvalue())
            self.assert_plots_match_tsv(rows, prefix)

    @requires_scipy
    def test_cli_excludes_failed_comparison_and_writes_all_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_sweep(root)
            prefix = root / "convergence"
            wide = convergence_ot.SDOTResult(13, 16, .01, np.zeros(1))
            solve = convergence_ot.solve_sdot

            def fail_dt(*args):
                if solver.call_count <= 2:
                    return wide
                if solver.call_count == 3:
                    raise MemoryError
                return solve(*args)

            with (patch.object(plot, "solve_sdot", side_effect=fail_dt) as solver,
                  contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as error):
                plot.main([directory, "--output", str(prefix)])
            self.assertEqual(error.exception.code, 1)
            logs = stderr.getvalue()
            self.assertLess(logs.index("[ERROR] series=dt"), logs.index("[START] comparison=3/8"))
            self.assertIn("Processed 8/8 comparisons with 1 failures", logs)
            rows = read_tsv(prefix.with_suffix(".tsv"))
            failed = next(row for row in rows if row["converged"] == "False")
            self.assertEqual(failed["series"], "dt")
            self.assertEqual(failed["w2"], "")
            self.assertEqual(failed["ot_refine"], "2")
            self.assertEqual(failed["interval_ot_refine"], "1")
            self.assertLess(float(failed["w2_lower"]), 3.75)
            self.assertGreater(float(failed["w2_upper"]), 3.75)
            self.assertEqual(failed["status"], "out of memory")
            self.assert_plots_match_tsv(rows, prefix)

    @requires_scipy
    def test_cli_uses_linear_axis_when_a_non_reference_distance_is_zero(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_sweep(root)
            prefix = root / "convergence"
            shutil.copyfile(root / "dt_reference.npz", root / "dt_comparison.npz")
            with contextlib.redirect_stderr(io.StringIO()):
                plot.main([directory, "--output", str(prefix)])
            dt = ET.parse(f"{prefix}_dt.svg")
            grid = dt.find(f'{self.namespace}g[@class="grid"]')
            self.assertEqual(grid.get("data-y-scale"), "linear")
            self.assertEqual(len(dt.findall(f".//{self.namespace}circle")), 2)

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
