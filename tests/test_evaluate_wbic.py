"""Tests for WBIC convergence evaluation from the initial solver state."""

from contextlib import redirect_stderr
import csv
import io
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import numpy as np

import evaluate_wbic as evaluation
from hmf import HMF, HMFError
from run_wbic import set_waterbag, wbic_half_widths


A, B = wbic_half_widths(evaluation.ENERGY, evaluation.MAGNETIZATION, 4.0)


class EvaluationTest(unittest.TestCase):
    def test_condition_order_and_deduplication_preserve_last_value_as_baseline(self):
        conditions = list(evaluation.evaluation_conditions([12, 8, 16, 8], [9, 17, 13]))
        self.assertEqual(conditions, [
            ("baseline", 8, 13), ("n-theta", 16, 13), ("n-theta", 12, 13),
            ("n-p", 8, 17), ("n-p", 8, 9),
        ])

    def test_range_includes_only_reachable_endpoints(self):
        for bounds, counts in [
            ((8, 14, 3), [8, 11, 14]),
            ((8, 15, 3), [8, 11, 14]),
            ((14, 8, -3), [14, 11, 8]),
            ((8, 8, 3), [8]),
        ]:
            with self.subTest(bounds=bounds):
                self.assertEqual(list(evaluation.grid_candidates(None, bounds)), counts)
        for bounds in [(8, 14, 0), (8, 14, -3), (14, 8, 3)]:
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "range STEP"):
                evaluation.grid_candidates(None, bounds)

    def test_mixed_cli_sweep_evaluates_baseline_once_and_releases_each_solver(self):
        close = HMF.close
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wbic.tsv"
            with (
                patch.object(evaluation, "evaluate_condition", wraps=evaluation.evaluate_condition) as evaluate,
                patch.object(HMF, "advance", side_effect=AssertionError("unexpected time evolution")),
                patch.object(HMF, "close", autospec=True, side_effect=close) as close_solver,
            ):
                evaluation.main([
                    "--n-theta", "8", "9", "16", "16",
                    "--n-p-range", "8", "13", "2", "--p-max", "4", "--output", str(path),
                ])
            expected = [
                ("baseline", 16, 12), ("n-theta", 9, 12), ("n-theta", 8, 12),
                ("n-p", 16, 10), ("n-p", 16, 8),
            ]
            self.assertEqual(evaluate.call_args_list, [
                call(n_theta, n_p, 4.0, A, B) for _, n_theta, n_p in expected
            ])
            self.assertEqual(close_solver.call_count, len(expected))
            for args, _ in close_solver.call_args_list:
                with self.assertRaisesRegex(HMFError, "closed"):
                    args[0].grid()
            with path.open(newline="") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                rows = list(reader)
            self.assertEqual(tuple(reader.fieldnames), evaluation.TSV_COLUMNS)

        self.assertEqual([(r["vary"], int(r["n_theta"]), int(r["n_p"])) for r in rows], expected)
        baseline = rows[0]
        for row in rows:
            self.assertEqual(float(row["p_max"]), 4.0)
            self.assertEqual(float(row["dtheta"]), math.tau / int(row["n_theta"]))
            self.assertEqual(float(row["dp"]), 8.0 / (int(row["n_p"]) - 1))
            self.assertEqual(float(row["w2"]), math.hypot(float(row["w2_theta"]), float(row["w2_p"])))
            if row["vary"] == "n-theta":
                self.assertEqual(row["w2_p"], baseline["w2_p"])
            if row["vary"] == "n-p":
                self.assertEqual(row["w2_theta"], baseline["w2_theta"])

    def test_invalid_condition_preserves_existing_output_and_leaves_no_new_output(self):
        cases = [
            (["--n-theta", "3", "16", "--n-p", "9", "--p-max", "4"], "contains no grid points"),
            (["--n-theta", "1", "16", "--n-p", "9", "--p-max", "4"], "at least 2"),
            (["--n-theta", "16", "--n-p", "9", "--p-max", "nan"], "finite and positive"),
            (["--n-theta", "16", "--n-p", "9", "--p-max", "1"], "exceeds the momentum domain"),
            (["--n-theta", "16", "--n-theta-range", "8", "16", "2",
              "--n-p", "9", "--p-max", "4"], "not allowed"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "wbic.tsv"
            for cli_args, message in cases:
                for exists in (False, True):
                    with self.subTest(args=cli_args, exists=exists):
                        if exists:
                            output.write_bytes(b"previous results\n")
                        error = io.StringIO()
                        with redirect_stderr(error), self.assertRaises(SystemExit) as raised:
                            evaluation.main([*cli_args, "--output", str(output)])
                        self.assertEqual(raised.exception.code, 2)
                        self.assertIn(message, error.getvalue())
                        if exists:
                            self.assertEqual(output.read_bytes(), b"previous results\n")
                            output.unlink()
                        self.assertEqual(list(Path(directory).iterdir()), [])

    def test_support_from_even_and_odd_solver_grids(self):
        for n_theta, n_p, expected_a, expected_b in [
            (8, 8, math.pi / 8, 16.0 / 7),
            (9, 9, 2.0 * math.pi / 9, 1.5),
        ]:
            with self.subTest(n_theta=n_theta, n_p=n_p):
                with HMF(n_theta, n_p, 4.0, 1.0, n_steps=1) as sim:
                    set_waterbag(sim, A, B)
                    rectangle = evaluation.cell_rectangle(sim.get_f(), 4.0)
                self.assertEqual(rectangle.center_theta, 0.0)
                self.assertEqual(rectangle.center_p, 0.0)
                self.assertAlmostEqual(rectangle.half_width_theta, expected_a)
                self.assertAlmostEqual(rectangle.half_width_p, expected_b)

    def test_periodic_support_and_one_sided_momentum_clipping(self):
        f = np.zeros((5, 12))
        f[:2, [11, 0]] = 0.2
        rectangle = evaluation.cell_rectangle(f, 4.0)
        self.assertAlmostEqual(rectangle.center_theta, 11.0 * math.pi / 12)
        self.assertAlmostEqual(rectangle.half_width_theta, math.pi / 6)
        self.assertEqual(rectangle.center_p, -2.5)
        self.assertEqual(rectangle.half_width_p, 1.5)
        # Reintegrate with the clipped endpoint cell and the full interior cell.
        mass = rectangle.density * (1.0 + 2.0) * (2 * math.tau / 12)
        self.assertAlmostEqual(mass, 1.0)

    def test_solver_waterbag_at_both_momentum_limits_is_clipped(self):
        with HMF(16, 9, B, 1.0, n_steps=1) as sim:
            set_waterbag(sim, A, B)
            f = sim.get_f()
        self.assertTrue(np.any(f[0] > 0) and np.any(f[-1] > 0))
        rectangle = evaluation.cell_rectangle(f, B)
        self.assertEqual(rectangle.half_width_p, B)
        self.assertEqual(evaluation.wasserstein_distances(rectangle, A, B)[1], 0.0)

    def test_bad_support_is_rejected(self):
        cases = [
            ([[0, 2, 2], [0, 0, 2]], "rectangular"),
            ([[0, 2, 1], [0, 2, 2]], "constant"),
            ([[0, 2], [0, 0], [0, 2]], "momentum support"),
            ([[2, 0, 2, 0], [0, 0, 0, 0]], "angular support"),
            ([[0, 0], [0, 0]], "nonempty"),
            ([[float("nan"), 1], [0, 0]], "finite"),
            ([[-1, 2], [0, 0]], "nonnegative"),
        ]
        for data, message in cases:
            with self.subTest(data=data), self.assertRaisesRegex(ValueError, message):
                evaluation.cell_rectangle(np.array(data), 4.0)

    def test_identical_waterbag_has_zero_distance(self):
        rectangle = evaluation.Rectangle(0.0, A, 0.0, B, 1.0 / (4 * A * B))
        self.assertEqual(evaluation.wasserstein_distances(rectangle, A, B), (0.0, 0.0, 0.0))

    def test_distances_agree_with_numerical_integration_of_displacement_cost(self):
        t, weights = np.polynomial.legendre.leggauss(24)
        for c_theta, width_theta, c_p, width_p in [
            (0.08, 0.83, -0.11, 2.1),
            (-0.13, 0.5, 0.17, 1.4),
            (8e-11, A + 2e-10, -5e-10, B - 4e-10),
        ]:
            with self.subTest(c_theta=c_theta, width_theta=width_theta):
                delta_theta = c_theta + (width_theta - A) * t
                delta_p = c_p + (width_p - B) * t
                angular_cost = (2 * np.sin(delta_theta / 2))**2
                momentum_cost = delta_p**2
                expected_theta = math.sqrt(np.dot(weights, angular_cost) / 2)
                expected_p = math.sqrt(np.dot(weights, momentum_cost) / 2)
                rectangle = evaluation.Rectangle(c_theta, width_theta, c_p, width_p,
                                                 1.0 / (4 * width_theta * width_p))
                actual = evaluation.wasserstein_distances(rectangle, A, B)
                expected = (expected_theta, expected_p, math.hypot(expected_theta, expected_p))
                np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0.0)

    def test_tiny_angular_width_error_is_preserved_for_centered_support(self):
        width = math.nextafter(A, math.inf)
        rectangle = evaluation.Rectangle(0.0, width, 0.0, B, 1.0 / (4 * width * B))
        angular, _, _ = evaluation.wasserstein_distances(rectangle, A, B)
        self.assertTrue(math.isclose(angular, (width - A) / math.sqrt(3), rel_tol=1e-15))


if __name__ == "__main__":
    unittest.main()
