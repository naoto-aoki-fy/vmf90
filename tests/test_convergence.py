import contextlib
import csv
import importlib.util
import io
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from hmf import HMF
import plot_convergence as plot
import run_convergence as run
from run_wbic import observations, set_waterbag, wbic_half_widths


BASE = ["--dt", ".05", "--n-theta", "16", "--n-p", "17", "--p-max", "4"]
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
                    run.main([*arguments, "--output", str(target)])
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
            plot.main([str(results), "--output", str(prefix), "--ot-refine", "2"])
            rows = read_tsv(prefix.with_suffix(".tsv"))
            self.assertEqual(len(rows), 8)
            references = {row["series"]: row for row in rows if row["is_reference"] == "True"}
            self.assertEqual(float(references["dt"]["dt"]), .05)
            self.assertEqual(int(references["n_theta"]["n_theta"]), 16)
            self.assertEqual(int(references["n_p"]["n_p"]), 17)
            self.assertEqual(float(references["p_max"]["p_max"]), 4)
            self.assertTrue(all(float(row["w2"]) == 0 for row in references.values()))
            self.assertTrue(all(int(row["ot_grid_points"]) == 32 * 33 for row in rows))
            namespace = "{http://www.w3.org/2000/svg}"
            for series, (suffix, _) in plot.PLOTS.items():
                svg = ET.parse(Path(f"{prefix}_{suffix}.svg"))
                grid = svg.find(f'{namespace}g[@class="grid"]')
                self.assertEqual(grid.get("data-x-scale"), "logarithmic")
                self.assertEqual(grid.get("data-y-scale"), "linear" if series == "dt" else "logarithmic")
                self.assertEqual(len(svg.findall(f".//{namespace}circle")), 2 if series == "dt" else 1)
                self.assertTrue(Path(f"{prefix}_{suffix}.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
