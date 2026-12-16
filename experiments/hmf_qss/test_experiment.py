"""Regression tests for the experiment's discrete moments, analysis and checkpoint I/O."""

import hashlib
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

from .analysis import (censored_fits, complete_main_ensemble, divergence, gaussian_mixtures,
                       kaplan_meier, load_runs, modality, scale_fit, sd_summary, window_stats)
from .initial import Grid, Reference, TARGETS, make_initial, seed_table, stream
from .run import Case, HERE, budget_clock, execute, write_json


class InitialTest(unittest.TestCase):
    def test_reference_matches_moments_and_discrete_cutoff_precalculations(self):
        targets = [(160, 233, .946892, .662083), (320, 465, .948635, .654980),
                   (640, 929, .949507, .651428)]
        for nx, nv, mx, energy in targets:
            ref = Reference(Grid(nx, nv, 4))
            correction = ref.correction
            self.assertAlmostEqual(correction["uncorrected_normalized"]["Mx"], mx, places=6)
            self.assertAlmostEqual(correction["uncorrected_normalized"]["energy"], energy, places=6)
            for name, target in TARGETS.items():
                self.assertAlmostEqual(correction["corrected"][name], target, places=10)
            self.assertEqual(np.count_nonzero(ref.f), len(ref.grid.ix)*len(ref.grid.ip))
            np.testing.assert_allclose(ref.f[:, 1:], ref.f[:, :0:-1], atol=1e-14)
            np.testing.assert_allclose(ref.f, ref.f[::-1], atol=1e-14)
        self.assertEqual(Grid(320, 465, 4).dp, Grid(320, 581, 5).dp)

    def test_projection_amplitude_and_seed_reproducibility(self):
        grids = [Grid(160, 233, 4), Grid(320, 465, 4)]
        table = seed_table("pilot", 3, 6, grids, .1)
        self.assertEqual(table, seed_table("pilot", 3, 6, grids[::-1], .1))
        self.assertNotEqual(table["accepted"], seed_table("main", 3, 6, grids, .1)["accepted"])
        for grid in grids:
            ref = Reference(grid)
            basis = ref.basis(table["modes"])
            for seed in table["accepted"]:
                pattern = ref.project(basis, seed["coefficients"])
                np.testing.assert_allclose(ref.q.T @ (pattern*ref.sqrt_weights), 0, atol=1e-13)
                self.assertAlmostEqual(np.linalg.norm(pattern*ref.sqrt_weights), 1, places=13)
                first, _ = ref.density(.1, pattern)
                second, _ = ref.density(1e-3, pattern)
                self.assertGreaterEqual(first.min(), 0)
                np.testing.assert_allclose(first-ref.f, 100*(second-ref.f), atol=3e-15)
                self.assertGreater(np.max(abs(first-first[::-1])), 1e-5)

    def test_hdf5_layout_and_rms(self):
        grid = Grid(160, 233, 4)
        table = seed_table("main", 1, 6, [grid], .1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ic.h5"
            details = make_initial(path, grid, .1, table["modes"], table["accepted"][0]["coefficients"])
            with h5py.File(path) as h5:
                self.assertEqual(h5["/f"].dtype, np.dtype("float64"))
                self.assertEqual(h5["/f"].shape, (grid.nv, grid.nx))
                self.assertTrue(np.all(h5["/f"][:] >= 0))
            self.assertAlmostEqual(details["effective_rms"], .1, places=13)


class StatisticTest(unittest.TestCase):
    def test_main_summary_requires_complete_amplitude_pairs(self):
        def trial(seed, epsilon, end, role="main"):
            return SimpleNamespace(meta=dict(seed=seed, epsilon=epsilon, role=role), end=end)

        pair = [trial(0, .05, 600), trial(0, .001, 1200)]
        other = [trial(1, .05, 600), trial(1, .001, 500), trial(2, .001, 600),
                 trial(2, .05, 600, "resolution")]
        self.assertEqual(complete_main_ensemble(pair + other, dict(end=600, amplitudes=[.05, .001])), pair)

    def test_window_fit_and_first_persistent_crossing(self):
        t = .2*np.arange(501)
        constant = window_stats(t, np.full_like(t, .23), 20, 80)
        self.assertTrue(constant["steady"])
        self.assertAlmostEqual(constant["mean"], .23, places=14)
        drift = window_stats(t, .1 + .001*t, 20, 80)
        self.assertFalse(drift["steady"])
        self.assertAlmostEqual(drift["trend_change"], .06, places=14)
        tau, crossed = divergence(t, np.where((t >= 20) & (t < 22), .012, 0))
        self.assertEqual((tau, crossed), (95., False))
        tau, crossed = divergence(t, np.where(t >= 20, .02, 0))
        self.assertTrue(crossed)
        self.assertAlmostEqual(tau, 21.2, places=10)
        np.testing.assert_allclose([x[4] for x in kaplan_meier([1, 2, 3, 3], [1, 0, 1, 0])],
                                   [1, .75, .75, .375])

    def test_paired_bootstrap_and_known_mixture(self):
        generator = stream("statistics", 11)
        eps = np.array([.1, .01, .001, .0001])
        sample = generator.normal(size=(42, 1))*eps**.75
        _, sd, boot = sd_summary(sample, eps, generator)
        fit = scale_fit(eps, sd, boot)
        np.testing.assert_allclose(fit["sd_ci"], [.75, .75], atol=1e-12)
        self.assertAlmostEqual(fit["variance_exponent"], 1.5, places=12)
        data = np.r_[generator.normal(-2, .26, 36), generator.normal(1.5, .25, 44)]
        report = modality(data)
        self.assertEqual(report["components"], 2)
        self.assertGreater(report["bic_improvement"], 10)
        weights, centers, _, _ = gaussian_mixtures(data, 2)
        np.testing.assert_allclose(weights[0], [.45, .55], atol=.02)
        np.testing.assert_allclose(centers[0], [-2, 1.5], atol=.15)
        self.assertEqual(len(report["KDE_maxima"]["1.0"]), 2)

    def test_censored_models(self):
        eps = np.repeat(np.geomspace(.1, 1e-5, 6), 24)
        rng = stream("statistics", 900)
        actual = 14 / eps**.32 * np.exp(rng.normal(0, .08, len(eps)))
        event = actual < 420
        fit = censored_fits(eps, np.minimum(actual, 420), event)
        self.assertGreater(fit["censored"], 0)
        self.assertAlmostEqual(fit["power"]["gamma"], .32, delta=.02)
        self.assertLess(fit["power"]["AIC"], fit["logarithmic"]["AIC"])


class RestartTest(unittest.TestCase):
    def test_paused_time_is_excluded_from_budget_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "budget.json"
            write_json(path, {"start": 1000., "main": 2500., "paused_at": 3000.})
            clock = budget_clock(path, "main", 9000.)
            self.assertEqual(clock["start"], 7000.)
            self.assertEqual(clock["main"], 8500.)
            self.assertEqual(clock["pauses"], [{"start": 3000., "end": 9000.}])
            self.assertEqual(clock, budget_clock(path, "main", 9100.))

    def test_resume_during_run_matches_single_invocation(self):
        solver = (HERE.parent.parent / "build/vmf90_hmf").resolve()
        self.assertTrue(solver.is_file(), "Build the HMF solver with make hmf")
        digest = hashlib.sha256(solver.read_bytes()).hexdigest()
        grid = Grid(32, 65, 4)
        deadline = time.time() + 30
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            table = seed_table("pilot", 1, 3, [grid], .001)
            perturbation = dict(phase="pilot", epsilon=.001, seed=0, limit=3, snapshot_interval=1)
            partial = Case("restart", "test", "grid", .1, 2, chunk=2, **perturbation)
            longer = Case("restart", "test", "grid", .1, 4, chunk=2, **perturbation)
            single = Case("single", "test", "grid", .1, 4, chunk=4, **perturbation)
            for case in (partial, longer, single):
                state = execute(case, grid, table, root, solver, digest, deadline)
                self.assertEqual(state["status"], "complete", state)
            resumed, continuous = load_runs(root)
            self.assertEqual(len(resumed.status["attempts"]), 2)
            for name, series in resumed.values.items():
                np.testing.assert_array_equal(series, continuous.values[name])
            for (t1, f1), (t2, f2) in zip(resumed.snapshots(), continuous.snapshots()):
                self.assertEqual(t1, t2)
                np.testing.assert_array_equal(f1, f2)
            old_mtime = (resumed.path / resumed.status["segments"][0]["path"]).stat().st_mtime
            state = execute(longer, grid, table, root, solver, digest, deadline)
            self.assertEqual(len(state["attempts"]), 2)
            self.assertEqual(old_mtime, (resumed.path / state["segments"][0]["path"]).stat().st_mtime)


if __name__ == "__main__":
    unittest.main()
