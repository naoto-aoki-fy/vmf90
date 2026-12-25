"""Tests for the waterbag runner and its streamed observations."""

from contextlib import redirect_stderr, redirect_stdout
import io
from itertools import islice
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from hmf import HMF
from run_wbic import main, observations, set_waterbag, update_angles, wbic_half_widths


CLI_ARGS = {
    "--n-theta": "8", "--n-p": "9", "--p-max": "2", "--e": "0.65",
    "--m0": "0.95", "--dt": "0.05", "--output-steps": "4",
}


class WaterbagTest(unittest.TestCase):
    def test_half_widths(self):
        a, b = wbic_half_widths(0.65, 0.95, 4.0)
        self.assertAlmostEqual(math.sin(a) / a, 0.95)
        self.assertAlmostEqual(b**2 / 6 + (1 - 0.95**2) / 2, 0.65)
        self.assertEqual(wbic_half_widths(0.5, 0.0, 2.0), (math.pi, 0.0))
        self.assertEqual(wbic_half_widths(0.0, 1.0, 2.0), (0.0, 0.0))
        self.assertEqual(wbic_half_widths(2.0 / 3.0, 1.0, 2.0), (0.0, 2.0))

    def test_point_distribution_is_uniform_and_normalized(self):
        with HMF(8, 9, 2.0, 0.05, n_steps=1) as sim:
            set_waterbag(sim, math.pi / 2, 1.0, sampling="point")
            f = sim.get_f()
            expected = np.zeros((9, 8))
            expected[2:7, 2:7] = 1.0 / (25 * (math.pi / 4) * 0.5)
            np.testing.assert_array_equal(f, expected)
            self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)

    def test_point_sampling_normalizes_zero_widths_when_origin_is_a_grid_point(self):
        with HMF(8, 9, 2.0, 0.05, n_steps=1) as sim:
            set_waterbag(sim, 0.0, 0.0, sampling="point")
            np.testing.assert_array_equal(np.argwhere(sim.get_f() > 0), [[4, 4]])
            self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)

    def test_cell_average_uses_full_partial_and_empty_cell_areas(self):
        with HMF(8, 9, 2.0, 0.05, n_steps=1) as sim:
            set_waterbag(sim, 5 * math.pi / 16, 0.625)
            weights = [0, 0, 0, 0.75, 1, 0.75, 0, 0, 0]
            expected = np.outer(weights, weights[:-1]) / (6.25 * (math.pi / 4) * 0.5)
            np.testing.assert_allclose(sim.get_f(), expected, rtol=1e-14, atol=0.0)
            self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)

    def test_cell_average_wraps_angular_cells_and_clips_momentum_cells(self):
        for n_theta in (8, 9):
            for n_p in (8, 9):
                with self.subTest(n_theta=n_theta, n_p=n_p):
                    dtheta = math.tau / n_theta
                    dp = 4.0 / (n_p - 1)
                    with HMF(n_theta, n_p, 2.0, 0.05, n_steps=1) as sim:
                        a, b = math.pi - dtheta / 4, 2.0 - dp / 4
                        set_waterbag(sim, a, b)
                        theta_weights = np.ones(n_theta)
                        theta_weights[0] = 0.5
                        p_weights = np.ones(n_p)
                        p_weights[[0, -1]] = 0.25
                        expected = np.outer(p_weights, theta_weights) / (4 * a * b)
                        f = sim.get_f()
                        np.testing.assert_allclose(f, expected, rtol=1e-14, atol=0.0)
                        np.testing.assert_array_equal(f, f[::-1, (-np.arange(n_theta)) % n_theta])
                        self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)

    def test_zero_widths_split_equally_only_when_origin_is_on_a_cell_boundary(self):
        for n_theta, theta_indices in [(8, [4]), (9, [4, 5])]:
            for n_p, p_indices in [(8, [3, 4]), (9, [4])]:
                with self.subTest(n_theta=n_theta, n_p=n_p):
                    with HMF(n_theta, n_p, 2.0, 0.05, n_steps=1) as sim:
                        set_waterbag(sim, *wbic_half_widths(0.0, 1.0, 2.0))
                        f = sim.get_f()
                        expected = np.zeros_like(f)
                        expected[np.ix_(p_indices, theta_indices)] = (
                            1.0 / (len(theta_indices) * len(p_indices) *
                                   (math.tau / n_theta) * (4.0 / (n_p - 1)))
                        )
                        np.testing.assert_allclose(f, expected, rtol=1e-14, atol=0.0)
                        self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)

    def assert_cli_error(self, args, message):
        argv = [item for pair in args.items() for item in pair]
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(argv)
        self.assertEqual(error.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "")

    def test_all_cli_options_are_required(self):
        for option in CLI_ARGS:
            with self.subTest(option=option):
                args = CLI_ARGS.copy()
                del args[option]
                self.assert_cli_error(args, f"required: {option}")

    def test_invalid_cli_inputs(self):
        cases = (
            ({"--n-theta": "1"}, "at least 2"),
            ({"--n-p": "0"}, "at least 2"),
            ({"--n-p": "2.5"}, "invalid int value"),
            ({"--p-max": "0"}, "--p-max must be finite and positive"),
            ({"--p-max": "inf"}, "--p-max must be finite and positive"),
            ({"--dt": "-1"}, "--dt must be finite and positive"),
            ({"--dt": "nan"}, "--dt must be finite and positive"),
            ({"--output-steps": "0"}, "--output-steps must be positive"),
            ({"--m0": "-0.1"}, "--m0 must be in [0, 1]"),
            ({"--m0": "1.1"}, "--m0 must be in [0, 1]"),
            ({"--m0": "nan"}, "--m0 must be in [0, 1]"),
            ({"--e": "inf"}, "--e must be finite"),
            ({"--e": "0", "--m0": "0.5"}, "below the minimum energy"),
            ({"--e": "1"}, "exceeds the momentum domain"),
            ({"--sampling": "point", "--n-theta": "9", "--m0": "1"}, "contains no grid points"),
            ({"--sampling": "point", "--n-p": "8", "--m0": "0", "--e": "0.5"},
             "contains no grid points"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                self.assert_cli_error(CLI_ARGS | overrides, message)

    def test_default_cli_initializes_when_no_grid_point_is_inside(self):
        def first_two_rows(sim, steps):
            return islice(observations(sim, steps), 2)

        args = CLI_ARGS | {"--n-theta": "3", "--n-p": "2"}
        self.assert_cli_error(args | {"--sampling": "point"}, "contains no grid points")
        argv = [item for pair in args.items() for item in pair]
        stdout = io.StringIO()
        with redirect_stdout(stdout), patch("run_wbic.observations", side_effect=first_two_rows):
            main(argv)
        header, initial, later = (line.split("\t") for line in stdout.getvalue().splitlines())
        self.assertEqual(header, [
            "time", "wall_time_s", "energy", "magnetization", "angle_rad", "angle_unwrapped_rad",
        ])
        self.assertEqual(len(initial), len(header))
        self.assertEqual(len(later), len(header))
        self.assertEqual(float(initial[0]), 0.0)
        self.assertAlmostEqual(float(later[0]), 0.2)

    def test_output_interval_preserves_observed_trajectory(self):
        def rows(interval, length):
            with HMF(32, 45, 4.0, 0.05, n_steps=1) as sim:
                set_waterbag(sim, *wbic_half_widths(0.65, 0.95, 4.0))
                return list(islice(observations(sim, interval), length))

        every_step = rows(1, 9)
        every_four_steps = rows(4, 3)
        np.testing.assert_allclose([row[0] for row in every_four_steps], [0, 0.2, 0.4])
        self.assertEqual([row[:1] + row[2:] for row in every_four_steps],
                         [row[:1] + row[2:] for row in every_step[::4]])
        wall_times = [row[1] for row in every_four_steps]
        self.assertGreaterEqual(wall_times[0], 0.0)
        self.assertEqual(wall_times, sorted(wall_times))

    def test_angle_unwrap_uses_steps_between_outputs(self):
        sim = Mock()
        angles = [math.radians(degrees) for degrees in (170, 260, 350, 440, 530)]

        def magnetization():
            angle = angles[sim.advance.call_count]
            return math.cos(angle), math.sin(angle)

        def observe():
            mx, my = magnetization()
            return SimpleNamespace(mx=mx, my=my, time=sim.advance.call_count, energy=0.65)

        sim.observables.side_effect = observe
        sim.get_magnetization.side_effect = magnetization
        initial, later = islice(observations(sim, 4), 2)
        self.assertAlmostEqual(initial[5], math.radians(170))
        self.assertAlmostEqual(later[4], math.radians(170))
        self.assertAlmostEqual(later[5], math.radians(530))
        self.assertEqual(sim.advance.call_count, 4)

    def test_angle_unwraps_in_both_directions(self):
        for direction in (1, -1):
            with self.subTest(direction=direction):
                previous = direction * math.radians(170)
                current = -previous
                _, angle, unwrapped = update_angles(math.cos(current), math.sin(current),
                                                     previous, previous)
                self.assertAlmostEqual(angle, current)
                self.assertAlmostEqual(unwrapped, direction * math.radians(190))

    def test_minute_magnetization_preserves_angles(self):
        self.assertEqual(update_angles(0.0, 1e-13, 0.0, 0.0), (1e-13, 0.0, 0.0))
        angle, unwrapped = 0.5, math.tau + 0.5
        self.assertEqual(update_angles(0.0, -1e-12, angle, unwrapped),
                         (1e-12, angle, unwrapped))
        _, angle, unwrapped = update_angles(0.0, 2e-12, angle, unwrapped)
        self.assertAlmostEqual(angle, math.pi / 2)
        self.assertAlmostEqual(unwrapped, math.tau + math.pi / 2)


if __name__ == "__main__":
    unittest.main()
