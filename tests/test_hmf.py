"""Regression and API tests for the shared HMF library."""

import ctypes as ct
from pathlib import Path
import unittest

import numpy as np

import hmf
from hmf import HMF, HMFError


NX, NV, VMAX, DT = 12, 15, 2.75, 0.073
EDF_BINS = 11
REFERENCE = Path(__file__).parent / "data" / "hmf_5ab7b6b.npz"
SCALARS = {
    "mass": "mass", "energy": "energy", "en_int": "en_int", "en_kin": "en_kin",
    "momentum": "momentum", "mx": "Mx", "my": "My", "i2": "I2", "i3": "I3",
}


def simulation(model="HMF", n_steps=4, **options):
    return HMF(NX, NV, VMAX, DT, n_steps, model=model, **options)


def all_getters(sim):
    return {
        "f": sim.get_f(),
        "rho": sim.get_rho(),
        "phi": sim.get_phi(),
        "pn": sim.get_pn(),
        "hn": sim.get_hn(),
        "edf": sim.get_edf()[1],
    }


class HMFTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = np.load(REFERENCE, allow_pickle=False)
        cls.addClassCleanup(cls.reference.close)
        cls.initial = cls.reference["initial"]

    def test_matches_legacy_cli(self):
        max_f, max_diagnostic = 0.0, 0.0
        for model, field in (("HMF", 0.0), ("HMFext", 0.29)):
            for n_steps in (1, 4):
                with self.subTest(model=model, n_steps=n_steps), simulation(
                    model, n_steps, hfield=field, n_pmoments=3, n_hmoments=3, edf_bins=EDF_BINS
                ) as sim:
                    prefix = f"{model}_{n_steps}_"
                    ref = {key[len(prefix):]: self.reference[key] for key in self.reference
                           if key.startswith(prefix)}
                    theta, p = sim.grid()
                    np.testing.assert_array_equal(theta, self.reference["theta"])
                    np.testing.assert_array_equal(p, self.reference["p"])
                    sim.set_f(self.initial)

                    for i, expected_time in enumerate(ref["time"]):
                        with self.subTest(frame=i):
                            if i:
                                sim.advance()
                            self.assertEqual(sim.time, expected_time)
                            obs = sim.observables()
                            self.assertEqual(obs.time, expected_time)
                            np.testing.assert_array_equal(sim.get_magnetization(), (obs.mx, obs.my))
                            edges, _ = sim.get_edf()
                            expected_edges = ref["e_min"] + np.arange(EDF_BINS + 1) * ref["de"]
                            expected_edges[-1] = ref["e_max"]
                            np.testing.assert_array_equal(edges, expected_edges)

                            actual = all_getters(sim)
                            actual.update({key: getattr(obs, attr) for attr, key in SCALARS.items()})
                            for key, value in actual.items():
                                tolerance = 1e-14 if key == "f" else 1e-13
                                np.testing.assert_allclose(value, ref[key][i], rtol=0, atol=tolerance,
                                                           err_msg=key)
                                error = float(np.max(abs(value - ref[key][i])))
                                if key == "f":
                                    max_f = max(max_f, error)
                                else:
                                    max_diagnostic = max(max_diagnostic, error)
        print(f"Legacy regression max absolute errors: f={max_f:.3g}, diagnostics={max_diagnostic:.3g}")

    def test_getters_do_not_affect_evolution(self):
        config = dict(hfield=0.29, n_pmoments=3, n_hmoments=3, edf_bins=EDF_BINS)
        with simulation("HMFext", **config) as queried, simulation("HMFext", **config) as unqueried:
            for sim in (queried, unqueried):
                sim.set_f(self.initial)
            for i in range(5):
                for _ in range(i):
                    all_getters(queried)
                    queried.observables()
                    queried.get_magnetization()
                    queried.time
                    queried.grid()
                queried.advance()
                unqueried.advance()
            self.assertEqual(queried.time, unqueried.time)
            np.testing.assert_array_equal(queried.get_f(), unqueried.get_f())

    def test_snapshot_can_resume_evolution(self):
        with simulation("HMFext", hfield=0.29) as original, simulation("HMFext", hfield=0.29) as resumed:
            original.set_f(self.initial)
            for _ in range(2):
                original.advance()
            start = original.time
            resumed.set_f(original.get_f())
            self.assertEqual(resumed.time, 0.0)
            for _ in range(5):
                resumed.advance()
                original.advance()
                np.testing.assert_array_equal(original.get_f(), resumed.get_f())
                self.assertAlmostEqual(original.time, start + resumed.time, places=14)

    def test_interleaved_instances_are_independent(self):
        first_initial = self.initial
        second_initial = np.roll(first_initial[:11, :9], 2, axis=1)
        second_config = dict(nx=9, nv=11, vmax=1.9, dt=0.04, n_steps=3,
                             model="HMFext", hfield=0.31, epsilon=0.7)

        with simulation() as first, HMF(**second_config) as second:
            first.set_f(first_initial)
            second.set_f(second_initial)
            for _ in range(5):
                first.advance()
                second.advance()
            first_result, second_result = first.get_f(), second.get_f()
            first_time, second_time = first.time, second.time
            first.close()
            np.testing.assert_array_equal(second.get_f(), second_result)

        with simulation() as alone:
            alone.set_f(first_initial)
            for _ in range(5):
                alone.advance()
            np.testing.assert_array_equal(alone.get_f(), first_result)
            self.assertEqual(alone.time, first_time)
        with HMF(**second_config) as alone:
            alone.set_f(second_initial)
            for _ in range(5):
                alone.advance()
            np.testing.assert_array_equal(alone.get_f(), second_result)
            self.assertEqual(alone.time, second_time)

    def test_array_copies_and_default_signed_input(self):
        f = np.asfortranarray(self.initial)
        f[1, 3] = -0.03125
        f[2, 6] = -0.0
        expected = f.copy()
        with simulation() as sim:
            sim.set_f(f)
            f.fill(0.0)
            output = sim.get_f()
            np.testing.assert_array_equal(output.view(np.uint64), expected.view(np.uint64))
            self.assertEqual(output.dtype, np.float64)
            self.assertTrue(output.flags.c_contiguous)
            output.fill(9.0)
            np.testing.assert_array_equal(sim.get_f(), expected)
            np.testing.assert_allclose(sim.get_rho(), expected.sum(axis=0) * (2 * VMAX / (NV - 1)),
                                       rtol=0, atol=1e-14)
            np.testing.assert_allclose(sim.get_phi(), expected.sum(axis=1) * (2 * np.pi / NX),
                                       rtol=0, atol=1e-14)
            self.assertNotAlmostEqual(sim.observables().mass, 1.0)

    def test_normalization_and_reset(self):
        with simulation() as sim:
            sim.set_f(self.initial, normalization="auto", allow_negative=False)
            self.assertAlmostEqual(sim.observables().mass, 1.0, places=14)
            normalized = sim.get_f()
            self.assertEqual(sim.time, 0.0)
            sim.advance()
            near_unit = normalized * (1.0 + 5e-11)
            sim.set_f(near_unit, normalization="check")
            self.assertEqual(sim.time, 0.0)
            np.testing.assert_array_equal(sim.get_f(), near_unit)
            with self.assertRaises(ValueError):
                sim.set_f(normalized * (1.0 - 2e-10), normalization="check")

    def test_invalid_distribution_leaves_state_intact(self):
        negative = self.initial.copy()
        negative[1, 3] = -1e-3
        bad_values = [
            (self.initial.T, {}), (self.initial.ravel(), {}),
            (np.full((NV, NX), np.nan), {}), (np.full((NV, NX), np.inf), {}),
            (np.zeros((NV, NX)), {}), (-self.initial, {}),
            (np.full((NV, NX), np.finfo(np.float64).max), {}),
            (negative, {"allow_negative": False}), (self.initial, {"normalization": "check"}),
            (self.initial, {"normalization": "unknown"}),
        ]
        with simulation() as sim:
            with self.assertRaises(ValueError):
                sim.set_f(-self.initial)
            with self.assertRaises(HMFError):
                sim.advance()
            sim.set_f(self.initial)
            sim.advance()
            snapshot, time = sim.get_f(), sim.time
            for f, options in bad_values:
                with self.subTest(shape=f.shape, options=options):
                    with self.assertRaises(ValueError):
                        sim.set_f(f, **options)
                    self.assertEqual(sim.time, time)
                    np.testing.assert_array_equal(sim.get_f(), snapshot)

    def test_failed_advance_leaves_state_intact(self):
        with HMF(NX, NV, VMAX, 0.5, 1, model="HMFext", epsilon=1e308, hfield=1e308) as sim:
            initial = self.initial * 100.0
            sim.set_f(initial)
            with self.assertRaises(FloatingPointError):
                sim.advance()
            self.assertEqual(sim.time, 0.0)
            np.testing.assert_array_equal(sim.get_f(), initial)

    def test_uninitialized_disabled_and_closed(self):
        with simulation() as sim:
            self.assertEqual(sim.time, 0.0)
            theta, p = sim.grid()
            self.assertEqual((theta.size, p.size), (NX, NV))
            for method in (sim.advance, sim.get_f, sim.get_rho, sim.get_phi, sim.get_magnetization,
                           sim.observables, sim.get_pn, sim.get_hn, sim.get_edf):
                with self.subTest(method=method.__name__), self.assertRaisesRegex(HMFError, "set the distribution"):
                    method()
            sim.set_f(self.initial)
            for method in (sim.get_pn, sim.get_hn, sim.get_edf):
                with self.subTest(method=method.__name__), self.assertRaisesRegex(HMFError, "disabled"):
                    method()
        sim.close()
        with self.assertRaisesRegex(HMFError, "closed"):
            sim.advance()

    def test_invalid_creation_arguments(self):
        args = dict(nx=NX, nv=NV, vmax=VMAX, dt=DT, n_steps=4)
        for invalid in ({"nx": 0}, {"nv": 1}, {"nv": 2**40}, {"dt": 0.0}, {"dt": np.nan},
                        {"vmax": np.inf}, {"n_steps": 0}, {"model": "FEL"}, {"edf_bins": 1},
                        {"n_pmoments": -1}, {"epsilon": np.nan}, {"hfield": 0.25}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                HMF(**(args | invalid))

    def test_minimum_grid_and_large_periodic_drift(self):
        with HMF(nx=2, nv=2, vmax=2.0, dt=9.0, n_steps=3) as sim:
            sim.set_f([[0.15, 0.01], [0.08, 0.04]])
            sim.advance()
            self.assertTrue(np.all(np.isfinite(sim.get_f())))
            self.assertEqual(sim.time, 27.0)

    def test_c_buffer_validation_and_lifetime(self):
        lib = hmf._load_library(hmf._LIBRARY)
        handle = ct.c_void_p()
        self.assertEqual(lib.hmf_advance(handle), 1)
        self.assertEqual(lib.hmf_create(None, NX, NV, VMAX, DT, 1, 0, 1, 0, 0, 0, 0), 1)
        self.assertEqual(lib.hmf_create(ct.byref(handle), NX, NV, VMAX, DT, 1, 0, 1, 0, 0, 0, 0), 0)
        self.addCleanup(lib.hmf_destroy, ct.byref(handle))
        self.assertEqual(lib.hmf_create(ct.byref(handle), NX, NV, VMAX, DT, 1, 0, 1, 0, 0, 0, 0), 1)
        self.assertEqual(lib.hmf_advance(handle), 3)
        self.assertEqual(lib.hmf_get_time(handle, None), 1)
        self.assertEqual(lib.hmf_get_grid(handle, None, NX, None, NV), 1)
        self.assertEqual(lib.hmf_set_f(handle, None, NX, NV, 0, 1), 1)
        data = self.initial.ctypes.data_as(hmf._ARRAY)
        self.assertEqual(lib.hmf_set_f(handle, data, NV, NX, 0, 1), 1)
        self.assertEqual(lib.hmf_set_f(handle, data, NX, NV, 0, 1), 0)
        self.assertEqual(lib.hmf_get_f(handle, None, NX, NV), 1)
        small = (ct.c_double * (NX - 1))(*([123.0] * (NX - 1)))
        self.assertEqual(lib.hmf_get_rho(handle, small, len(small)), 1)
        self.assertEqual(tuple(small), (123.0,) * (NX - 1))
        self.assertEqual(lib.hmf_destroy(ct.byref(handle)), 0)
        self.assertIsNone(handle.value)
        self.assertEqual(lib.hmf_destroy(ct.byref(handle)), 0)
        self.assertEqual(lib.hmf_destroy(None), 1)
        self.assertEqual(lib.hmf_strerror(99), b"unknown HMF status")


if __name__ == "__main__":
    unittest.main()
