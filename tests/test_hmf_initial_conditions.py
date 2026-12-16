"""Integration tests for vmf90_hmf using the regular HMF_in interface."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import h5py
import numpy as np

NX, NV, VMAX = 16, 25, 3.0
DX, DV = 2 * np.pi / NX, 2 * VMAX / (NV - 1)
CONFIG = {
    "model": "HMF",
    "Nx": NX,
    "Nv": NV,
    "vmax": VMAX,
    "DT": 0.05,
    "n_steps": 2,
    "n_top": 0,
    "n_images": 0,
    "Nedf": 0,
    "Hfield": 0,
    "n_pmoments": 2,
    "n_hmoments": 2,
}
WATERBAG = {"IC": "waterbag", "width": 1.3, "bag": 0.83}
OBSERVABLES = ("mass", "energy", "en_int", "en_kin", "momentum", "Mx", "My", "I2", "I3", "pn", "hn")


def mass(f):
    return np.sum(f) * DX * DV


def create_input(path, values, dataset="/f"):
    with h5py.File(path, "w") as h5:
        h5[dataset] = values


class InitialConditionsTest(unittest.TestCase):
    executable = Path("build/vmf90_hmf")
    baseline = None

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.values = (1 + np.arange(NV)[:, None]*NX + np.arange(NX)[None, :]) / 2048.0

    def simulate(self, name, *, expect_error=None, executable=None, **options):
        directory = self.root / name
        directory.mkdir(exist_ok=True)
        config = {**CONFIG, **options}
        (directory / "HMF_in").write_text(
            "".join(f"{key} = {value}\n" for key, value in config.items()), encoding="utf-8"
        )
        run = subprocess.run(
            [executable or self.executable], cwd=directory, capture_output=True, text=True, timeout=30
        )
        if expect_error is None:
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertNotIn("HDF5-DIAG", run.stderr)
        else:
            self.assertNotEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn(expect_error, run.stderr)
        return directory / "hmf.h5", run.stderr

    def assert_initial_values(self, h5, expected):
        initial = h5["fields/f/value"][0]
        self.assertEqual(initial.shape, (NV, NX + 1))
        np.testing.assert_array_equal(initial[:, :NX], expected)
        np.testing.assert_array_equal(initial[:, NX], expected[:, 0])
        self.assertEqual(h5["fields/f/step"][0], 0)
        self.assertEqual(h5["fields/f/time"][0], 0.0)

    def test_waterbag_reproduction_and_evolution(self):
        theta = -np.pi + DX * np.arange(NX)
        p = -VMAX + DV * np.arange(NV)
        raw = ((abs(theta[None, :]) <= WATERBAG["width"]) &
               (abs(p[:, None]) <= WATERBAG["bag"])).astype(np.float64)
        source = self.root / "waterbag.h5"
        create_input(source, raw)
        options = {"n_top": 3, "n_images": 3, "Nedf": 12}
        reference, _ = self.simulate("waterbag", **WATERBAG, **options)
        imported, _ = self.simulate("imported", IC="from_file", IC_file=source, **options)
        with h5py.File(reference) as ref, h5py.File(imported) as result:
            f_ref = ref["fields/f/value"][:, :, :NX]
            f_imported = result["fields/f/value"][:, :, :NX]
            np.testing.assert_allclose(f_imported, f_ref, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(result["fields/f/value"][0, :, NX], f_imported[0, :, 0])
            max_f = np.max(abs(f_imported - f_ref))
            max_obs = 0.0
            for observable in (*OBSERVABLES, "edf"):
                path = f"observables/{observable}/value"
                np.testing.assert_allclose(result[path][:], ref[path][:], rtol=0, atol=1e-13)
                max_obs = max(max_obs, np.max(abs(result[path][:] - ref[path][:])))
            self.assertEqual(result["parameters/IC_normalization"][()], b"auto")
            np.testing.assert_allclose(result["parameters/IC_mass_before"][()], mass(raw), rtol=1e-15)
            np.testing.assert_allclose(result["parameters/IC_mass_after"][()], 1.0, rtol=0, atol=1e-14)
            print(f"Waterbag, initial state and 6 time steps: max |Δf|={max_f:.3e}, max |Δobservable|={max_obs:.3e}")

    def test_minimal_asymmetric_input_preserves_values_and_periodicity(self):
        source = self.root / "minimal.h5"
        create_input(source, self.values)
        with h5py.File(source) as h5:
            self.assertEqual(list(h5), ["f"])
        output, log = self.simulate("minimal", IC="from_file", IC_file=source, IC_normalization="none")
        self.assertIn("mass differs from 1", log)
        with h5py.File(output) as h5:
            self.assert_initial_values(h5, self.values)
            par = h5["parameters"]
            self.assertEqual(par["IC_source"][()], b"from_file")
            self.assertEqual(par["IC_file"][()], os.fsencode(source))
            self.assertEqual(par["IC_dataset"][()], b"/f")
            self.assertEqual(par["IC_normalization"][()], b"none")
            self.assertEqual(par["IC_mass_before"][()], par["IC_mass_after"][()])
            np.testing.assert_allclose(par["IC_mass_before"][()], mass(self.values), rtol=1e-15)

    def test_custom_dataset_and_byte_order(self):
        source = self.root / "nested source.h5"
        dataset = "/input/initial values"
        create_input(source, self.values.astype(">f8"), dataset)
        output, _ = self.simulate(
            "nested", IC="from_file", IC_file=f"{source} # source file",
            IC_dataset=dataset, IC_normalization="none ! keep values",
        )
        with h5py.File(output) as h5:
            self.assert_initial_values(h5, self.values)
            self.assertEqual(h5["parameters/IC_dataset"][()], dataset.encode())

    def test_normalization_modes(self):
        source = self.root / "mass.h5"
        create_input(source, self.values)
        output, _ = self.simulate("auto", IC="from_file", IC_file=source, IC_normalization="auto")
        with h5py.File(output) as h5:
            initial = h5["fields/f/value"][0, :, :NX]
            np.testing.assert_allclose(initial, self.values / mass(self.values), rtol=1e-14, atol=0)
            self.assertLess(abs(mass(initial) - 1.0), 1e-14)

        near_one = self.values / mass(self.values) * (1.0 + 5e-11)
        create_input(source, near_one)
        for mode in ("check", "none"):
            with self.subTest(mode=mode):
                output, log = self.simulate(mode, IC="from_file", IC_file=source, IC_normalization=mode)
                self.assertNotIn("mass differs", log)
                with h5py.File(output) as h5:
                    self.assert_initial_values(h5, near_one)

        create_input(source, near_one * (1.0 - 3e-10))
        output, _ = self.simulate(
            "check_bad", IC="from_file", IC_file=source, IC_normalization="check", expect_error="mass differs from 1"
        )
        self.assertFalse(output.exists())
        _, log = self.simulate("none_low", IC="from_file", IC_file=source, IC_normalization="none")
        self.assertIn("mass differs from 1", log)

    def test_selected_and_last_snapshot(self):
        source, _ = self.simulate("source", **WATERBAG, n_top=6, n_images=2)
        with h5py.File(source) as h5:
            np.testing.assert_array_equal(h5["fields/f/step"][:], [0, 3, 6])
        for requested, index in ((3, 1), (-1, 2)):
            with self.subTest(requested=requested):
                output, log = self.simulate(
                    f"snapshot_{index}", IC="from_snapshot", IC_file=source, IC_step=requested, DT=0.03
                )
                self.assertIn("negative values", log)
                with h5py.File(source) as original, h5py.File(output) as h5:
                    self.assert_initial_values(h5, original["fields/f/value"][index, :, :NX])
                    parameters = h5["parameters"]
                    self.assertEqual(parameters["IC_source"][()], b"from_snapshot")
                    self.assertEqual(parameters["IC_normalization"][()], b"none")
                    self.assertEqual(parameters["IC_dataset"][()], b"/fields/f/value")
                    self.assertEqual(parameters["IC_step"][()], original["fields/f/step"][index])
                    self.assertEqual(parameters["IC_time"][()], original["fields/f/time"][index])
                    self.assertEqual(parameters["IC_mass_before"][()], parameters["IC_mass_after"][()])
                    for observable in OBSERVABLES:
                        path = f"observables/{observable}/value"
                        np.testing.assert_array_equal(h5[path][0], original[path][3 * index])

    def test_snapshot_reads_physical_points_of_selected_slice(self):
        source, _ = self.simulate("source", **WATERBAG, n_top=2, n_images=2)
        with h5py.File(source, "r+") as h5:
            f = h5["fields/f/value"]
            expected = f[1, :, :NX]
            f[1, :, NX] = np.inf
            f[0, :, :NX] = np.nan
            f[2, :, :NX] = np.nan
        output, _ = self.simulate("snapshot", IC="from_snapshot", IC_file=source, IC_step=1)
        with h5py.File(output) as h5:
            self.assert_initial_values(h5, expected)

    def test_bad_external_data_leaves_existing_file_intact(self):
        source = self.root / "initial.h5"
        directory = self.root / "invalid"
        directory.mkdir()
        output = directory / "hmf.h5"
        sentinel = b"existing output"
        output.write_bytes(sentinel)
        cases = {
            "missing_file": (None, "/f", "cannot open input HDF5 file"),
            "missing_dataset": (self.values, "/other", "cannot open dataset"),
            "rank": (self.values[None], "/f", "wrong dataset rank"),
            "shape": (self.values.T, "/f", "expected h5py shape"),
            "float32": (self.values.astype(np.float32), "/f", "expected double-precision"),
            "integer": (self.values.astype(np.int32), "/f", "expected double-precision"),
            "nan": (np.full_like(self.values, np.nan), "/f", "NaN or Inf"),
            "inf": (np.full_like(self.values, np.inf), "/f", "NaN or Inf"),
            "negative": (self.values - 0.001, "/f", "negative values"),
            "zero_mass": (np.zeros_like(self.values), "/f", "mass must be positive"),
            "overflow": (np.full_like(self.values, np.finfo(np.float64).max), "/f", "mass is not finite"),
        }
        for name, (values, dataset, message) in cases.items():
            with self.subTest(name=name):
                if values is not None:
                    create_input(source, values, dataset)
                self.simulate("invalid", IC="from_file", IC_file=source, expect_error=message)
                self.assertEqual(output.read_bytes(), sentinel)

    def test_bad_snapshot_data(self):
        source, _ = self.simulate("source", **WATERBAG, n_top=4, n_images=2)
        for options, message in (
            ({"IC_step": 1}, "requested IC_step was not saved"),
            ({"Nx": NX + 1}, "/parameters/Nx"),
            ({"Nv": NV + 1}, "/parameters/Nv"),
            ({"vmax": VMAX + 0.01}, "/parameters/vmin"),
        ):
            with self.subTest(options=options):
                output, _ = self.simulate(
                    "invalid", IC="from_snapshot", IC_file=source, expect_error=message, **{"IC_step": -1, **options}
                )
                self.assertFalse(output.exists())

        bad_source = self.root / "invalid_snapshot.h5"
        for dataset, value, message in (
            ("parameters/dx", 0.25, "grid parameter differs"),
            ("parameters/dv", [DV], "wrong dataset rank"),
            ("parameters/xmax", np.nan, "grid parameter is not finite"),
            ("parameters/xmin", None, "cannot open dataset"),
            ("fields/f/step", np.array([0, 2, 2], dtype=np.int32), "strictly increasing"),
            ("fields/f/step", np.array([0, 2, 2**40], dtype=np.int64), "supported integer range"),
            ("fields/f/time", [0.0], "time and step lengths differ"),
            ("fields/f/time", [0.0, 0.2, np.nan], "saved time is not finite"),
            ("fields/f/value", np.ones((3, NV, NX)), "expected h5py shape"),
            ("fields/f/value", -np.ones((3, NV, NX + 1)), "mass must be positive"),
        ):
            with self.subTest(dataset=dataset, message=message):
                shutil.copyfile(source, bad_source)
                with h5py.File(bad_source, "r+") as h5:
                    del h5[dataset]
                    if value is not None:
                        h5[dataset] = value
                output, _ = self.simulate(
                    "invalid", IC="from_snapshot", IC_file=bad_source, IC_step=-1, expect_error=message
                )
                self.assertFalse(output.exists())

    def test_bad_configuration(self):
        source = self.root / "initial.h5"
        create_input(source, self.values)
        cases = (
            ({"IC_file": ""}, "IC_file is required"),
            ({"IC_dataset": ""}, "IC_dataset must be a nonempty"),
            ({"IC_normalization": "AUTO"}, "IC_normalization must be"),
            ({"IC_normalization": "auto none"}, "IC_normalization must be"),
            ({"Nx": 1}, "Nx and Nv must be"),
            ({"vmax": -1}, "vmax must yield"),
            ({"vmax": "NaN"}, "vmax must be finite"),
            ({"IC": "from_snapshot"}, "IC_step must be"),
            ({"IC": "from_snapshot", "IC_step": -2}, "IC_step must be"),
            ({"IC": "from_snapshot", "IC_step": "1,2"}, "IC_step must be"),
            ({"IC": "from_snapshot", "IC_step": "9999999999999"}, "IC_step must be"),
        )
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                config = {"IC": "from_file", "IC_file": source, **overrides}
                output, _ = self.simulate("invalid_config", expect_error=message, **config)
                self.assertFalse(output.exists())

    def test_output_never_overwrites_input_paths(self):
        directory = self.root / "same"
        directory.mkdir()
        source = directory / "hmf.h5"
        create_input(source, self.values)
        original = source.read_bytes()
        self.simulate("same", IC="from_file", IC_file="./hmf.h5", expect_error="Cannot create output file")
        self.assertEqual(source.read_bytes(), original)

        snapshot, _ = self.simulate("snapshot_source", **WATERBAG)
        original = snapshot.read_bytes()
        self.simulate(
            "snapshot_source", IC="from_snapshot", IC_file="hmf.h5", IC_step=-1,
            expect_error="Cannot create output file",
        )
        self.assertEqual(snapshot.read_bytes(), original)

        for kind in ("symlink", "hardlink"):
            with self.subTest(kind=kind):
                directory = self.root / kind
                directory.mkdir()
                output = directory / "hmf.h5"
                if kind == "symlink":
                    output.symlink_to(snapshot)
                else:
                    os.link(snapshot, output)
                self.simulate(
                    kind, IC="from_snapshot", IC_file=snapshot, IC_step=0, expect_error="Cannot create output file"
                )
                self.assertEqual(snapshot.read_bytes(), original)
                self.assertEqual(output.read_bytes(), original)

    def test_existing_initial_conditions(self):
        initial_conditions = {
            "waterbag": {"width": 1.3, "bag": 0.83},
            "wb_eps": {"width": 1.3, "bag": 0.83, "epsilon": 0.05},
            "wb_selfc": {"wb_y0": 0.3, "wb_mx": 0.2},
            "gaussian": {"gaussian_beta": 2.0},
            "gaussian_eps": {"gaussian_beta": 2.0, "gaussian_epsilon": 0.05},
            "fermi_eps": {"beta": 2, "a": 1.0, "epsilon": 0.05},
            "LB": {"beta": 2, "fzero": 0.1, "ics": 1, "m0": 0.1},
            "squared_lorentzian": {"lorentz_gamma": 1.0, "lorentz_epsilon": 0.05},
        }
        for ic, options in initial_conditions.items():
            with self.subTest(ic=ic):
                config = {"IC": ic, "n_top": 2, "n_images": 2, "Nedf": 10, **options}
                output, _ = self.simulate(ic, **config)
                with h5py.File(output) as h5:
                    np.testing.assert_array_equal(h5["fields/f/step"][:], [0, 1, 2])
                    np.testing.assert_allclose(h5["fields/f/time"][:], [0, 0.1, 0.2], rtol=1e-15)
                    expected_mass = 1.0
                    if ic == "squared_lorentzian":
                        # The existing analytic normalization extends over infinite momentum.
                        p = -VMAX + DV * np.arange(NV)
                        expected_mass = 2 * DV / np.pi * np.sum(1 / (1 + p**2)**2)
                    self.assertAlmostEqual(h5["observables/mass/value"][0], expected_mass, places=13)
                    self.assertTrue(np.all(np.isfinite(h5["fields/f/value"][:, :, :NX])))
                    self.assertGreater(np.max(abs(h5["fields/f/value"][-1, :, :NX] -
                                                  h5["fields/f/value"][0, :, :NX])), 0.0)
                    if self.baseline:
                        reference, _ = self.simulate(f"baseline_{ic}", executable=self.baseline, **config)
                        with h5py.File(reference) as ref:
                            np.testing.assert_array_equal(h5["fields/f/value"][:, :, :NX],
                                                          ref["fields/f/value"][:, :, :NX])
                            for observable in (*OBSERVABLES, "edf"):
                                path = f"observables/{observable}/value"
                                np.testing.assert_array_equal(h5[path][:], ref[path][:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, default=InitialConditionsTest.executable)
    parser.add_argument("--baseline", type=Path, help="Optional pre-change vmf90_hmf executable")
    args, unittest_args = parser.parse_known_args()
    InitialConditionsTest.executable = args.executable.resolve(strict=True)
    if args.baseline:
        InitialConditionsTest.baseline = args.baseline.resolve(strict=True)
    unittest.main(argv=[__file__, *unittest_args])
