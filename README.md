vmf90 — Hamiltonian Mean-Field Vlasov library {#README}
=====================================================

Copyright © 2009–2015 Pierre de Buyl

vmf90 solves the Vlasov equation for the Hamiltonian Mean-Field model (HMF)
and its external-field variant (HMFext). It uses a semi-Lagrangian method with
cubic spline interpolation. The solver is available as `libhmf.so` with a C API
and a Python wrapper.

vmf90 is developed by Pierre de Buyl and distributed under the
[GNU General Public License](LICENSE). The original project is
[vmf90 on GitHub](https://github.com/pdebuyl/vmf90).

If you use vmf90 for scientific results, please cite P. de Buyl,
[The vmf90 program for the numerical resolution of the Vlasov equation for mean-field systems](https://doi.org/10.1016/j.cpc.2014.03.004),
*Computer Physics Communications* **185** (2014), 1822–1827.

Requirements
------------

- GNU Make and gfortran to build the shared library on Linux.
- Python 3.10 or later and NumPy for the Python wrapper and regression tests.
- SciPy and `rsvg-convert` for `plot_convergence.py`.

Usage
-----

Run `make` or `make hmf` to build `build/libhmf.so`. Run the example from the
repository root, or add the repository to `PYTHONPATH`.

```python
import numpy as np
from hmf import HMF

with HMF(nx=256, nv=512, vmax=2.5, dt=0.05, n_steps=10) as sim:
    theta, p = sim.grid()
    f0 = np.exp(-p[:, None] ** 2 / 2) * (1 + 0.2 * np.cos(theta))
    sim.set_f(f0, normalization="auto")

    for i in range(1, 101):
        sim.advance()
        obs = sim.observables()
        print(obs.time, obs.mx, obs.energy)
        if i % 20 == 0:
            f = sim.get_f()
```

Run the standard HMF model from a waterbag initial condition with

```bash
python3 run_wbic.py \
    --n-theta 320 \
    --n-p 465 \
    --p-max 4.0 \
    --e 0.65 \
    --m0 0.95 \
    --dt 0.05 \
    --output-steps 4 > run_cell_average.tsv
```

The script prints tab-separated observations at model time zero and every four
integration steps in this example. Press Ctrl+C to stop. Angle unwrapping
assumes the magnetization rotates by less than half a turn in one integration
step.

Both `run_wbic.py` and `evaluate_wbic.py` default to `--sampling cell-average`.
This weights each cell by its overlap with the waterbag. The measured initial
energy and magnetization can still differ from the requested values after
discretization. Use `--sampling point` to reproduce the previous grid-point
classification and save those observations to a file such as `run_point.tsv`.

`evaluate_wbic.py` compares the initial grid distribution with the continuous
waterbag and writes a nine-column TSV. Its default filename is
`evaluate_cell_average.csv` for cell-average sampling or `evaluate_point.csv`
for point sampling. Use `--output` to supply a filename.

Specify grid counts for each axis independently. Pass a single count or a
comma-separated list in one argument to `--n-theta` or `--n-p`. Alternatively,
pass `START STOP STEP` to `--n-theta-range` or `--n-p-range` for an arithmetic
sequence. Add `--n-theta-geometric` or `--n-p-geometric` to the corresponding
range to interpret its third argument as a common ratio. Use a finite ratio
greater than 1 for ascending ranges or between 0 and 1 for descending ranges.

| Grid count arguments | Generated counts |
| --- | --- |
| `--n-theta 8,16,32` | 8, 16, 32 |
| `--n-theta-range 8 32 8` | 8, 16, 24, 32 |
| `--n-theta-range 8 64 2 --n-theta-geometric` | 8, 16, 32, 64 |
| `--n-p-range 64 8 0.5 --n-p-geometric` | 64, 32, 16, 8 |
| `--n-p-range 8 61 1.5 --n-p-geometric` | 8, 12, 18, 27, 41, 61 |

Geometric ranges check each term against the bounds before rounding it to the
nearest integer, with ties rounded up. The last candidate on each axis sets
the baseline, and each distinct count is evaluated once per axis.

```bash
python3 evaluate_wbic.py \
    --n-theta-range 128 8192 2 --n-theta-geometric \
    --n-p-range 128 8192 2 --n-p-geometric \
    --p-max 4
```

Run `make test` to verify the library, including the numerical regression
against the legacy solver.

### WBIC time evolution convergence

`run_convergence.py` saves the final phase-space distribution for each
condition. Supply one candidate specification for each of the four parameters.
By default, the last candidate for each parameter sets the shared baseline.

Use comma-separated lists to specify each candidate directly.

```bash
python3 run_convergence.py \
    --dt 0.1,0.05,0.025 --n-theta 8,16,32 --n-p 9,17,33 --p-max 2,4,8 \
    --output results_list --jobs 4 --progress-interval 10
```

Use `-j N` or `--jobs N` to run up to `N` conditions concurrently. `N` must
be a positive integer and defaults to 1 for sequential execution. Memory usage
increases with the number of parallel jobs because each job has its own solver
and distribution. NPZ filenames and manifest row order are independent of
completion order. The manifest is written after every job succeeds.

The runner prints progress to standard error. Use `--progress-interval SECONDS`
to set how often each job reports progress after completing a step. The default
is 30 seconds. Set it to 0 to disable intermediate updates while keeping job
start, completion, and error messages and the final timing summary.

Use `START STOP RATIO` for geometric sequences.

```bash
python3 run_convergence.py \
    --dt-geometric 0.1 0.025 0.5 --n-theta-geometric 8 32 2 \
    --n-p-geometric 9 36 2 --p-max-geometric 2 8 2 \
    --output results_geometric
```

The two specification methods can be mixed, and explicit baseline values can
select any of the corresponding candidates.

```bash
python3 run_convergence.py \
    --dt-geometric 0.1 0.025 0.5 --n-theta 8,16,32 \
    --n-p 9,17,33 --p-max-geometric 2 8 2 \
    --base-dt 0.05 --base-n-theta 16 --base-n-p 17 --base-p-max 4 \
    --output results
python3 plot_convergence.py results --output convergence --ot-rtol 0.05 --ot-refine 1
```

The plot command writes `convergence.tsv` and four SVG/PNG pairs with the
`convergence` prefix. Semi-discrete optimal transport bounds the joint W₂
distance between the continuous distributions reconstructed from the snapshots.
The plots show the estimated distance and its asymmetric error bars.
`--ot-rtol` sets the maximum relative error with respect to that distance
(default `0.05`, strictly between 0 and 1). `--ot-refine` sets the initial
number of subdivisions per reference cell along each axis (default `1`).
The command doubles that number until the interval meets the tolerance.

Failed comparisons retain their last valid interval and failure reason in the
TSV. They have a blank `w2` and are omitted from the plots. The command writes
the outputs before returning status 1. Use `--t-eval 0` on the run command to
compare the initial distributions. See the
[numerical method, scope of the guarantee, and output fields](doc/convergence.md).

Documentation
-------------

The [API guide](doc/index.md) covers the Python wrapper, the C interface,
array layout, and diagnostic conventions. The C declarations are in
[`include/hmf.h`](include/hmf.h). If Doxygen is installed, `make doc` builds
the source documentation under `doc/html/`.
