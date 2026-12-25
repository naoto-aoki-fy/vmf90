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
- Python 3.9 or later and NumPy for the Python wrapper and regression tests.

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

Run `make test` to verify the library, including the numerical regression
against the legacy solver.

Documentation
-------------

The [API guide](doc/index.md) covers the Python wrapper, the C interface,
array layout, and diagnostic conventions. The C declarations are in
[`include/hmf.h`](include/hmf.h). If Doxygen is installed, `make doc` builds
the source documentation under `doc/html/`.
