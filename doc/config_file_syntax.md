Configuration files syntax {#config_file_syntax}
==========================

The vmf90 programs vmf90_hmf and vmf90_fel read the parameters for a simulation
in the files HMF_in and FEL_in, respectively.

Example parameter files are found in the ``scripts`` directory.

General syntax
--------------

Parameters are given according to the syntax:

    variable_name = variable_value


Parameters common to all vmf90 are requested to setup the simulation:

``Nx``
    Number of grid points in x-direction.

``Nv``
    Number of grid poits in v-direction.

``vmax``
    Upper boundary of the box in the v-direction.

``vmin``
    Lower boundary of the box in the v-direction. Not need for HMF_in where vmin
    is taken as -vmax.

``DT``
    Time step for the inner loop. This is the elementary timestep for the
    algorithm.

``n_steps``
    Number of repetitions of the inner loop. The observables are not computed
    within the inner loop.

``n_top``
    Number of repetitions of the outer loop. At each iteration, the observables
    are computed and written to the output file. The total number of timesteps
    is n_steps*n_top and the total time of the simulation is n_steps*n_top*DT.

``n_images``
    Number snapshots of phase space that are written to disk.

``IC``
    Initial condition. This is program-specific.


vmf90_hmf syntax
----------------

vmf90_hmf supports the following extra options:

``Nedf``
    Number of data points for storing the energy distribution function.

``Hfield``
    For fixed-field simulations, the value of the field.

Initial conditions for vmf90_hmf
--------------------------------

A waterbag. Calls \ref vlasov_module::init_carre

    IC = waterbag
    width = angular half width
    bag = velocity half width

A waterbag with a cosine perturbation. Calls \ref vlasov_module::init_carre

    IC = wb_eps
    width = angular half width
    bag = velocity half width
    epsilon = small perturbation

Initial distributions from HDF5
-------------------------------

### External data

Set `IC = from_file` and provide `IC_file` in `HMF_in`. Paths are resolved
relative to the working directory. The following options select the dataset
and normalization, with the defaults shown here.

    IC = from_file
    IC_file = initial.h5
    IC_dataset = /f
    IC_normalization = auto

The dataset has shape `(Nv, Nx)` in h5py and IEEE double-precision floating
point values (`numpy.float64`). Python's `f[j, i]` maps to Fortran's
`f(i+1, j+1)`. A file containing just this dataset is sufficient.

Use `pmax = vmax` from `HMF_in` to evaluate the distribution on the following grid.

- `theta[i] = -pi + i * (2*pi/Nx)` for `i = 0, ..., Nx-1`
- `p[j] = -pmax + j * (2*pmax/(Nv-1))` for `j = 0, ..., Nv-1`

The angle grid excludes the periodic endpoint at `+pi`. The solver appends
an auxiliary column copied from the first angle column. The momentum grid includes
both endpoints. The solver takes the entire grid definition from `HMF_in`.
The data creator must ensure the range and placement match these formulas
because coordinate datasets are unnecessary and the solver reads no coordinates.

The following Python example takes any vectorized function `distribution(theta, p)`.

```python
import h5py
import numpy as np

nx, nv, vmax = 256, 512, 2.5
theta = -np.pi + np.arange(nx)[None, :] * (2 * np.pi / nx)
p = -vmax + np.arange(nv)[:, None] * (2 * vmax / (nv - 1))
f = np.broadcast_to(distribution(theta, p), (nv, nx)).astype(np.float64)
with h5py.File("initial.h5", "x") as h5:
    h5["f"] = f
```

The script `scripts/create_hmf_initial.py` generates an asymmetric distribution
with two peaks whose momentum centers vary with angle. Run the example from
the repository root after building vmf90_hmf.

```sh
mkdir hmf-example
cd hmf-example
python3 ../scripts/create_hmf_initial.py initial.h5
cp ../scripts/HMF_in.from_file HMF_in
../build/vmf90_hmf
```

### A saved vmf90_hmf snapshot

    IC = from_snapshot
    IC_file = previous_run.h5
    IC_step = -1
    IC_normalization = none

Set `IC_step` to a step number listed in `/fields/f/step`, or set it to
`-1` to select the last saved snapshot. Step numbers count outer simulation
iterations and can be sparse when `n_images` is smaller than `n_top`.
The solver checks `Nx`, `Nv`, both axis bounds, and `dx` and `dv` in
`/parameters`. It reads only the selected distribution from
`/fields/f/value`, drops the stored auxiliary angle column, and reconstructs
it from the first angle column. The imported distribution starts the new
simulation at step zero and time zero. The new time step and model settings
come from the new `HMF_in`.

To import the last snapshot from the preceding example, keep its output under
a different filename before starting the new run.

```sh
mv hmf.h5 previous_run.h5
cp ../scripts/HMF_in.from_snapshot HMF_in
../build/vmf90_hmf
```

### Normalization, validation, and output

Mass is the sum over the `Nx * Nv` physical values times `dx * dv`, with
`dx = 2*pi/Nx` and `dv = 2*pmax/(Nv-1)`. Both momentum endpoints have full
weight. The auxiliary angle column has zero weight.

| `IC_normalization` | Behavior |
| --- | --- |
| `auto` | Divide the distribution by its mass. Default for `from_file`. |
| `check` | Preserve the values and fail if `abs(mass - 1) > 1e-10`. |
| `none` | Preserve the values and warn if `abs(mass - 1) > 1e-10`. Default for `from_snapshot`. |

Both input methods reject NaN, infinity, and a nonpositive or nonfinite total mass.
Negative values in external data are rejected. Negative values from a snapshot
produce a warning and are allowed if the total mass is positive. The solver
does not clip or interpolate during initialization.

For both file-based modes, the output `hmf.h5` is created after validation
and must have an unused pathname. This protects input files reached through
the output pathname, including aliases. Under `/parameters` the output records
`IC_source`, `IC_file`, `IC_dataset`, `IC_normalization`, `IC_mass_before`,
and `IC_mass_after`. Snapshot imports also record the resolved `IC_step`
and its source time in `IC_time`.

Run the HDF5 initial-condition integration tests after building vmf90_hmf.
They require Python with NumPy and h5py.

```sh
python3 tests/test_hmf_initial_conditions.py -v
```
