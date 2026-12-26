# WBIC time evolution convergence

The run script makes four one-at-a-time sweeps from a common baseline. Each
geometric sequence uses the decimal terms `START * RATIO**k`. It checks the
unrounded terms against the endpoint, then rounds angular and momentum grid
counts to the nearest integer, with ties rounded up. Duplicate conditions
share a snapshot. The last generated candidate sets the default baseline.

| Series | Varies | Reference |
| --- | --- | --- |
| `dt` | Time step | Smallest time step |
| `n_theta` | Angular grid count | Largest angular grid count |
| `n_p` | Momentum grid count | Largest momentum grid count |
| `p_max` | Momentum half-domain and its coupled grid count | Largest momentum half-domain |

In the domain sweep, the momentum grid count is
`1 + round_half_up((base_n_p - 1) * p_max / base_p_max)`. The actual
spacing `dp = 2*p_max/(n_p - 1)` can change slightly when the count is rounded.
Every time step must divide the requested evaluation time to floating-point
roundoff. The runner uses the library with one basic time step per
`advance()` call. It records the time returned by the solver, including
accumulation roundoff.

## Snapshot format

Each row of `manifest.tsv` describes a unique NPZ file. The `series` column
lists the sweeps that use it, with commas between memberships. The NPZ
contains scalar parameters `dt`, `n_theta`, `n_p`, `p_max`, `dtheta`, `dp`,
`e`, `m0`, `sampling`, `t_eval`, `time` and `n_steps`, plus `initial_*` and
`final_*` values for `mass`, `energy` and `magnetization`. Magnetization is
the magnitude of the solver's two-component vector. The `theta` and `p`
arrays give the grid coordinates. The float64 array `f[j, i]` contains the
uncorrected density at momentum index `j` and angle index `i`, including any
negative values produced by interpolation.

## Conservative reconstruction

The solver assigns mass `f[j, i] * dtheta * dp` to every sample. The plot
script uses that convention to record the signed total mass and the magnitude
of the negative mass before clipping. After clipping, each remaining sample
mass is spread uniformly over its cell. Angular cells have width `dtheta`, and
the cell at `-π` wraps around the seam. Momentum cells are delimited by
neighbor midpoints and by the domain endpoints. The two endpoint cells span
half a momentum interval each, so their reconstructed density is twice the
solver sample value for the same cell mass. The same reconstruction applies
to both sampling modes.

Each sweep uses its own evaluation grid on the angular circle and the largest
momentum domain in the sweep. Its base angular count is the largest angular
count. Its base number of momentum intervals is
`ceil(2 * max(p_max) / min(dp))`. A refinement factor multiplies the angular
count and the number of momentum intervals. A separable overlap calculation
integrates the source density over each evaluation cell, splitting the angular
seam when necessary and using zero density outside the source momentum
domain. Clipping and the linear transfer are followed by normalization to unit
mass. Every positive evaluation-cell mass is assigned to the corresponding
grid point, including any positive mass at momentum endpoints. Finer grids
reduce the discretization of the reconstructed density into point masses.

## Joint optimal transport and reporting

The cost is the squared Euclidean distance between points
`(cos(theta), sin(theta), p)`, which equals
`2*(1 - cos(theta - theta')) + (p - p')**2`. This uses the full joint
distribution. It captures dependence between angle and momentum and treats
points on either side of the angular seam as neighbors.

### Solver setup

MultiScaleOT 0.3.8 uses C++ and Eigen for its sparse transport kernels. On
Rocky Linux 9 with an existing Python 3.12 virtual environment, install the
system headers and then build into that environment. The build also needs
G++, CMake, and Make.

```bash
sudo dnf --enablerepo=crb install python3.12-devel eigen3-devel
uv pip install --python .venv/bin/python3.12 scipy setuptools wheel
uv pip install --python .venv/bin/python3.12 --no-build-isolation MultiScaleOT==0.3.8
```

See the [MultiScaleOT installation guide](https://bernhard-schmitzer.github.io/MultiScaleOT/build/html/installation.html).

### Pruning and precision

For the common evaluation grid, the minimum spacing between distinct points
is `h = min(2*sin(pi/n_theta), dp)`. The diameter is bounded by
`D = hypot(2, 2*p_max)`. With unit masses, total variation `TV` is half the L¹
difference on that grid. At least `TV` mass must travel between distinct
points, so `L = h*sqrt(TV)` is a lower bound on W₂. Identical masses on the
shared grid give W₂ = 0 by the identity coupling.

The code removes the smallest positive masses on each side up to a per-side
mass budget of `(0.05 * ot_rtol * L / D)**2` and normalizes the remaining
weights. Removing mass `δ` and renormalizing leaves total variation `δ`
from the original distribution, so a coupling can move that amount at cost
at most `D**2` per unit mass. Applying the triangle inequality for W₂ on both
sides bounds the absolute distance change by
`D * (sqrt(δ_source) + sqrt(δ_reference))`, at most `0.1 * ot_rtol * L`.

MultiScaleOT builds adaptive trees for the retained point clouds and solves
balanced Sinkhorn problems over sparse kernels from coarse to fine. Centers
and radii are tightened using the occupied descendants. Larger
layers accelerate balancing with damped Newton updates of the same entropic
dual on the sparse support. The updates use the target tree to precondition
the sparse linear solve. The refined duals are projected before the first
finest-grid solve at `epsilon = h**2 / 4`. A lifted nearest-neighbor search
accelerates this projection on the largest supports. Subsequent
stages halve `epsilon` and reuse the dual potentials. Each estimate is the
square root of `getScoreTransportCost()`. A stage must satisfy the L¹ mass
residual tolerance `min(1e-6, 0.01 * ot_rtol)` on both sides. The comparison
stops when `abs(current - previous) / current <= ot_rtol`, with a maximum of
eight stages. **Successive estimates can agree to the specified tolerance
while both differ from the true W₂ by more than that tolerance.** The
pruning bound applies to the effect of pruning alone.

### Output

`convergence.tsv` repeats the snapshot metadata for each series membership.
It records the reference file, signed total mass and unsigned negative mass,
and the evaluation-grid dimensions. `source_points` and `reference_points`
count positive weights before pruning. `source_points_after_pruning` and
`reference_points_after_pruning` count retained weights. `solve_seconds`
includes pruning, the solver, and the residual checks.

| Field | Meaning |
| --- | --- |
| `w2` | Approximate W₂ for a successful comparison |
| `ot_rtol` | Requested relative tolerance |
| `ot_epsilon` | Final attempted ε |
| `ot_stages` | Number of stages attempted, zero for identical distributions |
| `relative_change` | Relative change to the preceding estimate, when available |
| `mass_residual` | Maximum of the two final L¹ marginal residuals, when available |
| `pruning_error_bound` | Absolute distance-error bound from pruning |
| `last_estimate` | Most recent estimate that passed the mass residual check |
| `converged` | Whether the comparison met its stopping conditions |
| `status` | Comparison outcome or reason for failure |

Each stage logs ε, its W₂ estimate, the relative change, and elapsed time to
standard error. A failed comparison leaves `w2` blank and is omitted from
the plot. The command completes the remaining comparisons and writes the
TSV and four SVG/PNG pairs before returning exit status 1.

The horizontal axis is logarithmic. The vertical axis shows approximate W₂
on a logarithmic scale with the reference omitted unless a non-reference
distance is zero, in which case the axis is linear and includes the reference.

## Benchmarks

The 320×465 benchmark compares snapshots at `t = 1`, `p_max = 4`, and
`dt = 0.05` versus `0.025` with 80,743 and 80,613 positive weights. The exact
control run reproduced W₂ = 0.0033809840084, with 79.8 s to solve and 8.0 s to
verify on four threads, and 205 MiB peak resident memory.

The MultiScaleOT runs used Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, one
OpenBLAS thread, and the default evaluation grid on an Intel Core i7-6700K.
The comparison times are elapsed times from runs that overlapped with other
validation jobs. Peak resident memory covers the plot command, including
reading snapshots and writing output.

| `--ot-rtol` | Approximate W₂ | Absolute error | Relative error | Stages | Comparison time | Peak RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.00338232283 | 1.339 × 10⁻⁶ | 0.0396% | 3 | 49.4 s | 182 MiB |
| 0.05 | 0.00338229163 | 1.308 × 10⁻⁶ | 0.0387% | 3 | 35.2 s | 184 MiB |
| 0.01 | 0.00338231494 | 1.331 × 10⁻⁶ | 0.0394% | 3 | 64.5 s | 194 MiB |

The saved 1024×1024 sweep contains ten non-reference comparisons across the
four series. The momentum-domain series uses a 1024×1025 evaluation grid
because its finest momentum spacing is slightly smaller than the reference
spacing. At `--ot-rtol 0.05`, pruning the `dt = 0.025` and `0.0125` pair
reduced 553,532 and 553,755 positive weights to 81,826 and 86,845.

All ten comparisons reached the 5% relative-change criterion and the `1e-6`
L¹ marginal residual tolerance. Cases ran in parallel and peak resident
memory is the largest observed for any comparison in the series.

| Series | Converged comparisons | Comparison time | Peak RSS |
| --- | ---: | ---: | ---: |
| `dt` | 3/3 | 115–273 s | 403 MiB |
| `n_theta` | 3/3 | 214–626 s | 592 MiB |
| `n_p` | 3/3 | 156–1,251 s | 939 MiB |
| `p_max` | 1/1 | 245 s | 497 MiB |

The `n_p = 128` comparison accounts for the longest solve. It retained
369,222 positive source weights and 83,324 reference weights after pruning.
