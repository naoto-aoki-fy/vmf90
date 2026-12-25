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

The script uses float64 real flows in `deblais.solve(..., p=2)`. It uses
automatic method selection for initial distributions and a multiscale start
with zero decomposition sweeps for evolved distributions. It checks the plan with
`deblais.certify(..., p=2, all_pairs=True)`. A distance is
reported as the square root of the plan's cost when the solver reports
optimal status and the certificate passes at tolerance `1e-9`. The
reference's zero follows directly from its identity coupling.

`convergence.tsv` repeats the snapshot metadata for each series membership.
It includes the reference file, the signed total and unsigned negative mass,
the evaluation-grid dimensions, the positive point counts on each side,
the solve and verification times in seconds, and the certificate status.
`primal_dual_gap` is the gap relative to the primal objective when positive.
`strict_gap` includes a bound on the cost of repairing mass residuals.
`mass_residual` is the largest residual relative to the total
mass on the corresponding side. `local_mass_residual` is the solver's
pointwise residual diagnostic. An unsuccessful comparison has a blank
distance and is omitted from the plot. The command returns a nonzero exit
status after writing the diagnostics and plots if any comparison fails.

The horizontal axis is logarithmic. The vertical axis is logarithmic with the
reference omitted unless a non-reference distance is zero, in which case the
vertical axis is linear and includes the reference.

See the [deblais 2.3.0 documentation](https://pypi.org/project/deblais/2.3.0/)
for the transport solver and certificate API.

## Timing checks

Measurements used Python 3.12.16, NumPy 2.5.5, deblais 2.3.0, the default
initial waterbag parameters, `p_max = 4`, and no evaluation grid refinement.

| Workload | Solve | Verify | Peak resident memory |
| --- | ---: | ---: | ---: |
| Initial 160×465 versus 320×465, two threads | 1.64 s | 0.035 s | 80 MiB |
| Evolved 320×465 at `t = 1`, `dt = 0.05` versus `0.025`, four threads | 65.5 s | 9.5 s | 204 MiB |

The evolved comparison retained 80,743 and 80,613 positive points and
certified a distance of approximately 0.003381. The run script generated
both evolved snapshots in 3.2 s with 39 MiB peak resident memory. Exact
solve times depend on the two distributions and the available CPU threads.
