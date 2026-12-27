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

The plot script normalizes the reconstructed density to unit mass. Each
distribution retains its original cells and has zero density outside its
momentum domain. To detect identical distributions, the script compares the
piecewise-constant densities on the common partition of the two grids. It
accounts for the angular seam, different momentum extents, and the overall
normalization. Identical distributions have W₂ = 0.

## Semi-discrete optimal transport

The cost is the squared Euclidean distance between the embedded points
`(cos(theta), sin(theta), p)`. It uses the joint distribution and is periodic
in angle.

$$
c(x,y)=2(1-\cos(\theta-\theta'))+(p-p')^2.
$$

The comparison distribution remains continuous. The script subdivides each
reference cell along both axes, including the actual half-width intervals at
the momentum endpoints. It computes two discrete reference distributions.
One assigns each subcell's mass to its center. The other distributes the mass
equally among its four vertices. Shared vertices, including the same angular
vertex reached across the seam, are combined.

If a positive-density subcell's normalized mass rounds to zero, or its
normalized mass divided by four rounds to zero, both placements exclude the
subcell. The retained masses are renormalized to one. A stage fails if no
mass can be retained.

### Squared-cost bounds for a discrete reference

For reference masses $b_k$ at sites $y_k$ and continuous source $\mu$,
the semi-discrete dual maximizes the functional below.
[Kitagawa, Mérigot, and Thibert](https://arxiv.org/abs/1603.05579)

$$
F(\psi)=\sum_k b_k\psi_k+
\int \min_k [c(x,y_k)-\psi_k]\,d\mu(x).
$$

The minimizing sites define the Laguerre cells. The script linearly
interpolates the angular part of each site cost on intervals within each
source angular cell. On each interval the quadratic term in the source
momentum cancels in pairwise site comparisons. Each Laguerre cell intersects
a source rectangle in a polygon defined by affine half-planes. Its area
gives the assigned mass, and its first and second moments give the integrated
cost. SciPy's limited-memory BFGS optimizer uses the difference between
requested and assigned site masses as the dual gradient. Each placement at a
new stage starts from the potentials of its nearest previous-stage sites in
the embedded metric.

The absolute angular second derivative is bounded by 2. At position
$t$ within an interpolation interval of width $h$, the pointwise
absolute error for every site is at most $t(h-t)$. Its uniform average
is $h^2/6$. The same site-independent error envelope applies to the
pointwise minimum in the dual and to the cost of each assigned polygon.
Thus the total error allowance is $E=\sum_j a_jh_j^2/6$, where
$a_j$ is the source mass in angular interval $j$.

The interpolated dual minus $E$ is a lower bound on the exact squared
SDOT cost. The partition already transports all source mass. If its site
masses differ from the prescribed ones by total variation $r$
(half the L¹ difference), reassign at most $r$ of the source
mass from excess sites to deficit sites. Removing the original assignments
only decreases the cost, and each new assignment costs at most
$D^2=4+(p_{\max}-p_{\min})^2$, where the momentum span covers both
domains. The interpolated transport cost plus $E+D^2r$ is
therefore an upper bound. The stage targets $E$ and $D^2r$
of at most $B/8$ each, using the reference error allowance $B$
below. Both budgets shrink with refinement.

### Correction for the continuous reference

For a retained reference subcell of renormalized mass $m_i$ and widths
$\Delta\theta_i,\Delta p_i$, the variance of each uniform coordinate
is its squared width divided by 12. Define

$$
B=\sum_i m_i\frac{\Delta\theta_i^2+\Delta p_i^2}{12}.
$$

The second derivatives in the reference coordinates are
$2\cos(\theta-\theta')$ and 2, and there are no mixed terms.
For the center placement, lift a coupling by replacing each center with an
independent uniform draw from its subcell. The first-order terms about the
center average to zero. Taylor's upper bound on the cost increase is the
sum of the coordinate variances, which gives $B$ after weighting by
mass.

For the vertex placement, round the reference point independently in each
coordinate to a subcell endpoint with the linear interpolation weights.
This preserves its conditional mean and sends one quarter of each subcell's
mass to each vertex. Inside a coordinate interval $[l,r]$, the
conditional variance of the rounded coordinate at $z$ is
$(z-l)(r-z)$. Its uniform average is $(r-l)^2/6$. Applying
the same Taylor bound to a coupling with the continuous reference increases
its cost by at most $2B$. The argument uses an unwrapped angle within
each subcell and the periodic cost at its vertices.

Let $\delta$ be an upper bound on the excluded fraction of the original
reference mass. The script computes each excluded subcell's mass from its
original density and its two widths, rounding each multiplication upward
with `nextafter` so a positive contribution survives underflow. It divides an
upward-rounded sum by a lower bound on the retained mass to bound the excluded
fraction. Removing the excluded mass and renormalizing the retained subcells
changes the reference by at most $\delta$ in total variation. In either
direction, at most $\delta$ of the transport plan must be reassigned, with an
increase of at most $D^2$ per unit mass. The change in optimal squared cost is
therefore at most $D^2\delta$.

With $C_{\rm upper}$ from the center SDOT and $V_{\rm lower}$ from the
vertex SDOT, the resulting continuous-distance interval is

$$
L=\sqrt{\max(0,V_{\rm lower}-2B-D^2\delta)}\le W_2\le
\sqrt{C_{\rm upper}+B+D^2\delta}=U.
$$

When a stage excludes mass, the script rounds both endpoints outward.
The raw SDOT values can agree even when both miss the continuous W₂. The
script doubles the number of subdivisions along both reference axes until
$L>0$ and $\varepsilon_{\rm rel}=(U-L)/(U+L)$ is within
`--ot-rtol`. There is no configured limit on refinement stages or sites.
It reports $2LU/(L+U)$, the estimate that balances the relative errors
at $L$ and $U$.

**Scope of the guarantee.** The interval accounts for reference discretization,
excluded reference mass, angular interpolation, and incomplete SDOT optimization
between the continuous distributions reconstructed from the saved densities.
The underlying transport bounds use exact arithmetic. Other double-precision
rounding and errors from the original Vlasov time evolution are outside the
guarantee.

## Output

`convergence.tsv` repeats the snapshot metadata for each series membership.
It records the selected reference file, signed total mass, and unsigned
negative mass before clipping.

| Field | Meaning |
| --- | --- |
| `w2` | Relative-error-minimizing estimate for a successful comparison |
| `w2_lower`, `w2_upper` | Continuous-distance interval |
| `relative_error_bound` | Worst relative error over that interval for the harmonic-mean estimate |
| `center_cost_lower`, `center_cost_upper` | Squared SDOT cost interval for center placement |
| `vertex_cost_lower`, `vertex_cost_upper` | Squared SDOT cost interval for vertex placement |
| `ot_rtol` | Requested relative error tolerance |
| `ot_refine` | Last attempted subdivisions per reference cell along each axis |
| `ot_stages` | Number of attempted stages |
| `interval_ot_refine` | Subdivision count that produced the last valid interval |
| `mass_residual` | Larger total variation residual of the two placements at the last valid stage |
| `solve_seconds` | Elapsed comparison time in seconds |
| `converged`, `status` | Outcome and reason |

For identical distributions the script reports a zero distance and a zero
interval, with no SDOT stages. Each valid stage logs its continuous-distance
interval, relative error bound, and elapsed time. If the solver encounters a
numerical anomaly, a memory allocation failure, or a floating-point
precision limit, the TSV retains the last valid interval and the reason for
failure. The estimate remains blank. The command omits failed comparisons
from the plots and exits with status 1 after writing all results. Fatal input
or output errors use status 2.

Each SVG and its PNG rendering use the same asymmetric error bars, with
endpoints at the continuous-distance bounds. The horizontal axis is
logarithmic. The vertical axis is logarithmic and omits the reference at
zero, unless a non-reference distance is zero. In that case the axis is
linear and includes the reference.
