# HMF density perturbation experiment

The experiment measures how the finite-time magnetization and candidate quasi-stationary states (QSSs) respond to density changes inside a waterbag. The tested initial conditions hold mass, momentum, both magnetization components and kinetic energy fixed. They have the same total energy. The study uses vmf90 HMF at source revision `5ab7b6b` and the original Fortran routines for all time evolution.

## Initial conditions

The continuum waterbag is uniform on `|θ| < a, |p| < b`. Solving `sin(a)/a = 0.95` and setting `e = 0.65` gives `a = 0.551910978622`, `b = 1.899341991322` and initial kinetic energy `0.60125`. The solver integrates on the physical grid with full weights at both momentum endpoints and omits the auxiliary periodic angle column. On this grid, independently adjust the two angular edge weights to a common value and the two momentum edge weights to another common value. The remaining weights are one. The normalized product then gives the discrete moments exactly up to floating-point rounding.

A pattern uses unit-variance Legendre products on the box, with independent normal coefficients for total degrees one through the mode limit. Weighted QR removes the components along `1, p, p², cos θ, sin θ`. A second normalization sets the weighted RMS of the pattern to one. The initial density is the discrete reference times `1 + εg`. Thus ε measures relative weighted RMS density change. Support stays fixed and there is no imposed symmetry on the random coefficients. Projection uses the same coefficients across grids and amplitudes. Casimir invariants can differ across seeds because the density values change.

The seed streams use NumPy PCG64 with SeedSequence entropy 20261216. Pilot, main and analysis have disjoint spawn keys. Mode limits have separate substreams. A seed whose density would become negative at the largest amplitude on any experiment grid contributes a recorded rejected draw and uses the next whole coefficient vector. Rejection above 5% triggers a maximum of 0.05 and a reset of the logarithmic series. The generated file is float64 `/f` with shape `(Nv, Nx)`. Both Python and the solver's time-zero output must satisfy absolute moment and energy tolerances of 1e-10.

## Simulation and constraints

The pilot starts at t = 300 with four seeds at each of three amplitudes on coarse and medium grids. Matched baseline and selected perturbed trajectories vary the angle and momentum resolution together, then vary the time step or momentum domain separately. The wide medium grid has 581 momentum points across ±5 to maintain the same spacing as 465 points across ±4. Observable output is at 0.2 time units in every case. The elementary step and `n_steps` determine how often the split-step solver performs successive angular interpolations.

Numerical diagnostics include absolute errors in mass, momentum and energy, relative changes in I₂ and I₃, the integral of negative density, and absolute density within 0.25 of either momentum boundary. The last two are measured at saved snapshots. The provisional criteria are 1e-5 for mass and momentum, 1e-3 for energy, and 0.005 for the inter-grid baseline mean. Compare the grid-specific, baseline-subtracted responses at matched seeds against 30% of the ensemble standard deviation. At least two matched pairs per amplitude and time window are required to include that point in a resolution-screened scaling fit. A failed accuracy criterion can still permit an exploratory finite-grid ensemble.

Set the primary window and main parameters using the pilot before launching the main ensemble. The starting target is six logarithmically spaced amplitudes from 0.1 to 1e-6, with 32 common seeds. If cost requires a reduction, retain at least five amplitudes and eight common seeds when attainable. For the pilot and key convergence cases, write snapshots every ten time units. The main ensemble can use a sparser schedule to reduce disk use. Save matched representatives at higher resolution, extend representative trajectories with a matching baseline, and compare K = 3 and 12 against K = 6 at equal RMS amplitude.

The process limit is four concurrent solver jobs. The first three stages have solver windows of at most 90, 270 and 90 minutes. The last 30 minutes of the eight-hour ceiling are reserved for analysis and verification. Each invocation also respects the cumulative wall-clock deadline. An interrupted trajectory reuses the last verified checkpoint, which includes the complete physical density and the previous segment's terminal observables. Checkpoint input uses `from_snapshot` with normalization disabled so negative interpolation values and mass drift remain part of the measured trajectory. The resumed solver reconstructs its auxiliary angular endpoint. Snapshot compaction with the installed HDF5 `h5repack` tool preserves the data and avoids retaining the solver's allocation for 128 frames per segment.

## Outcomes and statistics

The response observables are the magnetization magnitude, its deviation from the matched baseline, and the separate Euclidean deviation between the magnetization vectors. Compare the sample variance and baseline RMS deviations at t = 10, 30, 100, 200, 300 and 600. The time series have a common clock. Finite-time averages use trapezoidal integration. A window is a QSS candidate when both the absolute difference between its half-window means and the absolute change predicted by its linear trend are at most 0.005. Retain all seeds in the sample spread and distribution plots. Use 50-unit blocks and longer tracking to determine how the interpretation depends on observation time.

Paired bootstrap sampling resamples the same seed indices across amplitudes 2,000 times and reports percentile intervals. Report log–log exponents of the standard deviation and variance, as well as local exponents. Dispersion estimates outside the resolution screen are descriptive. Inspect individual values, ECDFs, histograms and Gaussian KDE at three bandwidths. Compare 1–3 regularized Gaussian mixture models when at least 32 samples are available. The component standard deviation floor is 5% of the sample standard deviation. Mixtures with a BIC improvement of at least 10 are considered for follow-up. Branching requires distinct density maxima, reproducibility across bootstrap draws, and corroboration across windows and resolutions. Oscillation spectra, the momentum marginal and coarse phase-space densities provide independent comparisons.

Macroscopic divergence is the first trailing five-unit RMS difference above 0.01 that persists for another five units. Repeat at 0.005 and 0.02. A trajectory with no confirmed crossing is right-censored at the latest confirmable onset. Plot Kaplan–Meier survival estimates. Compare logarithmic and power-law median time models using a common lognormal residual assumption and censored likelihood, with AIC for comparison. Require four events spanning at least two amplitudes for a fit.

The experiment classifies branching as supported, unsupported, or indeterminate at the achieved numerical precision and sample size. It reports finite-time evidence and tracks the sensitivity of the result to numerical diffusion and the analysis window.

## Reproduction

Use the repository's standard HMF build, NumPy and h5py. Production commands set a single BLAS thread per worker.

```sh
make hmf
export OPENBLAS_NUM_THREADS=1
python tests/test_hmf_initial_conditions.py
python -m unittest experiments.hmf_qss.test_experiment
python -m experiments.hmf_qss.run pilot
python -m experiments.hmf_qss.run main
python -m experiments.hmf_qss.run followup
python -m experiments.hmf_qss.analysis
python -m experiments.hmf_qss.plots
```

The planned grids and actual selection are in [configs](configs/). The runner keeps one directory per trajectory in the Git-ignored `raw/` tree. It retains settings, wall times, per-segment Fortran logs, verification records and checkpoints. Running the same phase again validates and reuses recorded checkpoints. The runner uses a single budget clock for a raw directory. Use a new `--raw` directory for an independent replication. The tracked [results](results/) contain the compact experiment record and representative data.

The numerical diffusion diagnostics follow the discussion of finite-resolution effects in [de Buyl, 2010](https://arxiv.org/abs/0905.3647). The underlying method and program are described in [de Buyl, 2014](https://arxiv.org/abs/1310.0805).
