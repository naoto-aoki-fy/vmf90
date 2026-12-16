# Main ensemble decision

The 42 pilot trajectories reached their assigned endpoints. The three medium-grid baselines reached t = 600. Observables were sampled at Δt = 0.2 throughout, with elementary steps of 0.1, 0.05 and 0.025 in the time-step checks.

| Grid | p max | Elementary step | Baseline mean M over 200–300 | Maximum absolute energy error |
| --- | ---: | ---: | ---: | ---: |
| 160 × 233 | 4 | 0.100 | 0.006787 | 5.88e-4 |
| 320 × 465 | 4 | 0.100 | 0.091265 | 5.88e-4 |
| 640 × 929 | 4 | 0.100 | 0.034961 | 5.88e-4 |
| 320 × 581 | 5 | 0.100 | 0.091265 | 5.88e-4 |
| 320 × 465 | 4 | 0.050 | 0.102318 | 1.47e-4 |
| 640 × 929 | 4 | 0.050 | 0.130248 | 1.47e-4 |
| 320 × 465 | 4 | 0.025 | 0.133127 | 3.67e-5 |
| 640 × 929 | 4 | 0.025 | 0.089073 | 3.67e-5 |

All baselines pass the provisional conservation criteria. The baseline mean changes by 0.02793 between the medium and fine grids at step 0.05. The fine-grid mean changes by 0.04118 when that step is halved. The provisional 0.005 mean tolerance failed. Widening the domain from ±4 to ±5 at fixed spacing changed the baseline and matched pilot means by less than 1e-8 in the tested window.

Use the 320 × 465 grid at p max = 4, step 0.05, with observations through t = 600. Halving the step from 0.1 reduced the energy error by a factor of four. Halving it again improved energy conservation further while leaving substantial grid sensitivity in magnetization and increasing cost. The selected settings support a finite-grid ensemble and a larger matched-seed comparison at fine resolution within the stage budgets. Physical interpretation is conditional on the baseline-subtracted resolution screen.

The primary window starts at t = 200. On the selected grid and step, the baseline and both matched pilots passed half-window and trend criteria over 200–300. The medium-grid baseline also passed over 200–600. The earlier 150 start failed for the medium baseline and some perturbed cases at step 0.1. Keep all main seeds in the finite-time averages, and compare 200–300, 300–600 and 400–600 plus the longer representative windows where available.

The candidate screen covered 64 K = 6 seeds and eight seeds each at K = 3 and K = 12 across the design grids. At ε = 0.1, six of 86 candidates were rejected, exceeding 5%. Repeat the screen at 0.05 and set six geometrically spaced amplitudes ending at 1e-6. There were no rejections at the reduced amplitude. The pilot K = 6 screen used its own stream and had no rejections at 0.1.

The medium-grid step-0.05 pilot median was 14.53 seconds per 50-unit segment. Its middle half spanned 13.82 to 16.59 seconds. This forecasts about 3.5 to 4.0 hours for 48 common seeds at six amplitudes with four processes, before allowance for workload variation and restarts. Commit to 48 paired seeds and extend in blocks of up to eight if measured throughput leaves room in the 270-minute main window. Use 100-unit checkpoints and 50-unit snapshots. The compact storage forecast is roughly 6.4 GB for the initial main ensemble. Keep the original build after a three-case, t = 100 comparison of native link-time optimization gave identical observables and similar aggregate throughput.
