# Experiment checkpoint

The experiment was paused again at the user's request at 01:17 JST on 17 December 2026. The active experiment window was 1 hour 9 minutes 42 seconds, including 36 minutes 59 seconds in the main stage. The earlier 26-minute pause is excluded from these totals.

| Stage | Verified progress |
| --- | --- |
| Pilot | 42 completed trajectories and 270 verified segments |
| Main baseline | Completed through t = 600 |
| Main perturbations | 48 trajectories completed through t = 600 |
| Main common seeds | Seeds 0 through 7 completed all six amplitudes |
| Paused trajectories | Three trajectories for seed 8 have verified checkpoints at t = 500. A fourth has its generated initial distribution and can restart from t = 0. |
| Planned main ensemble | 48 common seeds across six amplitudes |

All four trajectories interrupted during the first pause ran through t = 600 after resumption. The pilot found both grid and time-step sensitivity. Fine-grid checks on the main seeds, long-time follow-up, and the final QSS branching analysis remain pending.

The local Git-ignored `raw/` directory holds the verified checkpoints, interrupted attempts and solver logs. The main phase can reuse completed runs and continue the unfinished trajectories. An explicit future run command resumes the budget clock and excludes the operator pause from the computational allowance.

[Checkpoint inventory](checkpoint_runs.csv) · [Pause record](checkpoint.json) · [Pilot decision](../configs/decision.md) · [Main settings](../configs/main.json)
