# Experiment checkpoint

The experiment was paused at the user's request at 00:30 JST on 17 December 2026. The elapsed experiment window was 48 minutes 17 seconds, including 15 minutes 33 seconds in the main stage.

| Stage | Verified progress |
| --- | --- |
| Pilot | 42 completed trajectories and 270 verified segments |
| Main baseline | Completed through t = 600 |
| Main perturbations | 19 completed trajectories through t = 600 |
| Main common seeds | Seeds 0, 1 and 2 completed all six amplitudes |
| Paused trajectories | Four calculations for seed 3 have verified checkpoints at t = 200 |
| Planned main ensemble | 48 common seeds across six amplitudes |

The pilot found both grid and time-step sensitivity. The available main sample is preliminary. The resolution checks on the main seeds and the final QSS branching analysis remain pending.

The local Git-ignored `raw/` directory contains the verified checkpoints, the four interrupted attempts and their solver logs. The main phase can reuse completed runs and continue each paused trajectory from t = 200. An explicit future run command resumes the budget clock and excludes the operator pause from the computational allowance.

[Checkpoint inventory](checkpoint_runs.csv) · [Pause record](checkpoint.json) · [Pilot decision](../configs/decision.md) · [Main settings](../configs/main.json)
