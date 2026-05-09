Run 19 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Final-style training setup:
- train on `train.csv + val.csv`
- no validation-based checkpoint selection
- save the final epoch adapter for submission

Ablation:
- fixed `3` epochs
- learning rate `2e-4`

Purpose:
- test whether adding all labeled data lifts the winning binary pipeline beyond the held-out-validation setup
- use the epoch count that matched the best epoch from `run_12`

Result:
- public leaderboard score: `0.89336`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no_train_plus_val_final`
- training mode: `train_plus_val_final`

Artifacts saved:
- `submission_run_19_public_0_89336.csv`
- `metrics_run_19_public_0_89336.json`
- `best_adapter/`

Status:
- final-style train+val training did not beat held-out-validation tuning
