Run 20 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Final-style training setup:
- train on `train.csv + val.csv`
- no validation-based checkpoint selection
- save the final epoch adapter for submission

Ablation:
- fixed `4` epochs
- learning rate `1.5e-4`

Purpose:
- test whether more labeled data plus slightly gentler optimization improves final leaderboard performance
- provide a second final-style run with a different optimization profile from `run_19`

Result:
- public leaderboard score: `0.89537`
- best epoch: `4`
- pipeline: `binary_choice_scoring_yes_no_train_plus_val_final`
- training mode: `train_plus_val_final`

Artifacts saved:
- `submission_run_20_public_0_89537.csv`
- `metrics_run_20_public_0_89537.json`
- `best_adapter/`

Status:
- stronger than `run_19`
- still below the held-out-validation champion runs
