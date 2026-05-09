Run 15 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Ablation:
- lower the learning rate from `2e-4` to `1.5e-4`

Purpose:
- test whether slightly gentler LoRA optimization improves generalization on the winning binary pipeline
- reduce the chance of overshooting while keeping the rest of the run identical to `run_12`

Result:
- not submitted to leaderboard
- best checkpoint subset score: `0.8503937008`
- best full validation score: `0.8654580153`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_15_not_submitted.csv`
- `metrics_run_15_not_submitted.json`
- `best_adapter/`

Status:
- clear negative learning-rate ablation
- lower LR `1.5e-4` underperformed the `run_12` baseline
