Run 16 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Ablation:
- raise the learning rate from `2e-4` to `2.5e-4`

Purpose:
- test whether slightly more aggressive LoRA optimization improves the winning binary pipeline
- measure whether `run_12` is underfitting or already near the best optimization point

Result:
- public leaderboard score: `0.90744`
- best checkpoint subset score: `0.8818897638`
- best full validation score: `0.8874045802`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_16_public_0_90744.csv`
- `metrics_run_16_public_0_90744.json`
- `best_adapter/`

Status:
- current best known run
- improved over `run_12` by increasing LR to `2.5e-4`
