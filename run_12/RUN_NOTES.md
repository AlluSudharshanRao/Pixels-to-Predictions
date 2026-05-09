Run 12 workspace.

Parent baseline:
- `run_11` binary choice-scoring winner with public score `0.87`

Ablation:
- class-balance the yes/no training set by oversampling positive (`yes`) examples to match the number of negative (`no`) examples

Purpose:
- reduce bias toward the much more common negative examples
- test whether more balanced binary supervision improves option discrimination

Result:
- public leaderboard score: `0.90140`
- best checkpoint subset score: `0.8818897638`
- best full validation score: `0.8816793893`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_12_public_0_90140.csv`
- `metrics_run_12_public_0_90140.json`
- `best_adapter/`

Status:
- current best known run
- first run to cross `0.90`
