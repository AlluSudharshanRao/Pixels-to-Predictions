Run 18 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Ablation:
- increase training length from `4` epochs to `5` epochs

Purpose:
- test whether the winning binary pipeline still has learning headroom beyond the current epoch budget
- rely on the existing early stopping and checkpoint selection to avoid keeping a worse final epoch

Result:
- public leaderboard score: `0.89738`
- best checkpoint subset score: `0.8779527559`
- best full validation score: `0.8826335878`
- best epoch: `4`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_18_public_0_89738.csv`
- `metrics_run_18_public_0_89738.json`
- `best_adapter/`

Status:
- very strong run
- still below `run_12`
