Run 13 workspace.

Parent baseline:
- `run_11` binary choice-scoring winner with public score `0.87`

Ablation:
- replace simple next-token yes/no margin scoring with full completion-likelihood scoring for `yes` versus `no`

Purpose:
- test whether stronger inference scoring extracts more signal from the same trained binary pipeline
- diagnose whether the remaining gap is in training or in the final option-scoring rule

Result:
- public leaderboard score: `0.87927`
- best checkpoint subset score: `0.8543307087`
- best full validation score: `0.8702290076`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_13_public_0_87927.csv`
- `metrics_run_13_public_0_87927.json`
- `best_adapter/`

Status:
- improved slightly over `run_11`
- below `run_12`
