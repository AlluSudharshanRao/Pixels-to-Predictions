Run 5 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- increase `checkpoint_eval_size` from `256` to `512`

Purpose:
- improve checkpoint selection quality
- test whether better model selection improves final leaderboard score without changing the prompt itself

Outcome:
- public leaderboard score: `0.79`
- this did not improve over the `run_3` baseline (`0.82`)

Artifact note:
- the downloaded results folder was mislabeled as `run_6_outputs`
- those artifacts have been recorded here as the true `run_5` outputs

Artifacts in this folder:
- `submission_run_5_public_0_79.csv`
- `metrics_run_5_public_0_79.json`
- `best_adapter/`
