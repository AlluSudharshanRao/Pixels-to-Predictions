Run 9 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- change choice formatting from `0. choice` to `Option 0: choice`

Purpose:
- test whether a more explicit option-label format helps the model ground its answer index more reliably

Outcome:
- public leaderboard score: `0.76659`
- this was a clearly negative ablation and should not be used as a base for future experiments

Artifacts in this folder:
- `submission_run_9_public_0_76659.csv`
- `metrics_run_9_public_0_76659.json`
- `best_adapter/`
