Run 8 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- stricter answer-only prompt
- stronger instruction that the response must be exactly one digit

Purpose:
- reduce generation ambiguity
- test whether cleaner answer formatting improves final option selection

Outcome:
- public leaderboard score: `0.80281`
- this improved over several later ablations, but did not beat the `run_3` baseline (`0.82`)

Artifacts in this folder:
- `submission_run_8_public_0_80281.csv`
- `metrics_run_8_public_0_80281.json`
- `best_adapter/`
