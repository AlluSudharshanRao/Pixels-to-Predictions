Run 7 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- increase `lora_r` from `16` to `24`
- increase `lora_alpha` from `32` to `48`

Purpose:
- test whether higher adapter capacity improves score while staying under the competition's `5M` trainable parameter cap

Expected behavior:
- training may become slightly slower
- validation may improve if the current adapter is capacity-limited

Outcome:
- public leaderboard score: `0.796`
- this underperformed the `run_3` baseline (`0.82`)

Artifacts in this folder:
- `submission_run_7_public_0_796.csv`
- `metrics_run_7_public_0_796.json`
- `best_adapter/`
