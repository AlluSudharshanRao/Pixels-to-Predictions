Run 10 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- move `Hint` before the question and choices
- increase `max_lecture_chars` from `500` to `650`

Purpose:
- test whether giving short guidance earlier in the prompt and slightly richer lecture context improves reasoning quality

Outcome:
- public leaderboard score: `0.8055`
- this was the best of runs `8-10`, but still did not beat the `run_3` baseline (`0.82`)

Artifacts in this folder:
- `submission_run_10_public_0_8055.csv`
- `metrics_run_10_public_0_8055.json`
- `best_adapter/`
