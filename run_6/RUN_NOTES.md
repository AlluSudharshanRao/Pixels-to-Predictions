Run 6 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Ablation:
- increase `epochs` from `4` to `5`
- increase `max_hint_chars` from `350` to `500`
- increase `max_lecture_chars` from `500` to `800`

Purpose:
- test whether slightly richer textual context plus one more training opportunity improves score while early stopping still protects against overfitting

Outcome:
- public leaderboard score: `0.80`
- this improved over `run_5` (`0.79`) but did not beat the `run_3` baseline (`0.82`)

Note:
- the folder `C:\Users\sudha\Downloads\results (2)` was confirmed to belong to `run_5`, despite being named `run_6_outputs`
- treat `run_5` as the authoritative location for those downloaded artifacts
