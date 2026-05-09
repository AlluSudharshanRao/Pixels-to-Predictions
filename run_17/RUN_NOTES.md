Run 17 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Ablation:
- increase text context from `max_hint_chars = 350` / `max_lecture_chars = 500`
- to `max_hint_chars = 400` / `max_lecture_chars = 600`

Purpose:
- test whether the winning binary pipeline is slightly underusing available textual context
- keep the change small enough to avoid diluting the prompt with too much extra text

Result:
- public leaderboard score: `0.89336`
- best checkpoint subset score: `0.8897637795`
- best full validation score: `0.8883587786`
- best epoch: `4`
- pipeline: `binary_choice_scoring_yes_no`

Artifacts saved:
- `submission_run_17_public_0_89336.csv`
- `metrics_run_17_public_0_89336.json`
- `best_adapter/`

Status:
- strong run
- below `run_12`
