Run 21 workspace.

Parent baseline set:
- `run_12`
- `run_14`
- `run_16`
- `run_18`

Ensemble type:
- majority vote across the four strongest legitimate binary-choice submissions

Calibration:
- compute each member's validation accuracy on `val.csv`
- use validation-derived weights only for tie-breaking, not for primary vote counts

Purpose:
- create a simple, robust legitimate ensemble without training a new model
- test whether model diversity across the strongest runs improves final predictions

Reported result:
- public leaderboard score: `0.90561`

Status:
- ensemble improved over several single-model runs
- but did not beat the best single-model baseline `run_16` (`0.90744`)

Artifacts saved:
- `submission_run_21_public_0_90561.csv`
