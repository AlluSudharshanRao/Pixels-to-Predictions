Run 22 workspace.

Parent baseline set:
- `run_12`
- `run_14`
- `run_16`
- `run_18`

Ensemble type:
- weighted vote across the four strongest legitimate binary-choice submissions

Calibration:
- compute each member's validation accuracy on `val.csv`
- convert validation accuracies into log-odds weights
- use those weights directly for per-row test voting

Purpose:
- test whether validation-calibrated weighting beats simple majority vote
- remain fully legitimate by calibrating only on `val.csv` and reusing saved member submissions for `test.csv`

Reported result:
- public leaderboard score: `0.93762`

Status:
- current best known run
- strongest result across all recorded experiments so far

Artifacts saved:
- `submission_run_22_public_0_93762.csv`
