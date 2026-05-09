# Ablation Summary

This file consolidates the experimental history across all numbered runs retained in the repository.

## Best runs

- Best single-model run: `run_16` with score `0.90744`
- Best ensemble run: `run_22` with score `0.93762`

## File guide

- [ablation_summary.csv](C:\Users\sudha\OneDrive\Documents\New project 3\ablation_summary.csv)
  Contains one row per run with:
  - parent run
  - experiment phase
  - pipeline family
  - main change
  - key hyperparameters when known
  - split usage
  - submission status
  - recorded competition score
  - validation metrics where available
  - artifact availability notes

## Important notes

- `run_2` was prepared but no result was saved.
- `run_6` has a score documented in notes (`0.80000`), but its submission/metrics artifacts were not preserved.
- `run_15` was intentionally not submitted because validation performance was clearly below the strongest baseline.
- `run_21` and `run_22` are legitimate ensemble runs built only from saved strong runs (`run_12`, `run_14`, `run_16`, `run_18`) and validation-derived calibration.
