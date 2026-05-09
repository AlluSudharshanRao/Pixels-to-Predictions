Run 2 workspace.

Goal:
- reduce total runtime substantially relative to run 1
- keep model behavior close to the 0.78 baseline

Main changes:
- smaller image size: `640`
- shorter hint and lecture truncation
- fixed stratified checkpoint-validation subset of `256` rows during training
- full validation only for the top `2` candidate checkpoints

Files in this folder:
- `pixels_to_predictions_smolvlm_run_2.ipynb`: next experiment notebook

Use this folder for the next round of changes and submissions.
