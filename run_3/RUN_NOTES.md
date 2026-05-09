Run 3 workspace.

Goal:
- use all available Kaggle GPUs explicitly
- speed up training and inference with distributed execution

Files in this folder:
- `train_multi_gpu.py`: source script used to build the notebook launcher
- `pixels_to_predictions_smolvlm_run_3_multi_gpu.ipynb`: self-contained Kaggle notebook that writes the script into `/kaggle/working` and launches it
- `submission_run_3_public_0_82.csv`: recorded submission from the current best multi-GPU run

Recommended Kaggle workflow:
- upload only `pixels_to_predictions_smolvlm_run_3_multi_gpu.ipynb`
- run the cells in order
- if needed, change the `--dataset-root` path in the launch cell

Current best known result:
- public leaderboard score: `0.82`
