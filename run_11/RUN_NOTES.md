Run 11 workspace.

Parent baseline:
- `run_3` multi-GPU winner with public score `0.82`

Pipeline change:
- reformulate the task from direct digit generation to binary choice scoring
- training examples are expanded into `(question, one candidate option) -> yes/no`
- inference scores each option with a yes-vs-no margin and selects the best choice

Purpose:
- diagnose whether the current pipeline ceiling comes from the answer-generation formulation
- test a task setup that is more directly aligned with multiple-choice classification

Expected tradeoff:
- more training examples and more expensive inference
- potentially better task alignment if the old digit-only formulation was limiting performance

Outcome:
- public leaderboard score: `0.87`
- this is the best known result so far
- this strongly suggests that the earlier bottleneck was indeed the task formulation / inference pipeline

Artifacts in this folder:
- `submission_run_11_public_0_87.csv`
- `metrics_run_11_public_0_87.json`
- `best_adapter/`
