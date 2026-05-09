Run 14 workspace.

Parent baseline:
- `run_12` class-balanced binary choice-scoring winner with public score `0.90140`

Ablation:
- replace generic class-balanced yes/no training with class-balanced hard-negative training
- keep all positive (`yes`) examples
- rank negative (`no`) choices per question using lexical overlap with the correct choice and question context
- keep the top `2` harder negatives per question, then rebalance yes/no counts

Purpose:
- spend more training capacity on confusing distractors instead of easy negatives
- improve option discrimination without changing the winning binary yes/no pipeline

Expected outcome:
- similar runtime profile to `run_12`
- stronger training signal than plain balancing

Result:
- public leaderboard score: `0.89939`
- best checkpoint subset score: `0.8661417323`
- best full validation score: `0.8864503817`
- best epoch: `3`
- pipeline: `binary_choice_scoring_yes_no_hard_negative_balance`
- hard negatives per question: `2`

Artifacts saved:
- `submission_run_14_public_0_89939.csv`
- `metrics_run_14_public_0_89939.json`
- `best_adapter/`

Status:
- very strong run, but slightly below `run_12`
- hard-negative training did not beat the `run_12` class-balanced baseline on public leaderboard
