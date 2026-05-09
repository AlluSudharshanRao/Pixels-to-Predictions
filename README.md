# Pixels-to-Predictions

## Overview

This repository documents our end-to-end experimentation process for the **Pixels to Predictions: DL Vision Challenge**, a multimodal science multiple-choice reasoning competition. The task requires a model to jointly process an image and accompanying textual context, then predict the correct **0-indexed answer option** for each question. The repository is organized as a research-grade experimental record: each numbered run preserves the exact notebook or script used for that stage, the generated submission file, run notes, and lightweight metrics where available.

The project evolved through three major methodological phases:

1. **Direct answer generation baseline** using the official `HuggingFaceTB/SmolVLM-500M-Instruct` checkpoint.
2. **Binary choice scoring reformulation**, where each candidate option is scored independently with a yes/no decision.
3. **Validation-calibrated ensembling** over the strongest single-model runs.

The strongest single-model run was **`run_16`** with a score of **`0.90744`**. The strongest overall run was the **weighted ensemble in `run_22`**, which achieved **`0.93762`**.

## Research Objective

The competition objective is to map a multimodal input

- image
- question
- answer choices
- optional textual context (`hint`, `lecture`)

to a single **0-indexed integer answer**. Evaluation is based on **classification accuracy** over the hidden test set.

Our work was governed by the original course constraints:

- base model fixed to `HuggingFaceTB/SmolVLM-500M-Instruct`
- trainable parameter budget capped at **5 million**
- offline-compatible development and inference
- practical runtime within free-tier cloud resources

## Repository Scope

This repository is intentionally curated for **code submission** rather than archival of every large training artifact.

### Included

- all numbered experimental run folders (`run_1` through `run_22`)
- notebooks used to launch experiments
- Python scripts used for training or ensemble construction
- run notes (`RUN_NOTES.md`)
- lightweight metrics files (`metrics_*.json`) where available
- competition submission files for completed runs
- consolidated experiment ledger:
  - [ablation_summary.csv](C:\Users\sudha\OneDrive\Documents\New project 3\ablation_summary.csv)
  - [ablation_summary.md](C:\Users\sudha\OneDrive\Documents\New project 3\ablation_summary.md)

### Excluded

- report assets and LaTeX sources
- local virtual environment
- raw dataset and extracted image folder
- heavy adapter weights and checkpoint artifacts
- temporary scratch outputs and large runtime byproducts

This keeps the repository lightweight while preserving full experimental traceability.

## Repository Structure

```text
Pixels-to-Predictions/
- run_1/ ... run_22/         # Experiment folders with code, notes, metrics, submissions
- ablation_summary.csv       # Structured run-by-run summary
- ablation_summary.md        # Human-readable ablation overview
- README.md                  # Repository-level documentation
- .gitignore                 # Exclusions for data, weights, and local artifacts
```

Within a typical run folder:

- `*.ipynb` stores the runnable notebook for that experiment
- `train_multi_gpu.py` or `ensemble_submission.py` stores the corresponding script logic
- `RUN_NOTES.md` records the ablation intent and observed outcome
- `submission_*.csv` stores the generated competition submission
- `metrics_*.json` stores lightweight metrics when the run preserved them

## Experimental Progression

### Phase I: Direct answer generation

The early runs (`run_1` to `run_10`) framed the problem as direct generation of the option index from the combined image-text prompt. These experiments established the basic data pipeline, LoRA adaptation workflow, checkpointing logic, and multi-GPU training setup. Prompt formatting, image resolution, context length, and evaluation subset size were explored extensively during this phase.

This family produced the first stable multi-GPU baseline in **`run_3`** with a score of **`0.82`**, but subsequent prompt-only and capacity-only ablations showed diminishing returns.

### Phase II: Binary choice scoring

The major methodological shift arrived in **`run_11`**, where the task was reformulated as **candidate-wise yes/no scoring**. Instead of asking the model to emit a digit directly, each answer choice was paired with the question and image, and the model scored whether the option was correct. This better aligned the optimization objective with the multiple-choice structure of the task.

This reformulation produced a large improvement, and subsequent runs focused on:

- class-balanced yes/no training
- harder negative construction
- learning-rate tuning
- text-context tuning
- longer training schedules
- final-style train+val variants

The best single-model result emerged in **`run_16`**, which increased the learning rate from `2e-4` to `2.5e-4`.

### Phase III: Ensembles

The final phase used only legitimate saved predictions from the strongest single-model runs:

- `run_12`
- `run_14`
- `run_16`
- `run_18`

Two ensemble strategies were retained:

- **`run_21`**: majority-vote ensemble with validation-calibrated tie resolution
- **`run_22`**: weighted ensemble with validation-derived weights

The weighted ensemble in **`run_22`** delivered the best overall score in the project.

## Key Results

| Run | Family | Main Change | Score |
|---|---|---|---:|
| `run_3` | Direct generation | First explicit multi-GPU baseline | `0.82000` |
| `run_11` | Binary choice scoring | Candidate-wise yes/no reformulation | `0.87000` |
| `run_12` | Binary choice scoring | Class-balanced yes/no training | `0.90140` |
| `run_14` | Binary choice scoring | Hard-negative balanced training | `0.89939` |
| `run_16` | Binary choice scoring | Higher learning rate (`2.5e-4`) | `0.90744` |
| `run_21` | Ensemble | Majority vote with validation tie-breaking | `0.90561` |
| `run_22` | Ensemble | Validation-calibrated weighted vote | `0.93762` |

The full run-by-run ledger is available in [ablation_summary.csv](C:\Users\sudha\OneDrive\Documents\New project 3\ablation_summary.csv).

## Reproducibility Notes

The repository is organized so that a reviewer can reconstruct the methodological trajectory without large hidden dependencies in the code tree.

### Training conventions used across working runs

- base model: `HuggingFaceTB/SmolVLM-500M-Instruct`
- adaptation method: LoRA-based parameter-efficient fine-tuning
- parameter budget: kept within the competition's **5M trainable parameter** limit
- principal working binary-choice configuration:
  - `lora_r = 16`
  - `lora_alpha = 32`
  - `lora_dropout = 0.05`
  - image longest edge around `640`
  - `hint` and `lecture` truncation for memory/runtime control

Representative binary-choice training runs use:

- learning rates in the `2e-4` to `2.5e-4` range
- `epochs = 4` or `5`
- `train_batch_size = 1`
- `gradient_accumulation_steps = 8`
- validation-based checkpoint selection where applicable

Ensemble runs (`run_21`, `run_22`) are lightweight and do not retrain the model. They aggregate saved predictions from strong earlier runs using validation-derived calibration.

## Recommended Entry Points

For a reviewer who wants to inspect the strongest components first:

1. [run_16](C:\Users\sudha\OneDrive\Documents\New project 3\run_16)  
   Best single-model run. Recommended starting point for understanding the strongest standalone configuration.

2. [run_12](C:\Users\sudha\OneDrive\Documents\New project 3\run_12)  
   First run to exceed `0.90`; demonstrates the impact of class-balanced binary training.

3. [run_22](C:\Users\sudha\OneDrive\Documents\New project 3\run_22)  
   Final weighted ensemble and best overall result.

4. [ablation_summary.csv](C:\Users\sudha\OneDrive\Documents\New project 3\ablation_summary.csv)  
   Structured summary of the entire ablation trajectory.

## Run Families at a Glance

- `run_1` to `run_10`: direct-generation baselines and prompt/data ablations
- `run_11` to `run_20`: binary choice-scoring runs and optimization ablations
- `run_21` to `run_22`: ensemble runs built from saved strong submissions

## Submission Notes

This repository is intended to accompany an academic submission. It therefore prioritizes:

- experimental transparency
- run-by-run provenance
- clean notebook/script preservation
- lightweight reproducibility

Heavy checkpoint artifacts and dataset files are intentionally omitted from version control to keep the repository usable, inspectable, and professionally organized.
