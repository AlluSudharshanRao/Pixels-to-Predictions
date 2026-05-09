import argparse
import gc
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import torch
from peft import PeftModel
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor


SYSTEM_PROMPT = (
    "Decide whether the candidate answer option is correct for the science question. "
    "Reply with exactly one word: yes or no."
)
ENSEMBLE_TYPE = "majority"
ENSEMBLE_MEMBERS = ["run_12", "run_14", "run_16", "run_18"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace-root", type=str, default="")
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="./run_21_outputs")
    parser.add_argument("--base-model-id", type=str, default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-image-longest-edge", type=int, default=640)
    parser.add_argument("--max-hint-chars", type=int, default=350)
    parser.add_argument("--max-lecture-chars", type=int, default=500)
    return parser.parse_args()


def configure_cuda_backend() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def resolve_workspace_root(arg_root: str) -> Path:
    candidates: List[Path] = []
    if arg_root:
        candidates.append(Path(arg_root))
    script_path = Path(__file__).resolve()
    candidates.extend([script_path.parents[1], Path.cwd(), Path.cwd().parent])
    for candidate in candidates:
        if all((candidate / run_name / "best_adapter").exists() for run_name in ENSEMBLE_MEMBERS):
            return candidate
    raise FileNotFoundError("Could not locate workspace root with ensemble member adapters.")


def resolve_dataset_root(arg_root: str, workspace_root: Path) -> Path:
    candidates: List[Path] = []
    if arg_root:
        candidates.append(Path(arg_root))
    candidates.extend(
        [
            workspace_root,
            workspace_root / "pixels-to-predictions",
            Path("/kaggle/input/pixels-to-predictions"),
            Path("/kaggle/input/competitions/pixels-to-predictions"),
        ]
    )
    for candidate in candidates:
        if (candidate / "train.csv").exists() and (candidate / "val.csv").exists() and (candidate / "test.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate train.csv/val.csv/test.csv.")


def resolve_image_root(dataset_root: Path) -> Path:
    for candidate in [dataset_root, dataset_root / "images"]:
        if (candidate / "images" / "val").exists() and (candidate / "images" / "test").exists():
            return candidate
    raise FileNotFoundError("Could not locate image root.")


def clip_text(text: Optional[str], max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + " ..."


def build_binary_prompt(row: pd.Series, choice_idx: int, max_hint_chars: int, max_lecture_chars: int) -> str:
    choice_text = row["choices_list"][choice_idx]
    sections = [
        SYSTEM_PROMPT,
        f"Question: {clip_text(row['question'], 500)}",
        f"Candidate option ({choice_idx}): {choice_text}",
    ]
    hint = clip_text(row.get("hint", ""), max_hint_chars)
    lecture = clip_text(row.get("lecture", ""), max_lecture_chars)
    if hint:
        sections.append(f"Hint: {hint}")
    if lecture:
        sections.append(f"Lecture: {lecture}")
    sections.append("Is this candidate option correct? Answer yes or no.")
    return "\n\n".join(sections)


def prepare_frames(dataset_root: Path, image_root: Path):
    val_df = pd.read_csv(dataset_root / "val.csv")
    test_df = pd.read_csv(dataset_root / "test.csv")
    for df, split in [(val_df, "val"), (test_df, "test")]:
        df["split"] = split
        df["choices_list"] = df["choices"].apply(json.loads)
        df["resolved_image_path"] = df["image_path"].apply(lambda x: image_root / x)
    return val_df, test_df


def build_choice_records(df: pd.DataFrame, args: argparse.Namespace, include_answer: bool) -> List[Dict]:
    records: List[Dict] = []
    for row_idx, row in enumerate(df.to_dict("records")):
        row_series = pd.Series(row)
        for choice_idx in range(int(row["num_choices"])):
            records.append(
                {
                    "row_index": row_idx,
                    "choice_index": choice_idx,
                    "num_choices": int(row["num_choices"]),
                    "answer": int(row["answer"]) if include_answer else -1,
                    "resolved_image_path": row["resolved_image_path"],
                    "prompt": build_binary_prompt(
                        row_series,
                        choice_idx=choice_idx,
                        max_hint_chars=args.max_hint_chars,
                        max_lecture_chars=args.max_lecture_chars,
                    ),
                }
            )
    return records


class EvalDataset(Dataset):
    def __init__(self, records: List[Dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        return self.records[idx]


class EvalCollator:
    def __init__(self, processor: AutoProcessor):
        self.processor = processor

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_pixel_values = []
        batch_pixel_attention_mask = []
        row_indices = []
        choice_indices = []
        answers = []

        for feature in features:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": str(feature["resolved_image_path"])},
                        {"type": "text", "text": feature["prompt"]},
                    ],
                }
            ]
            encoding = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            batch_input_ids.append(encoding["input_ids"][0])
            batch_attention_mask.append(encoding["attention_mask"][0])
            batch_pixel_values.append(encoding["pixel_values"][0])
            batch_pixel_attention_mask.append(encoding["pixel_attention_mask"][0])
            row_indices.append(int(feature["row_index"]))
            choice_indices.append(int(feature["choice_index"]))
            answers.append(int(feature["answer"]))

        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                batch_input_ids,
                batch_first=True,
                padding_value=self.processor.tokenizer.pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(batch_attention_mask, batch_first=True, padding_value=0),
            "pixel_values": torch.stack(batch_pixel_values),
            "pixel_attention_mask": torch.stack(batch_pixel_attention_mask),
            "row_indices": torch.tensor(row_indices, dtype=torch.long),
            "choice_indices": torch.tensor(choice_indices, dtype=torch.long),
            "answers": torch.tensor(answers, dtype=torch.long),
        }


def get_binary_token_id(processor: AutoProcessor, text: str) -> int:
    token_ids = processor.tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"Binary label '{text}' is not a single token: {token_ids}")
    return token_ids[0]


def infer_predictions_for_df(
    base_model_id: str,
    adapter_dir: Path,
    df: pd.DataFrame,
    args: argparse.Namespace,
    device: torch.device,
) -> List[int]:
    processor = AutoProcessor.from_pretrained(base_model_id, size={"longest_edge": args.max_image_longest_edge})
    processor.tokenizer.padding_side = "right"
    yes_token_id = get_binary_token_id(processor, "yes")
    no_token_id = get_binary_token_id(processor, "no")

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        _attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.to(device)
    model.eval()

    records = build_choice_records(df.reset_index(drop=True), args=args, include_answer="answer" in df.columns)
    loader = DataLoader(
        EvalDataset(records),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=EvalCollator(processor),
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )

    row_to_candidates: Dict[int, List[Dict]] = {}
    autocast_enabled = device.type == "cuda"
    autocast_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    with torch.inference_mode():
        for batch in loader:
            row_indices = batch.pop("row_indices")
            choice_indices = batch.pop("choice_indices")
            answers = batch.pop("answers")
            batch = {key: value.to(device) for key, value in batch.items()}

            with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=autocast_enabled):
                outputs = model(**batch)
                next_token_logits = outputs.logits[:, -1, :]
                scores = next_token_logits[:, yes_token_id] - next_token_logits[:, no_token_id]

            for row_idx, choice_idx, score, answer in zip(
                row_indices.tolist(), choice_indices.tolist(), scores.detach().cpu().tolist(), answers.tolist()
            ):
                row_to_candidates.setdefault(row_idx, []).append(
                    {"choice_idx": int(choice_idx), "score": float(score), "answer": int(answer)}
                )

    preds: List[int] = []
    for row_idx in range(len(df)):
        best_choice = max(row_to_candidates[row_idx], key=lambda item: item["score"])
        preds.append(int(best_choice["choice_idx"]))

    del model
    del base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return preds


def load_test_predictions(workspace_root: Path) -> pd.DataFrame:
    merged: Optional[pd.DataFrame] = None
    for run_name in ENSEMBLE_MEMBERS:
        submission_files = sorted((workspace_root / run_name).glob("submission*.csv"))
        if not submission_files:
            raise FileNotFoundError(f"No saved submission file found for {run_name}.")
        pred_df = pd.read_csv(submission_files[0])[["id", "answer"]].rename(columns={"answer": run_name})
        merged = pred_df if merged is None else merged.merge(pred_df, on="id", how="inner")
    if merged is None:
        raise RuntimeError("No ensemble submission files loaded.")
    return merged


def compute_val_accuracies(val_df: pd.DataFrame, val_predictions: Dict[str, List[int]]) -> Dict[str, float]:
    truth = val_df["answer"].astype(int).tolist()
    return {
        run_name: sum(int(pred == actual) for pred, actual in zip(preds, truth)) / len(truth)
        for run_name, preds in val_predictions.items()
    }


def vote_predictions(
    member_predictions: Dict[str, List[int]],
    weights: Dict[str, float],
    ensemble_type: str,
) -> List[int]:
    run_names = list(member_predictions.keys())
    row_count = len(next(iter(member_predictions.values())))
    final_preds: List[int] = []

    for row_idx in range(row_count):
        label_scores: Dict[int, float] = {}
        label_counts: Dict[int, int] = {}
        for run_name in run_names:
            label = int(member_predictions[run_name][row_idx])
            label_counts[label] = label_counts.get(label, 0) + 1
            if ensemble_type == "majority":
                label_scores[label] = label_scores.get(label, 0.0) + 1.0
            else:
                label_scores[label] = label_scores.get(label, 0.0) + weights[run_name]

        best_score = max(label_scores.values())
        candidate_labels = [label for label, score in label_scores.items() if score == best_score]
        if len(candidate_labels) == 1:
            final_preds.append(candidate_labels[0])
            continue

        if ensemble_type == "majority":
            tie_break_scores = {
                label: sum(weights[run_name] for run_name in run_names if int(member_predictions[run_name][row_idx]) == label)
                for label in candidate_labels
            }
            best_tie = max(tie_break_scores.values())
            candidate_labels = [label for label, score in tie_break_scores.items() if score == best_tie]
        else:
            max_count = max(label_counts[label] for label in candidate_labels)
            candidate_labels = [label for label in candidate_labels if label_counts[label] == max_count]

        final_preds.append(min(candidate_labels))

    return final_preds


def main() -> None:
    args = parse_args()
    configure_cuda_backend()
    workspace_root = resolve_workspace_root(args.workspace_root)
    dataset_root = resolve_dataset_root(args.dataset_root, workspace_root)
    image_root = resolve_image_root(dataset_root)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_df, test_df = prepare_frames(dataset_root, image_root)

    val_predictions: Dict[str, List[int]] = {}
    for run_name in ENSEMBLE_MEMBERS:
        adapter_dir = workspace_root / run_name / "best_adapter"
        print(f"running_validation_inference_for={run_name}")
        val_predictions[run_name] = infer_predictions_for_df(
            base_model_id=args.base_model_id,
            adapter_dir=adapter_dir,
            df=val_df,
            args=args,
            device=device,
        )

    val_accuracies = compute_val_accuracies(val_df, val_predictions)
    weights = {run_name: math.log(acc / max(1e-6, 1.0 - acc)) for run_name, acc in val_accuracies.items()}
    ensemble_val_preds = vote_predictions(val_predictions, weights=weights, ensemble_type=ENSEMBLE_TYPE)
    ensemble_val_acc = sum(
        int(pred == actual) for pred, actual in zip(ensemble_val_preds, val_df["answer"].astype(int).tolist())
    ) / len(val_df)

    test_predictions_df = load_test_predictions(workspace_root)
    test_member_predictions = {run_name: test_predictions_df[run_name].astype(int).tolist() for run_name in ENSEMBLE_MEMBERS}
    ensemble_test_preds = vote_predictions(test_member_predictions, weights=weights, ensemble_type=ENSEMBLE_TYPE)

    submission = test_predictions_df[["id"]].copy()
    submission["answer"] = ensemble_test_preds
    submission.to_csv(output_dir / "submission.csv", index=False)

    val_pred_frame = val_df[["id", "answer"]].copy()
    for run_name, preds in val_predictions.items():
        val_pred_frame[f"{run_name}_pred"] = preds
    val_pred_frame["ensemble_pred"] = ensemble_val_preds
    val_pred_frame.to_csv(output_dir / "val_predictions.csv", index=False)

    metrics = {
        "ensemble_type": ENSEMBLE_TYPE,
        "members": ENSEMBLE_MEMBERS,
        "member_val_accuracy": val_accuracies,
        "member_weights": weights,
        "ensemble_val_accuracy": ensemble_val_acc,
        "device": str(device),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"saved_submission={output_dir / 'submission.csv'}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
