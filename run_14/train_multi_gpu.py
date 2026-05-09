import argparse
import gc
import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from accelerate import Accelerator
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForImageTextToText, AutoProcessor, get_linear_schedule_with_warmup


SYSTEM_PROMPT = (
    "Decide whether the candidate answer option is correct for the science question. "
    "Reply with exactly one word: yes or no."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="./run_14_outputs")
    parser.add_argument("--model-id", type=str, default="HuggingFaceTB/SmolVLM-500M-Instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--train-batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--logging-steps", type=int, default=25)
    parser.add_argument("--max-image-longest-edge", type=int, default=640)
    parser.add_argument("--max-hint-chars", type=int, default=350)
    parser.add_argument("--max-lecture-chars", type=int, default=500)
    parser.add_argument("--checkpoint-eval-size", type=int, default=256)
    parser.add_argument("--early-stopping-patience", type=int, default=2)
    parser.add_argument("--final-full-eval-top-k", type=int, default=2)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--hard-negatives-per-question", type=int, default=2)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dataset_root(arg_root: str) -> Path:
    candidates = []
    if arg_root:
        candidates.append(Path(arg_root))
    candidates.extend(
        [
            Path.cwd(),
            Path.cwd() / "pixels-to-predictions",
            Path("/kaggle/input/pixels-to-predictions"),
            Path("/kaggle/input"),
            Path("/kaggle/input/competitions/pixels-to-predictions"),
        ]
    )
    for candidate in candidates:
        if (candidate / "train.csv").exists() and (candidate / "val.csv").exists() and (candidate / "test.csv").exists():
            return candidate
    raise FileNotFoundError("Could not locate train.csv/val.csv/test.csv.")


def resolve_image_root(dataset_root: Path) -> Path:
    for candidate in [dataset_root, dataset_root / "images"]:
        if (candidate / "images" / "train").exists() and (candidate / "images" / "val").exists():
            return candidate
    raise FileNotFoundError("Could not locate image root.")


def clip_text(text: Optional[str], max_chars: int) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0] + " ..."


def tokenize_for_overlap(text: str) -> set[str]:
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def lexical_overlap_score(left_text: str, right_text: str) -> float:
    left_tokens = tokenize_for_overlap(left_text)
    right_tokens = tokenize_for_overlap(right_text)
    if not left_tokens or not right_tokens:
        return 0.0
    intersection = left_tokens & right_tokens
    union = left_tokens | right_tokens
    return len(intersection) / len(union)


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


def prepare_frames(dataset_root: Path, image_root: Path, args: argparse.Namespace):
    train_df = pd.read_csv(dataset_root / "train.csv")
    val_df = pd.read_csv(dataset_root / "val.csv")
    test_df = pd.read_csv(dataset_root / "test.csv")

    for df, split in [(train_df, "train"), (val_df, "val"), (test_df, "test")]:
        df["split"] = split
        df["choices_list"] = df["choices"].apply(json.loads)
        df["resolved_image_path"] = df["image_path"].apply(lambda x: image_root / x)

    val_df["stratify_key"] = val_df["answer"].astype(str) + "__" + val_df["num_choices"].astype(str)
    target_fraction = min(1.0, args.checkpoint_eval_size / len(val_df))
    sampled_groups = []
    for _, group in val_df.groupby("stratify_key", sort=False):
        sample_n = max(1, round(len(group) * target_fraction))
        sampled_groups.append(group.sample(n=min(sample_n, len(group)), random_state=args.seed))
    checkpoint_eval_df = pd.concat(sampled_groups, axis=0).drop_duplicates(subset=["id"])
    if len(checkpoint_eval_df) > args.checkpoint_eval_size:
        checkpoint_eval_df = checkpoint_eval_df.sample(args.checkpoint_eval_size, random_state=args.seed)
    checkpoint_eval_df = checkpoint_eval_df.reset_index(drop=True)

    return train_df, val_df, test_df, checkpoint_eval_df


def build_choice_records(df: pd.DataFrame, args: argparse.Namespace, include_answer: bool) -> List[Dict]:
    records: List[Dict] = []
    for row_idx, row in enumerate(df.to_dict("records")):
        row_series = pd.Series(row)
        for choice_idx in range(int(row["num_choices"])):
            label_text = None
            if include_answer:
                label_text = "yes" if int(row["answer"]) == choice_idx else "no"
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
                    "label_text": label_text,
                }
            )
    return records


def oversample_records(records: List[Dict], target_size: int, seed: int, prefix: str) -> List[Dict]:
    if not records or len(records) >= target_size:
        return [record.copy() for record in records[:target_size]]

    rng = random.Random(seed)
    oversampled: List[Dict] = []
    for idx in range(target_size):
        source = records[idx % len(records)].copy()
        source[f"{prefix}_oversample_id"] = idx
        oversampled.append(source)
    rng.shuffle(oversampled)
    return oversampled


def build_hard_negative_train_records(df: pd.DataFrame, args: argparse.Namespace) -> List[Dict]:
    positives: List[Dict] = []
    selected_negatives: List[Dict] = []

    for row_idx, row in enumerate(df.to_dict("records")):
        row_series = pd.Series(row)
        correct_choice_idx = int(row["answer"])
        correct_choice_text = row["choices_list"][correct_choice_idx]
        question_text = row["question"]
        hint_text = row.get("hint", "")
        lecture_text = row.get("lecture", "")
        question_overlap_anchor = " ".join(
            part for part in [question_text, clip_text(hint_text, args.max_hint_chars), clip_text(lecture_text, 200)] if part
        )

        positives.append(
            {
                "row_index": row_idx,
                "choice_index": correct_choice_idx,
                "num_choices": int(row["num_choices"]),
                "answer": correct_choice_idx,
                "resolved_image_path": row["resolved_image_path"],
                "prompt": build_binary_prompt(
                    row_series,
                    choice_idx=correct_choice_idx,
                    max_hint_chars=args.max_hint_chars,
                    max_lecture_chars=args.max_lecture_chars,
                ),
                "label_text": "yes",
            }
        )

        negative_candidates: List[Dict] = []
        for choice_idx in range(int(row["num_choices"])):
            if choice_idx == correct_choice_idx:
                continue
            choice_text = row["choices_list"][choice_idx]
            overlap_with_correct = lexical_overlap_score(choice_text, correct_choice_text)
            overlap_with_context = lexical_overlap_score(choice_text, question_overlap_anchor)
            choice_token_count = len(tokenize_for_overlap(choice_text))
            hard_score = (
                0.6 * overlap_with_correct
                + 0.25 * overlap_with_context
                + 0.05 * min(choice_token_count / 12.0, 1.0)
                + 0.10 * max(int(row["num_choices"]) - 2, 0)
            )
            negative_candidates.append(
                {
                    "row_index": row_idx,
                    "choice_index": choice_idx,
                    "num_choices": int(row["num_choices"]),
                    "answer": correct_choice_idx,
                    "resolved_image_path": row["resolved_image_path"],
                    "prompt": build_binary_prompt(
                        row_series,
                        choice_idx=choice_idx,
                        max_hint_chars=args.max_hint_chars,
                        max_lecture_chars=args.max_lecture_chars,
                    ),
                    "label_text": "no",
                    "hard_negative_score": hard_score,
                }
            )

        negative_candidates.sort(key=lambda record: record["hard_negative_score"], reverse=True)
        keep_count = min(args.hard_negatives_per_question, len(negative_candidates))
        selected_negatives.extend(negative_candidates[:keep_count])

    if not positives or not selected_negatives:
        return positives + selected_negatives

    target_size = max(len(positives), len(selected_negatives))
    balanced_positives = oversample_records(positives, target_size=target_size, seed=args.seed, prefix="yes")
    balanced_negatives = oversample_records(selected_negatives, target_size=target_size, seed=args.seed + 1, prefix="no")

    train_records = balanced_positives + balanced_negatives
    random.Random(args.seed).shuffle(train_records)
    return train_records


class TrainDataset(Dataset):
    def __init__(self, records: List[Dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        return self.records[idx]


class EvalDataset(Dataset):
    def __init__(self, records: List[Dict]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        return self.records[idx]


class TrainCollator:
    def __init__(self, processor: AutoProcessor):
        self.processor = processor

    def __call__(self, features: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_input_ids = []
        batch_attention_mask = []
        batch_pixel_values = []
        batch_pixel_attention_mask = []
        batch_labels = []

        for feature in features:
            prompt_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "path": str(feature["resolved_image_path"])},
                        {"type": "text", "text": feature["prompt"]},
                    ],
                }
            ]
            full_messages = prompt_messages + [
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": feature["label_text"]}],
                }
            ]

            prompt_encoding = self.processor.apply_chat_template(
                prompt_messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                add_generation_prompt=True,
            )
            full_encoding = self.processor.apply_chat_template(
                full_messages,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )

            input_ids = full_encoding["input_ids"][0]
            attention_mask = full_encoding["attention_mask"][0]
            labels = input_ids.clone()
            labels[: prompt_encoding["input_ids"].shape[1]] = -100
            labels[attention_mask == 0] = -100

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_pixel_values.append(full_encoding["pixel_values"][0])
            batch_pixel_attention_mask.append(full_encoding["pixel_attention_mask"][0])
            batch_labels.append(labels)

        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                batch_input_ids,
                batch_first=True,
                padding_value=self.processor.tokenizer.pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                batch_attention_mask,
                batch_first=True,
                padding_value=0,
            ),
            "pixel_values": torch.stack(batch_pixel_values),
            "pixel_attention_mask": torch.stack(batch_pixel_attention_mask),
            "labels": torch.nn.utils.rnn.pad_sequence(
                batch_labels,
                batch_first=True,
                padding_value=-100,
            ),
        }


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
        num_choices = []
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
            num_choices.append(int(feature["num_choices"]))
            answers.append(int(feature["answer"]))

        return {
            "input_ids": torch.nn.utils.rnn.pad_sequence(
                batch_input_ids,
                batch_first=True,
                padding_value=self.processor.tokenizer.pad_token_id,
            ),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                batch_attention_mask,
                batch_first=True,
                padding_value=0,
            ),
            "pixel_values": torch.stack(batch_pixel_values),
            "pixel_attention_mask": torch.stack(batch_pixel_attention_mask),
            "row_indices": torch.tensor(row_indices, dtype=torch.long),
            "choice_indices": torch.tensor(choice_indices, dtype=torch.long),
            "num_choices": torch.tensor(num_choices, dtype=torch.long),
            "answers": torch.tensor(answers, dtype=torch.long),
        }


def get_binary_token_id(processor: AutoProcessor, text: str) -> int:
    token_ids = processor.tokenizer.encode(text, add_special_tokens=False)
    if len(token_ids) != 1:
        raise ValueError(f"Binary label '{text}' is not a single token: {token_ids}")
    return token_ids[0]


def get_trainable_state(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    return {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}


def load_trainable_state(model: torch.nn.Module, state: Dict[str, torch.Tensor]) -> None:
    named_params = dict(model.named_parameters())
    for name, tensor in state.items():
        named_params[name].data.copy_(tensor.to(device=named_params[name].device, dtype=named_params[name].dtype))


def broadcast_int(accelerator: Accelerator, value: int) -> int:
    tensor = torch.tensor([value], dtype=torch.long, device=accelerator.device)
    if accelerator.num_processes > 1:
        dist.broadcast(tensor, src=0)
    return int(tensor.item())


def broadcast_float(accelerator: Accelerator, value: float) -> float:
    tensor = torch.tensor([value], dtype=torch.float32, device=accelerator.device)
    if accelerator.num_processes > 1:
        dist.broadcast(tensor, src=0)
    return float(tensor.item())


@torch.inference_mode()
def distributed_score_rows(
    accelerator: Accelerator,
    model: torch.nn.Module,
    processor: AutoProcessor,
    row_df: pd.DataFrame,
    args: argparse.Namespace,
    yes_token_id: int,
    no_token_id: int,
) -> Dict[str, List[int]]:
    choice_records = build_choice_records(row_df.reset_index(drop=True), args=args, include_answer="answer" in row_df.columns)
    dataset = EvalDataset(choice_records)
    loader = DataLoader(
        dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=EvalCollator(processor),
        num_workers=2,
        pin_memory=True,
    )
    loader = accelerator.prepare(loader)

    gathered_rows: List[int] = []
    gathered_choices: List[int] = []
    gathered_scores: List[float] = []
    gathered_answers: List[int] = []

    model.eval()
    for batch in loader:
        row_indices = batch.pop("row_indices")
        choice_indices = batch.pop("choice_indices")
        answers = batch.pop("answers")
        _ = batch.pop("num_choices")

        outputs = model(**batch)
        next_token_logits = outputs.logits[:, -1, :]
        yes_scores = next_token_logits[:, yes_token_id]
        no_scores = next_token_logits[:, no_token_id]
        candidate_scores = yes_scores - no_scores

        all_rows = accelerator.gather_for_metrics(row_indices)
        all_choices = accelerator.gather_for_metrics(choice_indices)
        all_scores = accelerator.gather_for_metrics(candidate_scores)
        all_answers = accelerator.gather_for_metrics(answers)

        if accelerator.is_main_process:
            gathered_rows.extend(all_rows.cpu().tolist())
            gathered_choices.extend(all_choices.cpu().tolist())
            gathered_scores.extend(all_scores.cpu().tolist())
            gathered_answers.extend(all_answers.cpu().tolist())

    if not accelerator.is_main_process:
        return {}

    row_to_candidates: Dict[int, List[Dict]] = {}
    row_to_answer: Dict[int, int] = {}
    for row_idx, choice_idx, score, answer in zip(gathered_rows, gathered_choices, gathered_scores, gathered_answers):
        row_to_candidates.setdefault(row_idx, []).append({"choice_idx": choice_idx, "score": score})
        row_to_answer[row_idx] = answer

    preds = []
    answers = []
    for row_idx in sorted(row_to_candidates.keys()):
        best = max(row_to_candidates[row_idx], key=lambda x: x["score"])
        preds.append(int(best["choice_idx"]))
        answers.append(int(row_to_answer[row_idx]))

    return {"preds": preds, "answers": answers}


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    accelerator = Accelerator(mixed_precision="fp16", gradient_accumulation_steps=args.grad_accum_steps)
    output_dir = Path(args.output_dir)
    if accelerator.is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)

    dataset_root = resolve_dataset_root(args.dataset_root)
    image_root = resolve_image_root(dataset_root)
    train_df, val_df, test_df, checkpoint_eval_df = prepare_frames(dataset_root, image_root, args)

    if accelerator.is_main_process:
        print(
            {
                "num_processes": accelerator.num_processes,
                "dataset_root": str(dataset_root),
                "image_root": str(image_root),
                "train_rows": len(train_df),
                "val_rows": len(val_df),
                "checkpoint_eval_rows": len(checkpoint_eval_df),
            }
        )

    processor = AutoProcessor.from_pretrained(args.model_id, size={"longest_edge": args.max_image_longest_edge})
    processor.tokenizer.padding_side = "right"
    yes_token_id = get_binary_token_id(processor, "yes")
    no_token_id = get_binary_token_id(processor, "no")

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_id,
        torch_dtype=torch.float16,
        _attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)

    if accelerator.is_main_process:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(
            {
                "trainable_params": trainable,
                "total_params": total,
                "trainable_pct": round(100 * trainable / total, 4),
            }
        )
        assert trainable < 5_000_000, "Trainable parameter budget exceeded."

    train_records = build_hard_negative_train_records(train_df, args=args)
    if accelerator.is_main_process:
        yes_count = sum(1 for record in train_records if record["label_text"] == "yes")
        no_count = sum(1 for record in train_records if record["label_text"] == "no")
        print(
            {
                "train_choice_records": len(train_records),
                "train_yes_records": yes_count,
                "train_no_records": no_count,
                "hard_negatives_per_question": args.hard_negatives_per_question,
            }
        )
    train_loader = DataLoader(
        TrainDataset(train_records),
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=TrainCollator(processor),
        num_workers=2,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum_steps)
    total_train_steps = steps_per_epoch * args.epochs
    warmup_steps = int(total_train_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_train_steps,
    )

    model, optimizer, train_loader, scheduler = accelerator.prepare(model, optimizer, train_loader, scheduler)

    best_subset_score = -1.0
    stale_epochs = 0
    candidate_infos: List[Dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader, start=1):
            with accelerator.accumulate(model):
                outputs = model(**batch)
                loss = outputs.loss
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            running_loss += accelerator.gather_for_metrics(loss.detach()).mean().item()
            if accelerator.is_main_process and step % args.logging_steps == 0:
                print(f"epoch={epoch} step={step}/{len(train_loader)} avg_loss={running_loss / step:.4f}")

        subset_result = distributed_score_rows(
            accelerator=accelerator,
            model=model,
            processor=processor,
            row_df=checkpoint_eval_df,
            args=args,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
        )

        subset_score = -1.0
        improved_flag = 0
        stop_flag = 0
        if accelerator.is_main_process:
            subset_score = accuracy_score(subset_result["answers"], subset_result["preds"])
            print(f"checkpoint_validation_accuracy_full={subset_score:.4f}")
            if subset_score > best_subset_score:
                best_subset_score = subset_score
                stale_epochs = 0
                improved_flag = 1
                candidate_path = output_dir / f"candidate_epoch_{epoch}.pt"
                torch.save(get_trainable_state(accelerator.unwrap_model(model)), candidate_path)
                candidate_infos.append({"epoch": epoch, "subset_score": subset_score, "path": str(candidate_path)})
                candidate_infos = sorted(candidate_infos, key=lambda x: x["subset_score"], reverse=True)[
                    : args.final_full_eval_top_k
                ]
                print(f"saved_candidate_state epoch={epoch} subset_score={subset_score:.4f}")
            else:
                stale_epochs += 1
                print(f"no_improvement_count={stale_epochs}/{args.early_stopping_patience}")
            if stale_epochs >= args.early_stopping_patience:
                stop_flag = 1

        subset_score = broadcast_float(accelerator, subset_score)
        _ = broadcast_int(accelerator, improved_flag)
        stop_flag = broadcast_int(accelerator, stop_flag)

        if stop_flag == 1:
            if accelerator.is_main_process:
                print("early_stopping_triggered=True")
            break

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest_path = output_dir / "candidate_manifest.json"
    if accelerator.is_main_process:
        manifest_path.write_text(json.dumps(candidate_infos, indent=2), encoding="utf-8")
    accelerator.wait_for_everyone()

    candidate_infos = json.loads(manifest_path.read_text(encoding="utf-8"))
    best_full_score = -1.0
    best_candidate_path: Optional[str] = None
    best_epoch: Optional[int] = None

    for candidate in candidate_infos:
        state = torch.load(candidate["path"], map_location="cpu")
        load_trainable_state(accelerator.unwrap_model(model), state)
        accelerator.wait_for_everyone()

        full_result = distributed_score_rows(
            accelerator=accelerator,
            model=model,
            processor=processor,
            row_df=val_df,
            args=args,
            yes_token_id=yes_token_id,
            no_token_id=no_token_id,
        )

        if accelerator.is_main_process:
            full_score = accuracy_score(full_result["answers"], full_result["preds"])
            print(
                f"full_validation_accuracy_epoch_{candidate['epoch']}={full_score:.4f} "
                f"(subset_score={candidate['subset_score']:.4f})"
            )
            if full_score > best_full_score:
                best_full_score = full_score
                best_candidate_path = candidate["path"]
                best_epoch = candidate["epoch"]

    accelerator.wait_for_everyone()

    best_candidate_path = best_candidate_path or candidate_infos[0]["path"]
    best_state = torch.load(best_candidate_path, map_location="cpu")
    load_trainable_state(accelerator.unwrap_model(model), best_state)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        best_dir = output_dir / "best_adapter"
        best_dir.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(model).save_pretrained(best_dir, save_function=accelerator.save)
        metrics = {
            "best_checkpoint_subset_score": best_subset_score,
            "best_full_validation_score": best_full_score,
            "best_epoch": best_epoch,
            "num_processes": accelerator.num_processes,
            "pipeline": "binary_choice_scoring_yes_no_hard_negative_balance",
            "hard_negatives_per_question": args.hard_negatives_per_question,
        }
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(metrics)

    accelerator.wait_for_everyone()

    test_result = distributed_score_rows(
        accelerator=accelerator,
        model=model,
        processor=processor,
        row_df=test_df,
        args=args,
        yes_token_id=yes_token_id,
        no_token_id=no_token_id,
    )

    if accelerator.is_main_process:
        submission = test_df[["id"]].copy().reset_index(drop=True)
        submission["answer"] = test_result["preds"]
        submission_path = output_dir / "submission.csv"
        submission.to_csv(submission_path, index=False)
        print(f"saved_submission={submission_path}")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
