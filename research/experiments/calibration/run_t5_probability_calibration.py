"""Train a HotpotQA-only T5-Small router and evaluate probability-space KNN.

The classifier is trained only on released Adaptive-RAG silver labels after an
exact ID/text exclusion of the frozen 225 questions.  Router decisions are
made before cached Gemma outcomes are joined for offline evaluation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import shutil
import sys
import tarfile
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .minilm_knn import STRATEGIES, observed_gains
from .probability_knn import ProbabilityKNNConfig, predict_probability_gains, validate_probabilities
from .run_minilm_calibration import (
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    REPO_ROOT,
    atomic_csv,
    atomic_json,
    atomic_jsonl,
    configure_model,
    load_and_validate_data,
    sha256,
)


BASE_MODEL = "google-t5/t5-small"
BASE_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
MODEL_CACHE = REPO_ROOT / ".calibration-cache/huggingface/hub/models--google-t5--t5-small/snapshots" / BASE_REVISION
CHECKPOINT = REPO_ROOT / ".calibration-cache/checkpoints/t5-small-hotpotqa-silver/best_model"
OUTPUT = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b"
ARCHIVE = REPO_ROOT / "adaptive-rag/data.tar.gz"
SILVER_VARIANT = "flan_t5_xxl"
SILVER_PREFIX = "./classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xxl/silver"
SEED = 4812026
TARGET_MODEL_ID = "google/gemma-4-12B-it-qat-w4a16-ct"
K_VALUES = (1, 3, 5, 10)
WEIGHTINGS = ("uniform", "inverse_distance")
METRICS = ("euclidean", "cosine", "jensen_shannon")
EPSILON = 1e-6


class T5CalibrationError(RuntimeError):
    pass


def configure_target(model_name: str) -> None:
    """Select model-specific outcomes/output while sharing the frozen T5 features."""
    global OUTPUT, TARGET_MODEL_ID
    configure_model(model_name)
    if model_name == "gemma31b":
        OUTPUT = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b"
        TARGET_MODEL_ID = "google/gemma-4-31B-it-qat-w4a16-ct"
    else:
        OUTPUT = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b"
        TARGET_MODEL_ID = "google/gemma-4-12B-it-qat-w4a16-ct"


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)


def counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    values = Counter(str(row["answer"]) for row in rows)
    return {key: values.get(key, 0) for key in STRATEGIES}


def load_silver_data(manifests: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    frozen_ids = {str(row["question_id"]) for split in manifests.values() for row in split}
    frozen_text = {str(row["question_text"]).strip().casefold() for split in manifests.values() for row in split}
    released: list[dict[str, Any]] = []
    upstream_counts: dict[str, Any] = {}
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        for part in ("train", "valid"):
            member = archive.extractfile(f"{SILVER_PREFIX}/{part}.json")
            if member is None:
                raise T5CalibrationError(f"missing released silver {part}")
            all_rows = json.load(member)
            hotpot = [row for row in all_rows if row.get("dataset_name") == "hotpotqa"]
            upstream_counts[part] = {"records": len(hotpot), "labels": counts(hotpot)}
            for row in hotpot:
                released.append({
                    "id": str(row["id"]),
                    "question": str(row["question"]),
                    "answer": str(row["answer"]),
                    "total_answer": list(row.get("total_answer", [])),
                    "upstream_part": part,
                })
    if any(row["answer"] not in STRATEGIES for row in released):
        raise T5CalibrationError("unexpected silver label")
    if len({row["id"] for row in released}) != len(released) or len({row["question"].strip().casefold() for row in released}) != len(released):
        raise T5CalibrationError("duplicate released HotpotQA silver record")
    excluded = [row for row in released if row["id"] in frozen_ids or row["question"].strip().casefold() in frozen_text]
    eligible = [row for row in released if row not in excluded]
    if {row["id"] for row in eligible} & frozen_ids or {row["question"].strip().casefold() for row in eligible} & frozen_text:
        raise T5CalibrationError("frozen leakage remains after exclusion")
    eligible.sort(key=lambda row: row["id"])
    train, valid = train_test_split(
        eligible,
        test_size=0.20,
        random_state=SEED,
        shuffle=True,
        stratify=[row["answer"] for row in eligible],
    )
    train, valid = sorted(train, key=lambda row: row["id"]), sorted(valid, key=lambda row: row["id"])
    if {row["id"] for row in train} & {row["id"] for row in valid}:
        raise T5CalibrationError("classifier train/validation overlap")
    audit = {
        "source_archive": str(ARCHIVE.relative_to(REPO_ROOT)),
        "source_archive_sha256": sha256(ARCHIVE),
        "upstream_repository": "starsuzi/Adaptive-RAG",
        "upstream_silver_variant": SILVER_VARIANT,
        "label_definition": {"A": "zero retrieval", "B": "single-step retrieval", "C": "multi-step retrieval"},
        "released_hotpotqa_records": len(released),
        "released_counts": counts(released),
        "upstream_parts": upstream_counts,
        "ambiguous_multi_success_records": sum(len(row["total_answer"]) > 1 for row in released),
        "excluded_frozen_records": len(excluded),
        "excluded_frozen_ids": sorted(row["id"] for row in excluded),
        "eligible_records": len(eligible),
        "eligible_counts": counts(eligible),
        "duplicate_ids": 0,
        "duplicate_normalized_questions": 0,
        "classifier_split_seed": SEED,
        "classifier_train_records": len(train),
        "classifier_train_counts": counts(train),
        "classifier_validation_records": len(valid),
        "classifier_validation_counts": counts(valid),
        "frozen_overlap_after_exclusion_ids": 0,
        "frozen_overlap_after_exclusion_text": 0,
        "router_validation_used_for_training": False,
    }
    return train, valid, audit


class SilverDataset(Dataset):
    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        self.rows = list(rows)
    def __len__(self) -> int:
        return len(self.rows)
    def __getitem__(self, index: int) -> Mapping[str, Any]:
        return self.rows[index]


def make_collator(tokenizer: Any, max_length: int):
    def collate(rows: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = tokenizer([str(row["question"]) for row in rows], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        targets = tokenizer(text_target=[str(row["answer"]) for row in rows], padding=True, return_tensors="pt")["input_ids"]
        targets[targets == tokenizer.pad_token_id] = -100
        encoded["labels"] = targets
        return encoded
    return collate


@torch.inference_mode()
def score_probabilities(model: Any, tokenizer: Any, questions: Sequence[str], batch_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    all_scores: list[np.ndarray] = []
    candidate_ids = [tokenizer(label, add_special_tokens=True)["input_ids"] for label in STRATEGIES]
    if len({tuple(ids) for ids in candidate_ids}) != 3 or len({len(ids) for ids in candidate_ids}) != 1:
        raise T5CalibrationError(f"candidate label tokenization is not uniform/distinct: {candidate_ids}")
    target = torch.tensor(candidate_ids, dtype=torch.long)
    started = time.perf_counter()
    for start in range(0, len(questions), batch_size):
        batch = list(questions[start : start + batch_size])
        encoded = tokenizer(batch, padding=True, truncation=True, max_length=384, return_tensors="pt")
        n = len(batch)
        labels = target.repeat(n, 1)
        outputs = model(
            input_ids=encoded["input_ids"].repeat_interleave(3, dim=0),
            attention_mask=encoded["attention_mask"].repeat_interleave(3, dim=0),
            labels=labels,
        )
        logp = torch.log_softmax(outputs.logits, dim=-1)
        gathered = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum(dim=1).reshape(n, 3)
        all_scores.append(gathered.cpu().numpy().astype(np.float64))
    elapsed = time.perf_counter() - started
    scores = np.concatenate(all_scores, axis=0)
    shifted = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(shifted); probs /= probs.sum(axis=1, keepdims=True)
    return scores, validate_probabilities(probs, len(questions)), elapsed


def classification_metrics(labels: Sequence[str], probs: np.ndarray) -> dict[str, Any]:
    pred = np.asarray(STRATEGIES)[np.argmax(probs, axis=1)].tolist()
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, labels=list(STRATEGIES), average="macro", zero_division=0)),
        "per_class_f1": {label: float(value) for label, value in zip(STRATEGIES, f1_score(labels, pred, labels=list(STRATEGIES), average=None, zero_division=0))},
        "confusion_matrix_labels": list(STRATEGIES),
        "confusion_matrix": confusion_matrix(labels, pred, labels=list(STRATEGIES)).tolist(),
        "prediction_counts": dict(Counter(pred)),
    }


def benchmark_steps(train: Sequence[Mapping[str, Any]], tokenizer: Any, steps: int, batch_size: int, max_length: int) -> dict[str, Any]:
    seed_everything()
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CACHE, local_files_only=True)
    loader = DataLoader(SilverDataset(train), batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED), collate_fn=make_collator(tokenizer, max_length))
    iterator = iter(loader); optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    started = time.perf_counter(); losses = []
    model.train()
    for _ in range(steps):
        try: batch = next(iterator)
        except StopIteration: iterator = iter(loader); batch = next(iterator)
        optimizer.zero_grad(set_to_none=True); loss = model(**batch).loss; loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
    elapsed = time.perf_counter() - started
    del model, optimizer
    return {"steps": steps, "seconds": elapsed, "seconds_per_step": elapsed / steps, "first_loss": losses[0], "last_loss": losses[-1]}


def train_classifier(train: Sequence[Mapping[str, Any]], valid: Sequence[Mapping[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CACHE, local_files_only=True)
    benchmark = benchmark_steps(train, tokenizer, args.benchmark_steps, args.batch_size, args.max_length)
    seed_everything()
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_CACHE, local_files_only=True)
    loader = DataLoader(SilverDataset(train), batch_size=args.batch_size, shuffle=True, generator=torch.Generator().manual_seed(SEED), collate_fn=make_collator(tokenizer, args.max_length))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    history: list[dict[str, Any]] = []; best = (-1.0, -1.0); best_epoch = None
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train(); losses = []
        for batch in loader:
            optimizer.zero_grad(set_to_none=True); loss = model(**batch).loss; loss.backward(); optimizer.step(); losses.append(float(loss.detach()))
        _, probs, eval_seconds = score_probabilities(model, tokenizer, [row["question"] for row in valid], args.eval_batch_size)
        metrics = classification_metrics([row["answer"] for row in valid], probs)
        row = {"epoch": epoch, "mean_train_loss": float(np.mean(losses)), "validation_scoring_seconds": eval_seconds, **metrics}
        history.append(row)
        key = (metrics["accuracy"], metrics["macro_f1"])
        if key > best:
            best = key; best_epoch = epoch
            if CHECKPOINT.parent.exists(): CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            if CHECKPOINT.exists(): shutil.rmtree(CHECKPOINT)
            CHECKPOINT.mkdir(parents=True)
            model.save_pretrained(CHECKPOINT, safe_serialization=True); tokenizer.save_pretrained(CHECKPOINT)
    duration = time.perf_counter() - started
    if best_epoch is None: raise T5CalibrationError("no classifier checkpoint selected")
    selected = history[best_epoch - 1]
    result = {
        "status": "COMPLETE",
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "device": "cpu",
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "max_input_length": args.max_length,
        "benchmark": benchmark,
        "training_duration_seconds": duration,
        "history": history,
        "selected_epoch": best_epoch,
        "selection_criterion": "classifier-validation accuracy, then macro F1",
        "selected_validation_metrics": selected,
        "checkpoint_path_ignored": str(CHECKPOINT.relative_to(REPO_ROOT)),
    }
    atomic_json(OUTPUT / "training_metrics.json", result)
    return result


def outcome_row(question: Mapping[str, Any], strategy: str, actual: Mapping[str, Mapping[str, Any]], method: str, extras: Mapping[str, Any]) -> dict[str, Any]:
    selected = actual[strategy]; scores = {s: float(actual[s]["f1"]) for s in STRATEGIES}; best = max(scores.values())
    oracle = [s for s in STRATEGIES if np.isclose(scores[s], best, atol=1e-12)]
    return {
        "question_id": str(question["question_id"]), "model_id": TARGET_MODEL_ID, "method": method,
        "selected_strategy": strategy, "realized_answer_f1": float(selected["f1"]), "realized_em": float(selected["exact_match"]),
        "oracle_strategies": oracle, "oracle_agreement": strategy in oracle, "routing_regret": best - float(selected["f1"]),
        "retrieval_calls": int(selected["retrieval_calls"]), "llm_calls": int(selected["llm_api_calls"]),
        "input_tokens": selected.get("input_tokens"), "output_tokens": selected.get("output_tokens"), "total_tokens": selected.get("total_tokens"),
        "recorded_strategy_latency_seconds": float(selected["latency_seconds"]), **dict(extras),
    }


def summarize(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows); dist = Counter(row["selected_strategy"] for row in rows)
    return {
        "questions": n, "mean_f1": float(np.mean([r["realized_answer_f1"] for r in rows])), "mean_em": float(np.mean([r["realized_em"] for r in rows])),
        "selection_counts": {s: dist.get(s, 0) for s in STRATEGIES}, "selection_percent": {s: 100 * dist.get(s, 0) / n for s in STRATEGIES},
        "oracle_agreement": float(np.mean([r["oracle_agreement"] for r in rows])), "mean_routing_regret": float(np.mean([r["routing_regret"] for r in rows])),
        "mean_retrieval_calls": float(np.mean([r["retrieval_calls"] for r in rows])), "mean_llm_calls": float(np.mean([r["llm_calls"] for r in rows])),
        "mean_input_tokens": float(np.mean([r["input_tokens"] for r in rows])), "mean_output_tokens": float(np.mean([r["output_tokens"] for r in rows])),
        "mean_total_tokens": float(np.mean([r["total_tokens"] for r in rows])), "mean_recorded_strategy_latency_seconds": float(np.mean([r["recorded_strategy_latency_seconds"] for r in rows])),
    }


def route_knn(split: str, config: ProbabilityKNNConfig, manifests: Mapping[str, Sequence[Mapping[str, Any]]], records: Mapping[str, Mapping[str, Mapping[str, Any]]], vectors: Mapping[str, np.ndarray], memory_ids: Sequence[str], gain_b: np.ndarray, gain_c: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for q, vector in zip(manifests[split], vectors[split]):
        pred = predict_probability_gains(vector, vectors["calibration"], memory_ids, gain_b, gain_c, config)
        chosen = pred.selected_strategy
        rows.append(outcome_row(q, chosen, records[str(q["question_id"])], "T5-Small Probability-KNN", {
            "config_id": config.config_id, "predicted_gain_A": 0.0, "predicted_gain_B": pred.predicted_gain_B, "predicted_gain_C": pred.predicted_gain_C,
            "nearest_neighbor_ids": list(pred.neighbor_ids), "neighbor_distances": list(pred.neighbor_distances), "normalized_neighbor_weights": list(pred.normalized_weights),
            "realized_gain_vs_A": float(records[str(q["question_id"])][chosen]["f1"]) - float(records[str(q["question_id"])]["A"]["f1"]),
        }))
    return rows


def config_order(config: ProbabilityKNNConfig) -> tuple[int, int, int]:
    return (METRICS.index(config.metric), WEIGHTINGS.index(config.weighting), config.k)


def choose_config(candidates: Sequence[tuple[ProbabilityKNNConfig, Mapping[str, Any]]]) -> ProbabilityKNNConfig:
    top = max(s["mean_f1"] for _, s in candidates); tied = [(c, s) for c, s in candidates if top - s["mean_f1"] <= 1e-12]
    low = min(s["mean_retrieval_calls"] for _, s in tied); tied = [(c, s) for c, s in tied if s["mean_retrieval_calls"] - low <= 1e-12]
    return min((c for c, _ in tied), key=config_order)


def paired_bootstrap(method_rows: Mapping[str, Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED); names = list(method_rows); n = len(next(iter(method_rows.values())))
    arrays = {name: np.asarray([r["realized_answer_f1"] for r in rows]) for name, rows in method_rows.items()}
    index = rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n)); output = {}
    primary = ("T5-Small Direct Router", "T5-Small Probability-KNN", "MiniLM-KNN")
    for left in primary:
        for right in names:
            if left == right: continue
            diff = arrays[left] - arrays[right]; estimates = diff[index].mean(1)
            output[f"{left} minus {right}"] = {"mean_difference": float(diff.mean()), "ci95_percentile": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))]}
    return {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "method": "paired question-level percentile bootstrap", "comparisons": output}


def evaluate(args: argparse.Namespace, manifests: Mapping[str, Sequence[Mapping[str, Any]]], records: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    if not CHECKPOINT.exists(): raise T5CalibrationError("trained checkpoint missing; run train first")
    vectors: dict[str, np.ndarray] = {}; scoring: dict[str, Any] = {}
    if args.reuse_probabilities:
        source = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b"
        for split, expected in (("calibration", 50), ("validation", 25), ("test", 150)):
            probability_path = source / f"{split}_probabilities.npy"
            index_path = source / f"{split}_probabilities.jsonl"
            probs = validate_probabilities(np.load(probability_path, allow_pickle=False), expected_rows=expected)
            indexed = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            expected_ids = [str(row["question_id"]) for row in manifests[split]]
            if [str(row["question_id"]) for row in indexed] != expected_ids:
                raise T5CalibrationError(f"cached T5 {split} IDs differ from frozen manifest")
            vectors[split] = probs
            np.save(OUTPUT / f"{split}_probabilities.npy", probs.astype(np.float32), allow_pickle=False)
            atomic_jsonl(OUTPUT / f"{split}_probabilities.jsonl", indexed)
            scoring[split] = {
                "questions": expected,
                "source": "reused frozen question-only probability features",
                "source_path": str(probability_path.relative_to(REPO_ROOT)),
                "source_sha256": sha256(probability_path),
                "seconds_per_question": None,
                "repeat_max_abs_probability_difference": 0.0,
            }
    else:
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True); model = AutoModelForSeq2SeqLM.from_pretrained(CHECKPOINT, local_files_only=True)
        for split, expected in (("calibration", 50), ("validation", 25), ("test", 150)):
            questions = [str(row["question_text"]) for row in manifests[split]]
            scores, probs, elapsed = score_probabilities(model, tokenizer, questions, args.eval_batch_size)
            scores2, probs2, elapsed2 = score_probabilities(model, tokenizer, questions, args.eval_batch_size)
            maxdiff = float(np.max(np.abs(probs - probs2)))
            if maxdiff > 1e-10: raise T5CalibrationError(f"nondeterministic probabilities for {split}: {maxdiff}")
            vectors[split] = probs
            np.save(OUTPUT / f"{split}_probabilities.npy", probs.astype(np.float32), allow_pickle=False)
            atomic_jsonl(OUTPUT / f"{split}_probabilities.jsonl", ({"question_id": q["question_id"], "split": split, "log_likelihood_A": float(score[0]), "log_likelihood_B": float(score[1]), "log_likelihood_C": float(score[2]), "p_A": float(p[0]), "p_B": float(p[1]), "p_C": float(p[2]), "direct_strategy": STRATEGIES[int(np.argmax(p))]} for q, score, p in zip(manifests[split], scores, probs)))
            scoring[split] = {"questions": expected, "first_seconds": elapsed, "repeat_seconds": elapsed2, "seconds_per_question": elapsed / expected, "repeat_max_abs_probability_difference": maxdiff}
    # Direct router: prediction is determined solely from question probability vectors.
    direct = [outcome_row(q, STRATEGIES[int(np.argmax(p))], records[str(q["question_id"])], "T5-Small Direct Router", {"p_A": float(p[0]), "p_B": float(p[1]), "p_C": float(p[2])}) for q, p in zip(manifests["test"], vectors["test"])]
    atomic_jsonl(OUTPUT / "direct_test_predictions.jsonl", direct); direct_summary = summarize(direct)
    memory_ids = [str(q["question_id"]) for q in manifests["calibration"]]
    gain_b, gain_c, memory = [], [], []
    for q, p in zip(manifests["calibration"], vectors["calibration"]):
        qid = str(q["question_id"]); gb, gc = observed_gains(*(float(records[qid][s]["f1"]) for s in STRATEGIES)); gain_b.append(gb); gain_c.append(gc)
        memory.append({"question_id": qid, "p_A": float(p[0]), "p_B": float(p[1]), "p_C": float(p[2]), "f1_A": records[qid]["A"]["f1"], "f1_B": records[qid]["B"]["f1"], "f1_C": records[qid]["C"]["f1"], "gain_B": gb, "gain_C": gc, "model_id": TARGET_MODEL_ID})
    atomic_jsonl(OUTPUT / "calibration_memory.jsonl", memory); gain_b = np.asarray(gain_b); gain_c = np.asarray(gain_c)
    candidate_results = []; search_rows = []; validation_predictions = {}
    for metric in METRICS:
        for k in K_VALUES:
            for weighting in WEIGHTINGS:
                config = ProbabilityKNNConfig(k, weighting, metric, EPSILON); preds = route_knn("validation", config, manifests, records, vectors, memory_ids, gain_b, gain_c); summary = summarize(preds)
                candidate_results.append((config, summary)); validation_predictions[config.config_id] = preds
                search_rows.append({"config_id": config.config_id, **asdict(config), **summary, "selected_A": summary["selection_counts"]["A"], "selected_B": summary["selection_counts"]["B"], "selected_C": summary["selection_counts"]["C"]})
    selected = choose_config(candidate_results)
    atomic_csv(OUTPUT / "validation_hyperparameter_search.csv", search_rows, list(search_rows[0])); atomic_jsonl(OUTPUT / "validation_predictions.jsonl", validation_predictions[selected.config_id])
    atomic_json(OUTPUT / "selected_config.json", {**asdict(selected), "config_id": selected.config_id, "selection_split": "validation", "selection_questions": 25, "primary_criterion": "highest mean validation answer F1", "tie_breakers": ["lower validation retrieval calls", "euclidean then cosine then Jensen-Shannon", "uniform then inverse-distance", "smaller K"], "strategy_tie_order": list(STRATEGIES)})
    knn_started = time.perf_counter()
    probability = route_knn("test", selected, manifests, records, vectors, memory_ids, gain_b, gain_c)
    knn_seconds = time.perf_counter() - knn_started
    atomic_jsonl(OUTPUT / "test_predictions.jsonl", probability); probability_summary = summarize(probability)
    # Consolidate cached baselines and the existing validation-selected MiniLM router.
    baseline_rows = {}
    for strategy in STRATEGIES:
        baseline_rows[f"Always {strategy}"] = [outcome_row(q, strategy, records[str(q["question_id"])], f"Always {strategy}", {}) for q in manifests["test"]]
    minilm_dir = "minilm_gemma31b" if args.model == "gemma31b" else "minilm_gemma12b"
    minilm = [json.loads(line) for line in (REPO_ROOT / "research/results/calibration" / minilm_dir / "test_predictions.jsonl").read_text().splitlines() if line.strip()]
    minilm_rows = [{**row, "method": "MiniLM-KNN"} for row in minilm]
    all_methods = {**baseline_rows, "MiniLM-KNN": minilm_rows, "T5-Small Direct Router": direct, "T5-Small Probability-KNN": probability}
    comparison = []
    for name, rows in all_methods.items(): comparison.append({"method": name, **summarize(rows)})
    atomic_csv(OUTPUT / "test_comparison.csv", comparison, list(comparison[0])); bootstrap = paired_bootstrap(all_methods); atomic_json(OUTPUT / "bootstrap_results.json", bootstrap)
    result = {"status": "COMPLETE", "probability_scoring": scoring, "router_overhead": {"device": "cpu", "t5_probability_seconds_per_test_question": scoring["test"]["seconds_per_question"], "probability_knn_total_seconds_for_150": knn_seconds, "probability_knn_seconds_per_question": knn_seconds / 150, "note": "Router-only local timing; cached selected-strategy execution latency is reported separately."}, "direct_router": direct_summary, "selected_probability_knn": {"config": {**asdict(selected), "config_id": selected.config_id}, "validation": next(s for c, s in candidate_results if c == selected), "test": probability_summary}, "comparison": comparison, "bootstrap": bootstrap}
    atomic_json(OUTPUT / "test_summary_metrics.json", result); return result


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--mode", choices=("train", "evaluate", "all"), default="all"); parser.add_argument("--model", choices=("gemma12b", "gemma31b"), default="gemma12b"); parser.add_argument("--reuse-probabilities", action="store_true", help="Reuse the frozen 225 question-only T5 vectors without model execution."); parser.add_argument("--epochs", type=int, default=8); parser.add_argument("--batch-size", type=int, default=8); parser.add_argument("--eval-batch-size", type=int, default=16); parser.add_argument("--learning-rate", type=float, default=3e-4); parser.add_argument("--max-length", type=int, default=384); parser.add_argument("--benchmark-steps", type=int, default=20); args = parser.parse_args()
    configure_target(args.model)
    if args.model == "gemma31b" and args.mode in {"train", "all"}:
        raise T5CalibrationError("Gemma 31B adaptation reuses the frozen classifier; training is disabled")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if not MODEL_CACHE.exists(): raise T5CalibrationError(f"base model cache missing: {MODEL_CACHE}")
    manifests, records, source_hashes = load_and_validate_data(); train, valid, audit = load_silver_data(manifests)
    atomic_json(OUTPUT / "silver_data_audit.json", audit); atomic_json(OUTPUT / "classifier_split_ids.json", {"train": [r["id"] for r in train], "validation": [r["id"] for r in valid]})
    source_before = {"archive": sha256(ARCHIVE), **source_hashes}
    training = None
    if args.mode in {"train", "all"}: training = train_classifier(train, valid, args)
    evaluation = None
    if args.mode in {"evaluate", "all"}: evaluation = evaluate(args, manifests, records)
    source_after = {"archive": sha256(ARCHIVE), **load_and_validate_data()[2]}
    if source_before != source_after: raise T5CalibrationError("source artifact changed during run")
    training_provenance = training
    if training_provenance is None and (OUTPUT / "training_metrics.json").exists():
        training_provenance = json.loads((OUTPUT / "training_metrics.json").read_text())
    atomic_json(OUTPUT / "provenance.json", {"base_model": BASE_MODEL, "base_revision": BASE_REVISION, "silver_variant": SILVER_VARIANT, "target_model_id": TARGET_MODEL_ID, "python": sys.version.split()[0], "torch": torch.__version__, "transformers": __import__("transformers").__version__, "sentencepiece": __import__("sentencepiece").__version__, "platform": platform.platform(), "device": "cpu", "source_sha256": source_before, "source_sha256_after": source_after, "training": training_provenance, "evaluation_status": evaluation and evaluation["status"]})
    print(json.dumps({"training": training and training["selected_validation_metrics"], "evaluation": evaluation and {"direct": evaluation["direct_router"], "probability_knn": evaluation["selected_probability_knn"]}}, indent=2)); return 0


if __name__ == "__main__":
    raise SystemExit(main())
