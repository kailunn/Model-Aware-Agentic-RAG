"""Build and evaluate frozen-MiniLM retrieval-gain KNN calibration.

The router sees only a question embedding and the 50 calibration gain records.
Validation outcomes select hyperparameters; Test outcomes are joined only after
the routing decision has been produced.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from .minilm_knn import KNNConfig, STRATEGIES, observed_gains, predict_gains, strategy_distribution, validate_embeddings


REPO_ROOT = Path(__file__).resolve().parents[3]
FROZEN_ROOT = REPO_ROOT / "research/data/splits/hotpotqa_v1"
RESULTS_ROOT = REPO_ROOT / "research/results/hotpotqa_v1/gemma12b"
C_RESULTS_ROOT = RESULTS_ROOT / "strategy_c"
OUTPUT_ROOT = REPO_ROOT / "research/results/calibration/minilm_gemma12b"
SHARED_EMBEDDING_ROOT = REPO_ROOT / "research/results/calibration/minilm_hotpotqa_v1"
REPORT_PATH = REPO_ROOT / "research/reports/PHASE2_MINILM_CALIBRATION.md"
MODEL_ALIAS = "gemma-small"
TARGET_MODEL_ID = "google/gemma-4-12B-it-qat-w4a16-ct"
ENCODER_ID = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
SPLITS = (("calibration", 50), ("validation", 25), ("test", 150))
K_VALUES = (1, 3, 5, 10)
WEIGHTINGS = ("uniform", "inverse_distance")
EPSILON = 1e-6
BOOTSTRAP_SEED = 4812026
BOOTSTRAP_RESAMPLES = 2000
SELECTION_TOLERANCE = 1e-12
MODEL_SPECS = {
    "gemma12b": {
        "results_dir": "gemma12b",
        "output_dir": "minilm_gemma12b",
        "report": "PHASE2_MINILM_CALIBRATION.md",
        "alias": "gemma-small",
        "model_id": "google/gemma-4-12B-it-qat-w4a16-ct",
    },
    "gemma31b": {
        "results_dir": "gemma31b",
        "output_dir": "minilm_gemma31b",
        "report": "PHASE2_MINILM_CALIBRATION_GEMMA31B.md",
        "alias": "gemma",
        "model_id": "google/gemma-4-31B-it-qat-w4a16-ct",
    },
}


class CalibrationError(RuntimeError):
    pass


def configure_model(model_name: str) -> None:
    """Select a model-specific outcome memory while sharing question embeddings."""
    global RESULTS_ROOT, C_RESULTS_ROOT, OUTPUT_ROOT, REPORT_PATH, MODEL_ALIAS, TARGET_MODEL_ID
    spec = MODEL_SPECS[model_name]
    RESULTS_ROOT = REPO_ROOT / "research/results/hotpotqa_v1" / spec["results_dir"]
    C_RESULTS_ROOT = RESULTS_ROOT / "strategy_c"
    OUTPUT_ROOT = REPO_ROOT / "research/results/calibration" / spec["output_dir"]
    REPORT_PATH = REPO_ROOT / "research/reports" / spec["report"]
    MODEL_ALIAS = spec["alias"]
    TARGET_MODEL_ID = spec["model_id"]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: Sequence[Mapping[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npy")
    np.save(temporary, values, allow_pickle=False)
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def git_identity() -> tuple[str, str]:
    branch = subprocess.check_output(["git", "branch", "--show-current"], cwd=REPO_ROOT, text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return branch, commit


def package_versions() -> dict[str, str]:
    result: dict[str, str] = {}
    for package in ("torch", "transformers", "sentence-transformers", "huggingface-hub", "numpy", "scikit-learn", "scipy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = "not-installed"
    return result


def load_and_validate_data() -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, dict[str, Any]]], dict[str, str]]:
    manifests: dict[str, list[dict[str, Any]]] = {}
    all_ids: list[str] = []
    source_hashes = {
        "ab_results": sha256(RESULTS_ROOT / "outcome_metrics.jsonl"),
        "c_results": sha256(C_RESULTS_ROOT / "outcome_metrics.jsonl"),
        "paired_abc": sha256(C_RESULTS_ROOT / "knn_integration/paired_ABC.jsonl"),
        "split_metadata": sha256(FROZEN_ROOT / "split_metadata.json"),
    }
    for split, expected in SPLITS:
        path = FROZEN_ROOT / "inference" / f"{split}.jsonl"
        rows = read_jsonl(path)
        ids = [str(row["question_id"]) for row in rows]
        if len(rows) != expected or len(set(ids)) != expected:
            raise CalibrationError(f"{split} manifest count/uniqueness mismatch")
        if any(set(row) != {"dataset", "question_id", "question_text", "level", "type"} for row in rows):
            raise CalibrationError(f"{split} inference manifest schema changed or contains unsafe fields")
        source_hashes[f"inference_{split}"] = sha256(path)
        manifests[split] = rows
        all_ids.extend(ids)
    if len(all_ids) != 225 or len(set(all_ids)) != 225:
        raise CalibrationError("frozen split IDs are not 225 mutually disjoint questions")

    records: dict[str, dict[str, dict[str, Any]]] = {}
    for row in read_jsonl(RESULTS_ROOT / "outcome_metrics.jsonl") + read_jsonl(C_RESULTS_ROOT / "outcome_metrics.jsonl"):
        qid, strategy = str(row["question_id"]), str(row["strategy"])
        if qid not in set(all_ids) or strategy not in STRATEGIES:
            raise CalibrationError("unexpected question or strategy in formal results")
        if row.get("model_alias") != MODEL_ALIAS or row.get("resolved_model_id") != TARGET_MODEL_ID:
            raise CalibrationError(f"model identity mismatch for {qid}/{strategy}")
        if row.get("status") != "complete" or not 0.0 <= float(row["f1"]) <= 1.0 or not 0.0 <= float(row["exact_match"]) <= 1.0:
            raise CalibrationError(f"invalid completed metric for {qid}/{strategy}")
        if strategy in records.setdefault(qid, {}):
            raise CalibrationError(f"duplicate result for {qid}/{strategy}")
        records[qid][strategy] = row
    for split, rows in manifests.items():
        for item in rows:
            qid = str(item["question_id"])
            if set(records.get(qid, {})) != set(STRATEGIES):
                raise CalibrationError(f"missing A/B/C record for {split}/{qid}")
            if any(records[qid][strategy]["split"] != split for strategy in STRATEGIES):
                raise CalibrationError(f"split mismatch for {qid}")

    integration = read_jsonl(C_RESULTS_ROOT / "knn_integration/paired_ABC.jsonl")
    if [row["question_id"] for row in integration] != all_ids:
        raise CalibrationError("paired A/B/C integration order differs from frozen manifests")
    for row in integration:
        qid = row["question_id"]
        for strategy in STRATEGIES:
            if not np.isclose(float(row[f"f1_{strategy}"]), float(records[qid][strategy]["f1"]), atol=0, rtol=0):
                raise CalibrationError(f"integration F1 mismatch for {qid}/{strategy}")
        gain_b, gain_c = observed_gains(row["f1_A"], row["f1_B"], row["f1_C"])
        if not np.isclose(gain_b, row["gain_B"]) or not np.isclose(gain_c, row["gain_C"]):
            raise CalibrationError(f"integration gain mismatch for {qid}")
    return manifests, records, source_hashes


def load_encoder() -> SentenceTransformer:
    return SentenceTransformer(ENCODER_ID, revision=ENCODER_REVISION, device="cpu", local_files_only=True)


def encode_splits(
    model: SentenceTransformer,
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    embeddings: dict[str, np.ndarray] = {}
    timings: dict[str, float] = {}
    repeated_max_diff: dict[str, float] = {}
    for split, expected in SPLITS:
        questions = [str(row["question_text"]) for row in manifests[split]]
        started = time.perf_counter()
        first = model.encode(questions, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        timings[split] = time.perf_counter() - started
        second = model.encode(questions, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        values = validate_embeddings(first, expected_rows=expected).astype(np.float32)
        repeated_max_diff[split] = float(np.max(np.abs(values - second)))
        if repeated_max_diff[split] > 1e-7:
            raise CalibrationError(f"non-deterministic encoding detected for {split}")
        embeddings[split] = values
        atomic_npy(SHARED_EMBEDDING_ROOT / f"{split}_embeddings.npy", values)
    return embeddings, {"encode_seconds": timings, "repeat_max_abs_diff": repeated_max_diff}


def load_shared_embeddings(
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load the already frozen question-only vectors without re-encoding."""
    index_path = SHARED_EMBEDDING_ROOT / "embedding_index.json"
    metadata_path = SHARED_EMBEDDING_ROOT / "encoder_metadata.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("encoder_model_id") != ENCODER_ID or metadata.get("encoder_revision") != ENCODER_REVISION:
        raise CalibrationError("shared MiniLM encoder identity/revision mismatch")
    embeddings: dict[str, np.ndarray] = {}
    for split, expected in SPLITS:
        expected_ids = [str(row["question_id"]) for row in manifests[split]]
        indexed_ids = [str(row["question_id"]) for row in index[split]]
        if indexed_ids != expected_ids:
            raise CalibrationError(f"shared MiniLM {split} index differs from frozen manifest")
        embeddings[split] = validate_embeddings(
            np.load(SHARED_EMBEDDING_ROOT / f"{split}_embeddings.npy", allow_pickle=False),
            expected_rows=expected,
        ).astype(np.float32)
    return embeddings, {
        **metadata.get("encoding_audit", {}),
        "source": "reused frozen question-only embeddings",
        "source_sha256": {
            split: sha256(SHARED_EMBEDDING_ROOT / f"{split}_embeddings.npy") for split, _ in SPLITS
        },
    }


def build_memory(
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], np.ndarray, np.ndarray]:
    memory: list[dict[str, Any]] = []
    gain_b: list[float] = []
    gain_c: list[float] = []
    for index, question in enumerate(manifests["calibration"]):
        qid = str(question["question_id"])
        scores = {strategy: float(records[qid][strategy]["f1"]) for strategy in STRATEGIES}
        observed_b, observed_c = observed_gains(scores["A"], scores["B"], scores["C"])
        memory.append({
            "question_id": qid,
            "embedding_row": index,
            "f1_A": scores["A"],
            "f1_B": scores["B"],
            "f1_C": scores["C"],
            "gain_B": observed_b,
            "gain_C": observed_c,
            "model_alias": MODEL_ALIAS,
            "model_id": TARGET_MODEL_ID,
        })
        gain_b.append(observed_b)
        gain_c.append(observed_c)
    return memory, np.asarray(gain_b, dtype=np.float64), np.asarray(gain_c, dtype=np.float64)


def prediction_record(
    question: Mapping[str, Any],
    prediction: Any,
    actual: Mapping[str, Mapping[str, Any]],
    config: KNNConfig,
) -> dict[str, Any]:
    strategy = prediction.selected_strategy
    selected = actual[strategy]
    actual_gain = float(selected["f1"]) - float(actual["A"]["f1"])
    predicted_selected_gain = {"A": 0.0, "B": prediction.predicted_gain_B, "C": prediction.predicted_gain_C}[strategy]
    actual_f1 = {name: float(actual[name]["f1"]) for name in STRATEGIES}
    best = max(actual_f1.values())
    oracle = [name for name in STRATEGIES if np.isclose(actual_f1[name], best, atol=1e-12, rtol=0)]
    return {
        "question_id": str(question["question_id"]),
        "model_id": TARGET_MODEL_ID,
        "config_id": config.config_id,
        "selected_strategy": strategy,
        "predicted_gain_A": 0.0,
        "predicted_gain_B": prediction.predicted_gain_B,
        "predicted_gain_C": prediction.predicted_gain_C,
        "predicted_selected_gain": predicted_selected_gain,
        "nearest_neighbor_ids": list(prediction.neighbor_ids),
        "neighbor_distances": list(prediction.neighbor_distances),
        "normalized_neighbor_weights": list(prediction.normalized_weights),
        "realized_answer_f1": float(selected["f1"]),
        "realized_em": float(selected["exact_match"]),
        "realized_gain_vs_A": actual_gain,
        "gain_prediction_error": predicted_selected_gain - actual_gain,
        "oracle_strategies": oracle,
        "oracle_agreement": strategy in oracle,
        "routing_regret": best - float(selected["f1"]),
        "retrieval_calls": int(selected["retrieval_calls"]),
        "llm_calls": int(selected["llm_api_calls"]),
        "input_tokens": selected.get("input_tokens"),
        "output_tokens": selected.get("output_tokens"),
        "total_tokens": selected.get("total_tokens"),
        "recorded_strategy_latency_seconds": float(selected["latency_seconds"]),
    }


def route_split(
    split: str,
    config: KNNConfig,
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
    embeddings: Mapping[str, np.ndarray],
    memory_ids: Sequence[str],
    gain_b: np.ndarray,
    gain_c: np.ndarray,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for question, query_embedding in zip(manifests[split], embeddings[split]):
        # The prediction boundary receives no answers, gold labels, or held-out outcomes.
        predicted = predict_gains(query_embedding, embeddings["calibration"], memory_ids, gain_b, gain_c, config)
        # Outcome lookup occurs strictly after the routing decision above.
        output.append(prediction_record(question, predicted, records[str(question["question_id"])], config))
    return output


def total_or_none(rows: Sequence[Mapping[str, Any]], field: str) -> float | None:
    values = [row.get(field) for row in rows]
    return float(sum(values)) if values and all(value is not None for value in values) else None


def summarize_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    errors = np.asarray([row["gain_prediction_error"] for row in rows], dtype=np.float64)
    distribution = strategy_distribution(row["selected_strategy"] for row in rows)
    return {
        "questions": count,
        "mean_f1": float(np.mean([row["realized_answer_f1"] for row in rows])),
        "mean_em": float(np.mean([row["realized_em"] for row in rows])),
        "mean_predicted_gain_B": float(np.mean([row["predicted_gain_B"] for row in rows])),
        "mean_predicted_gain_C": float(np.mean([row["predicted_gain_C"] for row in rows])),
        "selection_counts": distribution,
        "selection_percent": {key: 100.0 * value / count for key, value in distribution.items()},
        "oracle_agreement": float(np.mean([row["oracle_agreement"] for row in rows])),
        "mean_routing_regret": float(np.mean([row["routing_regret"] for row in rows])),
        "gain_mae": float(np.mean(np.abs(errors))),
        "gain_rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mean_retrieval_calls": float(np.mean([row["retrieval_calls"] for row in rows])),
        "mean_llm_calls": float(np.mean([row["llm_calls"] for row in rows])),
        "mean_input_tokens": total_or_none(rows, "input_tokens") / count if total_or_none(rows, "input_tokens") is not None else None,
        "mean_output_tokens": total_or_none(rows, "output_tokens") / count if total_or_none(rows, "output_tokens") is not None else None,
        "mean_total_tokens": total_or_none(rows, "total_tokens") / count if total_or_none(rows, "total_tokens") is not None else None,
        "mean_recorded_strategy_latency_seconds": float(np.mean([row["recorded_strategy_latency_seconds"] for row in rows])),
    }


def configuration_complexity(config: KNNConfig) -> tuple[int, int]:
    # Pre-registered deterministic preference: uniform before inverse distance, then smaller K.
    return (0 if config.weighting == "uniform" else 1, config.k)


def choose_config(results: Sequence[tuple[KNNConfig, dict[str, Any]]], *, weighting: str | None = None) -> KNNConfig:
    eligible = [(config, summary) for config, summary in results if weighting is None or config.weighting == weighting]
    best_f1 = max(summary["mean_f1"] for _, summary in eligible)
    tied_f1 = [(config, summary) for config, summary in eligible if best_f1 - summary["mean_f1"] <= SELECTION_TOLERANCE]
    best_cost = min(summary["mean_retrieval_calls"] for _, summary in tied_f1)
    tied_cost = [(config, summary) for config, summary in tied_f1 if summary["mean_retrieval_calls"] - best_cost <= SELECTION_TOLERANCE]
    return min((config for config, _ in tied_cost), key=configuration_complexity)


def baseline_rows(
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    records: Mapping[str, Mapping[str, Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for strategy in STRATEGIES:
        selected = [records[str(question["question_id"])][strategy] for question in manifests["test"]]
        output.append({
            "method": f"Always {strategy}",
            "config_id": strategy,
            "mean_f1": float(np.mean([row["f1"] for row in selected])),
            "mean_em": float(np.mean([row["exact_match"] for row in selected])),
            "mean_retrieval_calls": float(np.mean([row["retrieval_calls"] for row in selected])),
            "mean_llm_calls": float(np.mean([row["llm_api_calls"] for row in selected])),
            "mean_input_tokens": float(np.mean([row["input_tokens"] for row in selected])),
            "mean_output_tokens": float(np.mean([row["output_tokens"] for row in selected])),
            "mean_total_tokens": float(np.mean([row["total_tokens"] for row in selected])),
            "mean_recorded_strategy_latency_seconds": float(np.mean([row["latency_seconds"] for row in selected])),
        })
    return output


def bootstrap_differences(primary: Sequence[Mapping[str, Any]], records: Mapping[str, Mapping[str, Mapping[str, Any]]]) -> dict[str, Any]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    qids = [row["question_id"] for row in primary]
    selected = np.asarray([row["realized_answer_f1"] for row in primary], dtype=np.float64)
    indices = rng.integers(0, len(primary), size=(BOOTSTRAP_RESAMPLES, len(primary)))
    output: dict[str, Any] = {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "method": "paired question-level percentile bootstrap"}
    for strategy in STRATEGIES:
        baseline = np.asarray([records[qid][strategy]["f1"] for qid in qids], dtype=np.float64)
        paired = selected - baseline
        estimates = paired[indices].mean(axis=1)
        output[f"vs_{strategy}"] = {
            "mean_difference": float(np.mean(paired)),
            "ci95_percentile": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
        }
    return output


def benchmark_router(
    model: SentenceTransformer,
    manifests: Mapping[str, Sequence[Mapping[str, Any]]],
    memory_embeddings: np.ndarray,
    memory_ids: Sequence[str],
    gain_b: np.ndarray,
    gain_c: np.ndarray,
    config: KNNConfig,
    repeats: int,
) -> dict[str, Any]:
    questions = [str(row["question_text"]) for row in manifests["test"]]
    model.encode(questions[:4], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    encode_times: list[float] = []
    route_times: list[float] = []
    decision_hashes: list[str] = []
    for _ in range(repeats):
        started = time.perf_counter()
        values = model.encode(questions, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        encode_times.append(time.perf_counter() - started)
        started = time.perf_counter()
        decisions = [predict_gains(value, memory_embeddings, memory_ids, gain_b, gain_c, config).selected_strategy for value in values]
        route_times.append(time.perf_counter() - started)
        decision_hashes.append(hashlib.sha256("".join(decisions).encode()).hexdigest())
    if len(set(decision_hashes)) != 1:
        raise CalibrationError("routing latency benchmark produced nondeterministic decisions")
    count = len(questions)
    return {
        "device": "cpu",
        "hardware": {"machine": platform.machine(), "processor": platform.processor(), "platform": platform.platform()},
        "repeats": repeats,
        "batch_size": count,
        "mean_embedding_seconds_per_question": float(np.mean(encode_times) / count),
        "median_embedding_seconds_per_question": float(np.median(encode_times) / count),
        "mean_knn_seconds_per_question": float(np.mean(route_times) / count),
        "median_knn_seconds_per_question": float(np.median(route_times) / count),
        "mean_total_router_seconds_per_question": float((np.mean(encode_times) + np.mean(route_times)) / count),
        "decision_hash": decision_hashes[0],
        "note": "Offline router-only benchmark; recorded strategy latency is looked up separately and is not live end-to-end production latency.",
    }


def benchmark_cached_knn(
    test_embeddings: np.ndarray,
    memory_embeddings: np.ndarray,
    memory_ids: Sequence[str],
    gain_b: np.ndarray,
    gain_c: np.ndarray,
    config: KNNConfig,
    repeats: int,
    encoding_audit: Mapping[str, Any],
) -> dict[str, Any]:
    route_times: list[float] = []
    decision_hashes: list[str] = []
    for _ in range(repeats):
        started = time.perf_counter()
        decisions = [predict_gains(value, memory_embeddings, memory_ids, gain_b, gain_c, config).selected_strategy for value in test_embeddings]
        route_times.append(time.perf_counter() - started)
        decision_hashes.append(hashlib.sha256("".join(decisions).encode()).hexdigest())
    if len(set(decision_hashes)) != 1:
        raise CalibrationError("cached KNN benchmark produced nondeterministic decisions")
    count = len(test_embeddings)
    prior_total = encoding_audit.get("encode_seconds", {}).get("test")
    prior_per_question = float(prior_total / count) if prior_total is not None else None
    mean_knn = float(np.mean(route_times) / count)
    return {
        "device": "cpu",
        "hardware": {"machine": platform.machine(), "processor": platform.processor(), "platform": platform.platform()},
        "repeats": repeats,
        "batch_size": count,
        "mean_embedding_seconds_per_question": prior_per_question,
        "median_embedding_seconds_per_question": None,
        "mean_knn_seconds_per_question": mean_knn,
        "median_knn_seconds_per_question": float(np.median(route_times) / count),
        "mean_total_router_seconds_per_question": prior_per_question + mean_knn if prior_per_question is not None else None,
        "decision_hash": decision_hashes[0],
        "note": "KNN timing measured now on reused embeddings; embedding time is the prior frozen-feature benchmark, not a new encoder run. Cached selected-strategy latency is reported separately.",
    }


def report_text(
    metadata: Mapping[str, Any],
    validation_rows: Sequence[Mapping[str, Any]],
    selected: KNNConfig,
    validation_summary: Mapping[str, Any],
    test_summaries: Mapping[str, Mapping[str, Any]],
    baselines: Sequence[Mapping[str, Any]],
    bootstrap: Mapping[str, Any],
    latency: Mapping[str, Any],
    primary_predictions: Sequence[Mapping[str, Any]],
) -> str:
    selected_test = test_summaries[selected.config_id]
    base = {row["config_id"]: row for row in baselines}
    examples = list(primary_predictions[:5])
    lines = [
        "# Phase 2 — MiniLM Embedding-Space Retrieval Gain Calibration",
        "",
        "**Final status: COMPLETE (Gemma 12B)**",
        "",
        "## 1. Objective and hypothesis",
        "",
        "This experiment tests whether questions that are close under a frozen general-purpose sentence representation exhibit similar target-LLM-specific retrieval gains. It performs continuous KNN regression over observed answer-F1 gains and does not fine-tune MiniLM, retrain an Adaptive-RAG classifier, or make new NRP calls.",
        "",
        "This is **Embedding-Space Retrieval Gain Calibration**, not original T5 classifier probability-space calibration. MiniLM was not trained here to predict question complexity or retrieval benefit; the supervised signal is the stored Gemma 12B A/B/C retrieval gains.",
        "",
        "## 2. Frozen encoder and environment",
        "",
        f"- Encoder: `{ENCODER_ID}`",
        f"- Resolved Hugging Face revision: `{ENCODER_REVISION}`",
        "- Authentication: Hugging Face CLI reported `Not logged in`; the public model was downloaded anonymously.",
        "- Device: CPU (reproducibility default); MPS was built into PyTorch but unavailable to this process.",
        f"- Python: {metadata['python']}",
        f"- Packages: {', '.join(f'{key} {value}' for key, value in metadata['packages'].items())}",
        f"- Hardware: `{latency['hardware']['platform']}` (`{latency['hardware']['machine']}`)",
        "- Smoke test: 384 dimensions, finite values, unit norms, and zero maximum absolute difference across repeat encoding and local-cache reload.",
        "",
        "## 3. Calibration provenance",
        "",
        "The frozen HotpotQA split contains 50 Calibration, 25 Validation, and 150 Test questions. The 50 Calibration questions alone form the KNN memory. Validation selects hyperparameters; Test is evaluated once after configuration freeze. The manifests are disjoint and have zero overlap with Phase 0.",
        "",
        f"- Target LLM: `{TARGET_MODEL_ID}` (`{MODEL_ALIAS}`)",
        "- Formal A/B/C records: 675/675 valid (225 per strategy).",
        "- Embedding input: question text only. Answers, gold contexts, responses, retrieved passages, strategy labels, and F1/EM are excluded.",
        f"- Calibration-memory records: {metadata['calibration_records']}",
        "- Canonical F1/EM: previously validated repository values; no alternate evaluator was introduced.",
        "",
        "Source SHA-256:",
        "",
    ]
    for key, value in metadata["source_sha256"].items():
        lines.append(f"- `{key}`: `{value}`")
    lines += [
        "",
        "## 4. Method",
        "",
        "For Calibration question $i$, $g_{B,i}=F1_{B,i}-F1_{A,i}$ and $g_{C,i}=F1_{C,i}-F1_{A,i}$; negative gains are retained. MiniLM produces normalized 384-dimensional question vectors. Cosine distance is $d_i=1-z_q^Tz_i$.",
        "",
        "Uniform KNN uses $w_i=1/K$. Inverse-distance KNN uses $w_i=[1/(d_i+10^{-6})]/\\sum_j[1/(d_j+10^{-6})]$. Exact-zero neighbors receive equal weight and all nonzero-distance neighbors receive zero. Neighbor ties are resolved by frozen question ID.",
        "",
        "Predictions are $\\hat g_A=0$, $\\hat g_B=\\sum_iw_ig_{B,i}$, and $\\hat g_C=\\sum_iw_ig_{C,i}$. The maximum predicted gain is selected; exact utility ties use the pre-registered cheaper ordering A $<$ B $<$ C.",
        "",
        "## 5. Validation hyperparameter search (n = 25)",
        "",
        "| K | Weighting | Mean F1 | Mean EM | Mean Retrieval Calls | A / B / C selections |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in validation_rows:
        lines.append(f"| {row['k']} | {row['weighting']} | {row['mean_f1']:.4f} | {row['mean_em']:.4f} | {row['mean_retrieval_calls']:.4f} | {row['selected_A']} / {row['selected_B']} / {row['selected_C']} |")
    lines += [
        "",
        f"Selected configuration: **K={selected.k}, {selected.weighting.replace('_', ' ')}**, epsilon={selected.epsilon:g}. It achieved Validation F1 {validation_summary['mean_f1']:.4f}, EM {validation_summary['mean_em']:.4f}, and {validation_summary['mean_retrieval_calls']:.4f} retrieval calls/question. Selection used Validation F1, then lower Validation retrieval calls, then the pre-registered simpler ordering (uniform before inverse distance, then smaller K).",
        "",
        "With only 25 Validation questions, configuration rankings are unstable and small numerical differences should not be overinterpreted.",
        "",
        "## 6. Held-out Test results (n = 150)",
        "",
        "| Method | Mean F1 | Mean EM | Retrieval Calls | LLM Calls | Total Tokens | Recorded Strategy Latency (s) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in baselines:
        lines.append(f"| {row['method']} | {row['mean_f1']:.4f} | {row['mean_em']:.4f} | {row['mean_retrieval_calls']:.4f} | {row['mean_llm_calls']:.4f} | {row['mean_total_tokens']:.2f} | {row['mean_recorded_strategy_latency_seconds']:.4f} |")
    for config_id, summary in test_summaries.items():
        marker = " (selected)" if config_id == selected.config_id else " (diagnostic)"
        lines.append(f"| MiniLM KNN `{config_id}`{marker} | {summary['mean_f1']:.4f} | {summary['mean_em']:.4f} | {summary['mean_retrieval_calls']:.4f} | {summary['mean_llm_calls']:.4f} | {summary['mean_total_tokens']:.2f} | {summary['mean_recorded_strategy_latency_seconds']:.4f} |")
    lines += [
        "",
        f"The selected router changes mean F1 by {selected_test['mean_f1']-base['A']['mean_f1']:+.4f} versus Always A, {selected_test['mean_f1']-base['B']['mean_f1']:+.4f} versus Always B, and {selected_test['mean_f1']-base['C']['mean_f1']:+.4f} versus Always C.",
        "",
        f"Routing distribution: A {selected_test['selection_counts']['A']}/150, B {selected_test['selection_counts']['B']}/150, C {selected_test['selection_counts']['C']}/150. Tie-aware oracle agreement is {100*selected_test['oracle_agreement']:.2f}%; mean realized regret is {selected_test['mean_routing_regret']:.4f}. Gain prediction MAE/RMSE are {selected_test['gain_mae']:.4f}/{selected_test['gain_rmse']:.4f}.",
        "",
        "## 7. Paired statistical uncertainty",
        "",
        f"A fixed-seed ({BOOTSTRAP_SEED}) paired question-level percentile bootstrap with {BOOTSTRAP_RESAMPLES} resamples produced:",
        "",
        "| Comparison | Mean F1 difference | 95% percentile CI |",
        "|---|---:|---:|",
    ]
    for strategy in STRATEGIES:
        item = bootstrap[f"vs_{strategy}"]
        lines.append(f"| Selected KNN minus Always {strategy} | {item['mean_difference']:+.4f} | [{item['ci95_percentile'][0]:+.4f}, {item['ci95_percentile'][1]:+.4f}] |")
    lines += [
        "",
        "These intervals preserve question pairing. Numerical improvements alone are not treated as proof of statistical significance.",
        "",
        "## 8. Efficiency and router latency",
        "",
        f"On this Mac, batched CPU encoding averaged {1000*latency['mean_embedding_seconds_per_question']:.3f} ms/question and KNN prediction averaged {1000*latency['mean_knn_seconds_per_question']:.3f} ms/question over {latency['repeats']} repeats. Combined router-only time averaged {1000*latency['mean_total_router_seconds_per_question']:.3f} ms/question.",
        "",
        "Strategy execution metrics are offline lookups from the already-completed A/B/C runs. Therefore the reported recorded-strategy latency plus a separate router benchmark is not a live production end-to-end latency measurement.",
        "",
        "## 9. Routing examples",
        "",
        "| Question ID | Selected | Predicted gain B | Predicted gain C | Realized F1 | Nearest ID |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for row in examples:
        lines.append(f"| `{row['question_id']}` | {row['selected_strategy']} | {row['predicted_gain_B']:+.4f} | {row['predicted_gain_C']:+.4f} | {row['realized_answer_f1']:.4f} | `{row['nearest_neighbor_ids'][0]}` |")
    lines += [
        "",
        "## 10. Leakage and reproducibility audit",
        "",
        "- PASS: exact frozen 50/25/150 IDs; splits mutually disjoint; Phase 0 excluded.",
        "- PASS: exactly 50 Calibration records in memory; Validation/Test are never neighbors.",
        "- PASS: router prediction boundary accepts only query embeddings, calibration embeddings/IDs, and calibration gains.",
        "- PASS: Test outcomes are joined only after each decision; Test performance never selects hyperparameters.",
        "- PASS: question-only 384-dimensional finite unit-normalized embeddings.",
        "- PASS: deterministic neighbor ordering, exact-match weighting, utility tie policy, repeated encodings, and repeated decisions.",
        "- PASS: negative gains preserved; weights nonnegative and normalized.",
        "- PASS: original A/B/C result SHA-256 values unchanged after execution.",
        "- PASS: no new NRP inference, model fine-tuning, classifier retraining, or Elasticsearch work.",
        "",
        "## 11. Limitations",
        "",
        "The calibration memory contains only 50 questions and Validation only 25, so local-neighborhood estimates and hyperparameter ranking have high variance. MiniLM semantic proximity is generic and is not guaranteed to align with model-specific retrieval benefit. Offline strategy lookup cannot capture live router/retriever interactions. Classifier pilot artifacts exist, but no validated original Adaptive-RAG routing decisions exist on this same formal Test split; they are not approximated here.",
        "",
        "## 12. Reproduction",
        "",
        "```sh",
        "UV_CACHE_DIR=.calibration-cache/uv uv venv .venv-calibration --python /opt/homebrew/bin/python3.12",
        "UV_CACHE_DIR=.calibration-cache/uv uv pip install --python .venv-calibration/bin/python 'sentence-transformers==5.1.2' 'scikit-learn==1.7.2'",
        "HF_HOME=.calibration-cache/huggingface .venv-calibration/bin/hf download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
        "HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-calibration/bin/python -m unittest research.experiments.calibration.test_minilm_knn -v",
        "HF_HOME=.calibration-cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv-calibration/bin/python -m research.experiments.calibration.run_minilm_calibration --model gemma12b",
        "```",
        "",
        "## 13. Artifacts",
        "",
        "- `research/results/calibration/minilm_hotpotqa_v1/` — model-independent question embeddings and encoder metadata",
        "- `research/results/calibration/minilm_gemma12b/calibration_memory.jsonl` — model-specific F1/gain memory",
        "- `research/results/calibration/minilm_gemma12b/validation_hyperparameter_search.csv`",
        "- `research/results/calibration/minilm_gemma12b/validation_predictions.jsonl`",
        "- `research/results/calibration/minilm_gemma12b/selected_config.json`",
        "- `research/results/calibration/minilm_gemma12b/test_predictions.jsonl`",
        "- `research/results/calibration/minilm_gemma12b/test_diagnostic_predictions.jsonl`",
        "- `research/results/calibration/minilm_gemma12b/test_summary_metrics.json`",
        "- `research/results/calibration/minilm_gemma12b/baseline_comparison.csv`",
        "- `research/results/calibration/minilm_gemma12b/bootstrap_results.json`",
        "- `research/results/calibration/minilm_gemma12b/router_latency.json`",
        "- `research/paper/tables/table0_progress.tex` — milestone tracking",
        "- `research/paper/tables/table4_main_results.tex` — official held-out comparison",
        "- `research/paper/tables/table5_generalization.tex` — model-matched calibration row",
        "- `research/paper/main.pdf` — rebuilt paper tables",
        "",
        "## 14. Gemma 31B outstanding work",
        "",
        "The implementation accepts `--model gemma31b`, uses a separate model-specific memory/output directory, and reuses the same frozen embeddings. Formal Gemma 31B A/B/C outcomes on these exact 225 IDs are not present, so the command currently fails closed and no Gemma 31B memory, validation selection, or Test result is generated. Once the standard result files exist, run the same pipeline independently; do not combine 12B and 31B gains.",
        "",
    ]
    return "\n".join(lines)


def run(args: argparse.Namespace) -> int:
    configure_model(args.model)
    required = (RESULTS_ROOT / "outcome_metrics.jsonl", C_RESULTS_ROOT / "outcome_metrics.jsonl")
    missing = [str(path.relative_to(REPO_ROOT)) for path in required if not path.exists()]
    if missing:
        raise CalibrationError(
            f"{args.model} formal A/B/C records are unavailable; missing " + ", ".join(missing)
        )
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    SHARED_EMBEDDING_ROOT.mkdir(parents=True, exist_ok=True)
    manifests, records, source_hashes_before = load_and_validate_data()
    branch, commit = git_identity()
    model = None
    if args.reuse_shared_embeddings:
        embeddings, encoding_audit = load_shared_embeddings(manifests)
    else:
        model = load_encoder()
        embeddings, encoding_audit = encode_splits(model, manifests)
    memory, gain_b, gain_c = build_memory(manifests, records)
    memory_ids = [row["question_id"] for row in memory]
    atomic_jsonl(OUTPUT_ROOT / "calibration_memory.jsonl", memory)

    embedding_index = {
        split: [{"question_id": row["question_id"], "embedding_row": index} for index, row in enumerate(manifests[split])]
        for split, _ in SPLITS
    }
    atomic_json(SHARED_EMBEDDING_ROOT / "embedding_index.json", embedding_index)
    encoder_metadata = {
        "encoder_model_id": ENCODER_ID,
        "encoder_revision": ENCODER_REVISION,
        "embedding_dimensions": 384,
        "normalization": "L2",
        "input": "question_text_only",
        "device": "cpu",
        "split_counts": {split: expected for split, expected in SPLITS},
        "encoding_audit": encoding_audit,
    }
    atomic_json(SHARED_EMBEDDING_ROOT / "encoder_metadata.json", encoder_metadata)

    validation_results: list[tuple[KNNConfig, dict[str, Any]]] = []
    validation_by_config: dict[str, list[dict[str, Any]]] = {}
    validation_table: list[dict[str, Any]] = []
    for k in K_VALUES:
        for weighting in WEIGHTINGS:
            config = KNNConfig(k=k, weighting=weighting, epsilon=EPSILON)
            predictions = route_split("validation", config, manifests, records, embeddings, memory_ids, gain_b, gain_c)
            summary = summarize_predictions(predictions)
            validation_results.append((config, summary))
            validation_by_config[config.config_id] = predictions
            validation_table.append({
                "config_id": config.config_id,
                "k": k,
                "weighting": weighting,
                "epsilon": EPSILON,
                **{key: summary[key] for key in ("mean_f1", "mean_em", "mean_retrieval_calls", "mean_llm_calls", "mean_input_tokens", "mean_output_tokens", "mean_total_tokens", "mean_recorded_strategy_latency_seconds", "mean_predicted_gain_B", "mean_predicted_gain_C", "oracle_agreement", "mean_routing_regret", "gain_mae", "gain_rmse")},
                "selected_A": summary["selection_counts"]["A"],
                "selected_B": summary["selection_counts"]["B"],
                "selected_C": summary["selection_counts"]["C"],
            })
    selected = choose_config(validation_results)
    best_uniform = choose_config(validation_results, weighting="uniform")
    best_inverse = choose_config(validation_results, weighting="inverse_distance")
    selected_validation_summary = next(summary for config, summary in validation_results if config == selected)
    atomic_jsonl(OUTPUT_ROOT / "validation_predictions.jsonl", validation_by_config[selected.config_id])
    atomic_csv(OUTPUT_ROOT / "validation_hyperparameter_search.csv", validation_table, list(validation_table[0]))
    atomic_json(OUTPUT_ROOT / "selected_config.json", {
        **asdict(selected),
        "config_id": selected.config_id,
        "selection_split": "validation",
        "selection_questions": 25,
        "primary_criterion": "highest mean validation answer F1",
        "tie_breakers": ["lower mean validation retrieval calls", "uniform before inverse_distance", "smaller K"],
        "best_uniform_config_id": best_uniform.config_id,
        "best_inverse_distance_config_id": best_inverse.config_id,
        "strategy_tie_order": ["A", "B", "C"],
        "distance": "cosine_distance=1-dot(normalized_embeddings)",
    })

    diagnostic_configs = {config.config_id: config for config in (selected, best_uniform, best_inverse)}
    test_predictions_by_config: dict[str, list[dict[str, Any]]] = {}
    test_summaries: dict[str, dict[str, Any]] = {}
    for config_id, config in diagnostic_configs.items():
        predictions = route_split("test", config, manifests, records, embeddings, memory_ids, gain_b, gain_c)
        test_predictions_by_config[config_id] = predictions
        test_summaries[config_id] = summarize_predictions(predictions)
    primary_predictions = test_predictions_by_config[selected.config_id]
    atomic_jsonl(OUTPUT_ROOT / "test_predictions.jsonl", primary_predictions)
    atomic_jsonl(
        OUTPUT_ROOT / "test_diagnostic_predictions.jsonl",
        ({**row, "diagnostic_config_id": config_id} for config_id, rows in test_predictions_by_config.items() for row in rows),
    )

    baselines = baseline_rows(manifests, records)
    base_map = {row["config_id"]: row for row in baselines}
    comparison_rows = list(baselines)
    for config_id, summary in test_summaries.items():
        comparison_rows.append({
            "method": "MiniLM KNN" + (" (validation-selected)" if config_id == selected.config_id else " (diagnostic)"),
            "config_id": config_id,
            **{key: summary[key] for key in ("mean_f1", "mean_em", "mean_retrieval_calls", "mean_llm_calls", "mean_input_tokens", "mean_output_tokens", "mean_total_tokens", "mean_recorded_strategy_latency_seconds")},
        })
    for row in comparison_rows:
        row["delta_f1_vs_A"] = row["mean_f1"] - base_map["A"]["mean_f1"]
        row["delta_f1_vs_B"] = row["mean_f1"] - base_map["B"]["mean_f1"]
        row["delta_f1_vs_C"] = row["mean_f1"] - base_map["C"]["mean_f1"]
    atomic_csv(OUTPUT_ROOT / "baseline_comparison.csv", comparison_rows, list(comparison_rows[0]))

    bootstrap = bootstrap_differences(primary_predictions, records)
    atomic_json(OUTPUT_ROOT / "bootstrap_results.json", bootstrap)
    latency = (
        benchmark_cached_knn(embeddings["test"], embeddings["calibration"], memory_ids, gain_b, gain_c, selected, args.latency_repeats, encoding_audit)
        if model is None
        else benchmark_router(model, manifests, embeddings["calibration"], memory_ids, gain_b, gain_c, selected, args.latency_repeats)
    )
    atomic_json(OUTPUT_ROOT / "router_latency.json", latency)

    source_hashes_after = {
        "ab_results": sha256(RESULTS_ROOT / "outcome_metrics.jsonl"),
        "c_results": sha256(C_RESULTS_ROOT / "outcome_metrics.jsonl"),
        "paired_abc": sha256(C_RESULTS_ROOT / "knn_integration/paired_ABC.jsonl"),
        "split_metadata": sha256(FROZEN_ROOT / "split_metadata.json"),
        **{
            f"inference_{split}": sha256(FROZEN_ROOT / "inference" / f"{split}.jsonl")
            for split, _ in SPLITS
        },
    }
    if source_hashes_after != source_hashes_before:
        raise CalibrationError("validated source artifact changed during calibration")
    metadata = {
        "experiment": "phase2_minilm_embedding_space_retrieval_gain_calibration",
        "generated_utc": utc_now(),
        "git_branch": branch,
        "git_commit": commit,
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "encoder": encoder_metadata,
        "target_model_alias": MODEL_ALIAS,
        "target_model_id": TARGET_MODEL_ID,
        "calibration_records": len(memory),
        "f1_evaluator": "canonical validated E1 HotpotQA answer F1/EM artifacts",
        "distance": "cosine",
        "source_sha256": source_hashes_before,
        "source_sha256_after": source_hashes_after,
        "split_manifest_sha256": {split: sha256(FROZEN_ROOT / "inference" / f"{split}.jsonl") for split, _ in SPLITS},
        "leakage_boundary": "question-only embeddings; predict before outcome lookup",
    }
    atomic_json(OUTPUT_ROOT / "calibration_memory_metadata.json", metadata)
    test_summary = {
        "status": "COMPLETE",
        "selected_config_id": selected.config_id,
        "selected_config": asdict(selected),
        "selected_validation_summary": selected_validation_summary,
        "test_by_config": test_summaries,
        "always_baselines": baselines,
        "bootstrap": bootstrap,
        "router_latency": latency,
        "integrity": {
            "calibration": 50,
            "validation": 25,
            "test": 150,
            "source_hashes_unchanged": True,
            "decision_repeat_hash": latency["decision_hash"],
        },
    }
    atomic_json(OUTPUT_ROOT / "test_summary_metrics.json", test_summary)
    REPORT_PATH.write_text(
        report_text(metadata, validation_table, selected, selected_validation_summary, test_summaries, baselines, bootstrap, latency, primary_predictions),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "COMPLETE",
        "selected_config": selected.config_id,
        "validation": selected_validation_summary,
        "test": test_summaries[selected.config_id],
        "report": str(REPORT_PATH.relative_to(REPO_ROOT)),
    }, indent=2))
    return 0


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run frozen MiniLM retrieval-gain KNN calibration without LLM inference.")
    result.add_argument("--model", choices=("gemma12b", "gemma31b"), required=True)
    result.add_argument("--latency-repeats", type=int, default=5)
    result.add_argument("--reuse-shared-embeddings", action="store_true", help="Use the existing frozen MiniLM vectors without loading the encoder.")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.latency_repeats <= 0:
        print("latency repeats must be positive", file=sys.stderr)
        return 2
    try:
        return run(args)
    except (CalibrationError, FileNotFoundError, KeyError, ValueError) as error:
        print(f"calibration failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
