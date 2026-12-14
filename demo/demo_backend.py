"""Read-only backend for the cached Model-Aware RAG Streamlit demo.

The backend deliberately loads question text from the inference-safe manifests.
Gold answers and Test outcomes never participate in route selection.  Cached
outcomes are joined only after the strategy has been selected.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
import sys
from typing import Any, Iterable

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.experiments.calibration.minilm_knn import (  # noqa: E402
    KNNConfig,
    predict_gains,
    validate_embeddings,
)
from research.experiments.calibration.probability_knn import (  # noqa: E402
    ProbabilityKNNConfig,
    predict_probability_gains,
    validate_probabilities,
)


MODEL_LABELS = {"gemma12b": "Gemma 12B", "gemma31b": "Gemma 31B"}
MODEL_IDS = {
    "gemma12b": "google/gemma-4-12B-it-qat-w4a16-ct",
    "gemma31b": "google/gemma-4-31B-it-qat-w4a16-ct",
}
METHOD_LABELS = {
    "minilm_knn": "Embedding-Space Gain Calibration — MiniLM-KNN (Ours)",
    "t5_knn": "Probability-Space Gain Calibration — T5-KNN (Ours)",
    "t5_direct": "Fine-tuned T5-Small Direct Router (Baseline)",
    "always_a": "Always A — No Retrieval",
    "always_b": "Always B — Single-step Retrieval",
    "always_c": "Always C — Iterative Multi-step Retrieval",
}
STRATEGY_LABELS = {
    "A": "A — No Retrieval",
    "B": "B — Single-step Retrieval",
    "C": "C — Iterative Multi-step Retrieval",
}


class ArtifactError(RuntimeError):
    """Raised when a required immutable experiment artifact is unavailable."""


@dataclass(frozen=True)
class RouteResult:
    question_id: str
    question_text: str
    model_key: str
    method_key: str
    selected_strategy: str
    representation_kind: str
    representation: tuple[float, ...] | None
    predicted_gains: dict[str, float] | None
    classifier_scores: dict[str, float] | None
    neighbors: tuple[dict[str, Any], ...]
    configuration: dict[str, Any]
    cached_record: dict[str, Any] | None


def _require(path: Path) -> Path:
    if not path.is_file():
        raise ArtifactError(f"Required artifact is missing: {path.relative_to(REPO_ROOT)}")
    return path


def _json(path: Path) -> Any:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    with _require(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


@lru_cache(maxsize=1)
def safe_questions() -> dict[str, dict[str, dict[str, Any]]]:
    base = REPO_ROOT / "research/data/splits/hotpotqa_v1/inference"
    result = {}
    for split, expected in (("calibration", 50), ("test", 150)):
        rows = _jsonl(base / f"{split}.jsonl")
        if len(rows) != expected or len({r["question_id"] for r in rows}) != expected:
            raise ArtifactError(f"Invalid inference-safe {split} manifest")
        result[split] = {r["question_id"]: r for r in rows}
    if set(result["calibration"]) & set(result["test"]):
        raise ArtifactError("Calibration and Test IDs overlap")
    return result


def test_questions() -> list[dict[str, Any]]:
    """Return frozen Test questions in manifest order."""
    path = REPO_ROOT / "research/data/splits/hotpotqa_v1/inference/test.jsonl"
    return _jsonl(path)


def normalize_question_text(value: str) -> str:
    """Normalize harmless input variation while preserving exact question words."""
    return re.sub(r"\s+", " ", value).strip().casefold()


@lru_cache(maxsize=1)
def _test_question_text_index() -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for row in test_questions():
        normalized = normalize_question_text(str(row["question_text"]))
        if not normalized:
            raise ArtifactError("Frozen Test manifest contains an empty question")
        if normalized in index:
            raise ArtifactError("Frozen Test questions collide after text normalization")
        index[normalized] = row
    if len(index) != 150:
        raise ArtifactError("Expected 150 normalized Test questions")
    return index


def match_test_question(value: str) -> dict[str, Any] | None:
    """Return the exact frozen Test record for normalized text, or ``None``."""
    normalized = normalize_question_text(value)
    return _test_question_text_index().get(normalized) if normalized else None


@lru_cache(maxsize=1)
def _embedding_bundle() -> dict[str, Any]:
    base = REPO_ROOT / "research/results/calibration/minilm_hotpotqa_v1"
    index = _json(base / "embedding_index.json")
    calibration = validate_embeddings(np.load(_require(base / "calibration_embeddings.npy")), expected_rows=50)
    test = validate_embeddings(np.load(_require(base / "test_embeddings.npy")), expected_rows=150)
    for split, count in (("calibration", 50), ("test", 150)):
        rows = index.get(split, [])
        if len(rows) != count or sorted(r["embedding_row"] for r in rows) != list(range(count)):
            raise ArtifactError(f"Invalid MiniLM {split} embedding index")
    return {
        "calibration": calibration,
        "test": test,
        "calibration_rows": {r["question_id"]: r["embedding_row"] for r in index["calibration"]},
        "test_rows": {r["question_id"]: r["embedding_row"] for r in index["test"]},
    }


@lru_cache(maxsize=2)
def _memory(model_key: str, feature: str) -> dict[str, Any]:
    if model_key not in MODEL_LABELS:
        raise ValueError(f"Unknown model: {model_key}")
    if feature == "minilm":
        base = REPO_ROOT / f"research/results/calibration/minilm_{model_key}"
        rows = _jsonl(base / "calibration_memory.jsonl")
        ids = [r["question_id"] for r in rows]
        embedding_rows = _embedding_bundle()["calibration_rows"]
        vectors = np.asarray([_embedding_bundle()["calibration"][embedding_rows[qid]] for qid in ids])
    elif feature == "t5":
        base = REPO_ROOT / f"research/results/calibration/t5_small_probability_{model_key}"
        rows = _jsonl(base / "calibration_memory.jsonl")
        ids = [r["question_id"] for r in rows]
        vectors = validate_probabilities(np.asarray([[r["p_A"], r["p_B"], r["p_C"]] for r in rows]), 50)
    else:
        raise ValueError(feature)
    if len(rows) != 50 or len(set(ids)) != 50 or set(ids) != set(safe_questions()["calibration"]):
        raise ArtifactError(f"Invalid {model_key} {feature} calibration memory")
    if any(r.get("model_id") != MODEL_IDS[model_key] for r in rows):
        raise ArtifactError(f"Wrong model identity in {model_key} {feature} memory")
    return {
        "rows": rows,
        "ids": ids,
        "vectors": vectors,
        "gain_b": np.asarray([r["gain_B"] for r in rows], dtype=np.float64),
        "gain_c": np.asarray([r["gain_C"] for r in rows], dtype=np.float64),
    }


@lru_cache(maxsize=2)
def _t5_test_probabilities(model_key: str) -> dict[str, dict[str, Any]]:
    path = REPO_ROOT / f"research/results/calibration/t5_small_probability_{model_key}/test_probabilities.jsonl"
    rows = _jsonl(path)
    by_id = {r["question_id"]: r for r in rows}
    if len(rows) != 150 or len(by_id) != 150 or set(by_id) != set(safe_questions()["test"]):
        raise ArtifactError(f"Invalid {model_key} Test probability artifact")
    validate_probabilities(np.asarray([[r["p_A"], r["p_B"], r["p_C"]] for r in rows]), 150)
    return by_id


def _load_strategy_rows(paths: Iterable[Path]) -> dict[tuple[str, str], dict[str, Any]]:
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in _jsonl(path):
            if row.get("split") != "test":
                continue
            key = (row["question_id"], row["strategy"])
            if key in result:
                raise ArtifactError(f"Duplicate cached outcome: {key}")
            result[key] = row
    return result


@lru_cache(maxsize=2)
def cached_outcomes(model_key: str) -> dict[tuple[str, str], dict[str, Any]] | None:
    base = REPO_ROOT / f"research/results/hotpotqa_v1/{model_key}"
    if model_key not in MODEL_LABELS:
        raise ValueError(model_key)
    paths = (base / "outcome_metrics.jsonl", base / "strategy_c/outcome_metrics.jsonl")
    # Public copies intentionally omit generated Gemma answer text. If the
    # compact metric artifacts are also absent, routing remains usable.
    if not all(path.is_file() for path in paths):
        return None
    rows = _load_strategy_rows(paths)
    expected = {(qid, strategy) for qid in safe_questions()["test"] for strategy in "ABC"}
    if set(rows) != expected:
        missing = expected - set(rows)
        extra = set(rows) - expected
        raise ArtifactError(f"Cached {model_key} outcomes misaligned: {len(missing)} missing, {len(extra)} extra")
    for row in rows.values():
        if row.get("resolved_model_id") != MODEL_IDS[model_key] or row.get("status") != "complete":
            raise ArtifactError(f"Invalid cached {model_key} outcome")
    # Optional local answer files are ignored by Git and are only read when a
    # distributor has approval to provide them. Public metrics remain usable
    # without answer text.
    private_answer_paths = (base / "results.jsonl", base / "strategy_c/results.jsonl")
    for path in private_answer_paths:
        if not path.is_file():
            continue
        for answer_row in _jsonl(path):
            if answer_row.get("split") != "test":
                continue
            key = (str(answer_row.get("question_id")), str(answer_row.get("strategy")))
            if key not in rows:
                raise ArtifactError(f"Unmatched local answer record: {model_key} {key}")
            metrics = rows[key]
            if answer_row.get("resolved_model_id") != MODEL_IDS[model_key] or answer_row.get("status") != "complete":
                raise ArtifactError(f"Invalid local answer record: {model_key} {key}")
            if not np.isclose(float(answer_row.get("f1", -1)), float(metrics["f1"]), atol=0, rtol=0):
                raise ArtifactError(f"Local answer metric mismatch: {model_key} {key}")
            if str(answer_row.get("generated_answer", "")).strip():
                metrics["generated_answer"] = str(answer_row["generated_answer"])
    return rows


def _selected_config(model_key: str, method_key: str) -> dict[str, Any]:
    if method_key == "minilm_knn":
        path = REPO_ROOT / f"research/results/calibration/minilm_{model_key}/selected_config.json"
    elif method_key == "t5_knn":
        path = REPO_ROOT / f"research/results/calibration/t5_small_probability_{model_key}/selected_config.json"
    else:
        return {"rule": "argmax with A < B < C tie order"} if method_key == "t5_direct" else {"rule": method_key}
    return _json(path)


def _t5_vector(model_key: str, question_id: str) -> np.ndarray:
    row = _t5_test_probabilities(model_key)[question_id]
    return np.asarray([row["p_A"], row["p_B"], row["p_C"]], dtype=np.float64)


def _neighbor_details(prediction: Any, memory: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    by_id = {row["question_id"]: row for row in memory["rows"]}
    questions = safe_questions()["calibration"]
    details = []
    for qid, distance, weight in zip(
        prediction.neighbor_ids, prediction.neighbor_distances, prediction.normalized_weights
    ):
        row = by_id[qid]
        details.append(
            {
                "question_id": qid,
                "question": questions[qid]["question_text"],
                "gain_B": float(row["gain_B"]),
                "gain_C": float(row["gain_C"]),
                "distance": float(distance),
                "weight": float(weight),
            }
        )
    return tuple(details)


def route(model_key: str, method_key: str, question_id: str) -> RouteResult:
    """Execute the frozen router, then join the chosen cached outcome."""
    if question_id not in safe_questions()["test"]:
        raise ValueError("The demo only routes frozen Test questions")
    question_text = safe_questions()["test"][question_id]["question_text"]
    config = _selected_config(model_key, method_key)
    representation: tuple[float, ...] | None = None
    gains: dict[str, float] | None = None
    scores: dict[str, float] | None = None
    neighbors: tuple[dict[str, Any], ...] = ()

    if method_key == "minilm_knn":
        bundle = _embedding_bundle()
        query = bundle["test"][bundle["test_rows"][question_id]]
        memory = _memory(model_key, "minilm")
        knn_config = KNNConfig(
            k=int(config["k"]), weighting=config["weighting"],
            epsilon=float(config["epsilon"]), zero_tolerance=float(config["zero_tolerance"]),
        )
        prediction = predict_gains(
            query, memory["vectors"], memory["ids"], memory["gain_b"], memory["gain_c"], knn_config
        )
        selected = prediction.selected_strategy
        representation = tuple(float(x) for x in query)
        gains = {"A": 0.0, "B": prediction.predicted_gain_B, "C": prediction.predicted_gain_C}
        neighbors = _neighbor_details(prediction, memory)
        representation_kind = "384-dimensional normalized MiniLM embedding"
    elif method_key == "t5_knn":
        query = _t5_vector(model_key, question_id)
        memory = _memory(model_key, "t5")
        knn_config = ProbabilityKNNConfig(
            k=int(config["k"]), weighting=config["weighting"], metric=config["metric"],
            epsilon=float(config["epsilon"]), zero_tolerance=float(config["zero_tolerance"]),
        )
        prediction = predict_probability_gains(
            query, memory["vectors"], memory["ids"], memory["gain_b"], memory["gain_c"], knn_config
        )
        selected = prediction.selected_strategy
        representation = tuple(float(x) for x in query)
        scores = dict(zip("ABC", representation))
        gains = {"A": 0.0, "B": prediction.predicted_gain_B, "C": prediction.predicted_gain_C}
        neighbors = _neighbor_details(prediction, memory)
        representation_kind = "three normalized T5 candidate-label scores"
    elif method_key == "t5_direct":
        query = _t5_vector(model_key, question_id)
        # np.argmax returns the first maximum, implementing the established A<B<C tie rule.
        selected = "ABC"[int(np.argmax(query))]
        representation = tuple(float(x) for x in query)
        scores = dict(zip("ABC", representation))
        representation_kind = "three normalized T5 candidate-label scores"
    elif method_key in {"always_a", "always_b", "always_c"}:
        selected = method_key[-1].upper()
        representation_kind = "fixed baseline (no question representation used for routing)"
    else:
        raise ValueError(f"Unknown method: {method_key}")

    outcomes = cached_outcomes(model_key)
    cached = dict(outcomes[(question_id, selected)]) if outcomes is not None else None
    return RouteResult(
        question_id=question_id,
        question_text=question_text,
        model_key=model_key,
        method_key=method_key,
        selected_strategy=selected,
        representation_kind=representation_kind,
        representation=representation,
        predicted_gains=gains,
        classifier_scores=scores,
        neighbors=neighbors,
        configuration=config,
        cached_record=cached,
    )


def saved_prediction(model_key: str, method_key: str, question_id: str) -> str:
    if method_key == "minilm_knn":
        path = REPO_ROOT / f"research/results/calibration/minilm_{model_key}/test_predictions.jsonl"
    elif method_key == "t5_knn":
        path = REPO_ROOT / f"research/results/calibration/t5_small_probability_{model_key}/test_predictions.jsonl"
    elif method_key == "t5_direct":
        path = REPO_ROOT / f"research/results/calibration/t5_small_probability_{model_key}/direct_test_predictions.jsonl"
    else:
        return method_key[-1].upper()
    row = next((r for r in _jsonl(path) if r["question_id"] == question_id), None)
    if row is None:
        raise ArtifactError(f"No saved prediction for {question_id}")
    return row["selected_strategy"]


def validate_artifacts() -> dict[str, Any]:
    """Perform the read-only readiness checks used by tests and the UI."""
    questions = test_questions()
    ids = [q["question_id"] for q in questions]
    if len(ids) != 150 or len(set(ids)) != 150:
        raise ArtifactError("Expected 150 unique Test questions")
    _embedding_bundle()
    _test_question_text_index()
    metrics_available = True
    responses_available = True
    for model in MODEL_LABELS:
        outcomes = cached_outcomes(model)
        metrics_available = metrics_available and outcomes is not None
        responses_available = responses_available and outcomes is not None and all(
            bool(str(row.get("generated_answer", "")).strip()) for row in outcomes.values()
        )
        _memory(model, "minilm")
        _memory(model, "t5")
        _t5_test_probabilities(model)
    # The shared frozen classifier must yield identical Test vectors across target LLMs.
    for qid in ids:
        if not np.array_equal(_t5_vector("gemma12b", qid), _t5_vector("gemma31b", qid)):
            raise ArtifactError(f"T5 feature mismatch across models for {qid}")
    return {
        "test_questions": 150,
        "calibration_questions": 50,
        "models": 2,
        "strategies_per_model": 3,
        "outcome_metrics_available": metrics_available,
        "cached_responses_available": responses_available,
    }
