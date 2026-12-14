"""Independent integrity checks for the cached Gemma 31B routing artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .run_minilm_calibration import REPO_ROOT, atomic_json, configure_model, load_and_validate_data


OUTPUT = REPO_ROOT / "research/results/calibration/gemma31b_offline_validation.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_predictions(path: Path, expected_ids: list[str], records: dict) -> list[dict]:
    rows = read_jsonl(path)
    if len(rows) != len(expected_ids) or [str(row["question_id"]) for row in rows] != expected_ids:
        raise RuntimeError(f"prediction IDs/order mismatch: {path}")
    if len({str(row["question_id"]) for row in rows}) != len(rows):
        raise RuntimeError(f"duplicate prediction: {path}")
    for row in rows:
        qid, strategy = str(row["question_id"]), str(row["selected_strategy"])
        actual = records[qid][strategy]
        if not np.isclose(float(row["realized_answer_f1"]), float(actual["f1"]), atol=0, rtol=0):
            raise RuntimeError(f"F1 join mismatch: {path}/{qid}")
        if not np.isclose(float(row["realized_em"]), float(actual["exact_match"]), atol=0, rtol=0):
            raise RuntimeError(f"EM join mismatch: {path}/{qid}")
    return rows


def main() -> int:
    configure_model("gemma31b")
    manifests, records, source_hashes_before = load_and_validate_data()
    test_ids = [str(row["question_id"]) for row in manifests["test"]]
    validation_ids = [str(row["question_id"]) for row in manifests["validation"]]
    paths = {
        "minilm": REPO_ROOT / "research/results/calibration/minilm_gemma31b/test_predictions.jsonl",
        "direct": REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/direct_test_predictions.jsonl",
        "probability_knn": REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/test_predictions.jsonl",
        "minilm_transfer": REPO_ROOT / "research/results/calibration/cross_llm_gemma31b/minilm_12b_memory_test_predictions.jsonl",
        "probability_transfer": REPO_ROOT / "research/results/calibration/cross_llm_gemma31b/t5_probability_12b_memory_test_predictions.jsonl",
    }
    predictions = {name: validate_predictions(path, test_ids, records) for name, path in paths.items()}

    source_probability_root = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b"
    target_probability_root = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b"
    for split, expected in (("calibration", 50), ("validation", 25), ("test", 150)):
        source = np.load(source_probability_root / f"{split}_probabilities.npy", allow_pickle=False)
        target = np.load(target_probability_root / f"{split}_probabilities.npy", allow_pickle=False)
        if source.shape != (expected, 3) or not np.array_equal(source, target):
            raise RuntimeError(f"reused T5 probability mismatch: {split}")
    test_probabilities = np.load(source_probability_root / "test_probabilities.npy", allow_pickle=False)
    direct = [str(row["selected_strategy"]) for row in predictions["direct"]]
    expected_direct = [("A", "B", "C")[int(index)] for index in np.argmax(test_probabilities, axis=1)]
    if direct != expected_direct:
        raise RuntimeError("direct decisions differ from frozen T5 argmax")

    mini_validation = REPO_ROOT / "research/results/calibration/minilm_gemma31b/validation_predictions.jsonl"
    probability_validation = REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/validation_predictions.jsonl"
    validate_predictions(mini_validation, validation_ids, records)
    validate_predictions(probability_validation, validation_ids, records)

    with (REPO_ROOT / "research/results/calibration/minilm_gemma31b/validation_hyperparameter_search.csv").open(newline="", encoding="utf-8") as handle:
        mini_search = list(csv.DictReader(handle))
    mini_expected = min(
        mini_search,
        key=lambda row: (-float(row["mean_f1"]), float(row["mean_retrieval_calls"]), 0 if row["weighting"] == "uniform" else 1, int(row["k"])),
    )["config_id"]
    mini_selected = json.loads((REPO_ROOT / "research/results/calibration/minilm_gemma31b/selected_config.json").read_text())["config_id"]
    if mini_expected != mini_selected:
        raise RuntimeError("MiniLM Validation selection is not reproducible")

    with (REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/validation_hyperparameter_search.csv").open(newline="", encoding="utf-8") as handle:
        prob_search = list(csv.DictReader(handle))
    metrics = {"euclidean": 0, "cosine": 1, "jensen_shannon": 2}
    prob_expected = min(
        prob_search,
        key=lambda row: (-float(row["mean_f1"]), float(row["mean_retrieval_calls"]), metrics[row["metric"]], 0 if row["weighting"] == "uniform" else 1, int(row["k"])),
    )["config_id"]
    prob_selected = json.loads((REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/selected_config.json").read_text())["config_id"]
    if prob_expected != prob_selected:
        raise RuntimeError("T5 probability Validation selection is not reproducible")

    donor_paths = {
        "minilm_transfer": REPO_ROOT / "research/results/calibration/minilm_gemma12b/test_predictions.jsonl",
        "probability_transfer": REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b/test_predictions.jsonl",
    }
    for name, donor_path in donor_paths.items():
        donor = read_jsonl(donor_path)
        if [row["selected_strategy"] for row in predictions[name]] != [row["selected_strategy"] for row in donor]:
            raise RuntimeError(f"transfer decisions changed from donor: {name}")

    if load_and_validate_data()[2] != source_hashes_before:
        raise RuntimeError("canonical cached inputs changed during validation")
    result = {
        "status": "PASS",
        "model_id": "google/gemma-4-31B-it-qat-w4a16-ct",
        "input_records": {"questions": 225, "strategy_records": 675, "calibration": 150, "validation": 75, "test": 450},
        "output_predictions": {name: len(rows) for name, rows in predictions.items()},
        "selected_configs": {"minilm": mini_selected, "t5_probability": prob_selected},
        "checks": [
            "exact frozen manifest alignment and complete A/B/C outcomes",
            "question-level routed F1/EM joins",
            "frozen T5 feature byte equality and direct argmax decisions",
            "Validation-only hyperparameter selection reproduction",
            "unchanged donor decisions in transfer evaluation",
            "source hashes unchanged during validation",
        ],
    }
    atomic_json(OUTPUT, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
