"""Evaluate frozen 31B-derived routing decisions against cached 12B outcomes.

This mirrors ``evaluate_gemma31b_transfer``: donor decisions, donor gain memory,
and donor Validation-selected hyperparameters are preserved unchanged. Gemma
12B Test outcomes are joined only after routing, with no target-Test tuning.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .run_minilm_calibration import (
    REPO_ROOT,
    atomic_json,
    atomic_jsonl,
    configure_model,
    load_and_validate_data,
    sha256,
)
from .run_t5_probability_calibration import outcome_row, summarize


OUTPUT = REPO_ROOT / "research/results/calibration/cross_llm_gemma12b"
DONOR_MODEL = "google/gemma-4-31B-it-qat-w4a16-ct"
TARGET_MODEL = "google/gemma-4-12B-it-qat-w4a16-ct"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def paired_bootstrap(methods: dict[str, list[dict]]) -> dict:
    rng = np.random.default_rng(4812026)
    arrays = {name: np.asarray([row["realized_answer_f1"] for row in rows]) for name, rows in methods.items()}
    index = rng.integers(0, 150, size=(2000, 150))
    comparisons: dict[str, dict] = {}
    transfers = [name for name in methods if "transfer" in name]
    references = [name for name in methods if name == "Always C" or "specific memory" in name]
    for left in transfers:
        for right in references:
            difference = arrays[left] - arrays[right]
            estimates = difference[index].mean(axis=1)
            comparisons[f"{left} minus {right}"] = {
                "mean_difference": float(difference.mean()),
                "ci95_percentile": [float(np.percentile(estimates, 2.5)), float(np.percentile(estimates, 97.5))],
            }
    return {
        "seed": 4812026,
        "resamples": 2000,
        "method": "paired question-level percentile bootstrap",
        "comparisons": comparisons,
    }


def main() -> int:
    configure_model("gemma12b")
    manifests, records, source_hashes = load_and_validate_data()
    sources = {
        "MiniLM-KNN 31B-memory transfer": REPO_ROOT / "research/results/calibration/minilm_gemma31b/test_predictions.jsonl",
        "T5 Probability-KNN 31B-memory transfer": REPO_ROOT / "research/results/calibration/t5_small_probability_gemma31b/test_predictions.jsonl",
    }
    test_ids = [str(row["question_id"]) for row in manifests["test"]]
    methods: dict[str, list[dict]] = {}
    for method, path in sources.items():
        donor = read_jsonl(path)
        if len(donor) != 150 or [str(row["question_id"]) for row in donor] != test_ids:
            raise RuntimeError(f"{method} donor decisions differ from frozen Test order")
        routed: list[dict] = []
        for question, decision in zip(manifests["test"], donor):
            strategy = str(decision["selected_strategy"])
            routed.append(outcome_row(
                question,
                strategy,
                records[str(question["question_id"])],
                method,
                {
                    "donor_model_id": DONOR_MODEL,
                    "target_model_id": TARGET_MODEL,
                    "donor_prediction_source": str(path.relative_to(REPO_ROOT)),
                    "donor_config_id": decision.get("config_id"),
                    "donor_predicted_gain_B": decision.get("predicted_gain_B"),
                    "donor_predicted_gain_C": decision.get("predicted_gain_C"),
                },
            ))
        methods[method] = routed
        filename = "minilm_31b_memory_test_predictions.jsonl" if method.startswith("MiniLM") else "t5_probability_31b_memory_test_predictions.jsonl"
        atomic_jsonl(OUTPUT / filename, routed)

    baselines = {
        f"Always {strategy}": [
            outcome_row(question, strategy, records[str(question["question_id"])], f"Always {strategy}", {})
            for question in manifests["test"]
        ]
        for strategy in ("A", "B", "C")
    }
    matched_paths = {
        "MiniLM-KNN 12B-specific memory": REPO_ROOT / "research/results/calibration/minilm_gemma12b/test_predictions.jsonl",
        "T5 Probability-KNN 12B-specific memory": REPO_ROOT / "research/results/calibration/t5_small_probability_gemma12b/test_predictions.jsonl",
    }
    matched = {name: read_jsonl(path) for name, path in matched_paths.items()}
    all_methods = {**baselines, **matched, **methods}
    summary = {name: summarize(rows) for name, rows in all_methods.items()}
    result = {
        "status": "COMPLETE",
        "protocol": "Frozen Gemma 31B-selected configuration and 31B gain memory applied to Gemma 12B; no 12B Test tuning.",
        "donor_model_id": DONOR_MODEL,
        "target_model_id": TARGET_MODEL,
        "questions": 150,
        "source_sha256": {
            **source_hashes,
            **{name: sha256(path) for name, path in sources.items()},
            **{name: sha256(path) for name, path in matched_paths.items()},
        },
        "methods": summary,
        "bootstrap": paired_bootstrap(all_methods),
    }
    atomic_json(OUTPUT / "test_summary_metrics.json", result)
    print(json.dumps({"status": "COMPLETE", "transfer": {name: summary[name] for name in methods}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
