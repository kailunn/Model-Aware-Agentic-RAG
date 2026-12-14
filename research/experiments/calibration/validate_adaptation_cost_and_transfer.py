"""Independent structural and arithmetic validation for transfer/cost outputs."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from .run_minilm_calibration import REPO_ROOT, atomic_json


ROOT = REPO_ROOT
RESULTS = ROOT / "research/results/analysis/adaptation_cost_and_transfer"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_reverse() -> dict:
    manifest = read_jsonl(ROOT / "research/data/splits/hotpotqa_v1/inference/test.jsonl")
    expected_ids = [str(row["question_id"]) for row in manifest]
    summary = json.loads((ROOT / "research/results/calibration/cross_llm_gemma12b/test_summary_metrics.json").read_text())
    specs = [
        (
            "MiniLM",
            ROOT / "research/results/calibration/minilm_gemma31b/test_predictions.jsonl",
            ROOT / "research/results/calibration/cross_llm_gemma12b/minilm_31b_memory_test_predictions.jsonl",
            "MiniLM-KNN 31B-memory transfer",
            "k10_uniform",
        ),
        (
            "T5 Probability",
            ROOT / "research/results/calibration/t5_small_probability_gemma31b/test_predictions.jsonl",
            ROOT / "research/results/calibration/cross_llm_gemma12b/t5_probability_31b_memory_test_predictions.jsonl",
            "T5 Probability-KNN 31B-memory transfer",
            "cosine_k10_inverse_distance",
        ),
    ]
    results: dict[str, dict] = {}
    for label, donor_path, routed_path, summary_key, config in specs:
        donor = read_jsonl(donor_path)
        routed = read_jsonl(routed_path)
        ids = [str(row["question_id"]) for row in routed]
        assert len(routed) == len(set(ids)) == 150 and ids == expected_ids
        assert [row["selected_strategy"] for row in routed] == [row["selected_strategy"] for row in donor]
        assert all(row["donor_config_id"] == config for row in routed)
        assert all(row["model_id"] == "google/gemma-4-12B-it-qat-w4a16-ct" for row in routed)
        recomputed = {
            "mean_f1": sum(float(row["realized_answer_f1"]) for row in routed) / 150,
            "mean_em": sum(float(row["realized_em"]) for row in routed) / 150,
            "mean_retrieval_calls": sum(float(row["retrieval_calls"]) for row in routed) / 150,
            "mean_llm_calls": sum(float(row["llm_calls"]) for row in routed) / 150,
            "mean_input_tokens": sum(float(row["input_tokens"]) for row in routed) / 150,
            "mean_output_tokens": sum(float(row["output_tokens"]) for row in routed) / 150,
            "mean_total_tokens": sum(float(row["total_tokens"]) for row in routed) / 150,
            "mean_recorded_strategy_latency_seconds": sum(float(row["recorded_strategy_latency_seconds"]) for row in routed) / 150,
        }
        expected = summary["methods"][summary_key]
        for field, value in recomputed.items():
            assert math.isclose(value, float(expected[field]), rel_tol=0, abs_tol=1e-12)
        results[label] = {
            **recomputed,
            "selection_counts": dict(Counter(row["selected_strategy"] for row in routed)),
            "config_id": config,
            "decisions_equal_donor": True,
        }
    return results


def validate_break_even() -> dict:
    rows = list(csv.DictReader((RESULTS / "break_even_results.csv").open(encoding="utf-8")))
    finite = 0
    infinite = 0
    for row in rows:
        adapt = float(row["adaptation_cost"])
        saving = float(row["per_question_saving"])
        if row["status"] == "finite":
            exact = adapt / saving
            assert math.isclose(exact, float(row["break_even_exact"]), rel_tol=0, abs_tol=1e-12)
            assert math.ceil(exact) == int(row["break_even_queries_ceiling"])
            finite += 1
        else:
            assert saving <= 0 and not row["break_even_exact"] and not row["break_even_queries_ceiling"]
            infinite += 1
    return {"rows": len(rows), "finite": finite, "no_finite_break_even": infinite, "formula_recomputed": True}


def main() -> int:
    payload = {
        "status": "PASS",
        "reverse_transfer": validate_reverse(),
        "break_even": validate_break_even(),
        "checks": [
            "150 unique frozen Test IDs in manifest order",
            "reverse-transfer decisions byte-for-byte strategy-equal to 31B donor outputs",
            "31B Validation-selected configuration IDs preserved",
            "12B target model identity verified",
            "F1/EM/calls/tokens/latency independently re-aggregated",
            "break-even formula and ceiling independently recomputed",
        ],
    }
    atomic_json(RESULTS / "validation.json", payload)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
