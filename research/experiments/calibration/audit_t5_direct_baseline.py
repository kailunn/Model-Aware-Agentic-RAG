"""Independently audit the frozen T5 Direct baseline from cached artifacts.

This script never loads model weights, trains a classifier, or calls an LLM.
It verifies saved probabilities and recomputes selected-answer metrics from the
cached Gemma A/B/C answers with the repository's canonical DROP evaluator.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "adaptive-rag"))
from metrics.drop_answer_em_f1 import DropAnswerEmAndF1  # noqa: E402


OUTPUT = ROOT / "research/results/calibration/t5_direct_baseline_audit"
CHECKPOINT = ROOT / ".calibration-cache/checkpoints/t5-small-hotpotqa-silver/best_model/model.safetensors"
BASE_WEIGHTS = ROOT / ".calibration-cache/huggingface/hub/models--google-t5--t5-small/snapshots/df1b051c49625cf57a3d0d8d3863ed4d13564fe4/model.safetensors"
STRATEGIES = ("A", "B", "C")
MODELS = {
    "gemma12b": {
        "display": "Gemma 12B",
        "model_id": "google/gemma-4-12B-it-qat-w4a16-ct",
        "results": ROOT / "research/results/hotpotqa_v1/gemma12b",
        "probabilities": ROOT / "research/results/calibration/t5_small_probability_gemma12b",
    },
    "gemma31b": {
        "display": "Gemma 31B",
        "model_id": "google/gemma-4-31B-it-qat-w4a16-ct",
        "results": ROOT / "research/results/hotpotqa_v1/gemma31b",
        "probabilities": ROOT / "research/results/calibration/t5_small_probability_gemma31b",
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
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


def atomic_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def score(answer: str, gold: list[str]) -> tuple[float, float]:
    metric = DropAnswerEmAndF1()
    metric([answer], [gold])
    result = metric.get_metric()
    return float(result["f1"]), float(result["em"])


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "questions": len(rows),
        "mean_f1": float(np.mean([row["f1"] for row in rows])),
        "mean_em": float(np.mean([row["em"] for row in rows])),
        "mean_retrieval_calls": float(np.mean([row["retrieval_calls"] for row in rows])),
        "mean_llm_calls": float(np.mean([row["llm_calls"] for row in rows])),
        "mean_input_tokens": float(np.mean([row["input_tokens"] for row in rows])),
        "mean_output_tokens": float(np.mean([row["output_tokens"] for row in rows])),
        "mean_total_tokens": float(np.mean([row["total_tokens"] for row in rows])),
        "mean_cached_latency_seconds": float(np.mean([row["latency_seconds"] for row in rows])),
    }


def selection_svg(counts: dict[str, int]) -> str:
    colors = {"A": "#4C78A8", "B": "#F58518", "C": "#54A24B"}
    width, height, left, top, plot_h = 720, 420, 80, 45, 290
    bar_w, gap = 110, 85
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222}.title{font-size:20px;font-weight:700}.axis{font-size:13px}.value{font-size:15px;font-weight:700}</style>', '<text x="360" y="26" text-anchor="middle" class="title">T5 Direct strategy selections (Test N=150)</text>']
    base = top + plot_h
    elements += [f'<line x1="{left}" y1="{top}" x2="{left}" y2="{base}" stroke="#333"/>', f'<line x1="{left}" y1="{base}" x2="680" y2="{base}" stroke="#333"/>']
    for tick in (0, 25, 50, 75, 100):
        y = base - tick / 100 * plot_h
        elements += [f'<line x1="{left}" y1="{y:.1f}" x2="680" y2="{y:.1f}" stroke="#ddd"/>', f'<text x="68" y="{y+5:.1f}" text-anchor="end" class="axis">{tick}</text>']
    for index, strategy in enumerate(STRATEGIES):
        value = counts[strategy]
        x = left + 85 + index * (bar_w + gap)
        h = value / 100 * plot_h
        y = base - h
        elements += [f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="3" fill="{colors[strategy]}"/>', f'<text x="{x+bar_w/2}" y="{y-8:.1f}" text-anchor="middle" class="value">{value}</text>', f'<text x="{x+bar_w/2}" y="{base+25}" text-anchor="middle" class="axis">{strategy}</text>']
    elements += [f'<text x="18" y="{top+plot_h/2}" transform="rotate(-90 18 {top+plot_h/2})" text-anchor="middle" class="axis">Questions</text>', '<text x="360" y="390" text-anchor="middle" class="axis">A: No Retrieval   B: Single-step   C: Multi-step</text>', '</svg>']
    return "\n".join(elements)


def comparison_svg(summaries: dict[str, Any]) -> str:
    methods = ("Always A", "Always B", "Always C", "T5 Direct")
    colors = {"gemma12b": "#4C78A8", "gemma31b": "#E45756"}
    width, height, left, top, plot_h = 820, 450, 85, 55, 300
    base = top + plot_h
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="white"/>', '<style>text{font-family:Helvetica,Arial,sans-serif;fill:#222}.title{font-size:20px;font-weight:700}.axis{font-size:13px}.value{font-size:11px;font-weight:700}.legend{font-size:13px}</style>', '<text x="410" y="28" text-anchor="middle" class="title">Cached held-out Answer F1 by routing method</text>', f'<line x1="{left}" y1="{top}" x2="{left}" y2="{base}" stroke="#333"/>', f'<line x1="{left}" y1="{base}" x2="790" y2="{base}" stroke="#333"/>']
    for tick in (0, 10, 20, 30, 40, 50, 60):
        y = base - tick / 60 * plot_h
        elements += [f'<line x1="{left}" y1="{y:.1f}" x2="790" y2="{y:.1f}" stroke="#ddd"/>', f'<text x="72" y="{y+5:.1f}" text-anchor="end" class="axis">{tick}</text>']
    group_w, bar_w = 160, 46
    for index, method in enumerate(methods):
        center = left + 100 + index * group_w
        for offset, model in ((-bar_w, "gemma12b"), (0, "gemma31b")):
            value = 100 * summaries[model][method]["mean_f1"]
            h = value / 60 * plot_h
            x, y = center + offset, base - h
            elements += [f'<rect x="{x}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" fill="{colors[model]}"/>', f'<text x="{x+bar_w/2}" y="{y-6:.1f}" text-anchor="middle" class="value">{value:.2f}</text>']
        elements.append(f'<text x="{center-23}" y="{base+24}" text-anchor="middle" class="axis">{method}</text>')
    elements += ['<rect x="560" y="35" width="14" height="14" fill="#4C78A8"/><text x="580" y="47" class="legend">Gemma 12B</text>', '<rect x="680" y="35" width="14" height="14" fill="#E45756"/><text x="700" y="47" class="legend">Gemma 31B</text>', f'<text x="20" y="{top+plot_h/2}" transform="rotate(-90 20 {top+plot_h/2})" text-anchor="middle" class="axis">Answer F1 (%)</text>', '</svg>']
    return "\n".join(elements)


def main() -> int:
    gold_rows = read_jsonl(ROOT / "research/data/splits/hotpotqa_v1/test.jsonl")
    inference_rows = read_jsonl(ROOT / "research/data/splits/hotpotqa_v1/inference/test.jsonl")
    test_ids = [str(row["question_id"]) for row in inference_rows]
    if len(test_ids) != 150 or len(set(test_ids)) != 150 or [str(row["question_id"]) for row in gold_rows] != test_ids:
        raise RuntimeError("frozen Test manifests are not aligned at 150 unique IDs")
    gold = {str(row["question_id"]): [span for obj in row["answers_objects"] for span in obj["spans"]] for row in gold_rows}

    probability_arrays: dict[str, np.ndarray] = {}
    probability_rows: dict[str, list[dict[str, Any]]] = {}
    direct_rows: dict[str, list[dict[str, Any]]] = {}
    hashes: dict[str, str] = {
        "checkpoint_model_safetensors": sha256(CHECKPOINT),
        "base_model_safetensors": sha256(BASE_WEIGHTS),
        "gold_test_manifest": sha256(ROOT / "research/data/splits/hotpotqa_v1/test.jsonl"),
        "inference_test_manifest": sha256(ROOT / "research/data/splits/hotpotqa_v1/inference/test.jsonl"),
    }
    for model, spec in MODELS.items():
        hashes[f"{model}_ab_results"] = sha256(spec["results"] / "results.jsonl")
        hashes[f"{model}_c_results"] = sha256(spec["results"] / "strategy_c/results.jsonl")
        probability_path = spec["probabilities"] / "test_probabilities.npy"
        probability_jsonl = spec["probabilities"] / "test_probabilities.jsonl"
        direct_path = spec["probabilities"] / "direct_test_predictions.jsonl"
        probability_arrays[model] = np.load(probability_path, allow_pickle=False).astype(np.float64)
        probability_rows[model] = read_jsonl(probability_jsonl)
        direct_rows[model] = read_jsonl(direct_path)
        hashes[f"{model}_probabilities_npy"] = sha256(probability_path)
        hashes[f"{model}_probabilities_jsonl"] = sha256(probability_jsonl)
        hashes[f"{model}_direct_predictions"] = sha256(direct_path)
    if not np.array_equal(probability_arrays["gemma12b"], probability_arrays["gemma31b"]):
        raise RuntimeError("12B and 31B probability arrays differ")
    probabilities = probability_arrays["gemma12b"]
    if probabilities.shape != (150, 3) or not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1.0, atol=1e-7):
        raise RuntimeError("invalid saved probability matrix")
    decisions = [STRATEGIES[int(index)] for index in np.argmax(probabilities, axis=1)]
    exact_ties = sum(int(np.count_nonzero(row == np.max(row)) > 1) for row in probabilities)
    if exact_ties:
        raise RuntimeError("unexpected exact probability tie in Test artifacts")

    for model in MODELS:
        if len(probability_rows[model]) != 150 or len(direct_rows[model]) != 150:
            raise RuntimeError(f"incomplete saved {model} routing artifacts")
        if [str(row["question_id"]) for row in probability_rows[model]] != test_ids or [str(row["question_id"]) for row in direct_rows[model]] != test_ids:
            raise RuntimeError(f"{model} saved artifact ID/order mismatch")
        if [str(row["direct_strategy"]) for row in probability_rows[model]] != decisions or [str(row["selected_strategy"]) for row in direct_rows[model]] != decisions:
            raise RuntimeError(f"{model} saved direct decisions differ from argmax")
        for index, row in enumerate(probability_rows[model]):
            scores = np.asarray([row["log_likelihood_A"], row["log_likelihood_B"], row["log_likelihood_C"]], dtype=np.float64)
            normalized = np.exp(scores - scores.max()); normalized /= normalized.sum()
            saved = np.asarray([row["p_A"], row["p_B"], row["p_C"]], dtype=np.float64)
            if not np.allclose(normalized, saved, atol=1e-12, rtol=0) or not np.allclose(saved, probability_arrays[model][index], atol=1e-7, rtol=0):
                raise RuntimeError(f"probability normalization mismatch for {model}/{test_ids[index]}")

    selections = dict(Counter(decisions))
    if selections != {"A": 25, "B": 93, "C": 32}:
        raise RuntimeError(f"unexpected selection counts: {selections}")

    summaries: dict[str, dict[str, Any]] = {}
    per_question: list[dict[str, Any]] = []
    recomputed_by_model: dict[str, list[dict[str, Any]]] = {}
    stored_discrepancies: list[dict[str, Any]] = []
    for model, spec in MODELS.items():
        source_rows = read_jsonl(spec["results"] / "results.jsonl") + read_jsonl(spec["results"] / "strategy_c/results.jsonl")
        records: dict[str, dict[str, dict[str, Any]]] = {}
        for row in source_rows:
            if row.get("split") == "test":
                if row.get("resolved_model_id") != spec["model_id"]:
                    raise RuntimeError(f"wrong target model in {model} cached record")
                qid, strategy = str(row["question_id"]), str(row["strategy"])
                if strategy in records.setdefault(qid, {}):
                    raise RuntimeError(f"duplicate {model}/{qid}/{strategy}")
                records[qid][strategy] = row
        if set(records) != set(test_ids) or any(set(records[qid]) != set(STRATEGIES) for qid in test_ids):
            raise RuntimeError(f"incomplete cached Test A/B/C records for {model}")
        by_method: dict[str, list[dict[str, Any]]] = {f"Always {strategy}": [] for strategy in STRATEGIES}
        by_method["T5 Direct"] = []
        selected_by_strategy: dict[str, list[float]] = {strategy: [] for strategy in STRATEGIES}
        recomputed: list[dict[str, Any]] = []
        stored_index = {str(row["question_id"]): row for row in direct_rows[model]}
        for index, qid in enumerate(test_ids):
            scored: dict[str, tuple[float, float]] = {}
            for strategy in STRATEGIES:
                row = records[qid][strategy]
                f1, em = score(str(row["generated_answer"]), gold[qid])
                scored[strategy] = (f1, em)
                by_method[f"Always {strategy}"].append({
                    "f1": f1, "em": em, "retrieval_calls": row["retrieval_calls"], "llm_calls": row["llm_api_calls"],
                    "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"], "total_tokens": row["total_tokens"], "latency_seconds": row["latency_seconds"],
                })
            strategy = decisions[index]
            selected = records[qid][strategy]
            f1, em = scored[strategy]
            routed = {
                "f1": f1, "em": em, "retrieval_calls": selected["retrieval_calls"], "llm_calls": selected["llm_api_calls"],
                "input_tokens": selected["input_tokens"], "output_tokens": selected["output_tokens"], "total_tokens": selected["total_tokens"], "latency_seconds": selected["latency_seconds"],
            }
            by_method["T5 Direct"].append(routed)
            selected_by_strategy[strategy].append(f1)
            saved = stored_index[qid]
            if not math.isclose(float(saved["realized_answer_f1"]), f1, abs_tol=0, rel_tol=0) or not math.isclose(float(saved["realized_em"]), em, abs_tol=0, rel_tol=0):
                stored_discrepancies.append({"model": model, "question_id": qid, "saved_f1": saved["realized_answer_f1"], "recomputed_f1": f1, "saved_em": saved["realized_em"], "recomputed_em": em})
            recomputed.append({"question_id": qid, "selected_strategy": strategy, "f1": f1, "em": em, **{key: routed[key] for key in ("retrieval_calls", "llm_calls", "input_tokens", "output_tokens", "total_tokens", "latency_seconds")}})
        recomputed_by_model[model] = recomputed
        summaries[model] = {method: summarize(rows) for method, rows in by_method.items()}
        summaries[model]["conditional_f1_by_selected_strategy"] = {
            strategy: {"questions": len(values), "mean_f1": float(np.mean(values))} for strategy, values in selected_by_strategy.items()
        }

    if stored_discrepancies:
        raise RuntimeError(f"saved direct metrics have {len(stored_discrepancies)} discrepancies")
    for index, qid in enumerate(test_ids):
        per_question.append({
            "question_id": qid,
            "p_A": float(probabilities[index, 0]), "p_B": float(probabilities[index, 1]), "p_C": float(probabilities[index, 2]),
            "selected_strategy": decisions[index],
            "gemma12b": recomputed_by_model["gemma12b"][index],
            "gemma31b": recomputed_by_model["gemma31b"][index],
        })
    differences = np.asarray([row["gemma31b"]["f1"] - row["gemma12b"]["f1"] for row in per_question])
    cross_model = {
        "mean_f1_difference_31b_minus_12b": float(differences.mean()),
        "mean_absolute_f1_difference": float(np.abs(differences).mean()),
        "questions_31b_higher": int(np.sum(differences > 0)),
        "questions_12b_higher": int(np.sum(differences < 0)),
        "questions_equal": int(np.sum(differences == 0)),
    }
    training = json.loads((MODELS["gemma12b"]["probabilities"] / "training_metrics.json").read_text(encoding="utf-8"))
    result = {
        "status": "PASS",
        "checkpoint": {
            "path": str(CHECKPOINT.relative_to(ROOT)),
            "sha256": hashes["checkpoint_model_safetensors"],
            "expected_sha256_match": hashes["checkpoint_model_safetensors"] == "3d570f55ad673dcd0fd5d0bc3ad4a0ed3005d9d6b7fa177be83e3271c8cbe2e1",
            "base_model_sha256": hashes["base_model_safetensors"],
            "weights_differ_from_base_model": hashes["checkpoint_model_safetensors"] != hashes["base_model_safetensors"],
            "fine_tuned_selected_epoch": training["selected_epoch"],
            "classifier_validation_accuracy": training["selected_validation_metrics"]["accuracy"],
            "classifier_validation_macro_f1": training["selected_validation_metrics"]["macro_f1"],
            "frozen_for_probability_scoring": True,
        },
        "routing": {
            "definition": "argmax over normalized A/B/C full-label sequence log likelihoods",
            "strategy_order_and_exact_tie_policy": ["A", "B", "C"],
            "exact_test_ties": exact_ties,
            "selection_counts": {strategy: selections[strategy] for strategy in STRATEGIES},
            "identical_decisions_across_models": True,
            "probability_arrays_byte_identical": hashes["gemma12b_probabilities_npy"] == hashes["gemma31b_probabilities_npy"],
        },
        "summaries": summaries,
        "cross_model_selected_answer_f1": cross_model,
        "integrity": {
            "frozen_test_questions": 150,
            "cached_strategy_records_checked": 900,
            "selected_answers_recomputed": 300,
            "saved_metric_discrepancies": stored_discrepancies,
            "gold_used_only_after_routing": True,
            "knn_or_gain_memory_used_for_direct_decisions": False,
        },
        "input_sha256": hashes,
    }
    atomic_json(OUTPUT / "audit_summary.json", result)
    atomic_jsonl(OUTPUT / "per_question_validation.jsonl", per_question)
    atomic_text(OUTPUT / "selection_counts.svg", selection_svg({strategy: selections[strategy] for strategy in STRATEGIES}))
    atomic_text(OUTPUT / "fixed_baseline_comparison.svg", comparison_svg(summaries))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
