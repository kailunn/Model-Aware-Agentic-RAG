"""Recompute merged Gemma 31B A/B/C metrics from saved answers and gold data."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "adaptive-rag"))
from metrics.drop_answer_em_f1 import DropAnswerEmAndF1  # noqa: E402


OUTPUT = REPO_ROOT / "research/results/hotpotqa_v1/gemma31b/merged_abc_validation.json"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def main() -> int:
    manifests = {
        split: read_jsonl(REPO_ROOT / "research/data/splits/hotpotqa_v1/inference" / f"{split}.jsonl")
        for split in ("calibration", "validation", "test")
    }
    canonical_root = REPO_ROOT / "research/results/hotpotqa_v1/gemma31b"
    canonical = read_jsonl(canonical_root / "results.jsonl") + read_jsonl(canonical_root / "strategy_c/results.jsonl")
    records: dict[str, dict[str, dict]] = {}
    for row in canonical:
        records.setdefault(str(row["question_id"]), {})[str(row["strategy"])] = row
    if len(records) != 225 or any(set(value) != {"A", "B", "C"} for value in records.values()):
        raise RuntimeError("canonical A/B/C records are incomplete")
    source_hashes = json.loads((canonical_root / "offline_routing_input_provenance.json").read_text())["source_sha256"]
    answers: dict[str, list[str]] = {}
    for split, expected in (("calibration", 50), ("validation", 25), ("test", 150)):
        gold = read_jsonl(REPO_ROOT / "research/data/splits/hotpotqa_v1" / f"{split}.jsonl")
        if len(gold) != expected:
            raise RuntimeError(f"invalid gold count for {split}")
        for row in gold:
            spans = [span for obj in row["answers_objects"] for span in obj["spans"]]
            if not spans:
                raise RuntimeError(f"no gold answer spans for {row['question_id']}")
            answers[str(row["question_id"])] = spans

    aggregates: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    discrepancies: list[dict] = []
    for split, questions in manifests.items():
        for strategy in ("A", "B", "C"):
            rows = [records[str(question["question_id"])][strategy] for question in questions]
            for row in rows:
                metric = DropAnswerEmAndF1()
                metric([str(row["generated_answer"])], [answers[str(row["question_id"])]])
                computed = metric.get_metric()
                if not np.isclose(float(row["f1"]), float(computed["f1"]), atol=0, rtol=0) or not np.isclose(float(row["exact_match"]), float(computed["em"]), atol=0, rtol=0):
                    discrepancies.append({"question_id": row["question_id"], "strategy": strategy, "stored_f1": row["f1"], "computed_f1": computed["f1"], "stored_em": row["exact_match"], "computed_em": computed["em"]})
            aggregates[split][strategy] = {
                "records": len(rows),
                "mean_f1": float(np.mean([row["f1"] for row in rows])),
                "mean_em": float(np.mean([row["exact_match"] for row in rows])),
                "mean_retrieval_calls": float(np.mean([row["retrieval_calls"] for row in rows])),
                "mean_llm_calls": float(np.mean([row["llm_api_calls"] for row in rows])),
                "mean_total_tokens": float(np.mean([row["total_tokens"] for row in rows])),
                "mean_latency_seconds": float(np.mean([row["latency_seconds"] for row in rows])),
            }
    if discrepancies:
        raise RuntimeError(f"{len(discrepancies)} per-question metric discrepancies")
    result = {
        "status": "PASS",
        "model_id": "google/gemma-4-31B-it-qat-w4a16-ct",
        "records": 675,
        "questions": 225,
        "per_question_f1_em_recomputed": 675,
        "discrepancies": discrepancies,
        "aggregates": aggregates,
        "source_sha256": source_hashes,
        "strategy_c_primary_run": "E1C_20261117T052753Z_7b283358",
        "tyler_independent_c_raw_records_available": False,
    }
    atomic_json(OUTPUT, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
