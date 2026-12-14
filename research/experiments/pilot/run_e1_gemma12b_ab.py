"""Run and validate the frozen HotpotQA E1 Gemma 12B A/B experiment.

This entry point deliberately keeps evaluation manifests outside the upstream
model graph.  It reads an answer-free/context-free manifest for execution and
opens the corresponding frozen evaluation manifest only after generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping


REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".pilot-cache" / "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(REPO_ROOT / ".pilot-cache" / "huggingface" / "transformers"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from .adaptive_rag_bridge import AdaptiveRAGNRPGenerator
from .nrp_adapter import NRPChatAdapter, NRPConfig, NRPConfigurationError, NRPRequestError
from .pipeline import (
    RESOLVED_MODEL_IDS,
    STRATEGIES,
    PilotPaths,
    ResourceValidationError,
    aggregate_trace,
    build_upstream_backends,
    capture_retrieval_trace,
    classify_error,
    directory_sha256s,
    file_sha256,
    read_selected_examples,
    score_answer,
    upstream_import_context,
    validate_resources,
)
from .run import load_env_file


MODEL_ALIAS = "gemma-small"
EXPECTED_MODEL_ID = "google/gemma-4-12B-it-qat-w4a16-ct"
DATASET_VERSION = "hotpotqa_v1"
SPLITS = (("calibration", 50), ("validation", 25), ("test", 150))
STRATEGY_CODES = ("A", "B")
OUTPUT_ROOT = REPO_ROOT / "research/results/hotpotqa_v1/gemma12b"
REPORT_PATH = REPO_ROOT / "research/reports/E1_gemma12b_AB_full_inference.md"
FROZEN_ROOT = REPO_ROOT / "research/data/splits/hotpotqa_v1"
PHASE0_MANIFEST = REPO_ROOT / "research/results/hotpotqa_500_question_manifest_seed100.json"
ENV_PATH = Path(__file__).with_name(".env")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, ensure_ascii=False)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(payload, ensure_ascii=False) + "\n")
        output.flush()
        os.fsync(output.fileno())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def manifest_rows(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    if not rows:
        raise ResourceValidationError(f"empty frozen manifest: {path}")
    return rows


def projected_record(record: Mapping[str, Any]) -> dict[str, Any]:
    return {key: record[key] for key in ("dataset", "question_id", "question_text", "level", "type")}


def verify_frozen_manifests() -> dict[str, Any]:
    metadata_path = FROZEN_ROOT / "split_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("version") != DATASET_VERSION:
        raise ResourceValidationError("frozen dataset version mismatch")
    phase0 = json.loads(PHASE0_MANIFEST.read_text(encoding="utf-8"))
    phase0_ids = {str(value) for value in phase0["question_ids"]}
    global_ids: list[str] = []
    details: dict[str, Any] = {}
    forbidden = {
        "answer", "answers", "answers_objects", "context", "contexts", "gold_contexts",
        "pinned_contexts", "supporting_facts", "oracle_strategy", "f1",
    }
    for split, expected in SPLITS:
        evaluation_path = FROZEN_ROOT / f"{split}.jsonl"
        inference_path = FROZEN_ROOT / "inference" / f"{split}.jsonl"
        evaluation = manifest_rows(evaluation_path)
        inference = manifest_rows(inference_path)
        if len(evaluation) != expected or len(inference) != expected:
            raise ResourceValidationError(f"{split} count mismatch: {len(evaluation)}/{len(inference)} != {expected}")
        evaluation_ids = [str(row["question_id"]) for row in evaluation]
        inference_ids = [str(row["question_id"]) for row in inference]
        if len(set(evaluation_ids)) != expected:
            raise ResourceValidationError(f"duplicate IDs within {split}")
        if evaluation_ids != inference_ids:
            raise ResourceValidationError(f"ID/order mismatch between {split} manifests")
        if [projected_record(row) for row in evaluation] != inference:
            raise ResourceValidationError(f"question projection mismatch between {split} manifests")
        leaked = sorted(set().union(*(set(row) & forbidden for row in inference)))
        if leaked:
            raise ResourceValidationError(f"gold/model-unsafe fields in inference/{split}: {', '.join(leaked)}")
        overlap = set(evaluation_ids) & phase0_ids
        if overlap:
            raise ResourceValidationError(f"{split} overlaps Phase 0 by {len(overlap)} question(s)")
        global_ids.extend(evaluation_ids)
        details[split] = {
            "count": expected,
            "evaluation_sha256": file_sha256(evaluation_path),
            "inference_sha256": file_sha256(inference_path),
            "question_ids": evaluation_ids,
        }
    if len(global_ids) != 225 or len(set(global_ids)) != 225:
        raise ResourceValidationError("frozen split IDs are not 225 globally unique questions")
    return {
        "version": DATASET_VERSION,
        "metadata_sha256": file_sha256(metadata_path),
        "phase0_manifest_sha256": file_sha256(PHASE0_MANIFEST),
        "phase0_overlap": 0,
        "total_questions": 225,
        "splits": details,
    }


def current_git() -> tuple[str, str]:
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    return branch, commit


def experiment_paths(dataset_path: Path) -> PilotPaths:
    return PilotPaths(
        repo_root=REPO_ROOT,
        upstream_root=REPO_ROOT / "adaptive-rag",
        dataset_path=dataset_path,
        retriever_address_path=REPO_ROOT / "adaptive-rag/.retriever_address.jsonnet",
        results_root=OUTPUT_ROOT,
    )


def configuration_payload(config: NRPConfig | None = None) -> dict[str, Any]:
    upstream = REPO_ROOT / "adaptive-rag"
    specs = [spec for spec in STRATEGIES if spec.code in STRATEGY_CODES]
    payload: dict[str, Any] = {
        "model_alias": MODEL_ALIAS,
        "expected_resolved_model_id": EXPECTED_MODEL_ID,
        "strategy_config_sha256": {spec.code: file_sha256(spec.config_path(upstream, "hotpotqa")) for spec in specs},
        "retriever_address_config_sha256": file_sha256(upstream / ".retriever_address.jsonnet"),
        "prompt_file_sha256": directory_sha256s(upstream / "prompts/hotpotqa"),
        "decoding": {"max_tokens": 300, "temperature": 0, "top_p": 1, "stop": ["\\n"], "enable_thinking": False},
        "retrieval_corpus": "hotpotqa",
        "dataset_version": DATASET_VERSION,
    }
    if config is not None:
        payload["adapter"] = {
            "api_base": config.api_base,
            "timeout_seconds": config.timeout_seconds,
            "max_retries": config.max_retries,
            "backoff_initial_seconds": config.backoff_initial_seconds,
            "backoff_max_seconds": config.backoff_max_seconds,
            "max_concurrency": config.max_concurrency,
        }
    return payload


def configuration_id(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def gold_reference_after_generation(split: str, question_id: str) -> tuple[str, ...]:
    """Open the evaluation-only file after generation and reproduce the upstream answer format."""
    candidates: list[tuple[str, ...]] = []
    for row in manifest_rows(FROZEN_ROOT / f"{split}.jsonl"):
        if str(row["question_id"]) != question_id:
            continue
        for answer in row["answers_objects"]:
            if answer["number"]:
                formatted: Any = answer["number"]
            elif answer["spans"]:
                formatted = answer["spans"]
            else:
                date = answer["date"]
                formatted = date["day"] + "-" + date["month"] + "-" + date["year"]
            candidates.append(tuple(formatted) if isinstance(formatted, list) else tuple(str(formatted)))
        break
    if not candidates:
        raise ResourceValidationError(f"evaluation answer unavailable for {split}/{question_id}")
    # Match MultiParaRCReader exactly: most-common tuple, with first occurrence breaking ties.
    return Counter(candidates).most_common(1)[0][0]


def trace_attempts(path: Path) -> int | None:
    records = read_jsonl(path)
    values = [row.get("attempts") for row in records if row.get("status") == "ok"]
    if not values or any(not isinstance(value, int) for value in values):
        return None
    return sum(int(value) for value in values)


def retrieved_ids(path: Path) -> list[str]:
    identifiers: list[str] = []
    for row in read_jsonl(path):
        retrieval = ((row.get("response") or {}).get("retrieval") or [])
        for document in retrieval:
            if isinstance(document, dict) and document.get("id") is not None:
                identifiers.append(str(document["id"]))
    return identifiers


def completed_map(config_id: str) -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row.get("question_id")), str(row.get("strategy")))
        if key in completed:
            raise ResourceValidationError(f"duplicate successful output record: {key}")
        if row.get("configuration_id") != config_id:
            raise ResourceValidationError("existing E1 result uses an incompatible configuration")
        if row.get("status") == "complete":
            completed[key] = row
    return completed


def write_checkpoint(completed: Mapping[tuple[str, str], Any], last: Mapping[str, Any] | None = None) -> None:
    counts: dict[str, dict[str, int]] = {split: {code: 0 for code in STRATEGY_CODES} for split, _ in SPLITS}
    for row in completed.values():
        counts[row["split"]][row["strategy"]] += 1
    atomic_json(OUTPUT_ROOT / "checkpoint.json", {
        "updated_utc": utc_now(), "completed": len(completed), "expected": 450,
        "counts": counts, "last_completed": last,
    })


def log(message: str) -> None:
    rendered = f"{utc_now()} {message}"
    print(rendered, flush=True)
    append_jsonl(OUTPUT_ROOT / "execution_log.jsonl", {"timestamp_utc": utc_now(), "message": message})


def execute() -> int:
    audit = verify_frozen_manifests()
    load_env_file(ENV_PATH)
    config = NRPConfig.from_env()
    if config.max_concurrency != 1:
        raise ResourceValidationError("E1 requires conservative sequential execution (NRP_MAX_CONCURRENCY=1)")
    config_payload = configuration_payload(config)
    config_id = configuration_id(config_payload)
    branch, commit = current_git()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "traces").mkdir(exist_ok=True)
    metadata_path = OUTPUT_ROOT / "run_metadata.json"
    metadata = {
        "experiment": "E1_gemma12b_AB_full_inference", "started_or_resumed_utc": utc_now(),
        "git_branch": branch, "git_commit": commit, "python": sys.version.split()[0],
        "configuration_id": config_id, "configuration": config_payload, "dataset_audit": audit,
        "execution_order": [split for split, _ in SPLITS], "strategies": list(STRATEGY_CODES),
        "model_input_schema": "inference_safe", "evaluation_boundary": "post_generation_only",
    }
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("configuration_id") != config_id:
            raise ResourceValidationError("existing run metadata has a different configuration ID")
    else:
        atomic_json(metadata_path, metadata)

    completed = completed_map(config_id)
    write_checkpoint(completed)
    adapter = NRPChatAdapter(config)
    specs = {spec.code: spec for spec in STRATEGIES if spec.code in STRATEGY_CODES}
    log(f"starting/resuming E1 with {len(completed)}/450 valid completed records")

    for split, expected in SPLITS:
        inference_path = FROZEN_ROOT / "inference" / f"{split}.jsonl"
        question_ids = audit["splits"][split]["question_ids"]
        paths = experiment_paths(inference_path)
        validate_resources(paths, "hotpotqa")
        with upstream_import_context(paths.upstream_root):
            all_backends = build_upstream_backends(paths, "hotpotqa")
            backends = {code: all_backends[code] for code in STRATEGY_CODES}
            example_maps = {
                code: {example["qid"]: example for example in read_selected_examples(backend, inference_path, question_ids)}
                for code, backend in backends.items()
            }
            for question_id in question_ids:
                for code in STRATEGY_CODES:
                    key = (question_id, code)
                    if key in completed:
                        continue
                    spec = specs[code]
                    safe_id = hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:16]
                    stem = f"{split}_{safe_id}_{code}"
                    llm_trace = OUTPUT_ROOT / "traces" / f"{stem}_llm.jsonl"
                    retrieval_trace = OUTPUT_ROOT / "traces" / f"{stem}_retrieval.jsonl"
                    # Stale traces represent an incomplete attempt; never mix them with a resume.
                    attempt_number = 1
                    while llm_trace.exists() or retrieval_trace.exists():
                        attempt_number += 1
                        llm_trace = OUTPUT_ROOT / "traces" / f"{stem}_attempt{attempt_number}_llm.jsonl"
                        retrieval_trace = OUTPUT_ROOT / "traces" / f"{stem}_attempt{attempt_number}_retrieval.jsonl"
                    generator = AdaptiveRAGNRPGenerator(
                        adapter, model=MODEL_ALIAS, metadata_path=llm_trace, max_tokens=300,
                        temperature=0, top_p=1, stop=["\n"], enable_thinking=False,
                    )
                    started = time.perf_counter()
                    answer: Any = ""
                    chain = ""
                    retrieval_calls = 0
                    error_value: str | None = None
                    try:
                        with capture_retrieval_trace(retrieval_trace):
                            answer, chain, retrieval_calls = backends[code].execute(example_maps[code][question_id], generator)
                        # Gold is opened only after the model-facing execution has returned.
                        reference = gold_reference_after_generation(split, question_id)
                        f1, exact_match = score_answer("hotpotqa", answer, reference)
                    except NRPRequestError as error:
                        error_value = f"api:{error.category}"
                        f1 = exact_match = None
                    except Exception as error:
                        error_value = classify_error(error)
                        f1 = exact_match = None
                    retrieval_calls = int(getattr(backends[code], "last_retrieval_calls", retrieval_calls))
                    trace = aggregate_trace(llm_trace)
                    attempts = trace_attempts(llm_trace)
                    retry_count = None if attempts is None else attempts - trace["llm_request_count"]
                    generated = answer[0] if isinstance(answer, list) and answer else answer
                    record = {
                        "question_id": question_id, "split": split, "dataset": "hotpotqa",
                        "model_alias": MODEL_ALIAS, "resolved_model_id": trace["resolved_model_id"],
                        "strategy": code, "strategy_name": spec.name,
                        "generated_answer": str(generated or ""), "exact_match": exact_match, "f1": f1,
                        "retrieval_calls": retrieval_calls, "llm_api_calls": trace["llm_request_count"],
                        "input_tokens": trace["input_tokens"], "output_tokens": trace["output_tokens"],
                        "total_tokens": trace["total_tokens"], "latency_seconds": time.perf_counter() - started,
                        "llm_latency_seconds": trace["latency"],
                        "status": "complete" if error_value is None else "failed", "error": error_value,
                        "retry_count": retry_count, "configuration_id": config_id,
                        "dataset_version": DATASET_VERSION,
                        "retrieved_document_ids": retrieved_ids(retrieval_trace) if code == "B" else [],
                        "llm_trace_file": str(llm_trace.relative_to(OUTPUT_ROOT)),
                        "retrieval_trace_file": str(retrieval_trace.relative_to(OUTPUT_ROOT)),
                        "attempt_number": attempt_number,
                    }
                    valid = (
                        error_value is None and record["generated_answer"].strip()
                        and trace["resolved_model_id"] == EXPECTED_MODEL_ID
                        and isinstance(f1, float) and 0.0 <= f1 <= 1.0
                        and isinstance(exact_match, float) and 0.0 <= exact_match <= 1.0
                        and (code != "A" or retrieval_calls == 0)
                        and (code != "B" or retrieval_calls == 1)
                    )
                    if valid:
                        append_jsonl(OUTPUT_ROOT / "results.jsonl", record)
                        completed[key] = record
                        write_checkpoint(completed, {"split": split, "question_id": question_id, "strategy": code})
                        log(f"completed {split} {question_id} {code} ({len(completed)}/450)")
                    else:
                        if error_value is None:
                            record["status"] = "failed"
                            record["error"] = "integrity_validation_failed"
                        append_jsonl(OUTPUT_ROOT / "attempts.jsonl", record)
                        write_checkpoint(completed)
                        log(f"failed {split} {question_id} {code}: {record['error']}")
                        # Stop on the first persistent/invalid record; a resume will use a fresh trace.
                        finalize(config_id, audit)
                        return 2
        log(f"finished split {split}: {expected * 2} expected records")
    return finalize(config_id, audit)


def integrity_summary(config_id: str, audit: Mapping[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    failures = read_jsonl(OUTPUT_ROOT / "attempts.jsonl")
    expected_keys = {
        (qid, split, strategy)
        for split, _ in SPLITS for qid in audit["splits"][split]["question_ids"] for strategy in STRATEGY_CODES
    }
    keys = [(row.get("question_id"), row.get("split"), row.get("strategy")) for row in rows]
    key_counts = Counter(keys)
    invalid: list[str] = []
    for index, row in enumerate(rows, 1):
        label = f"row {index} {row.get('split')}/{row.get('question_id')}/{row.get('strategy')}"
        if tuple(keys[index - 1]) not in expected_keys: invalid.append(label + ": unexpected key")
        if row.get("model_alias") != MODEL_ALIAS or row.get("resolved_model_id") != EXPECTED_MODEL_ID: invalid.append(label + ": model mismatch")
        if row.get("configuration_id") != config_id: invalid.append(label + ": configuration mismatch")
        if row.get("status") != "complete" or not str(row.get("generated_answer", "")).strip(): invalid.append(label + ": invalid completion")
        if not isinstance(row.get("f1"), (int, float)) or not 0 <= row["f1"] <= 1: invalid.append(label + ": invalid F1")
        if not isinstance(row.get("exact_match"), (int, float)) or not 0 <= row["exact_match"] <= 1: invalid.append(label + ": invalid EM")
        if row.get("strategy") == "A" and row.get("retrieval_calls") != 0: invalid.append(label + ": A retrieval call")
        if row.get("strategy") == "B" and row.get("retrieval_calls") != 1: invalid.append(label + ": B retrieval count")
    duplicates = [key for key, count in key_counts.items() if count != 1]
    actual_keys = set(keys)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    counts: dict[str, dict[str, dict[str, int]]] = {}
    for split, expected in SPLITS:
        counts[split] = {}
        for strategy in STRATEGY_CODES:
            completed = sum(1 for row in rows if row.get("split") == split and row.get("strategy") == strategy)
            counts[split][strategy] = {"completed": completed, "expected": expected, "missing": expected - completed}
    return {
        "generated_utc": utc_now(), "completed": len(rows), "expected": 450,
        "counts": counts, "failed_attempts": len(failures), "missing": [list(key) for key in missing],
        "unexpected": [list(key) for key in unexpected], "duplicates": [list(key) for key in duplicates],
        "invalid": invalid, "valid": len(rows) == 450 and not missing and not unexpected and not duplicates and not invalid,
    }


def aggregate_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    values = list(rows)
    def total(field: str) -> int | float | None:
        present = [row.get(field) for row in values]
        return sum(present) if present and all(value is not None for value in present) else None
    return {
        "records": len(values), "mean_f1": sum(float(row["f1"]) for row in values) / len(values) if values else None,
        "mean_exact_match": sum(float(row["exact_match"]) for row in values) / len(values) if values else None,
        "mean_latency_seconds": sum(float(row["latency_seconds"]) for row in values) / len(values) if values else None,
        "mean_retrieval_calls": sum(int(row["retrieval_calls"]) for row in values) / len(values) if values else None,
        "llm_api_calls": total("llm_api_calls"), "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"), "total_tokens": total("total_tokens"),
        "latency_seconds": total("latency_seconds"), "retries": total("retry_count"),
    }


def prepare_knn(rows: list[dict[str, Any]]) -> None:
    calibration = {code: {} for code in STRATEGY_CODES}
    for row in rows:
        if row["split"] == "calibration":
            calibration[row["strategy"]][row["question_id"]] = row
    output = OUTPUT_ROOT / "knn_integration/calibration_AB.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for safe in manifest_rows(FROZEN_ROOT / "inference/calibration.jsonl"):
            qid = str(safe["question_id"])
            if qid not in calibration["A"] or qid not in calibration["B"]:
                continue
            a, b = calibration["A"][qid], calibration["B"][qid]
            handle.write(json.dumps({
                "question_id": qid, "split": "calibration", "dataset_version": DATASET_VERSION,
                "model_alias": MODEL_ALIAS, "f1_A": a["f1"], "f1_B": b["f1"],
                "gain_B": b["f1"] - a["f1"], "f1_C": None, "gain_C": None,
                "configuration_id": a["configuration_id"],
            }, ensure_ascii=False) + "\n")
        handle.flush(); os.fsync(handle.fileno())
    os.replace(temporary, output)


def render_report(summary: Mapping[str, Any], audit: Mapping[str, Any], config_id: str, metrics: Mapping[str, Any]) -> str:
    metadata = json.loads((OUTPUT_ROOT / "run_metadata.json").read_text(encoding="utf-8"))
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    status = "COMPLETE" if summary["valid"] else ("PARTIAL" if rows else "BLOCKED")
    lines = [
        "# E1 — Gemma 12B A/B Full HotpotQA Inference", "", f"**Final status: {status}**", "",
        "## A. Experiment Setup", "",
        f"- Git branch: `{metadata['git_branch']}`", f"- Git commit: `{metadata['git_commit']}`",
        f"- Environment: `.venv-pilot`; Python {metadata['python']}", f"- Model alias: `{MODEL_ALIAS}`",
        f"- Resolved model ID: `{EXPECTED_MODEL_ID}`", "- Elasticsearch: OSS 7.10.2; `hotpotqa` index: 5,233,329 documents",
        f"- Dataset version: `{DATASET_VERSION}`", f"- Configuration ID: `{config_id}`",
        "- Prompt/decoding: unchanged Phase 0 Adaptive-RAG prompts; max tokens 300; temperature 0; top-p 1; stop `\\n`; thinking disabled",
        "- Retrieval: unchanged single-step `oner_qa_gpt_hotpotqa.jsonnet`, HotpotQA corpus, five-hit upstream retriever",
        "- Execution: sequential (concurrency 1), calibration → validation → test, manifest order, A then B per question",
        "", "Frozen manifest SHA-256:", "",
    ]
    for split, _ in SPLITS:
        detail = audit["splits"][split]
        lines += [f"- `{split}.jsonl`: `{detail['evaluation_sha256']}`", f"- `inference/{split}.jsonl`: `{detail['inference_sha256']}`"]
    lines += [f"- `split_metadata.json`: `{audit['metadata_sha256']}`", "", "Exact execution command:", "", "```sh", ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --execute", "```", "", "## B. Completion Summary", "", "| Split | Strategy | Completed | Failed attempts | Missing | Expected |", "|---|---:|---:|---:|---:|---:|"]
    attempts = read_jsonl(OUTPUT_ROOT / "attempts.jsonl")
    for split, _ in SPLITS:
        for code in STRATEGY_CODES:
            entry = summary["counts"][split][code]
            failed = sum(1 for row in attempts if row.get("split") == split and row.get("strategy") == code)
            lines.append(f"| {split} | {code} | {entry['completed']} | {failed} | {entry['missing']} | {entry['expected']} |")
    lines += ["", "## C. Main Results", "", "| Split | Strategy | Completed / Expected | Mean F1 | Mean EM | Mean Latency (s) | Mean Retrieval Calls |", "|---|---:|---:|---:|---:|---:|---:|"]
    for split, expected in SPLITS:
        for code in STRATEGY_CODES:
            selected = [row for row in rows if row["split"] == split and row["strategy"] == code]
            item = aggregate_metrics(selected)
            fmt = lambda value: "n/a" if value is None else f"{value:.4f}"
            lines.append(f"| {split} | {code} | {len(selected)} / {expected} | {fmt(item['mean_f1'])} | {fmt(item['mean_exact_match'])} | {fmt(item['mean_latency_seconds'])} | {fmt(item['mean_retrieval_calls'])} |")
    overall = metrics["overall"]
    lines += ["", "## D. Resource Usage", "", f"- Total LLM API calls: {overall['llm_api_calls'] if overall['llm_api_calls'] is not None else 'unavailable'}", f"- Total reported input tokens: {overall['input_tokens'] if overall['input_tokens'] is not None else 'unavailable'}", f"- Total reported output tokens: {overall['output_tokens'] if overall['output_tokens'] is not None else 'unavailable'}", f"- Total reported tokens: {overall['total_tokens'] if overall['total_tokens'] is not None else 'unavailable'}", f"- Total end-to-end inference latency: {overall['latency_seconds']:.3f} seconds" if overall['latency_seconds'] is not None else "- Total end-to-end inference latency: unavailable", f"- Retry count: {overall['retries'] if overall['retries'] is not None else 'unavailable'}", f"- Failed attempts: {summary['failed_attempts']}", "", "## E. Data Integrity", "", f"- Manifest consistency and exact question projection: {'PASS' if audit['total_questions'] == 225 else 'FAIL'}", f"- 225 unique IDs and zero Phase 0 overlap: {'PASS' if audit['phase0_overlap'] == 0 else 'FAIL'}", f"- Duplicate successful records: {len(summary['duplicates'])}", f"- Missing successful records: {len(summary['missing'])}", f"- Invalid successful records: {len(summary['invalid'])}", "- Evaluation consistency: upstream DROP EM/F1 utility; gold opened only after generation", "- Prompt leakage: inference-safe reader rejects answers, contexts, supporting facts, oracle labels, and per-question F1", "- Strategy A retrieval calls: required zero; Strategy B: original single-step graph and trace", "- Phase 0 outputs were read-only and not overwritten", "", "## F. Output Files", "", "- `results.jsonl` — machine-readable validated predictions", "- `attempts.jsonl` — failed/incomplete attempts, when present", "- `traces/*_llm.jsonl` — sanitized API accounting", "- `traces/*_retrieval.jsonl` — retrieval requests, document IDs, and responses", "- `checkpoint.json` — atomic resume checkpoint", "- `execution_log.jsonl` — incremental execution log", "- `summary_metrics.json` — aggregate validation and resource metrics", "- `knn_integration/calibration_AB.jsonl` — calibration-only A/B gain integration rows", "", "## G. Reproduction", "", "Start the existing retriever if it is not already running:", "", "```sh", ".venv-pilot/bin/python -m uvicorn serve:app --port 8000 --app-dir adaptive-rag/retriever_server", "```", "", "Reproduce or resume (already-completed valid records are skipped):", "", "```sh", ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --execute", "```", "", "Validate and regenerate the report without inference:", "", "```sh", ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_ab --validate", "```", "", "## H. Final Status", "", f"**{status}:** " + ("All 450 required records completed and validated." if status == "COMPLETE" else f"{len(rows)} valid records completed; {len(summary['missing'])} remain missing."), ""]
    return "\n".join(lines)


def finalize(config_id: str, audit: Mapping[str, Any]) -> int:
    summary = integrity_summary(config_id, audit)
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    grouped = {f"{split}_{code}": aggregate_metrics(row for row in rows if row["split"] == split and row["strategy"] == code) for split, _ in SPLITS for code in STRATEGY_CODES}
    metrics = {"generated_utc": utc_now(), "validation": summary, "by_split_strategy": grouped, "overall": aggregate_metrics(rows)}
    atomic_json(OUTPUT_ROOT / "summary_metrics.json", metrics)
    prepare_knn(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(summary, audit, config_id, metrics), encoding="utf-8")
    log(f"final validation: completed={summary['completed']}/450 valid={summary['valid']}")
    return 0 if summary["valid"] else 1


def validate_only() -> int:
    audit = verify_frozen_manifests()
    metadata_path = OUTPUT_ROOT / "run_metadata.json"
    if not metadata_path.exists():
        raise ResourceValidationError("no E1 run metadata exists")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return finalize(str(metadata["configuration_id"]), audit)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run or validate E1 Gemma 12B A/B inference.")
    mode = result.add_mutually_exclusive_group(required=True)
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--validate", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if EXPECTED_MODEL_ID != RESOLVED_MODEL_IDS[MODEL_ALIAS]:
            raise ResourceValidationError("repository alias/model mapping differs from the E1 assignment")
        return execute() if args.execute else validate_only()
    except (ResourceValidationError, NRPConfigurationError, ImportError, OSError, ValueError) as error:
        print(f"E1 failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
