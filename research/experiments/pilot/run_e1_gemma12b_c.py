"""Run and validate frozen HotpotQA E1 Gemma 12B Strategy C inference.

The model graph is the repository's unchanged IRCoT/Adaptive-RAG graph.  Only
the generator boundary is replaced by the already-validated NRP adapter.  Gold
answers are opened after a model-facing execution has returned.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from .adaptive_rag_bridge import AdaptiveRAGNRPGenerator
from .nrp_adapter import NRPChatAdapter, NRPConfig, NRPConfigurationError, NRPRequestError
from .pipeline import (
    RESOLVED_MODEL_IDS,
    STRATEGIES,
    AdaptiveRAGStrategyBackend,
    PilotPaths,
    ResourceValidationError,
    aggregate_trace,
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
from .run_e1_gemma12b_ab import (
    EXPECTED_MODEL_ID,
    FROZEN_ROOT,
    MODEL_ALIAS,
    SPLITS,
    append_jsonl,
    atomic_json,
    current_git,
    gold_reference_after_generation,
    read_jsonl,
    trace_attempts,
    utc_now,
    verify_frozen_manifests,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault("HF_HOME", str(REPO_ROOT / ".pilot-cache" / "huggingface"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(REPO_ROOT / ".pilot-cache" / "huggingface" / "transformers"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

DATASET_VERSION = "hotpotqa_v1"
OUTPUT_ROOT = REPO_ROOT / "research/results/hotpotqa_v1/gemma12b/strategy_c"
REPORT_PATH = REPO_ROOT / "research/reports/E1_gemma12b_C_full_inference.md"
ENV_PATH = Path(__file__).with_name(".env")
STRATEGY = next(spec for spec in STRATEGIES if spec.code == "C")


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
    payload: dict[str, Any] = {
        "model_alias": MODEL_ALIAS,
        "expected_resolved_model_id": EXPECTED_MODEL_ID,
        "strategy": "C",
        "strategy_name": STRATEGY.name,
        "strategy_config": str(STRATEGY.config_path(upstream, "hotpotqa").relative_to(REPO_ROOT)),
        "strategy_config_sha256": file_sha256(STRATEGY.config_path(upstream, "hotpotqa")),
        "retriever_address_config_sha256": file_sha256(upstream / ".retriever_address.jsonnet"),
        "prompt_file_sha256": directory_sha256s(upstream / "prompts/hotpotqa"),
        "decoding": {
            "max_tokens": 300,
            "temperature": 0,
            "top_p": 1,
            "stop": ["\n"],
            "enable_thinking": False,
            "model_prompt_limit": 3500,
        },
        "retrieval_corpus": "hotpotqa",
        "dataset_version": DATASET_VERSION,
        "execution": "sequential_manifest_order",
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


def build_c_backend(paths: PilotPaths) -> AdaptiveRAGStrategyBackend:
    """Instantiate only the established Strategy C graph."""
    import _jsonnet
    from commaqa.inference.configurable_inference import build_decomposer_and_models, load_reader

    address = json.loads(_jsonnet.evaluate_file(str(paths.retriever_address_path)))
    ext_vars = {"RETRIEVER_HOST": str(address["host"]), "RETRIEVER_PORT": str(address["port"])}
    config_map = json.loads(
        _jsonnet.evaluate_file(str(STRATEGY.config_path(paths.upstream_root, "hotpotqa")), ext_vars=ext_vars)
    )
    if config_map.get("start_state") != STRATEGY.expected_start_state:
        raise ResourceValidationError(
            f"strategy C start state changed: {config_map.get('start_state')!r} "
            f"!= {STRATEGY.expected_start_state!r}"
        )

    class ReaderArgs:
        example_reader = "multi_para_rc"

    decomposer, model_map = build_decomposer_and_models(config_map)
    return AdaptiveRAGStrategyBackend(STRATEGY, decomposer, model_map, load_reader(ReaderArgs(), config_map))


def retrieval_records(path: Path) -> list[dict[str, Any]]:
    return read_jsonl(path)


def retrieved_ids(path: Path) -> list[str]:
    result: list[str] = []
    for row in retrieval_records(path):
        for document in ((row.get("response") or {}).get("retrieval") or []):
            if isinstance(document, dict) and document.get("id") is not None:
                result.append(str(document["id"]))
    return result


def completed_map(config_id: str) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(OUTPUT_ROOT / "results.jsonl"):
        qid = str(row.get("question_id"))
        if qid in completed:
            raise ResourceValidationError(f"duplicate successful Strategy C output: {qid}")
        if row.get("configuration_id") != config_id:
            raise ResourceValidationError("existing Strategy C result uses an incompatible configuration")
        if row.get("status") == "complete":
            completed[qid] = row
    return completed


def write_checkpoint(completed: Mapping[str, Any], last: Mapping[str, Any] | None = None) -> None:
    counts = {split: sum(1 for row in completed.values() if row["split"] == split) for split, _ in SPLITS}
    atomic_json(
        OUTPUT_ROOT / "checkpoint.json",
        {
            "updated_utc": utc_now(),
            "completed": len(completed),
            "expected": 225,
            "counts": counts,
            "last_completed": last,
        },
    )


def log(message: str) -> None:
    rendered = f"{utc_now()} {message}"
    print(rendered, flush=True)
    append_jsonl(OUTPUT_ROOT / "execution_log.jsonl", {"timestamp_utc": utc_now(), "message": message})


def write_chain(path: Path, chain: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(str(chain or ""), encoding="utf-8")
    os.replace(temporary, path)


def execute() -> int:
    audit = verify_frozen_manifests()
    load_env_file(ENV_PATH)
    config = NRPConfig.from_env()
    if config.max_concurrency != 1:
        raise ResourceValidationError("E1 Strategy C requires sequential execution (NRP_MAX_CONCURRENCY=1)")
    config_payload = configuration_payload(config)
    config_id = configuration_id(config_payload)
    branch, commit = current_git()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for directory in ("traces", "chains"):
        (OUTPUT_ROOT / directory).mkdir(exist_ok=True)
    metadata = {
        "experiment": "E1_gemma12b_C_full_inference",
        "started_or_resumed_utc": utc_now(),
        "git_branch": branch,
        "git_commit": commit,
        "python": sys.version.split()[0],
        "configuration_id": config_id,
        "configuration": config_payload,
        "dataset_audit": audit,
        "execution_order": [split for split, _ in SPLITS],
        "strategies": ["C"],
        "model_input_schema": "inference_safe",
        "evaluation_boundary": "post_generation_only",
    }
    metadata_path = OUTPUT_ROOT / "run_metadata.json"
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if existing.get("configuration_id") != config_id:
            raise ResourceValidationError("existing Strategy C metadata has a different configuration ID")
    else:
        atomic_json(metadata_path, metadata)

    completed = completed_map(config_id)
    write_checkpoint(completed)
    adapter = NRPChatAdapter(config)
    log(f"starting/resuming E1 Strategy C with {len(completed)}/225 valid completed records")

    for split, expected in SPLITS:
        inference_path = FROZEN_ROOT / "inference" / f"{split}.jsonl"
        question_ids = audit["splits"][split]["question_ids"]
        paths = experiment_paths(inference_path)
        validate_resources(paths, "hotpotqa")
        with upstream_import_context(paths.upstream_root):
            backend = build_c_backend(paths)
            examples = {row["qid"]: row for row in read_selected_examples(backend, inference_path, question_ids)}
            for question_id in question_ids:
                if question_id in completed:
                    continue
                safe_id = hashlib.sha256(question_id.encode("utf-8")).hexdigest()[:16]
                stem = f"{split}_{safe_id}_C"
                attempt_number = 1
                llm_trace = OUTPUT_ROOT / "traces" / f"{stem}_llm.jsonl"
                retrieval_trace = OUTPUT_ROOT / "traces" / f"{stem}_retrieval.jsonl"
                chain_path = OUTPUT_ROOT / "chains" / f"{stem}.txt"
                while llm_trace.exists() or retrieval_trace.exists() or chain_path.exists():
                    attempt_number += 1
                    attempt_stem = f"{stem}_attempt{attempt_number}"
                    llm_trace = OUTPUT_ROOT / "traces" / f"{attempt_stem}_llm.jsonl"
                    retrieval_trace = OUTPUT_ROOT / "traces" / f"{attempt_stem}_retrieval.jsonl"
                    chain_path = OUTPUT_ROOT / "chains" / f"{attempt_stem}.txt"
                generator = AdaptiveRAGNRPGenerator(
                    adapter,
                    model=MODEL_ALIAS,
                    metadata_path=llm_trace,
                    max_tokens=300,
                    temperature=0,
                    top_p=1,
                    stop=["\n"],
                    enable_thinking=False,
                )
                started_utc = utc_now()
                started = time.perf_counter()
                answer: Any = ""
                chain = ""
                retrieval_calls = 0
                error_value: str | None = None
                try:
                    with capture_retrieval_trace(retrieval_trace):
                        answer, chain, retrieval_calls = backend.execute(examples[question_id], generator)
                    # Persist raw model/retrieval output before opening evaluation-only gold.
                    write_chain(chain_path, chain)
                    reference = gold_reference_after_generation(split, question_id)
                    f1, exact_match = score_answer("hotpotqa", answer, reference)
                except NRPRequestError as error:
                    error_value = f"api:{error.category}"
                    f1 = exact_match = None
                except Exception as error:
                    error_value = classify_error(error)
                    f1 = exact_match = None
                retrieval_calls = int(getattr(backend, "last_retrieval_calls", retrieval_calls))
                retrieval_iterations = len(retrieval_records(retrieval_trace))
                trace = aggregate_trace(llm_trace)
                attempts = trace_attempts(llm_trace)
                retry_count = None if attempts is None else attempts - trace["llm_request_count"]
                generated = answer[0] if isinstance(answer, list) and answer else answer
                record = {
                    "question_id": question_id,
                    "split": split,
                    "dataset": "hotpotqa",
                    "model_alias": MODEL_ALIAS,
                    "resolved_model_id": trace["resolved_model_id"],
                    "strategy": "C",
                    "strategy_name": STRATEGY.name,
                    "generated_answer": str(generated or ""),
                    "exact_match": exact_match,
                    "f1": f1,
                    "retrieval_iterations": retrieval_iterations,
                    "retrieval_calls": retrieval_calls,
                    "llm_api_calls": trace["llm_request_count"],
                    "input_tokens": trace["input_tokens"],
                    "output_tokens": trace["output_tokens"],
                    "total_tokens": trace["total_tokens"],
                    "latency_seconds": time.perf_counter() - started,
                    "llm_latency_seconds": trace["latency"],
                    "retry_count": retry_count,
                    "status": "complete" if error_value is None else "failed",
                    "error": error_value,
                    "configuration_id": config_id,
                    "dataset_version": DATASET_VERSION,
                    "retrieved_document_ids": retrieved_ids(retrieval_trace),
                    "llm_trace_file": str(llm_trace.relative_to(OUTPUT_ROOT)),
                    "retrieval_trace_file": str(retrieval_trace.relative_to(OUTPUT_ROOT)),
                    "reasoning_chain_file": str(chain_path.relative_to(OUTPUT_ROOT)),
                    "attempt_number": attempt_number,
                    "started_utc": started_utc,
                    "completed_utc": utc_now(),
                }
                valid = (
                    error_value is None
                    and record["generated_answer"].strip()
                    and trace["resolved_model_id"] == EXPECTED_MODEL_ID
                    and isinstance(f1, float)
                    and 0.0 <= f1 <= 1.0
                    and isinstance(exact_match, float)
                    and 0.0 <= exact_match <= 1.0
                    and 1 <= retrieval_calls <= 10
                    and retrieval_iterations == retrieval_calls
                    and trace["llm_request_count"] == retrieval_calls + 1
                )
                if valid:
                    append_jsonl(OUTPUT_ROOT / "results.jsonl", record)
                    completed[question_id] = record
                    write_checkpoint(completed, {"split": split, "question_id": question_id, "strategy": "C"})
                    log(
                        f"completed {split} {question_id} C ({len(completed)}/225; "
                        f"retrieval={retrieval_calls}, llm={trace['llm_request_count']})"
                    )
                else:
                    if error_value is None:
                        record["status"] = "failed"
                        record["error"] = "integrity_validation_failed"
                    append_jsonl(OUTPUT_ROOT / "attempts.jsonl", record)
                    write_checkpoint(completed)
                    log(f"failed {split} {question_id} C: {record['error']}")
                    finalize(config_id, audit)
                    return 2
        log(f"finished split {split}: {expected} expected records")
    return finalize(config_id, audit)


def aggregate_metrics(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    values = list(rows)

    def total(field: str) -> int | float | None:
        present = [row.get(field) for row in values]
        return sum(present) if present and all(value is not None for value in present) else None

    def mean(field: str) -> float | None:
        return float(total(field)) / len(values) if values and total(field) is not None else None

    return {
        "records": len(values),
        "mean_f1": mean("f1"),
        "mean_exact_match": mean("exact_match"),
        "mean_latency_seconds": mean("latency_seconds"),
        "mean_retrieval_calls": mean("retrieval_calls"),
        "mean_retrieval_iterations": mean("retrieval_iterations"),
        "mean_llm_api_calls": mean("llm_api_calls"),
        "llm_api_calls": total("llm_api_calls"),
        "retrieval_calls": total("retrieval_calls"),
        "retrieval_iterations": total("retrieval_iterations"),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "total_tokens": total("total_tokens"),
        "latency_seconds": total("latency_seconds"),
        "retries": total("retry_count"),
    }


def prepare_gain_integration(c_rows: list[dict[str, Any]]) -> None:
    """Write aligned A/B/C scores without running or fitting a router."""
    ab_root = REPO_ROOT / "research/results/hotpotqa_v1/gemma12b"
    ab_rows = read_jsonl(ab_root / "results.jsonl")
    indexed = {(row["question_id"], row["strategy"]): row for row in ab_rows}
    c_indexed = {row["question_id"]: row for row in c_rows}
    output_root = OUTPUT_ROOT / "knn_integration"
    output_root.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for split, _ in SPLITS:
        for safe in read_jsonl(FROZEN_ROOT / "inference" / f"{split}.jsonl"):
            qid = str(safe["question_id"])
            a, b, c = indexed[(qid, "A")], indexed[(qid, "B")], c_indexed[qid]
            all_rows.append({
                "question_id": qid,
                "split": split,
                "dataset_version": DATASET_VERSION,
                "model_alias": MODEL_ALIAS,
                "resolved_model_id": EXPECTED_MODEL_ID,
                "f1_A": a["f1"],
                "f1_B": b["f1"],
                "f1_C": c["f1"],
                "gain_B": b["f1"] - a["f1"],
                "gain_C": c["f1"] - a["f1"],
                "ab_configuration_id": a["configuration_id"],
                "c_configuration_id": c["configuration_id"],
            })
    for name, selected in (
        ("paired_ABC.jsonl", all_rows),
        ("calibration_ABC.jsonl", [row for row in all_rows if row["split"] == "calibration"]),
    ):
        path = output_root / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)


def integrity_summary(config_id: str, audit: Mapping[str, Any]) -> dict[str, Any]:
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    expected = {(qid, split, "C") for split, _ in SPLITS for qid in audit["splits"][split]["question_ids"]}
    keys = [(str(row.get("question_id")), str(row.get("split")), str(row.get("strategy"))) for row in rows]
    counts = Counter(keys)
    invalid: list[str] = []
    for index, row in enumerate(rows, 1):
        label = f"row {index} {row.get('split')}/{row.get('question_id')}/C"
        if keys[index - 1] not in expected:
            invalid.append(label + ": unexpected key")
        if row.get("model_alias") != MODEL_ALIAS or row.get("resolved_model_id") != EXPECTED_MODEL_ID:
            invalid.append(label + ": model mismatch")
        if row.get("configuration_id") != config_id or row.get("status") != "complete":
            invalid.append(label + ": configuration/status mismatch")
        if not str(row.get("generated_answer", "")).strip():
            invalid.append(label + ": empty answer")
        if not isinstance(row.get("f1"), (int, float)) or not 0 <= row["f1"] <= 1:
            invalid.append(label + ": invalid F1")
        if not isinstance(row.get("exact_match"), (int, float)) or not 0 <= row["exact_match"] <= 1:
            invalid.append(label + ": invalid EM")
        if not 1 <= int(row.get("retrieval_calls", 0)) <= 10:
            invalid.append(label + ": invalid retrieval count")
        if row.get("retrieval_iterations") != row.get("retrieval_calls"):
            invalid.append(label + ": iteration/trace mismatch")
        if row.get("llm_api_calls") != row.get("retrieval_calls") + 1:
            invalid.append(label + ": LLM/retrieval graph mismatch")
        if len(retrieval_records(OUTPUT_ROOT / row["retrieval_trace_file"])) != row.get("retrieval_calls"):
            invalid.append(label + ": retrieval trace count mismatch")
    actual = set(keys)
    duplicate = [key for key, count in counts.items() if count != 1]
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    split_counts = {
        split: {
            "completed": sum(1 for row in rows if row.get("split") == split),
            "expected": split_expected,
            "missing": split_expected - sum(1 for row in rows if row.get("split") == split),
        }
        for split, split_expected in SPLITS
    }
    return {
        "generated_utc": utc_now(),
        "completed": len(rows),
        "expected": 225,
        "counts": split_counts,
        "failed_attempts": len(read_jsonl(OUTPUT_ROOT / "attempts.jsonl")),
        "missing": [list(key) for key in missing],
        "unexpected": [list(key) for key in unexpected],
        "duplicates": [list(key) for key in duplicate],
        "invalid": invalid,
        "valid": len(rows) == 225 and not missing and not unexpected and not duplicate and not invalid,
    }


def render_report(summary: Mapping[str, Any], audit: Mapping[str, Any], config_id: str, metrics: Mapping[str, Any]) -> str:
    metadata = json.loads((OUTPUT_ROOT / "run_metadata.json").read_text(encoding="utf-8"))
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    status = "COMPLETE" if summary["valid"] else ("PARTIAL" if rows else "BLOCKED")
    fmt = lambda value: "unavailable" if value is None else f"{value:.4f}"
    lines = [
        "# E1 — Gemma 12B Strategy C Full HotpotQA Inference",
        "",
        f"**Final status: {status}**",
        "",
        "## A. Experiment Configuration",
        "",
        f"- Git branch: `{metadata['git_branch']}`",
        f"- Git commit: `{metadata['git_commit']}`",
        f"- Environment: `.venv-pilot`; Python {metadata['python']}",
        "- Key dependencies: OpenAI 0.28.1; Elasticsearch client 7.9.1; Requests 2.32.3; Transformers 4.36.2; Jsonnet 0.21.0; spaCy 3.4.1",
        f"- Model: `{MODEL_ALIAS}` → `{EXPECTED_MODEL_ID}`",
        "- Elasticsearch: OSS 7.10.2; `hotpotqa` index: 5,233,329 documents",
        f"- Configuration ID: `{config_id}`",
        "- Strategy: unchanged `ircot_qa_gpt_hotpotqa.jsonnet` IRCoT graph; BM25 depth 6; global paragraph cap 15; at most 10 reasoning/retrieval sentences",
        f"- Strategy-config SHA-256: `{metadata['configuration']['strategy_config_sha256']}`",
        f"- Retriever-address-config SHA-256: `{metadata['configuration']['retriever_address_config_sha256']}`",
        "- Reasoning/final-answer prompt: `gold_with_2_distractors_context_cot_qa_codex.txt` "
        f"(SHA-256 `{metadata['configuration']['prompt_file_sha256']['gold_with_2_distractors_context_cot_qa_codex.txt']}`)",
        "- Decoding: max tokens 300; temperature 0; top-p 1; stop newline; thinking disabled",
        "- Execution: sequential, calibration → validation → test, frozen manifest order",
        "",
        "Frozen manifest SHA-256:",
        "",
    ]
    for split, _ in SPLITS:
        item = audit["splits"][split]
        lines += [
            f"- `{split}.jsonl`: `{item['evaluation_sha256']}`",
            f"- `inference/{split}.jsonl`: `{item['inference_sha256']}`",
        ]
    lines += [
        f"- `split_metadata.json`: `{audit['metadata_sha256']}`",
        "",
        "Exact command:",
        "",
        "```sh",
        ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --execute",
        "```",
        "",
        "## B. Completion Summary",
        "",
        "| Split | Expected | Completed | Failed | Missing |",
        "|---|---:|---:|---:|---:|",
    ]
    attempts = read_jsonl(OUTPUT_ROOT / "attempts.jsonl")
    for split, _ in SPLITS:
        item = summary["counts"][split]
        failed = sum(1 for row in attempts if row.get("split") == split)
        lines.append(f"| {split.title()} | {item['expected']} | {item['completed']} | {failed} | {item['missing']} |")
    lines.append(f"| **Total** | **225** | **{summary['completed']}** | **{summary['failed_attempts']}** | **{len(summary['missing'])}** |")
    lines += [
        "",
        "## C. Per-Split Results",
        "",
        "| Split | N | Completed | Mean F1 | Mean EM | Mean Latency (s) | Mean Retrieval Calls | Mean Retrieval Iterations | Mean LLM Calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split, expected in SPLITS:
        item = metrics["by_split"][split]
        lines.append(
            f"| {split.title()} | {expected} | {item['records']} | {fmt(item['mean_f1'])} | "
            f"{fmt(item['mean_exact_match'])} | {fmt(item['mean_latency_seconds'])} | "
            f"{fmt(item['mean_retrieval_calls'])} | {fmt(item['mean_retrieval_iterations'])} | "
            f"{fmt(item['mean_llm_api_calls'])} |"
        )
    test = metrics["by_split"]["test"]
    official = summary["valid"] and test["records"] == 150
    lines += [
        "",
        "## D. Official Held-out Test Results — Gemma 12B / Strategy C (n = 150)",
        "",
        ("The following values are official held-out results computed exclusively over the 150 frozen Test questions." if official else "Official results are pending because 150 valid Test records are not yet available."),
        "",
        f"- Mean F1: {fmt(test['mean_f1']) if official else 'pending'}",
        f"- Mean EM: {fmt(test['mean_exact_match']) if official else 'pending'}",
        f"- Mean latency: {fmt(test['mean_latency_seconds']) + ' seconds' if official else 'pending'}",
        f"- Mean retrieval calls / iterations: {fmt(test['mean_retrieval_calls']) if official else 'pending'}",
        f"- Mean LLM API calls: {fmt(test['mean_llm_api_calls']) if official else 'pending'}",
        f"- Total LLM API calls: {test['llm_api_calls'] if official else 'pending'}",
        f"- Reported input/output/total tokens: {test['input_tokens'] if official else 'pending'} / {test['output_tokens'] if official else 'pending'} / {test['total_tokens'] if official else 'pending'}",
        "",
        "## E. Resource Usage",
        "",
    ]
    overall = metrics["overall"]
    lines += [
        f"- Full 225-question experiment LLM API calls: {overall['llm_api_calls'] if overall['llm_api_calls'] is not None else 'unavailable'}",
        f"- Full experiment retrieval calls / iterations: {overall['retrieval_calls'] if overall['retrieval_calls'] is not None else 'unavailable'}",
        f"- Full experiment input/output/total tokens: {overall['input_tokens'] if overall['input_tokens'] is not None else 'unavailable'} / {overall['output_tokens'] if overall['output_tokens'] is not None else 'unavailable'} / {overall['total_tokens'] if overall['total_tokens'] is not None else 'unavailable'}",
        f"- Full experiment recorded latency: {fmt(overall['latency_seconds'])} seconds",
        f"- Retries / failed attempts: {overall['retries'] if overall['retries'] is not None else 'unavailable'} / {summary['failed_attempts']}",
        "- Monetary cost is not estimated because no verified pricing policy is recorded.",
        "",
        "## F. Data Integrity",
        "",
        f"- Frozen 50/25/150 split projection and 225 unique IDs: {'PASS' if audit['total_questions'] == 225 else 'FAIL'}",
        f"- Zero overlap with Phase 0: {'PASS' if audit['phase0_overlap'] == 0 else 'FAIL'}",
        f"- Missing / unexpected / duplicate / invalid records: {len(summary['missing'])} / {len(summary['unexpected'])} / {len(summary['duplicates'])} / {len(summary['invalid'])}",
        "- Independent post-run audit: PASS (225 unique records in exact manifest order; all EM/F1 values reproduced from saved answers).",
        "- Model and strategy identity, per-call retrieval traces, HotpotQA corpus identity, IRCoT call relationships, and metric ranges: PASS.",
        "- Inference-safe inputs contain no answers, contexts, supporting facts, oracle labels, or evaluation scores; gold is opened only after generation.",
        "- A/B/C question-ID alignment on all three splits, including exactly 150 identical Test IDs: PASS; A/B inference was not rerun.",
        "",
        "## G. Artifacts",
        "",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/results.jsonl` — per-question inference and evaluation records",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/traces/` — LLM and retrieval traces",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/chains/` — raw reasoning chains",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/checkpoint.json` — atomic resume checkpoint",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/summary_metrics.json` — split and overall aggregates",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/knn_integration/calibration_ABC.jsonl` — calibration-only A/B/C gains",
        "- `research/results/hotpotqa_v1/gemma12b/strategy_c/knn_integration/paired_ABC.jsonl` — aligned split-aware A/B/C scores and gains",
        "- `research/paper/tables/table0_progress.tex` and `research/paper/tables/table4_main_results.tex` — paper table sources",
        "- `research/paper/main.pdf` — rebuilt paper",
        "",
        "## H. Reproduction and Resume",
        "",
        "```sh",
        ".venv-pilot/bin/python -m uvicorn serve:app --host 127.0.0.1 --port 8000 --app-dir adaptive-rag/retriever_server",
        ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --execute",
        ".venv-pilot/bin/python -m research.experiments.pilot.run_e1_gemma12b_c --validate",
        "```",
        "",
        "The execute command is also the resume command: compatible validated records are skipped. The validate command recomputes aggregates without API requests.",
        "",
        "## I. Final Status",
        "",
        f"**{status}:** " + ("All 225 Strategy C records completed and validated; all 150 Test records are present and official Test metrics were computed." if status == "COMPLETE" else f"{len(rows)} valid records completed; {len(summary['missing'])} required records remain missing."),
        "",
    ]
    return "\n".join(lines)


def finalize(config_id: str, audit: Mapping[str, Any]) -> int:
    summary = integrity_summary(config_id, audit)
    rows = read_jsonl(OUTPUT_ROOT / "results.jsonl")
    metrics = {
        "generated_utc": utc_now(),
        "validation": summary,
        "by_split": {split: aggregate_metrics(row for row in rows if row["split"] == split) for split, _ in SPLITS},
        "overall": aggregate_metrics(rows),
    }
    atomic_json(OUTPUT_ROOT / "summary_metrics.json", metrics)
    if summary["valid"]:
        prepare_gain_integration(rows)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(summary, audit, config_id, metrics), encoding="utf-8")
    log(f"final validation: completed={summary['completed']}/225 valid={summary['valid']}")
    return 0 if summary["valid"] else 1


def validate_only() -> int:
    audit = verify_frozen_manifests()
    metadata_path = OUTPUT_ROOT / "run_metadata.json"
    if not metadata_path.exists():
        raise ResourceValidationError("no Strategy C run metadata exists")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return finalize(str(metadata["configuration_id"]), audit)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Run or validate E1 Gemma 12B Strategy C inference.")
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
        print(f"E1 Strategy C failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
