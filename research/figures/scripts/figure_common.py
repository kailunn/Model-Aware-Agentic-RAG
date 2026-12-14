"""Shared data verification and plotting helpers for the paper figures."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import tarfile
from typing import Any, Iterable

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[3]
FIGURE_ROOT = ROOT / "research/figures"
DATA_DIR = FIGURE_ROOT / "data"
SVG_DIR = FIGURE_ROOT / "svg"
PDF_DIR = FIGURE_ROOT / "pdf"
PNG_DIR = FIGURE_ROOT / "png"

MODELS = ("gemma12b", "gemma31b")
MODEL_LABELS = {"gemma12b": "Gemma 12B", "gemma31b": "Gemma 31B"}
MODEL_IDS = {
    "gemma12b": "google/gemma-4-12B-it-qat-w4a16-ct",
    "gemma31b": "google/gemma-4-31B-it-qat-w4a16-ct",
}
METHODS = ("Always A", "Always B", "Always C", "T5 Direct", "MiniLM-KNN", "T5 Probability-KNN")
METHOD_COLORS = {
    "Always A": "#6B7280",
    "Always B": "#4C78A8",
    "Always C": "#E45756",
    "T5 Direct": "#54A24B",
    "MiniLM-KNN": "#7A5195",
    "T5 Probability-KNN": "#F28E2B",
}
METHOD_MARKERS = {
    "Always A": "o", "Always B": "s", "Always C": "^",
    "T5 Direct": "D", "MiniLM-KNN": "P", "T5 Probability-KNN": "X",
}
BOOTSTRAP_SEED = 4812026
BOOTSTRAP_RESAMPLES = 2000


class FigureDataError(RuntimeError):
    pass


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#D1D5DB",
        "grid.alpha": 0.55,
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "svg.hashsalt": "model-aware-rag-figures-v1",
        "pdf.fonttype": 42,
    })


def ensure_dirs() -> None:
    for path in (DATA_DIR, SVG_DIR, PDF_DIR, PNG_DIR):
        path.mkdir(parents=True, exist_ok=True)


def save_figure(fig: mpl.figure.Figure, stem: str) -> None:
    ensure_dirs()
    creator = "Model-Aware Adaptive-RAG deterministic figure pipeline"
    fig.savefig(SVG_DIR / f"{stem}.svg", bbox_inches="tight", metadata={"Date": None, "Creator": creator})
    fig.savefig(PDF_DIR / f"{stem}.pdf", bbox_inches="tight",
                metadata={"CreationDate": None, "ModDate": None, "Creator": creator})
    fig.savefig(PNG_DIR / f"{stem}.png", dpi=400, bbox_inches="tight", metadata={"Software": creator})
    plt.close(fig)


def read_json(path: Path) -> Any:
    if not path.is_file():
        raise FigureDataError(f"Missing source artifact: {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FigureDataError(f"Missing source artifact: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows:
        raise FigureDataError(f"Refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def frozen_manifests() -> dict[str, list[dict[str, Any]]]:
    base = ROOT / "research/data/splits/hotpotqa_v1/inference"
    expected = {"calibration": 50, "validation": 25, "test": 150}
    manifests = {split: read_jsonl(base / f"{split}.jsonl") for split in expected}
    all_ids: list[str] = []
    for split, count in expected.items():
        ids = [str(row["question_id"]) for row in manifests[split]]
        if len(ids) != count or len(set(ids)) != count:
            raise FigureDataError(f"Frozen {split} manifest count/uniqueness failure")
        all_ids.extend(ids)
    if len(set(all_ids)) != 225:
        raise FigureDataError("Frozen 50/25/150 manifests are not mutually disjoint")
    return manifests


def verify_dataset_counts() -> list[dict[str, Any]]:
    """Verify saved leakage audit, reconstructing upstream labels when available."""
    manifests = frozen_manifests()
    frozen_ids = {str(row["question_id"]) for rows in manifests.values() for row in rows}
    frozen_text = {str(row["question_text"]).strip().casefold() for rows in manifests.values() for row in rows}
    archive_path = ROOT / "adaptive-rag/data.tar.gz"
    split_ids = read_json(ROOT / "research/results/calibration/t5_small_probability_gemma12b/classifier_split_ids.json")
    train_ids, valid_ids = set(split_ids["train"]), set(split_ids["validation"])
    audit = read_json(ROOT / "research/results/calibration/t5_small_probability_gemma12b/silver_data_audit.json")
    expected_audit = {
        "released_hotpotqa_records": 515, "excluded_frozen_records": 123,
        "eligible_records": 392, "classifier_train_records": 313,
        "classifier_validation_records": 79,
    }
    for key, expected in expected_audit.items():
        if audit.get(key) != expected:
            raise FigureDataError(f"Silver audit mismatch for {key}")
    if len(train_ids) != 313 or len(valid_ids) != 79 or train_ids & valid_ids:
        raise FigureDataError("Saved classifier split IDs are not a 313/79 disjoint split")
    if (train_ids | valid_ids) & frozen_ids:
        raise FigureDataError("Classifier data overlaps frozen routing IDs")

    source_records_reconstructed = archive_path.is_file()
    if source_records_reconstructed:
        prefix = "./classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/flan_t5_xxl/silver"
        released: list[dict[str, Any]] = []
        upstream_counts: dict[str, int] = {}
        with tarfile.open(archive_path, "r:gz") as archive:
            for part in ("train", "valid"):
                member = archive.extractfile(f"{prefix}/{part}.json")
                if member is None:
                    raise FigureDataError(f"Missing {part}.json inside Adaptive-RAG archive")
                hotpot = [row for row in json.load(member) if row.get("dataset_name") == "hotpotqa"]
                upstream_counts[part] = len(hotpot)
                released.extend({"id": str(row["id"]), "question": str(row["question"])} for row in hotpot)
        if len(released) != 515 or upstream_counts != {"train": 254, "valid": 261}:
            raise FigureDataError(f"Released HotpotQA silver counts changed: {len(released)}, {upstream_counts}")
        if len({r["id"] for r in released}) != 515 or len({r["question"].strip().casefold() for r in released}) != 515:
            raise FigureDataError("Released silver records contain unexpected duplicates")
        excluded = [r for r in released if r["id"] in frozen_ids or r["question"].strip().casefold() in frozen_text]
        eligible = [r for r in released if r not in excluded]
        eligible_ids = {r["id"] for r in eligible}
        if len(excluded) != 123 or len(eligible) != 392:
            raise FigureDataError(f"Leakage exclusion mismatch: {len(excluded)} excluded, {len(eligible)} eligible")
        if train_ids | valid_ids != eligible_ids:
            raise FigureDataError("Saved classifier split IDs do not partition the eligible source IDs")
        archive_hash = sha256(archive_path)
    else:
        # The upstream archive is intentionally not redistributed. Use only
        # the independently saved source audit and its recorded archive hash.
        prior = read_json(DATA_DIR / "dataset_count_verification.json")
        if (prior.get("status") != "PASS" or prior.get("archive_sha256") != "9c044a3977460040f9cf88128713718f036e551a9571bd4cd7df2861a28c0902"
                or prior.get("upstream_parts") != {"train": 254, "valid": 261}
                or prior.get("released") != 515 or prior.get("excluded") != 123 or prior.get("eligible") != 392):
            raise FigureDataError("No archive; saved silver-data provenance audit is incomplete")
        archive_hash = prior["archive_sha256"]
    rows = [
        {"group": "Released FLAN-T5-XXL silver labels", "count": 515, "role": "classifier_source"},
        {"group": "Excluded overlap with frozen protocol", "count": 123, "role": "excluded"},
        {"group": "Eligible non-overlapping silver labels", "count": 392, "role": "classifier_source"},
        {"group": "Classifier training", "count": 313, "role": "classifier_training"},
        {"group": "Classifier validation", "count": 79, "role": "classifier_validation"},
        {"group": "Router calibration", "count": 50, "role": "frozen_routing"},
        {"group": "Router validation", "count": 25, "role": "frozen_routing"},
        {"group": "Held-out Test", "count": 150, "role": "frozen_routing"},
    ]
    write_csv(DATA_DIR / "dataset_counts.csv", rows)
    verification = {
        "status": "PASS",
        "adaptive_rag_archive": str(archive_path.relative_to(ROOT)),
        "archive_sha256": archive_hash,
        "source_records_reconstructed": source_records_reconstructed,
        "released": 515, "excluded": 123, "eligible": 392,
        "classifier_train": len(train_ids), "classifier_validation": len(valid_ids),
        "frozen_counts": {split: len(rows_) for split, rows_ in manifests.items()},
        "frozen_disjoint": True, "eligible_overlap_with_frozen_ids": 0,
        "upstream_parts": {"train": 254, "valid": 261},
    }
    (DATA_DIR / "dataset_count_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return rows


def training_history() -> list[dict[str, Any]]:
    source = ROOT / "research/results/calibration/t5_small_probability_gemma12b/training_metrics.json"
    payload = read_json(source)
    history = [{
        "epoch": int(row["epoch"]),
        "mean_train_loss": float(row["mean_train_loss"]),
        "validation_accuracy": float(row["accuracy"]),
        "validation_macro_f1": float(row["macro_f1"]),
        "selected_checkpoint": int(row["epoch"] == payload["selected_epoch"]),
    } for row in payload["history"]]
    if len(history) != 8 or [r["epoch"] for r in history] != list(range(1, 9)):
        raise FigureDataError("Incomplete eight-epoch training history")
    final = history[-1]
    if not math.isclose(final["validation_accuracy"], 0.569620253164557) or not math.isclose(final["validation_macro_f1"], 0.5574186991869919):
        raise FigureDataError("Final classifier metrics disagree with verified values")
    if payload["selected_epoch"] != 8:
        raise FigureDataError("Selected checkpoint is not epoch 8")
    write_csv(DATA_DIR / "training_history.csv", history)
    return history


def _cached_fixed_records(model: str) -> dict[tuple[str, str], dict[str, Any]]:
    base = ROOT / f"research/results/hotpotqa_v1/{model}"
    paths = (base / "outcome_metrics.jsonl", base / "strategy_c/outcome_metrics.jsonl")
    result: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        for row in read_jsonl(path):
            key = (str(row["question_id"]), str(row["strategy"]))
            if key in result:
                raise FigureDataError(f"Duplicate cached record: {model} {key}")
            result[key] = row
    return result


def _prediction_path(model: str, method: str) -> Path:
    if method == "T5 Direct":
        return ROOT / f"research/results/calibration/t5_small_probability_{model}/direct_test_predictions.jsonl"
    if method == "MiniLM-KNN":
        return ROOT / f"research/results/calibration/minilm_{model}/test_predictions.jsonl"
    if method == "T5 Probability-KNN":
        return ROOT / f"research/results/calibration/t5_small_probability_{model}/test_predictions.jsonl"
    raise ValueError(method)


def method_test_records() -> dict[tuple[str, str], list[dict[str, float]]]:
    test_ids = [str(row["question_id"]) for row in frozen_manifests()["test"]]
    expected_ids = set(test_ids)
    result: dict[tuple[str, str], list[dict[str, float]]] = {}
    for model in MODELS:
        cached = _cached_fixed_records(model)
        for strategy, method in zip("ABC", METHODS[:3]):
            rows = [cached[(qid, strategy)] for qid in test_ids]
            if any(row.get("split") != "test" or row.get("resolved_model_id") != MODEL_IDS[model] for row in rows):
                raise FigureDataError(f"Wrong split/model identity in {model} {method}")
            normalized = [{
                "question_id": qid, "f1": float(row["f1"]), "em": float(row["exact_match"]),
                "retrieval_calls": float(row["retrieval_calls"]), "llm_calls": float(row["llm_api_calls"]),
                "input_tokens": float(row["input_tokens"]), "output_tokens": float(row["output_tokens"]),
                "total_tokens": float(row["total_tokens"]), "latency_seconds": float(row["latency_seconds"]),
            } for qid, row in zip(test_ids, rows)]
            result[(model, method)] = normalized
        for method in METHODS[3:]:
            source = read_jsonl(_prediction_path(model, method))
            by_id = {str(row["question_id"]): row for row in source}
            if len(source) != 150 or len(by_id) != 150 or set(by_id) != expected_ids:
                raise FigureDataError(f"{model} {method} Test record alignment failure")
            if any(row.get("model_id") != MODEL_IDS[model] for row in source):
                raise FigureDataError(f"Wrong model identity in {model} {method}")
            result[(model, method)] = [{
                "question_id": qid, "f1": float(by_id[qid]["realized_answer_f1"]),
                "em": float(by_id[qid]["realized_em"]),
                "retrieval_calls": float(by_id[qid]["retrieval_calls"]), "llm_calls": float(by_id[qid]["llm_calls"]),
                "input_tokens": float(by_id[qid]["input_tokens"]), "output_tokens": float(by_id[qid]["output_tokens"]),
                "total_tokens": float(by_id[qid]["total_tokens"]),
                "latency_seconds": float(by_id[qid]["recorded_strategy_latency_seconds"]),
            } for qid in test_ids]
    return result


def _bootstrap_mean_ci(values: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(values)
    samples = values[rng.integers(0, n, size=(BOOTSTRAP_RESAMPLES, n))].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def aggregate_test_metrics() -> list[dict[str, Any]]:
    records = method_test_records()
    fields = ("f1", "em", "retrieval_calls", "llm_calls", "input_tokens", "output_tokens", "total_tokens", "latency_seconds")
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for method in METHODS:
            method_rows = records[(model, method)]
            if len(method_rows) != 150:
                raise FigureDataError(f"Expected 150 rows for {model} {method}")
            values = {field: np.asarray([row[field] for row in method_rows], dtype=np.float64) for field in fields}
            low, high = _bootstrap_mean_ci(values["f1"])
            rows.append({
                "model": model, "method": method, "n": 150,
                **{f"mean_{field}": float(array.mean()) for field, array in values.items()},
                "f1_bootstrap_ci_low": low, "f1_bootstrap_ci_high": high,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES, "bootstrap_seed": BOOTSTRAP_SEED,
            })
    write_csv(DATA_DIR / "model_test_summary.csv", rows)
    # Verify against independently saved validated summaries, but do not use them as plot input.
    validated = read_csv(ROOT / "research/results/analysis/adaptation_cost_and_transfer/online_method_costs.csv")
    expected = {(r["model"], r["method"]): r for r in validated}
    for row in rows:
        prior = expected[(row["model"], row["method"])]
        comparisons = {
            "mean_f1": "mean_f1", "mean_em": "mean_em",
            "mean_retrieval_calls": "mean_retrieval_calls", "mean_llm_calls": "mean_llm_calls",
            "mean_input_tokens": "mean_input_tokens", "mean_output_tokens": "mean_output_tokens",
            "mean_total_tokens": "mean_total_tokens", "mean_latency_seconds": "mean_cached_latency_seconds",
        }
        for current, old in comparisons.items():
            if not math.isclose(float(row[current]), float(prior[old]), rel_tol=0, abs_tol=1e-12):
                raise FigureDataError(f"Recomputed metric differs from validated summary: {row['model']} {row['method']} {current}")
    test_manifest = ROOT / "research/data/splits/hotpotqa_v1/inference/test.jsonl"
    verification = {
        "status": "PASS", "test_questions": 150, "methods_per_model": 6,
        "model_method_aggregates": 12, "test_manifest_sha256": sha256(test_manifest),
        "all_method_id_sets_equal_frozen_test": True,
        "aggregate_tolerance_against_validated_summary": 1e-12,
        "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
    }
    (DATA_DIR / "formal_test_verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    return rows


def calibration_costs() -> list[dict[str, Any]]:
    calibration_ids = [str(row["question_id"]) for row in frozen_manifests()["calibration"]]
    fields = ("llm_api_calls", "retrieval_calls", "input_tokens", "output_tokens", "total_tokens", "latency_seconds")
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        cached = _cached_fixed_records(model)
        for strategy in "ABC":
            selected = [cached[(qid, strategy)] for qid in calibration_ids]
            if len(selected) != 50:
                raise FigureDataError(f"Missing calibration records: {model} {strategy}")
            if any(row.get("split") != "calibration" or row.get("resolved_model_id") != MODEL_IDS[model] for row in selected):
                raise FigureDataError(f"Wrong split/model identity in calibration records: {model} {strategy}")
            row: dict[str, Any] = {"model": model, "strategy": strategy, "questions": 50}
            for field in fields:
                total = sum(float(record[field]) for record in selected)
                row[f"total_{field}"] = total
                row[f"mean_{field}"] = total / 50
            rows.append(row)
        selected_rows = [r for r in rows if r["model"] == model]
        total_row: dict[str, Any] = {"model": model, "strategy": "ALL", "questions": 150}
        for field in fields:
            total = sum(float(r[f"total_{field}"]) for r in selected_rows)
            total_row[f"total_{field}"] = total
            total_row[f"mean_{field}"] = total / 150
        rows.append(total_row)
    write_csv(DATA_DIR / "calibration_costs.csv", rows)
    return rows


def router_overheads() -> dict[tuple[str, str], float]:
    result: dict[tuple[str, str], float] = {}
    shared_t5 = read_json(ROOT / "research/results/calibration/t5_small_probability_gemma12b/test_summary_metrics.json")
    t5_feature = float(shared_t5["router_overhead"]["t5_probability_seconds_per_test_question"])
    for model in MODELS:
        mini = read_json(ROOT / f"research/results/calibration/minilm_{model}/test_summary_metrics.json")
        t5 = read_json(ROOT / f"research/results/calibration/t5_small_probability_{model}/test_summary_metrics.json")
        result[(model, "Always C")] = 0.0
        result[(model, "MiniLM-KNN")] = float(mini["router_latency"]["mean_total_router_seconds_per_question"])
        result[(model, "T5 Probability-KNN")] = t5_feature + float(t5["router_overhead"]["probability_knn_seconds_per_question"])
    return result


def break_even_data() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    costs = calibration_costs()
    summaries = aggregate_test_metrics()
    online = {(r["model"], r["method"]): r for r in summaries}
    total_cal = {model: next(r for r in costs if r["model"] == model and r["strategy"] == "ALL") for model in MODELS}
    overheads = router_overheads()
    results: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    max_n = {"gemma12b": 800, "gemma31b": 1500}
    for model in MODELS:
        baseline = float(online[(model, "Always C")]["mean_latency_seconds"])
        adaptation = float(total_cal[model]["total_latency_seconds"])
        for method in ("MiniLM-KNN", "T5 Probability-KNN"):
            per_question = float(online[(model, method)]["mean_latency_seconds"]) + overheads[(model, method)]
            saving = baseline - per_question
            exact = adaptation / saving if saving > 0 else None
            results.append({
                "model": model, "method": method, "baseline": "Always C", "metric": "latency_seconds",
                "adaptation_cost_seconds": adaptation, "baseline_seconds_per_question": baseline,
                "method_seconds_per_question_including_router": per_question,
                "router_overhead_seconds_per_question": overheads[(model, method)],
                "per_question_saving_seconds": saving,
                "break_even_exact": exact if exact is not None else "",
                "break_even_queries_ceiling": math.ceil(exact) if exact is not None else "",
                "status": "finite" if exact is not None else "no_finite_break_even",
            })
        for n in range(0, max_n[model] + 1):
            curves.append({"model": model, "method": "Always C", "future_questions": n, "projected_latency_seconds": n * baseline})
            for method in ("MiniLM-KNN", "T5 Probability-KNN"):
                per_question = float(online[(model, method)]["mean_latency_seconds"]) + overheads[(model, method)]
                curves.append({
                    "model": model, "method": method, "future_questions": n,
                    "projected_latency_seconds": adaptation + n * per_question,
                })
    write_csv(DATA_DIR / "break_even_results.csv", results)
    write_csv(DATA_DIR / "break_even_curves.csv", curves)
    expected = {
        ("gemma12b", "MiniLM-KNN"): 214,
        ("gemma12b", "T5 Probability-KNN"): 671,
        ("gemma31b", "MiniLM-KNN"): 1280,
        ("gemma31b", "T5 Probability-KNN"): 232,
    }
    for row in results:
        actual = int(row["break_even_queries_ceiling"])
        if actual != expected[(row["model"], row["method"])]:
            raise FigureDataError(f"Break-even discrepancy for {row['model']} {row['method']}: {actual}")
    return results, curves


def prepare_all_data() -> None:
    ensure_dirs()
    verify_dataset_counts()
    training_history()
    aggregate_test_metrics()
    break_even_data()
    source_paths = [
        *(ROOT / f"research/data/splits/hotpotqa_v1/inference/{split}.jsonl" for split in ("calibration", "validation", "test")),
        ROOT / "research/results/calibration/t5_small_probability_gemma12b/training_metrics.json",
        ROOT / "research/results/calibration/t5_small_probability_gemma12b/silver_data_audit.json",
        ROOT / "research/results/calibration/t5_small_probability_gemma12b/classifier_split_ids.json",
        ROOT / "research/results/analysis/adaptation_cost_and_transfer/online_method_costs.csv",
    ]
    # The large upstream silver-label archive is intentionally not bundled in
    # the public copy. Its audited SHA-256 and counts are preserved in the
    # figure's verification JSON; hash the archive itself only when supplied.
    upstream_archive = ROOT / "adaptive-rag/data.tar.gz"
    if upstream_archive.is_file():
        source_paths.append(upstream_archive)
    for model in MODELS:
        source_paths.extend([
            ROOT / f"research/results/hotpotqa_v1/{model}/outcome_metrics.jsonl",
            ROOT / f"research/results/hotpotqa_v1/{model}/strategy_c/outcome_metrics.jsonl",
            ROOT / f"research/results/calibration/minilm_{model}/test_predictions.jsonl",
            ROOT / f"research/results/calibration/minilm_{model}/test_summary_metrics.json",
            ROOT / f"research/results/calibration/t5_small_probability_{model}/direct_test_predictions.jsonl",
            ROOT / f"research/results/calibration/t5_small_probability_{model}/test_predictions.jsonl",
            ROOT / f"research/results/calibration/t5_small_probability_{model}/test_summary_metrics.json",
        ])
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in source_paths}
    (DATA_DIR / "source_artifact_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8")

