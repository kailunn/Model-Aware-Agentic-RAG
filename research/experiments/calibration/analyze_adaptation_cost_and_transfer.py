"""Analyze cached cross-LLM transfer and adaptation cost without inference.

Inputs are the frozen manifests, validated A/B/C records, saved router outputs,
and existing router timing audits. Outputs are compact JSON/CSV summaries and
dependency-free SVG figures. No model is loaded and no network call is made.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import math
from pathlib import Path
from typing import Any, Iterable

from . import run_minilm_calibration as mini


ROOT = mini.REPO_ROOT
OUTPUT = ROOT / "research/results/analysis/adaptation_cost_and_transfer"
FIGURES = OUTPUT / "figures"
MODELS = ("gemma12b", "gemma31b")
STRATEGIES = ("A", "B", "C")
FIELDS = ("llm_api_calls", "retrieval_calls", "input_tokens", "output_tokens", "total_tokens", "latency_seconds")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def calibration_costs() -> tuple[list[dict[str, Any]], dict[str, dict[str, float]], dict[str, str]]:
    rows: list[dict[str, Any]] = []
    totals: dict[str, dict[str, float]] = {}
    hashes: dict[str, str] = {}
    for model in MODELS:
        mini.configure_model(model)
        manifests, records, source_hashes = mini.load_and_validate_data()
        hashes.update({f"{model}:{key}": value for key, value in source_hashes.items()})
        model_total = {field: 0.0 for field in FIELDS}
        for strategy in STRATEGIES:
            selected = [records[str(question["question_id"])][strategy] for question in manifests["calibration"]]
            aggregate = {field: float(sum(float(record[field]) for record in selected)) for field in FIELDS}
            model_total = {field: model_total[field] + aggregate[field] for field in FIELDS}
            rows.append({
                "model": model,
                "strategy": strategy,
                "questions": len(selected),
                **{f"total_{field}": aggregate[field] for field in FIELDS},
                **{f"mean_{field}": aggregate[field] / len(selected) for field in FIELDS},
            })
        totals[model] = model_total
        rows.append({
            "model": model,
            "strategy": "ALL",
            "questions": 150,
            **{f"total_{field}": model_total[field] for field in FIELDS},
            **{f"mean_{field}": model_total[field] / 150 for field in FIELDS},
        })
    return rows, totals, hashes


def online_costs() -> tuple[list[dict[str, Any]], dict[str, dict[str, dict[str, float]]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_model: dict[str, dict[str, dict[str, float]]] = {}
    timing: dict[str, Any] = {}
    for model in MODELS:
        suffix = "gemma12b" if model == "gemma12b" else "gemma31b"
        t5 = read_json(ROOT / f"research/results/calibration/t5_small_probability_{suffix}/test_summary_metrics.json")
        minilm = read_json(ROOT / f"research/results/calibration/minilm_{suffix}/test_summary_metrics.json")
        comparisons = {row["method"]: row for row in t5["comparison"]}
        comparisons["MiniLM-KNN"] = minilm["test_by_config"][minilm["selected_config_id"]]
        comparisons["T5 Probability-KNN"] = t5["selected_probability_knn"]["test"]

        mini_router = minilm["router_latency"]
        t5_reference = read_json(ROOT / "research/results/calibration/t5_small_probability_gemma12b/test_summary_metrics.json")
        t5_feature = float(t5_reference["router_overhead"]["t5_probability_seconds_per_test_question"])
        t5_knn = float(t5["router_overhead"]["probability_knn_seconds_per_question"])
        timing[model] = {
            "minilm_embedding_seconds_per_question": mini_router["mean_embedding_seconds_per_question"],
            "minilm_knn_seconds_per_question": mini_router["mean_knn_seconds_per_question"],
            "minilm_total_seconds_per_question": mini_router["mean_total_router_seconds_per_question"],
            "t5_feature_seconds_per_question": t5_feature,
            "t5_knn_seconds_per_question": t5_knn,
            "t5_knn_total_seconds_per_question": t5_feature + t5_knn,
            "t5_feature_timing_source": "gemma12b shared frozen probability extraction benchmark",
        }
        mapping = {
            "Always A": comparisons["Always A"],
            "Always B": comparisons["Always B"],
            "Always C": comparisons["Always C"],
            "T5 Direct": comparisons["T5-Small Direct Router"],
            "MiniLM-KNN": comparisons["MiniLM-KNN"],
            "T5 Probability-KNN": comparisons["T5 Probability-KNN"],
        }
        by_model[model] = {}
        for method, summary in mapping.items():
            router_seconds = 0.0
            if method == "T5 Direct":
                router_seconds = t5_feature
            elif method == "MiniLM-KNN":
                router_seconds = float(mini_router["mean_total_router_seconds_per_question"])
            elif method == "T5 Probability-KNN":
                router_seconds = t5_feature + t5_knn
            normalized = {
                "mean_f1": float(summary["mean_f1"]),
                "mean_em": float(summary["mean_em"]),
                "mean_retrieval_calls": float(summary["mean_retrieval_calls"]),
                "mean_llm_calls": float(summary["mean_llm_calls"]),
                "mean_input_tokens": float(summary["mean_input_tokens"]),
                "mean_output_tokens": float(summary["mean_output_tokens"]),
                "mean_total_tokens": float(summary["mean_total_tokens"]),
                "mean_cached_latency_seconds": float(summary["mean_recorded_strategy_latency_seconds"]),
                "router_overhead_seconds": router_seconds,
                "latency_plus_router_seconds": float(summary["mean_recorded_strategy_latency_seconds"]) + router_seconds,
            }
            by_model[model][method] = normalized
            rows.append({"model": model, "method": method, **normalized})
    return rows, by_model, timing


def break_even_rows(
    adaptation: dict[str, dict[str, float]], online: dict[str, dict[str, dict[str, float]]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model in MODELS:
        for method in ("MiniLM-KNN", "T5 Probability-KNN"):
            for baseline in ("Always C", "T5 Direct"):
                for metric, adapt_field, online_field in (
                    ("total_tokens", "total_tokens", "mean_total_tokens"),
                    ("latency_seconds", "latency_seconds", "latency_plus_router_seconds"),
                ):
                    baseline_value = online[model][baseline][online_field]
                    method_value = online[model][method][online_field]
                    saving = baseline_value - method_value
                    adapt_cost = adaptation[model][adapt_field]
                    finite = saving > 0
                    exact = adapt_cost / saving if finite else None
                    rows.append({
                        "model": model,
                        "method": method,
                        "baseline": baseline,
                        "metric": metric,
                        "adaptation_cost": adapt_cost,
                        "baseline_per_question": baseline_value,
                        "method_per_question_including_router": method_value,
                        "per_question_saving": saving,
                        "break_even_exact": exact,
                        "break_even_queries_ceiling": math.ceil(exact) if exact is not None else None,
                        "status": "finite" if finite else "no_finite_break_even",
                    })
    return rows


def transfer_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    reverse = read_json(ROOT / "research/results/calibration/cross_llm_gemma12b/test_summary_metrics.json")
    forward = read_json(ROOT / "research/results/calibration/cross_llm_gemma31b/test_summary_metrics.json")
    specs = [
        ("gemma12b", "gemma12b", "MiniLM", reverse, "MiniLM-KNN 12B-specific memory"),
        ("gemma12b", "gemma31b", "MiniLM", reverse, "MiniLM-KNN 31B-memory transfer"),
        ("gemma12b", "gemma12b", "T5 Probability", reverse, "T5 Probability-KNN 12B-specific memory"),
        ("gemma12b", "gemma31b", "T5 Probability", reverse, "T5 Probability-KNN 31B-memory transfer"),
        ("gemma31b", "gemma31b", "MiniLM", forward, "MiniLM-KNN 31B-specific memory"),
        ("gemma31b", "gemma12b", "MiniLM", forward, "MiniLM-KNN 12B-memory transfer"),
        ("gemma31b", "gemma31b", "T5 Probability", forward, "T5 Probability-KNN 31B-specific memory"),
        ("gemma31b", "gemma12b", "T5 Probability", forward, "T5 Probability-KNN 12B-memory transfer"),
    ]
    rows: list[dict[str, Any]] = []
    for target, source, representation, payload, key in specs:
        summary = payload["methods"][key]
        rows.append({
            "evaluation_model": target,
            "calibration_source": source,
            "representation": representation,
            "mean_f1": summary["mean_f1"],
            "mean_em": summary["mean_em"],
            "mean_retrieval_calls": summary["mean_retrieval_calls"],
            "mean_llm_calls": summary["mean_llm_calls"],
            "mean_input_tokens": summary["mean_input_tokens"],
            "mean_output_tokens": summary["mean_output_tokens"],
            "mean_total_tokens": summary["mean_total_tokens"],
            "mean_cached_latency_seconds": summary["mean_recorded_strategy_latency_seconds"],
            "selection_A": summary["selection_counts"].get("A", 0),
            "selection_B": summary["selection_counts"].get("B", 0),
            "selection_C": summary["selection_counts"].get("C", 0),
        })
    return rows, {"forward": forward["bootstrap"], "reverse": reverse["bootstrap"]}


def svg_start(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-family="sans-serif" font-size="18" font-weight="bold">{html.escape(title)}</text>',
    ]


def svg_end(lines: list[str], path: Path) -> None:
    lines.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cost_curve_svg(adaptation: dict[str, dict[str, float]], online: dict[str, dict[str, dict[str, float]]], breaks: list[dict[str, Any]]) -> None:
    width, height = 1100, 480
    lines = svg_start(width, height, "Total latency-equivalent cost versus future queries")
    colors = {"Always C": "#c44e52", "MiniLM-KNN": "#8172b3", "T5 Probability-KNN": "#dd8452"}
    for panel, model in enumerate(MODELS):
        x0, y0, w, h = 70 + panel * 535, 65, 455, 330
        candidates = [row["break_even_queries_ceiling"] for row in breaks if row["model"] == model and row["metric"] == "latency_seconds" and row["baseline"] == "Always C" and row["break_even_queries_ceiling"]]
        xmax = max(500, int(max(candidates) * 1.2))
        ymax = adaptation[model]["latency_seconds"] + xmax * max(online[model][m]["latency_plus_router_seconds"] for m in colors)
        lines += [
            f'<text x="{x0+w/2}" y="52" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">{model.replace("gemma", "Gemma ").upper().replace("GEMMA ", "Gemma ")}</text>',
            f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="black"/>',
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="black"/>',
            f'<text x="{x0+w/2}" y="{y0+h+36}" text-anchor="middle" font-family="sans-serif" font-size="13">Future questions N</text>',
            f'<text transform="translate({x0-48},{y0+h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Summed latency-equivalent seconds</text>',
        ]
        for tick in range(0, 6):
            n = xmax * tick / 5
            x = x0 + w * tick / 5
            lines.append(f'<text x="{x}" y="{y0+h+18}" text-anchor="middle" font-family="sans-serif" font-size="11">{int(n)}</text>')
        for method, color in colors.items():
            points = []
            for step in range(101):
                n = xmax * step / 100
                initial = 0.0 if method == "Always C" else adaptation[model]["latency_seconds"]
                total = initial + n * online[model][method]["latency_plus_router_seconds"]
                x = x0 + w * n / xmax
                y = y0 + h - h * total / ymax
                points.append(f"{x:.1f},{y:.1f}")
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{" ".join(points)}"/>')
        for row in breaks:
            if row["model"] == model and row["baseline"] == "Always C" and row["metric"] == "latency_seconds" and row["break_even_exact"] is not None:
                n = row["break_even_exact"]
                x = x0 + w * n / xmax
                lines.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0+h}" stroke="#777" stroke-dasharray="4,4"/>')
                lines.append(f'<text x="{x+4:.1f}" y="{y0+16}" font-family="sans-serif" font-size="10">{row["method"].split("-")[0]}: {row["break_even_queries_ceiling"]}</text>')
    for idx, (name, color) in enumerate(colors.items()):
        x = 360 + idx * 165
        lines.append(f'<line x1="{x}" y1="445" x2="{x+26}" y2="445" stroke="{color}" stroke-width="3"/><text x="{x+32}" y="450" font-family="sans-serif" font-size="12">{html.escape(name)}</text>')
    svg_end(lines, FIGURES / "total_cost_vs_future_questions.svg")


def quality_cost_svg(online: dict[str, dict[str, dict[str, float]]]) -> None:
    width, height = 1100, 460
    lines = svg_start(width, height, "Observed answer F1 versus online total tokens")
    methods = ("Always A", "Always B", "Always C", "T5 Direct", "MiniLM-KNN", "T5 Probability-KNN")
    colors = {"Always A": "#666666", "Always B": "#4c72b0", "Always C": "#c44e52", "T5 Direct": "#55a868", "MiniLM-KNN": "#8172b3", "T5 Probability-KNN": "#dd8452"}
    for panel, model in enumerate(MODELS):
        x0, y0, w, h = 75 + panel * 530, 65, 440, 320
        vals = online[model]
        xmax = max(vals[m]["mean_total_tokens"] for m in methods) * 1.08
        ymin = min(vals[m]["mean_f1"] for m in methods) * 100 - 2
        ymax = max(vals[m]["mean_f1"] for m in methods) * 100 + 2
        lines += [
            f'<text x="{x0+w/2}" y="52" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">{model.replace("gemma12b", "Gemma 12B").replace("gemma31b", "Gemma 31B")}</text>',
            f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="black"/>',
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="black"/>',
            f'<text x="{x0+w/2}" y="{y0+h+34}" text-anchor="middle" font-family="sans-serif" font-size="13">Mean input + output tokens</text>',
            f'<text transform="translate({x0-45},{y0+h/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">Answer F1 (%)</text>',
        ]
        for method in methods:
            value = vals[method]
            x = x0 + w * value["mean_total_tokens"] / xmax
            y = y0 + h - h * (value["mean_f1"] * 100 - ymin) / (ymax - ymin)
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colors[method]}"/>')
            label = method.replace(" Probability", "").replace("Always ", "")
            lines.append(f'<text x="{x+7:.1f}" y="{y-7:.1f}" font-family="sans-serif" font-size="10" fill="{colors[method]}">{html.escape(label)}</text>')
    svg_end(lines, FIGURES / "quality_vs_online_tokens.svg")


def calibration_breakdown_svg(rows: list[dict[str, Any]]) -> None:
    width, height = 1050, 480
    lines = svg_start(width, height, "Offline model-specific calibration cost breakdown")
    colors = {"A": "#777777", "B": "#4c72b0", "C": "#dd8452"}
    metrics = (("total_total_tokens", "Total tokens"), ("total_llm_api_calls", "LLM calls"))
    for panel, (field, label) in enumerate(metrics):
        x0, y0, w, h = 90 + panel * 510, 75, 400, 300
        model_rows = {model: {r["strategy"]: r for r in rows if r["model"] == model and r["strategy"] in STRATEGIES} for model in MODELS}
        maximum = max(sum(model_rows[m][s][field] for s in STRATEGIES) for m in MODELS)
        lines += [
            f'<text x="{x0+w/2}" y="58" text-anchor="middle" font-family="sans-serif" font-size="15" font-weight="bold">{label}</text>',
            f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="black"/>',
            f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="black"/>',
        ]
        for idx, model in enumerate(MODELS):
            x = x0 + 90 + idx * 190
            bottom = y0 + h
            for strategy in STRATEGIES:
                value = model_rows[model][strategy][field]
                height_px = h * value / maximum
                bottom -= height_px
                lines.append(f'<rect x="{x}" y="{bottom:.1f}" width="70" height="{height_px:.1f}" fill="{colors[strategy]}" stroke="white"/>')
                if height_px > 18:
                    lines.append(f'<text x="{x+35}" y="{bottom+height_px/2+4:.1f}" text-anchor="middle" font-family="sans-serif" font-size="10">{strategy}</text>')
            lines.append(f'<text x="{x+35}" y="{y0+h+22}" text-anchor="middle" font-family="sans-serif" font-size="12">{model.replace("gemma12b", "Gemma 12B").replace("gemma31b", "Gemma 31B")}</text>')
    lines.append('<text x="525" y="435" text-anchor="middle" font-family="sans-serif" font-size="12">Each stack contains 50 A + 50 B + 50 C question-strategy evaluations; C expands to many LLM/retrieval calls.</text>')
    svg_end(lines, FIGURES / "calibration_cost_breakdown.svg")


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    calibration, adaptation_totals, hashes = calibration_costs()
    online_rows, online, timing = online_costs()
    breaks = break_even_rows(adaptation_totals, online)
    transfers, transfer_bootstrap = transfer_rows()

    write_csv(OUTPUT / "offline_calibration_cost.csv", calibration)
    write_csv(OUTPUT / "online_method_costs.csv", online_rows)
    write_csv(OUTPUT / "break_even_results.csv", breaks)
    write_csv(OUTPUT / "bidirectional_transfer_comparison.csv", transfers)
    summary = {
        "status": "COMPLETE",
        "analysis_scope": "cached offline analysis; no LLM inference or model training",
        "units": {
            "tokens": "reported input/output token counts; not USD or energy",
            "latency": "sum/mean of recorded per-question inference latency; not observed wall-clock runtime",
            "router_overhead": "local CPU timing audits, separately added for latency break-even",
        },
        "adaptation_totals": adaptation_totals,
        "router_timing": timing,
        "break_even": breaks,
        "transfer_bootstrap": transfer_bootstrap,
        "source_sha256": {
            **hashes,
            "reverse_transfer_summary": sha256(ROOT / "research/results/calibration/cross_llm_gemma12b/test_summary_metrics.json"),
            "forward_transfer_summary": sha256(ROOT / "research/results/calibration/cross_llm_gemma31b/test_summary_metrics.json"),
        },
        "assumptions": [
            "The 50-question A/B/C calibration outcome collection is charged once per target model.",
            "Frozen question features are model-independent and shared; encoder training/download cost is not charged again per target model.",
            "Token break-even adds no token cost for local feature extraction/KNN.",
            "Latency break-even adds measured local router overhead per online question.",
            "Summed recorded latency is an inference-time-equivalent estimate, not parallelized wall-clock runtime.",
        ],
    }
    write_json(OUTPUT / "analysis_summary.json", summary)
    cost_curve_svg(adaptation_totals, online, breaks)
    quality_cost_svg(online)
    calibration_breakdown_svg(calibration)
    print(json.dumps({"status": "COMPLETE", "output": str(OUTPUT), "break_even": breaks}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
