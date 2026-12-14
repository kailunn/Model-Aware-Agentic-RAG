"""Figure 1: deterministic methodology architecture diagram."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_common import DATA_DIR, configure_style, ensure_dirs, save_figure


BLUE = "#DCEAF7"
TEAL = "#DDF1EC"
GOLD = "#F8EDCF"
PURPLE = "#E9E1F3"
INK = "#223047"


def box(ax, xy, width, height, text, color, *, fontsize=8.5, linewidth=1.1, style="round,pad=0.015"):
    patch = FancyBboxPatch(xy, width, height, boxstyle=style, facecolor=color, edgecolor=INK, linewidth=linewidth)
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize, color=INK)
    return patch


def arrow(ax, start, end, *, dashed=False, color=INK, connection="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11, linewidth=1.1,
                                 linestyle="--" if dashed else "-", color=color, connectionstyle=connection))


def main() -> None:
    configure_style(); ensure_dirs()
    evidence = {
        "shared_representations": ["sentence-transformers/all-MiniLM-L6-v2", "fine-tuned then frozen google-t5/t5-small"],
        "calibration_questions_per_model": 50,
        "gain_definitions": {"A": "0", "B": "F1_B - F1_A", "C": "F1_C - F1_A"},
        "tie_order": ["A", "B", "C"],
        "implementation_sources": [
            "research/experiments/calibration/minilm_knn.py",
            "research/experiments/calibration/probability_knn.py",
            "research/experiments/calibration/run_minilm_calibration.py",
            "research/experiments/calibration/run_t5_probability_calibration.py",
        ],
    }
    (DATA_DIR / "figure1_architecture_config.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")

    fig, ax = plt.subplots(figsize=(12.2, 7.0))
    ax.set_xlim(0, 12.2); ax.set_ylim(0, 7.0); ax.axis("off")
    ax.text(6.1, 6.78, "Model-Aware Retrieval Gain Calibration", ha="center", va="center", fontsize=15, weight="bold", color=INK)

    # Stage backgrounds and headings.
    stages = [(0.15, 4.58, 11.9, 1.85, "A. Shared representation preparation", BLUE),
              (0.15, 2.25, 11.9, 2.05, "B. Offline model-specific calibration", TEAL),
              (0.15, 0.15, 11.9, 1.82, "C. Online routing — no gold answers or Test outcomes", GOLD)]
    for x, y, w, h, title, color in stages:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=color, edgecolor="#9AA7B6", linewidth=1.0, alpha=.42))
        ax.text(x + .18, y + h - .22, title, fontsize=10.5, weight="bold", color=INK, va="top")

    box(ax, (.55, 5.03), 1.55, .72, "Question text\nonly", "white")
    box(ax, (2.75, 5.43), 3.1, .58, "Frozen MiniLM · 384-D semantic embedding", PURPLE, fontsize=8)
    box(ax, (2.75, 4.72), 3.1, .58, "Fine-tuned, then frozen T5-Small · 3 A/B/C scores", PURPLE, fontsize=8)
    box(ax, (6.65, 5.03), 2.05, .72, "Frozen question\nrepresentation", "white", fontsize=8)
    box(ax, (9.38, 5.03), 2.15, .72, "Same encoders reused\nfor both target LLMs", "white", fontsize=8)
    arrow(ax, (2.1, 5.48), (2.75, 5.72), connection="arc3,rad=-.12")
    arrow(ax, (2.1, 5.28), (2.75, 5.01), connection="arc3,rad=.12")
    arrow(ax, (5.85, 5.72), (6.65, 5.48), dashed=True, connection="arc3,rad=.1")
    arrow(ax, (5.85, 5.01), (6.65, 5.28), dashed=True, connection="arc3,rad=-.1")
    arrow(ax, (8.7, 5.39), (9.38, 5.39), dashed=True)
    ax.text(7.05, 4.66, "No additional classifier training per target LLM", ha="center", fontsize=8.3, color="#4B5563")

    box(ax, (.55, 2.73), 1.55, .86, "50 frozen\nCalibration questions", "white")
    box(ax, (2.48, 2.68), 1.5, .96, "Execute A / B / C\nfor target model", "white")
    box(ax, (4.38, 2.68), 1.55, .96, "Offline scoring\nwith references", "white")
    box(ax, (6.33, 2.68), 1.7, .96, "Observed gains\nG_A=0\nG_B=F1_B−F1_A\nG_C=F1_C−F1_A", "white", fontsize=7.8)
    box(ax, (8.48, 3.17), 2.85, .62, "Gemma 12B memory\n(feature, gain B, gain C)", PURPLE, fontsize=8)
    box(ax, (8.48, 2.44), 2.85, .62, "Gemma 31B memory\n(feature, gain B, gain C)", PURPLE, fontsize=8)
    arrow(ax, (2.1, 3.16), (2.48, 3.16)); arrow(ax, (3.98, 3.16), (4.38, 3.16)); arrow(ax, (5.93, 3.16), (6.33, 3.16))
    arrow(ax, (8.03, 3.28), (8.48, 3.48)); arrow(ax, (8.03, 3.02), (8.48, 2.75))
    ax.text(3.23, 2.48, "Target identity fixed", ha="center", fontsize=7.5, color="#4B5563")

    box(ax, (.45, .55), 1.52, .76, "New question +\ntarget-model identity", "white", fontsize=8)
    box(ax, (2.3, .55), 1.62, .76, "Frozen question\nrepresentation", "white", fontsize=8)
    box(ax, (4.28, .55), 1.7, .76, "Select matching\nmodel memory", "white", fontsize=8)
    box(ax, (6.35, .55), 1.55, .76, "KNN gain\nregression", "white", fontsize=8)
    box(ax, (8.27, .48), 1.75, .9, "Predict gains\nA=0, B, C\nargmax; ties A→B→C", "white", fontsize=7.6)
    box(ax, (10.4, .55), 1.28, .76, "Execute selected\nA / B / C", "#F4D7D5", fontsize=8)
    for start, end in [((1.97,.93),(2.3,.93)),((3.92,.93),(4.28,.93)),((5.98,.93),(6.35,.93)),((7.9,.93),(8.27,.93)),((10.02,.93),(10.4,.93))]:
        arrow(ax, start, end)
    arrow(ax, (9.6, 3.17), (5.14, 1.31), dashed=True, color="#5B4B8A", connection="arc3,rad=.12")
    ax.text(7.55, 1.68, "target-specific lookup", fontsize=7.5, color="#5B4B8A")

    save_figure(fig, "figure1_method_architecture")


if __name__ == "__main__":
    main()

