"""Figure 2: verified dataset construction and leakage boundary."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from figure_common import configure_style, save_figure, verify_dataset_counts


INK = "#243447"


def box(ax, x, y, w, h, text, face, *, edge=INK, fontsize=9, dashed=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02",facecolor=face,edgecolor=edge,
                                linewidth=1.2,linestyle="--" if dashed else "-"))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fontsize,color=INK)


def arrow(ax, start, end, color=INK):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=11,linewidth=1.2,color=color))


def main() -> None:
    configure_style()
    counts = {row["group"]: int(row["count"]) for row in verify_dataset_counts()}
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.6), gridspec_kw={"wspace": .12})
    for ax in axes:
        ax.set_xlim(0,10); ax.set_ylim(0,10); ax.axis("off")

    left, right = axes
    left.set_title("(a) Classifier preparation from released silver labels", weight="bold", pad=10)
    box(left, .7, 7.8, 8.6, 1.1, f"FLAN-T5-XXL-specific HotpotQA silver labels\n{counts['Released FLAN-T5-XXL silver labels']} released records", "#DCEAF7")
    box(left, .7, 5.55, 3.3, 1.15, f"Excluded overlap\n{counts['Excluded overlap with frozen protocol']} records", "#F4D7D5", edge="#B94A48")
    box(left, 5.25, 5.55, 4.05, 1.15, f"Eligible non-overlapping records\n{counts['Eligible non-overlapping silver labels']}", "#DDF1EC")
    arrow(left, (3.2,7.8),(2.35,6.7),"#B94A48"); arrow(left,(6.8,7.8),(7.25,6.7),"#2F6F73")
    left.text(2.35,7.15,"leakage prevention",ha="center",fontsize=8,color="#B94A48",weight="bold")
    box(left, 4.65, 3.25, 2.0, 1.05, f"T5 training\n{counts['Classifier training']}", "#CFE3F5")
    box(left, 7.3, 3.25, 2.0, 1.05, f"Classifier validation\n{counts['Classifier validation']}", "#E8DCF2")
    arrow(left,(7.25,5.55),(5.65,4.3)); arrow(left,(7.25,5.55),(8.3,4.3))
    box(left, 5.55, 1.05, 3.2, .95, "Fine-tuned T5-Small\nthen frozen", "#F8EDCF")
    arrow(left,(5.65,3.25),(6.65,2.0)); arrow(left,(8.3,3.25),(7.65,2.0))
    left.text(5.0,.35,"Stratified 313/79 split · seed 4812026",ha="center",fontsize=8.5,color="#4B5563")

    right.set_title("(b) Separate frozen model-aware routing protocol", weight="bold", pad=10)
    box(right, .65, 7.7, 8.7, 1.2, "Frozen HotpotQA routing set\n225 unique questions", "#F8EDCF", dashed=True)
    box(right, .7, 5.15, 2.55, 1.25, f"Calibration\n{counts['Router calibration']} questions\nBuild gain memory", "#DDF1EC")
    box(right, 3.75, 5.15, 2.55, 1.25, f"Router Validation\n{counts['Router validation']} questions\nSelect KNN config", "#E8DCF2")
    box(right, 6.8, 5.15, 2.55, 1.25, f"Held-out Test\n{counts['Held-out Test']} questions\nFinal evaluation", "#F4D7D5")
    for x in (1.98,5.02,8.07): arrow(right,(5.0,7.7),(x,6.4))
    box(right, 1.1, 2.15, 7.8, 1.25, "No frozen 50/25/150 question enters T5 fine-tuning\n0 ID overlap after exclusion", "white", edge="#B94A48", fontsize=10)
    arrow(right,(5.0,5.15),(5.0,3.4),"#B94A48")
    right.text(5.0,1.2,"Classifier validation (79) and Router Validation (25) are distinct sets with distinct roles.",
               ha="center",fontsize=8.5,color="#4B5563")
    fig.suptitle("Dataset Construction and Leakage Prevention", fontsize=14, weight="bold", y=.99)
    save_figure(fig,"figure2_dataset_partition")


if __name__ == "__main__": main()

