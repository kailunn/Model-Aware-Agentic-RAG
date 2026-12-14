"""Figure 4A/B: recomputed Test quality versus cached inference costs."""

from __future__ import annotations

import matplotlib.pyplot as plt

from figure_common import (METHODS, METHOD_COLORS, METHOD_MARKERS, MODEL_LABELS, MODELS,
                           aggregate_test_metrics, configure_style, save_figure)


LABEL_OFFSETS = {
    "Always A": (5,5), "Always B": (5,-13), "Always C": (-54,7),
    "T5 Direct": (6,6), "MiniLM-KNN": (-65,-13), "T5 Probability-KNN": (-90,7),
}
MODEL_OFFSETS = {
    ("gemma31b", "MiniLM-KNN"): (6, -14),
    ("gemma31b", "T5 Probability-KNN"): (-82, 9),
    ("gemma31b", "Always C"): (-47, 9),
}


def plot_metric(rows, xfield, xlabel, stem, title, *, show_point_labels=True):
    lookup={(r["model"],r["method"]):r for r in rows}
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.65),sharey=True,gridspec_kw={"wspace":.1})
    for ax,model in zip(axes,MODELS):
        model_rows=[lookup[(model,m)] for m in METHODS]
        xmax=max(float(r[xfield]) for r in model_rows)
        for method,row in zip(METHODS,model_rows):
            x=float(row[xfield]); y=100*float(row["mean_f1"])
            low=100*float(row["f1_bootstrap_ci_low"]); high=100*float(row["f1_bootstrap_ci_high"])
            ax.errorbar(x,y,yerr=[[y-low],[high-y]],fmt=METHOD_MARKERS[method],markersize=7,
                        color=METHOD_COLORS[method],ecolor=METHOD_COLORS[method],elinewidth=1,capsize=2,zorder=3)
            if show_point_labels:
                dx,dy=MODEL_OFFSETS.get((model,method),LABEL_OFFSETS[method])
                ax.annotate(method.replace(" Probability", " Prob."),(x,y),xytext=(dx,dy),textcoords="offset points",
                            fontsize=7.7,color=METHOD_COLORS[method])
        ax.set_title(MODEL_LABELS[model],weight="bold")
        ax.set_xlabel(xlabel); ax.set_xlim(left=-.03*xmax,right=1.18*xmax)
        ax.set_ylim(0,65)
    axes[0].set_ylabel("Mean answer F1 (%)")
    fig.suptitle(title,fontsize=14,weight="bold",y=1.01)
    handles=[plt.Line2D([],[],marker=METHOD_MARKERS[m],linestyle="",color=METHOD_COLORS[m],label=m,markersize=6) for m in METHODS]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,-.08))
    fig.text(.5,-.14,"Vertical bars: paired-question bootstrap 95% intervals for each method mean (2,000 resamples; seed 4812026).",
             ha="center",fontsize=8,color="#4B5563")
    save_figure(fig,stem)


def main() -> None:
    configure_style(); rows=aggregate_test_metrics()
    plot_metric(rows,"mean_latency_seconds","Mean cached strategy latency (s)","figure4a_f1_vs_latency",
                "Answer Quality versus Cached Latency",show_point_labels=False)
    plot_metric(rows,"mean_retrieval_calls","Mean retrieval calls per question","figure4b_f1_vs_retrieval","Answer Quality versus Retrieval Effort")


if __name__ == "__main__": main()

