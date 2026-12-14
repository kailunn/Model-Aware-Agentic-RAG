"""Figure 5: latency-equivalent serving-cost projection and break-even."""

from __future__ import annotations

import matplotlib.pyplot as plt

from figure_common import DATA_DIR, MODEL_LABELS, MODELS, METHOD_COLORS, break_even_data, configure_style, read_csv, save_figure


def main() -> None:
    configure_style(); results,_=break_even_data()
    curves=read_csv(DATA_DIR/"break_even_curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(11.8,4.65),gridspec_kw={"wspace":.22})
    methods=("Always C","MiniLM-KNN","T5 Probability-KNN")
    for ax,model in zip(axes,MODELS):
        for method in methods:
            selected=[r for r in curves if r["model"]==model and r["method"]==method]
            x=[int(r["future_questions"]) for r in selected]
            y=[float(r["projected_latency_seconds"])/3600 for r in selected]
            ax.plot(x,y,color=METHOD_COLORS[method],linewidth=2,label=method)
        for row in results:
            if row["model"]!=model: continue
            n=int(row["break_even_queries_ceiling"])
            ax.axvline(n,color=METHOD_COLORS[row["method"]],linestyle="--",linewidth=1,alpha=.8)
            always=next(r for r in curves if r["model"]==model and r["method"]=="Always C" and int(r["future_questions"])==n)
            y=float(always["projected_latency_seconds"])/3600
            ax.scatter([n],[y],s=28,color=METHOD_COLORS[row["method"]],zorder=4)
            ax.annotate(f"{row['method'].replace(' Probability',' Prob.')}\nN={n}",(n,y),xytext=(5,7),textcoords="offset points",fontsize=7.6,color=METHOD_COLORS[row["method"]])
        ax.set_title(MODEL_LABELS[model],weight="bold")
        ax.set_xlabel("Future questions, N"); ax.set_ylabel("Projected summed latency-equivalent hours")
        ax.set_ylim(bottom=0); ax.legend(frameon=False,loc="upper left")
    fig.suptitle("Calibration Cost and Latency-Equivalent Break-Even versus Always C",fontsize=13.5,weight="bold",y=1.01)
    fig.text(.5,-.04,"Projection = measured 50×A/B/C calibration latency + N × (cached selected-strategy latency + measured local router overhead).",
             ha="center",fontsize=8,color="#4B5563")
    fig.text(.5,-.085,"Curves are projections—not observations on additional questions; summed latency is not wall-clock runtime.",
             ha="center",fontsize=8,color="#4B5563")
    save_figure(fig,"figure5_break_even")


if __name__ == "__main__": main()

