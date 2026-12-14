"""Figure 3: real eight-epoch T5-Small training diagnostics."""

from __future__ import annotations

import matplotlib.pyplot as plt

from figure_common import configure_style, save_figure, training_history


def main() -> None:
    configure_style()
    rows = training_history()
    epochs = [r["epoch"] for r in rows]
    loss = [r["mean_train_loss"] for r in rows]
    accuracy = [100*r["validation_accuracy"] for r in rows]
    macro_f1 = [100*r["validation_macro_f1"] for r in rows]
    fig, axes = plt.subplots(1,2,figsize=(10.8,4.35),gridspec_kw={"wspace":.28})
    ax=axes[0]
    ax.plot(epochs,loss,marker="o",color="#4C78A8",linewidth=2,label="Mean training loss")
    ax.scatter([8],[loss[-1]],s=80,facecolors="white",edgecolors="#E45756",linewidth=2,zorder=4)
    ax.annotate("selected checkpoint",(8,loss[-1]),xytext=(5.25,.65),arrowprops={"arrowstyle":"->","color":"#E45756"},color="#A33B3A",fontsize=8.5)
    ax.set(xlabel="Epoch",ylabel="Cross-entropy loss",title="(a) Fine-tuning loss",xticks=epochs,ylim=(0,max(loss)*1.08))
    ax=axes[1]
    ax.plot(epochs,accuracy,marker="o",color="#54A24B",linewidth=2,label="Validation accuracy")
    ax.plot(epochs,macro_f1,marker="s",color="#7A5195",linewidth=2,label="Validation macro-F1")
    ax.axvline(8,color="#E45756",linestyle="--",linewidth=1)
    ax.annotate(f"Epoch 8\nAcc. {accuracy[-1]:.2f}%\nMacro-F1 {macro_f1[-1]:.2f}%",(8,accuracy[-1]),
                xytext=(5.15,43),arrowprops={"arrowstyle":"->","color":"#E45756"},fontsize=8.5,
                bbox={"boxstyle":"round,pad=.25","facecolor":"white","edgecolor":"#D1D5DB"})
    ax.set(xlabel="Epoch",ylabel="Classifier-validation score (%)",title="(b) Classifier validation (n=79)",xticks=epochs,ylim=(0,65))
    ax.legend(loc="lower right",frameon=False)
    fig.suptitle("T5-Small Training Diagnostics",fontsize=14,weight="bold",y=1.02)
    fig.text(.5,-.02,"Classifier macro-F1 is label-prediction performance, not downstream QA answer F1.",ha="center",fontsize=8.5,color="#4B5563")
    save_figure(fig,"figure3_training_diagnostics")


if __name__ == "__main__": main()

