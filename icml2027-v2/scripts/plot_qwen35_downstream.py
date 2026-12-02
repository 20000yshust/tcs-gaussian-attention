"""Plot all paired stream-level changes in teacher-forced loss for the two interventions."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


def plot(report, out):
    study = json.loads(report.read_text())
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.75), sharey=True)
    for ax, tag, title, color in zip(axes, ("dense","moe"), ("Qwen3.5-27B","Qwen3.5-122B-A10B"),
                                     ("#21628a","#aa5036"), strict=True):
        model = study["models"][tag]
        series = [model[k] for k in ("recent","zero")]
        paired = np.array([np.asarray(s["per_stream"])[:,0] for s in series])
        ax.axhline(0, color="0.45", lw=.8, ls="--", zorder=0)
        for row in paired.T:
            ax.plot([0,1],row, color=color, alpha=.48, lw=.9, marker="o", ms=3.5)
        for i, s in enumerate(series):
            mean = s["means"][0]
            lo, hi = s["intervals"][0]
            ax.errorbar(i+.095, mean, yerr=[[mean-lo],[hi-mean]], fmt="D", color=".12", ms=4.3,
                        elinewidth=1.4, capsize=3, zorder=3)
        ax.set(xlim=(-.25,1.30), xticks=[0,1], xticklabels=["Recent 32K","Zero update"])
        ax.set_title(title, fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y", color=".91", lw=.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Change in NLL (nats/token)")
    handles = [Line2D([],[],color=".50",marker="o",lw=.9,ms=3.5,label="One text suffix"),
               Line2D([],[],color=".12",marker="D",lw=0,ms=4.3,label="Mean and 95% interval")]
    fig.legend(handles=handles,loc="lower center",ncol=2,frameon=False,fontsize=8)
    fig.subplots_adjust(left=.12,right=.985,top=.86,bottom=.27,wspace=.15)
    fig.savefig(out, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report",type=Path,default=Path("data/qwen35-budget-downstream.json"))
    parser.add_argument("--out",type=Path,default=Path("figures/qwen35-downstream.pdf"))
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    plot(args.report,args.out)
