"""Plot normalized finite-window response with whole-stream paired bootstrap intervals."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
import numpy as np


def plot(data, out):
    gaussian = json.loads((data / "qwen-gaussian-comparison.json").read_text())
    theory = dict(zip(gaussian["lengths"], np.array(gaussian["grids"][-1]["means"])[:, 1]))
    styles = [("dense", "Qwen3.5-27B", "#21628a", "o"), ("moe", "Qwen3.5-122B-A10B", "#aa5036", "s")]
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.75), sharey=True)
    for mode, ax in zip(("native", "yarn"), axes):
        for tag, label, color, symbol in styles:
            with np.load(data / f"qwen35-{tag}-panels.npz") as z:
                subset = z["modes"] == mode
                lengths = z["lengths"][subset]
                pooled = z["means"][..., 0][:, subset].mean(axis=(2, 3))
            central = pooled.mean(axis=0)
            normed = central / central[0]
            rng = np.random.default_rng(190731)
            boot = pooled[rng.integers(len(pooled), size=(20_000, len(pooled)))].mean(axis=1)
            lo, hi = np.percentile(boot / boot[:, :1], [2.5, 97.5], axis=0)
            ax.fill_between(lengths, lo, hi, color=color, alpha=.15, linewidth=0)
            ax.plot(lengths, normed, color=color, label=label, marker=symbol, markersize=4, linewidth=1.5)
        baseline = np.array([theory[n] for n in lengths])
        ax.plot(lengths, baseline / baseline[0], color=".30", ls="--", marker="^", markersize=3.8,
                linewidth=1.2, label="Causal Gaussian ($H=2$)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(lengths, [f"{n//1024}K" if n < 1_000_000 else "1M" for n in lengths])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_title("Native positions" if mode == "native" else "Fixed 4× YaRN", fontsize=10)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylim(.38, 1.045)
        ax.set_yticks([.4, .6, .8, 1.])
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", linewidth=.5, color=".87")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mark response / 32K response")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.52,.99), ncol=3,
               frameon=False, fontsize=8)
    fig.subplots_adjust(left=.105, right=.97, bottom=.21, top=.75, wspace=.2)
    fig.savefig(out, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("figures/qwen35-length.pdf"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot(args.data, args.out)
