"""Step 5: figures for the paper and slides, made from the files in results/.

Example:
    python -m dfd.figures --results results
"""

import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

LABELS = {"xception": "XceptionNet", "deit_small": "DeiT-Small", "mobilevit_s": "MobileViT-S",
          "deit_small_probe": "DeiT-Small (linear probe)", "deit_small_scratch": "DeiT-Small (no pretraining)",
          "mobilevit_s_scratch": "MobileViT-S (no pretraining)"}
MAIN = ["xception", "deit_small", "mobilevit_s"]
COLORS = {"xception": "#6b6b6b", "deit_small": "#2a78d6", "mobilevit_s": "#eb6834"}
SETS = {"ffpp_test": "FF++ c23", "ffpp_test_c40": "FF++ c40", "celeb_test": "Celeb-DF v2", "dfdc": "DFDC"}
SHORT = {"ffpp_test": "FF++\nc23", "ffpp_test_c40": "FF++\nc40", "celeb_test": "Celeb-DF\nv2", "dfdc": "DFDC"}

plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def auc_bars(summary, out):
    """Video-level AUC of the three main models on every test set (mean and std over seeds)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    x = np.arange(len(SETS))
    width = 0.26
    for i, model in enumerate(MAIN):
        rows = summary[summary.config == model].set_index("set").reindex(list(SETS))
        ax.bar(x + (i - 1) * width, rows.video_auc_mean, width, yerr=rows.video_auc_std.fillna(0),
               color=COLORS[model], label=LABELS[model], capsize=2)
    ax.set_xticks(x, [SHORT[k] for k in SETS], fontsize=8)
    ax.set_ylabel("Video-level AUC")
    ax.set_ylim(0.5, 1.0)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def roc_curves(videos, out):
    """ROC curves of seed 0 of each main model on the three main test sets."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, set_name in zip(axes, ["ffpp_test", "celeb_test", "dfdc"]):
        for model in MAIN:
            v = videos[(videos.run == f"{model}_s0") & (videos.set == set_name)]
            if v.empty:
                continue
            fpr, tpr, _ = roc_curve(v.label, v.score)
            ax.plot(fpr, tpr, color=COLORS[model], label=LABELS[model], linewidth=1.2)
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.6, linestyle=":")
        ax.set_title(SETS[set_name])
        ax.set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def frames_plot(frames, out):
    """Video AUC against the number of frames averaged per video."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=False)
    for ax, set_name in zip(axes, ["ffpp_test", "celeb_test", "dfdc"]):
        for model in MAIN:
            f = frames[(frames.config == model) & (frames.set == set_name)].sort_values("frames")
            ax.errorbar(f.frames, f["mean"], yerr=f["std"].fillna(0), marker="o", markersize=3,
                        color=COLORS[model], label=LABELS[model], linewidth=1.2, capsize=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32], ["4", "8", "16", "32"])
        ax.set_title(SETS[set_name])
        ax.set_xlabel("Frames per video")
    axes[0].set_ylabel("Video-level AUC")
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def training_curves(pred_dir, out):
    """Validation AUC per epoch for seed 0 of each main model."""
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    for model in MAIN:
        path = f"{pred_dir}/history_{model}_s0.csv"
        if os.path.exists(path):
            h = pd.read_csv(path)
            ax.plot(h.epoch, h.val_auc, marker="o", markersize=3, color=COLORS[model], label=LABELS[model])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AUC")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    r = args.results
    os.makedirs(f"{r}/figures", exist_ok=True)
    auc_bars(pd.read_csv(f"{r}/metrics_summary.csv"), f"{r}/figures/auc_by_test_set.png")
    roc_curves(pd.read_csv(f"{r}/video_scores.csv"), f"{r}/figures/roc_curves.png")
    frames_plot(pd.read_csv(f"{r}/frames_ablation.csv"), f"{r}/figures/frames_ablation.png")
    training_curves(f"{r}/predictions", f"{r}/figures/training_curves.png")
    print("Figures saved to", f"{r}/figures")


if __name__ == "__main__":
    main()
