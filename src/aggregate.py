"""Step 6: collect results/*/metrics.json into tables and figures for the paper.

  python -m src.aggregate --results results
Writes results/summary.csv, results/summary.md, results/fig_video_auc.png and ROC curves.
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ORDER = ["xception", "deit_small_linear", "deit_small", "mobilevit_s"]
LABEL = {"xception": "XceptionNet", "deit_small_linear": "DeiT-S (linear probe)",
         "deit_small": "DeiT-Small", "mobilevit_s": "MobileViT-S"}
SETS = ["ff_test_c23", "ff_test_c40", "celebdf_official", "dfdc_sample"]   # celebdf_all only differs if all 6,529 videos were extracted


def load(results):
    rows = []
    for f in glob.glob(os.path.join(results, "*", "metrics.json")):
        m = json.load(open(f))
        tag = os.path.basename(os.path.dirname(f))
        for s, r in m["sets"].items():
            rows.append(dict(run=tag, model=m["model"], seed=m["seed"], frames=m["frames"],
                             pretrained=m["pretrained"], set=s, **{k: v for k, v in r.items() if not isinstance(v, list)},
                             frame_ci_lo=r.get("frame_auc_ci", [np.nan, np.nan])[0],
                             frame_ci_hi=r.get("frame_auc_ci", [np.nan, np.nan])[1],
                             video_ci_lo=r.get("video_auc_ci", [np.nan, np.nan])[0],
                             video_ci_hi=r.get("video_auc_ci", [np.nan, np.nan])[1]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    df = load(a.results)
    if df.empty:
        raise SystemExit("no metrics.json found")
    df.to_csv(os.path.join(a.results, "all_runs.csv"), index=False)
    main_df = df[(df.frames == 16) & (df.pretrained)]
    g = main_df.groupby(["model", "set"]).agg(
        seeds=("seed", "nunique"), frame_auc=("frame_auc", "mean"), frame_auc_sd=("frame_auc", "std"),
        video_auc=("video_auc", "mean"), video_auc_sd=("video_auc", "std"),
        video_ci_lo=("video_ci_lo", "mean"), video_ci_hi=("video_ci_hi", "mean"),
        balanced_acc=("balanced_acc", "mean"), f1=("f1", "mean"), pr_auc=("pr_auc", "mean"),
        recall_real=("recall_real", "mean"), recall_fake=("recall_fake", "mean")).reset_index()
    g.to_csv(os.path.join(a.results, "summary.csv"), index=False)
    with open(os.path.join(a.results, "summary.md"), "w") as fh:
        fh.write("| Model | Test set | Seeds | Frame AUC | Video AUC (95% CI) | Bal. acc. | F1 | PR-AUC |\n|---|---|---|---|---|---|---|---|\n")
        for _, r in g.iterrows():
            sd = "" if np.isnan(r.frame_auc_sd) else f" ± {r.frame_auc_sd:.3f}"
            fh.write(f"| {LABEL.get(r.model, r.model)} | {r.set} | {r.seeds} | {r.frame_auc:.3f}{sd} | "
                     f"{r.video_auc:.3f} ({r.video_ci_lo:.3f}–{r.video_ci_hi:.3f}) | {r.balanced_acc:.3f} | {r.f1:.3f} | {r.pr_auc:.3f} |\n")
    
    sets = [s for s in SETS if s in set(g.set)]
    models = [m for m in ORDER if m in set(g.model)]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    w = 0.8 / max(1, len(models))
    for i, m in enumerate(models):
        sub = g[g.model == m].set_index("set").reindex(sets)
        err = None
        if sub.video_ci_lo.notna().all():
            err = [sub.video_auc - sub.video_ci_lo, sub.video_ci_hi - sub.video_auc]
        ax.bar(np.arange(len(sets)) + i * w, sub.video_auc, w, yerr=err, capsize=2, label=LABEL.get(m, m))
    ax.set_xticks(np.arange(len(sets)) + w * (len(models) - 1) / 2)
    ax.set_xticklabels([s.replace("_", "\n") for s in sets], fontsize=8)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_ylabel("Video-level AUC")
    ax.set_ylim(0.4, 1.0)
    ax.legend(fontsize=7, loc="lower center", ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(a.results, "fig_video_auc.png"), dpi=300)
    # ROC curves per cross-dataset test (first seed of each model)
    for s in sets:
        fig, ax = plt.subplots(figsize=(3.4, 3))
        for m in models:
            runs = sorted(glob.glob(os.path.join(a.results, f"{m}_s*", f"{s}_video_preds.csv")))
            if not runs:
                continue
            d = pd.read_csv(runs[0])
            fpr, tpr, _ = roc_curve(d.label, d.prob)
            ax.plot(fpr, tpr, label=LABEL.get(m, m))
        ax.plot([0, 1], [0, 1], "k--", lw=0.6)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(s, fontsize=8)
        ax.legend(fontsize=6)
        fig.tight_layout()
        fig.savefig(os.path.join(a.results, f"fig_roc_{s}.png"), dpi=300)
        plt.close(fig)
    print(open(os.path.join(a.results, "summary.md")).read())


if __name__ == "__main__":
    main()
