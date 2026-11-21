"""Step 3: turn the saved scores (pred_<run>.csv) into result tables.

- Frame-level and video-level AUC on every test set
- Balanced accuracy, precision, recall, F1 at a threshold chosen on FF++ validation only
- Mean and standard deviation over the three seeds, plus a 95% bootstrap interval for AUC
- Frames ablation: video AUC when only 4, 8, 16 or 32 frames per video are used

Example:
    python -m dfd.evaluate --preds results/predictions --out results
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import config

TEST_NAMES = {
    "ffpp_test": "FF++ test (c23)",
    "ffpp_test_c40": "FF++ test (c40, re-encoded)",
    "celeb_test": "Celeb-DF v2 (official test list)",
    "celeb_all": "Celeb-DF v2 (all videos)",
    "dfdc": "DFDC (public sample)",
}


def keep_frames(table, k):
    """Keep k evenly spaced frames per video. Test videos have 32 sampled frames, the others 16."""
    out = []
    for set_name, part in table.groupby("set"):
        if set_name == "celeb_all":       # already reduced to 16 frames in add_celeb_all
            out.append(part)
            continue
        n = config.TEST_FRAMES if set_name in {"ffpp_test", "ffpp_test_c40", "celeb_test", "dfdc"} else config.TRAIN_FRAMES
        wanted = set(np.linspace(0, n - 1, min(k, n)).round().astype(int))
        out.append(part[part.frame.isin(wanted)])
    return pd.concat(out)


def video_scores(table):
    """Video score = mean of its frame scores (Phase 3 plan)."""
    return table.groupby(["set", "group", "video"], as_index=False).agg(label=("label", "first"), score=("score", "mean"))


def best_threshold(labels, scores):
    """Threshold with the best balanced accuracy, chosen on FF++ validation videos."""
    best, best_t = -1, 0.5
    for t in np.unique(scores):
        pred = scores >= t
        bal = (np.mean(pred[labels == 1]) + np.mean(~pred[labels == 0])) / 2
        if bal > best:
            best, best_t = bal, t
    return best_t


def bootstrap_auc(labels, scores, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(labels), len(labels))
        if labels[idx].min() != labels[idx].max():
            aucs.append(roc_auc_score(labels[idx], scores[idx]))
    return np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)


def add_celeb_all(table):
    """'Celeb-DF all videos' = the test list (16 of its 32 frames) + every other video."""
    celeb = keep_frames(table[table.set.isin(["celeb_test", "celeb_rest"])], config.TRAIN_FRAMES).copy()
    celeb["set"] = "celeb_all"
    return pd.concat([table, celeb], ignore_index=True)


def evaluate_run(pred_path):
    table = pd.read_csv(pred_path)
    run = os.path.basename(pred_path)[5:-4]
    table = add_celeb_all(table)
    main = keep_frames(table, config.TRAIN_FRAMES)     # 16 frames per video for the main results
    videos = video_scores(main)

    val = videos[videos.set == "ffpp_val"]
    threshold = best_threshold(val.label.values, val.score.values)

    rows = []
    for set_name, name in TEST_NAMES.items():
        frames = main[main.set == set_name]
        vids = videos[videos.set == set_name]
        if vids.empty:
            continue
        y, s = vids.label.values, vids.score.values
        pred = s >= threshold
        low, high = bootstrap_auc(y, s)
        rows.append({
            "run": run, "set": set_name, "test_set": name, "videos": len(vids),
            "frame_auc": roc_auc_score(frames.label, frames.score),
            "video_auc": roc_auc_score(y, s), "video_auc_low": low, "video_auc_high": high,
            "pr_auc": average_precision_score(y, s),
            "balanced_acc": (recall_score(y, pred) + recall_score(1 - y, ~pred)) / 2,
            "precision": precision_score(y, pred, zero_division=0), "recall_fake": recall_score(y, pred),
            "recall_real": recall_score(1 - y, ~pred), "f1": f1_score(y, pred), "threshold": threshold,
        })

    frames_rows = []
    for k in [4, 8, 16, 32]:
        vids_k = video_scores(keep_frames(table, k))
        for set_name in ["ffpp_test", "celeb_test", "dfdc"]:
            v = vids_k[vids_k.set == set_name]
            if not v.empty:
                frames_rows.append({"run": run, "set": set_name, "frames": k, "video_auc": roc_auc_score(v.label, v.score)})
    return pd.DataFrame(rows), pd.DataFrame(frames_rows), videos.assign(run=run)


def run_info(run):
    """'deit_small_probe_s0' -> ('deit_small_probe', 0)"""
    name, seed = run.rsplit("_s", 1)
    return name, int(seed)


def summarize(metrics):
    metrics = metrics.copy()
    metrics["config"] = [run_info(r)[0] for r in metrics.run]
    cols = ["frame_auc", "video_auc", "video_auc_low", "video_auc_high", "balanced_acc", "f1", "recall_real", "recall_fake"]
    grouped = metrics.groupby(["config", "set", "test_set"])
    summary = grouped[cols].mean().add_suffix("_mean").join(grouped[["frame_auc", "video_auc", "balanced_acc"]].std().add_suffix("_std"))
    summary["seeds"] = grouped.size()
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", default="results/predictions")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    all_metrics, all_frames, all_videos = [], [], []
    for path in sorted(glob.glob(f"{args.preds}/pred_*.csv")):
        print("Evaluating", os.path.basename(path))
        m, f, v = evaluate_run(path)
        all_metrics.append(m), all_frames.append(f), all_videos.append(v)

    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(f"{args.out}/metrics_per_run.csv", index=False)
    summarize(metrics).to_csv(f"{args.out}/metrics_summary.csv", index=False)
    frames = pd.concat(all_frames, ignore_index=True)
    frames["config"] = [run_info(r)[0] for r in frames.run]
    frames.groupby(["config", "set", "frames"]).video_auc.agg(["mean", "std"]).reset_index().to_csv(
        f"{args.out}/frames_ablation.csv", index=False)
    pd.concat(all_videos).to_csv(f"{args.out}/video_scores.csv", index=False)

    # Thresholds chosen on FF++ validation, used by the demo app
    thresholds = metrics.drop_duplicates("run").set_index("run").threshold.astype(float).to_dict()
    json.dump(thresholds, open(f"{args.out}/thresholds.json", "w"), indent=1)

    infos = [json.load(open(p)) for p in sorted(glob.glob(f"{args.preds}/info_*.json"))]
    if infos:
        pd.DataFrame(infos).to_csv(f"{args.out}/training_runs.csv", index=False)
    print(summarize(metrics).round(3).to_string())


if __name__ == "__main__":
    main()
