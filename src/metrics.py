"""Frame/video metrics, a frozen-threshold report and a video-level bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score, precision_score, recall_score,
                             roc_auc_score)


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def video_scores(frames: pd.DataFrame) -> pd.DataFrame:
    """frames needs video_id, label, prob. Video score = mean of the frame probabilities."""
    return frames.groupby("video_id").agg(label=("label", "first"), prob=("prob", "mean")).reset_index()


def pick_threshold(video_df: pd.DataFrame) -> float:
    """Threshold that maximises balanced accuracy on the validation videos (then frozen)."""
    best, thr = -1, 0.5
    for t in np.unique(np.round(video_df.prob.values, 4)):
        pred = video_df.prob.values >= t
        y = video_df.label.values
        tpr = (pred[y == 1]).mean() if (y == 1).any() else 0
        tnr = (~pred[y == 0]).mean() if (y == 0).any() else 0
        if (tpr + tnr) / 2 > best:
            best, thr = (tpr + tnr) / 2, float(t)
    return thr


def threshold_report(video_df: pd.DataFrame, thr: float) -> dict:
    y, pred = video_df.label.values, (video_df.prob.values >= thr).astype(int)
    rec_fake = recall_score(y, pred, pos_label=1, zero_division=0)
    rec_real = recall_score(y, pred, pos_label=0, zero_division=0)
    return dict(threshold=thr, balanced_acc=(rec_fake + rec_real) / 2,
                precision=precision_score(y, pred, zero_division=0), recall_fake=rec_fake,
                recall_real=rec_real, f1=f1_score(y, pred, zero_division=0),
                pr_auc=float(average_precision_score(y, video_df.prob.values)))


def bootstrap_ci(frames: pd.DataFrame, n_boot=1000, seed=0):
    """95 % CI of frame- and video-level AUC, resampling videos with replacement."""
    rng = np.random.default_rng(seed)
    vids = frames.video_id.unique()
    idx = {v: np.where(frames.video_id.values == v)[0] for v in vids}
    y, p = frames.label.values, frames.prob.values
    vy = frames.groupby("video_id").label.first().reindex(vids).values
    vp = frames.groupby("video_id").prob.mean().reindex(vids).values
    fa, va = [], []
    for _ in range(n_boot):
        s = rng.integers(0, len(vids), len(vids))
        if len(np.unique(vy[s])) < 2:
            continue
        ii = np.concatenate([idx[vids[j]] for j in s])
        fa.append(roc_auc_score(y[ii], p[ii]))
        va.append(roc_auc_score(vy[s], vp[s]))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return dict(frame_auc_ci=q(fa), video_auc_ci=q(va), n_boot=len(va))


def full_report(frames: pd.DataFrame, thr: float, n_boot=1000) -> dict:
    v = video_scores(frames)
    out = dict(n_videos=int(len(v)), n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()),
               n_frames=int(len(frames)),
               frame_auc=auc(frames.label.values, frames.prob.values),
               video_auc=auc(v.label.values, v.prob.values))
    out.update(threshold_report(v, thr))
    if n_boot:
        out.update(bootstrap_ci(frames, n_boot))
    return out
