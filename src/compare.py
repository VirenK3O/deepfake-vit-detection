"""Paired bootstrap of the video-level AUC difference between two models on the same test videos.

  python -m src.compare --results results --out results/paired_bootstrap.csv
For every seed and test set, resample the videos (2,000 times) and compute AUC(A) - AUC(B).
"""
import argparse
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PAIRS = [("mobilevit_s", "xception"), ("deit_small", "xception"), ("mobilevit_s", "deit_small")]
SETS = ["ff_test_c23", "celebdf_official", "dfdc_sample"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/paired_bootstrap.csv")
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    rows = []
    for st, (m1, m2), seed in itertools.product(SETS, PAIRS, [int(x) for x in a.seeds.split(",")]):
        p1 = os.path.join(a.results, f"{m1}_s{seed}", f"{st}_video_preds.csv")
        p2 = os.path.join(a.results, f"{m2}_s{seed}", f"{st}_video_preds.csv")
        if not (os.path.exists(p1) and os.path.exists(p2)):
            continue
        A = pd.read_csv(p1).set_index("video_id")
        B = pd.read_csv(p2).set_index("video_id").reindex(A.index)
        y, pa, pb = A.label.values, A.prob.values, B.prob.values
        diffs = []
        for _ in range(a.n_boot):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                diffs.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        rows.append(dict(set=st, model_a=m1, model_b=m2, seed=seed, auc_diff=roc_auc_score(y, pa) - roc_auc_score(y, pb),
                         ci_lo=lo, ci_hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
