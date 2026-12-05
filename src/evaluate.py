"""Step 5: evaluate a trained run once on every test set with the frozen validation threshold.

  python -m src.evaluate --run runs/deit_small_s0 --crops work/crops.csv --out results/deit_small_s0
"""
import argparse
import json
import os

import pandas as pd
import torch

from .data import load_crops, select_frames
from .metrics import full_report, video_scores
from .models import Logit, build_model
from .train import predict

TEST_SETS = {
    "ff_test_c23": lambda c: c[(c.dataset == "ffpp") & (c.split == "test") & (c.comp == "c23")],
    "ff_test_c40": lambda c: c[(c.dataset == "ffpp") & (c.split == "test") & (c.comp == "c40")],
    "celebdf_official": lambda c: c[(c.dataset == "celebdf") & (c.official_test)],
    "celebdf_all": lambda c: c[c.dataset == "celebdf"],
    "dfdc_sample": lambda c: c[c.dataset == "dfdc"],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="folder written by src.train")
    ap.add_argument("--crops", default="work/crops.csv")
    ap.add_argument("--crops-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", default=",".join(TEST_SETS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bs", type=int, default=128, help="inference batch size")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    run = json.load(open(os.path.join(a.run, "run.json")))
    model = Logit(build_model(run["model"], pretrained=False)).to(a.device)
    model.load_state_dict(torch.load(os.path.join(a.run, "best.pt"), map_location=a.device))
    crops = load_crops(a.crops, a.crops_dir)
    os.makedirs(a.out, exist_ok=True)
    metrics = dict(model=run["model"], seed=run["seed"], frames=run["frames"], pretrained=run["pretrained"],
                   threshold=run["threshold"], sets={})
    for name in a.sets.split(","):
        df = TEST_SETS[name](crops)
        if df.empty:
            print(f"[{name}] no crops, skipped")
            continue
        df = select_frames(df, run["frames"])
        fr = predict(model, df, a.device, bs=a.bs, workers=a.workers)
        rep = full_report(fr, run["threshold"], a.n_boot)
        metrics["sets"][name] = rep
        video_scores(fr).to_csv(os.path.join(a.out, f"{name}_video_preds.csv"), index=False)
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items()}, flush=True)
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
