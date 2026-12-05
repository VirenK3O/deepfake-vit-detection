"""Step 4: fine-tune one model on FF++ c23 (train split), select on the FF++ validation split.
Test sets are never touched here (see src/evaluate.py).

  python -m src.train --model deit_small --seed 0 --crops work/crops.csv --out runs/deit_small_s0
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import MODEL_NAMES, set_seed
from .data import CropDataset, load_crops, select_frames, weighted_sampler
from .metrics import auc, pick_threshold, video_scores
from .models import Logit, build_model


@torch.no_grad()
def predict(model, df, device, bs=128, workers=2):
    dl = DataLoader(CropDataset(df, train=False), batch_size=bs, shuffle=False, num_workers=workers,
                    pin_memory=device == "cuda")
    model.eval()
    out = []
    for x, _, _ in dl:
        with torch.autocast(device_type="cuda", enabled=device == "cuda"):
            out.append(torch.sigmoid(model(x.to(device)).float()).cpu())
    res = df.copy().reset_index(drop=True)
    res["prob"] = torch.cat(out).numpy()
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, choices=list(MODEL_NAMES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--crops", default="work/crops.csv")
    ap.add_argument("--crops-dir", default=None, help="folder with the PNG crops (default: <crops.csv folder>/crops)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--frames", type=int, default=16, help="frames per video used (4, 8 or 16)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (ablation)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-train-videos", type=int, default=0, help="debug only")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    set_seed(a.seed)
    crops = load_crops(a.crops, a.crops_dir)
    ff = crops[(crops.dataset == "ffpp") & (crops.comp == "c23")]
    tr, va = ff[ff.split == "train"], ff[ff.split == "val"]
    if a.max_train_videos:
        keep = tr.video_id.drop_duplicates().sample(a.max_train_videos, random_state=a.seed)
        tr = tr[tr.video_id.isin(keep)]
    tr, va = select_frames(tr, a.frames), select_frames(va, a.frames)
    print(f"train {len(tr)} crops / {tr.video_id.nunique()} videos, val {len(va)} crops / {va.video_id.nunique()} videos")

    model = Logit(build_model(a.model, pretrained=not a.no_pretrained)).to(a.device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"{a.model}: {sum(p.numel() for p in params) / 1e6:.2f}M trainable parameters")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    dl = DataLoader(CropDataset(tr, train=True), batch_size=a.bs, sampler=weighted_sampler(tr),
                    num_workers=a.workers, pin_memory=a.device == "cuda", drop_last=True)
    steps, warm = a.epochs * len(dl), len(dl)               
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    scaler = torch.amp.GradScaler("cuda", enabled=a.device == "cuda")

    hist, best, bad = [], -1.0, 0
    for ep in range(a.epochs):
        model.train()
        t0, tot = time.time(), 0.0
        for x, y, _ in dl:
            x, y = x.to(a.device), y.to(a.device)
            with torch.autocast(device_type="cuda", enabled=a.device == "cuda"):
                loss = F.binary_cross_entropy_with_logits(model(x).float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        vp = predict(model, va, a.device)
        f_auc = auc(vp.label.values, vp.prob.values)
        vv = video_scores(vp)
        v_auc = auc(vv.label.values, vv.prob.values)
        hist.append(dict(epoch=ep + 1, train_loss=tot / len(dl), val_frame_auc=f_auc, val_video_auc=v_auc,
                         minutes=(time.time() - t0) / 60))
        print(hist[-1], flush=True)
        if f_auc > best:
            best, bad = f_auc, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: validation AUC did not improve for {a.patience} epochs")
                break
        json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)

    model.load_state_dict(torch.load(os.path.join(a.out, "best.pt"), map_location=a.device))
    vp = predict(model, va, a.device)
    thr = pick_threshold(video_scores(vp))                   
    json.dump(dict(model=a.model, seed=a.seed, best_val_frame_auc=best, threshold=thr, frames=a.frames,
                   pretrained=not a.no_pretrained, args=vars(a)), open(os.path.join(a.out, "run.json"), "w"), indent=1)
    json.dump(hist, open(os.path.join(a.out, "history.json"), "w"), indent=1)
    print(f"best val frame AUC {best:.4f}, frozen threshold {thr:.4f}")


if __name__ == "__main__":
    main()
