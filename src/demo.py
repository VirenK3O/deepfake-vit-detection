
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from .common import N_FRAMES
from .data import make_transform
from .extract_faces import crop_face, read_frames
from .models import Logit, build_model


def get_crops(video, mtcnn, n=N_FRAMES, conf=0.9, margin=0.2):
    _, frames = read_frames(video, n)
    idx = sorted(frames)
    if not idx:
        raise SystemExit("Could not read any frame from this video.")
    pil = [Image.fromarray(frames[i]) for i in idx]
    boxes, probs = mtcnn.detect(pil)
    crops, used = [], []
    for fi, b, p in zip(idx, boxes, probs):
        if b is None or p is None:
            continue
        ok = [(bb, pp) for bb, pp in zip(b, p) if pp is not None and pp >= conf]
        if not ok:
            continue
        bb, _ = max(ok, key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]))
        c = crop_face(frames[fi], bb, margin)
        if c is not None:
            crops.append(c)
            used.append(fi)
    return crops, used


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--run", nargs="+", required=True, help="one or more folders written by src.train")
    ap.add_argument("--out", default="demo.png")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(keep_all=True, device=a.device, post_process=False)
    t0 = time.time()
    crops, used = get_crops(a.video, mtcnn)
    t_det = time.time() - t0
    if not crops:
        raise SystemExit("No face found in this video.")
    print(f"{os.path.basename(a.video)}: {len(crops)} face crops, detection {t_det:.2f} s")
    tf = make_transform(train=False)
    x = torch.stack([tf(Image.fromarray(c)) for c in crops]).to(a.device)

    results = []
    for run in a.run:
        info = json.load(open(os.path.join(run, "run.json")))
        model = Logit(build_model(info["model"], pretrained=False)).to(a.device).eval()
        model.load_state_dict(torch.load(os.path.join(run, "best.pt"), map_location=a.device))
        t1 = time.time()
        with torch.no_grad():
            p = torch.sigmoid(model(x)).float().cpu().numpy()
        if a.device == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - t1
        score, thr = float(p.mean()), info["threshold"]
        verdict = "FAKE" if score >= thr else "REAL"
        results.append((info["model"], p, score, thr, verdict))
        print(f"  {info['model']:12s} video score {score:.3f} (threshold {thr:.3f}) -> {verdict}   "
              f"model time {dt * 1000:.0f} ms for {len(crops)} crops ({len(crops) / dt:.0f} crops/s)")

    name, p, score, thr, verdict = results[0]
    cols = min(8, len(crops))
    rows = int(np.ceil(len(crops) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.3, rows * 1.5 + 0.8), squeeze=False)
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k < len(crops):
            ax.imshow(crops[k])
            ax.set_title(f"{p[k]:.2f}", fontsize=7)
    fig.suptitle(" | ".join(f"{m}: {v} ({s:.2f})" for m, _, s, _, v in results) + "   [frame scores shown for " + name + "]", fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print("saved", a.out)


if __name__ == "__main__":
    main()
