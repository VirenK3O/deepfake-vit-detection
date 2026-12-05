"""Step 2: sample 16 evenly spaced frames per video, detect faces with MTCNN
(confidence >= 0.9), keep the largest face, add a 20 % margin on every side and save a
224x224 PNG crop. Resumable: finished videos are listed in extract_log.jsonl.

  python -m src.extract_faces --videos work/videos.csv --out work/crops [--shard 0/3]
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from .common import CROP_SIZE, N_FRAMES


def sample_indices(n_total, n):
    if n_total <= 0:
        return []
    return np.linspace(0, n_total - 1, n).round().astype(int).tolist()


def read_frames(path, n):
    """Return {frame_index: RGB uint8 array} for n evenly spaced frames."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    want = sample_indices(total, n)
    wanted, got, i = set(want), {}, 0
    while i < total and len(got) < len(wanted):
        if not cap.grab():
            break
        if i in wanted:
            ok, f = cap.retrieve()
            if ok:
                got[i] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()
    return want, got


def crop_face(img, box, margin, size=CROP_SIZE):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    x1, x2 = x1 - margin * bw, x2 + margin * bw
    y1, y2 = y1 - margin * bh, y2 + margin * bh
    x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(min(w, x2)), int(min(h, y2))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def process_video(row, mtcnn, out_dir, n_frames, conf, margin):
    want, frames = read_frames(row["path"], n_frames)
    if not frames:
        return dict(status="unreadable", frames=[])
    idxs = sorted(frames)
    pil = [Image.fromarray(frames[i]) for i in idxs]
    try:
        boxes, probs = mtcnn.detect(pil)
    except Exception:                       
        boxes, probs = [], []
        for im in pil:
            b, p = mtcnn.detect(im)
            boxes.append(b)
            probs.append(p)
    vdir = os.path.join(out_dir, row["video_id"])
    os.makedirs(vdir, exist_ok=True)
    kept, k = [], 0
    for fi, b, p in zip(idxs, boxes, probs):
        if b is None or p is None:
            continue
        ok = [(bb, pp) for bb, pp in zip(b, p) if pp is not None and pp >= conf]
        if not ok:
            continue
        bb, pp = max(ok, key=lambda t: (t[0][2] - t[0][0]) * (t[0][3] - t[0][1]))
        crop = crop_face(frames[fi], bb, margin)
        if crop is None:
            continue
        rel = f"{row['video_id']}/{k:02d}.png"
        cv2.imwrite(os.path.join(out_dir, rel), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_PNG_COMPRESSION, 1])
        kept.append(dict(k=k, frame_idx=fi, rel=rel, n_faces=len(ok), conf=float(pp),
                         face_h=float(bb[3] - bb[1])))
        k += 1
    return dict(status="ok" if kept else "no_face", frames=kept, n_sampled=len(idxs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="work/videos.csv")
    ap.add_argument("--out", default="work/crops")
    ap.add_argument("--log", default=None, help="default: <out>/../extract_log.jsonl")
    ap.add_argument("--datasets", default="ffpp,celebdf,dfdc")
    ap.add_argument("--n-frames", type=int, default=N_FRAMES)
    ap.add_argument("--conf", type=float, default=0.9)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th video, offset i")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N videos")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(keep_all=True, device=a.device, post_process=False)
    df = pd.read_csv(a.videos)
    df = df[df.dataset.isin(a.datasets.split(","))].reset_index(drop=True)
    i, n = map(int, a.shard.split("/"))
    df = df.iloc[i::n]
    if a.limit:
        df = df.head(a.limit)
    log_path = a.log or os.path.join(os.path.dirname(os.path.abspath(a.out)), "extract_log.jsonl")
    done = set()
    if os.path.exists(log_path):
        with open(log_path) as fh:
            done = {json.loads(l)["video_id"] for l in fh if l.strip()}
    todo = df[~df.video_id.isin(done)]
    print(f"{len(df)} videos in shard, {len(done)} already done, {len(todo)} to do on {a.device}")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    with open(log_path, "a") as lf:
        for _, row in tqdm(todo.iterrows(), total=len(todo)):
            try:
                res = process_video(row, mtcnn, a.out, a.n_frames, a.conf, a.margin)
            except Exception as e:          
                res = dict(status=f"error: {type(e).__name__}", frames=[])
            res["video_id"] = row["video_id"]
            lf.write(json.dumps(res) + "\n")
            lf.flush()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
