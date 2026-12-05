"""Build a tiny fake copy of the three datasets (one real photo with a face, perturbed) so the whole
pipeline can be smoke-tested on a laptop CPU without any real data."""
import json
import os
import sys

import cv2
import numpy as np
from skimage import data

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/synth"
HERE = os.path.dirname(os.path.abspath(__file__))
SPL = os.path.join(os.path.dirname(HERE), "splits")
face = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)[0:300, 100:400]      
face = cv2.resize(face, (320, 320))
rng = np.random.default_rng(0)


def write(path, fake, n=20):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 320))
    for i in range(n):
        f = np.roll(face, i, axis=1).astype(np.float32)
        if fake:
            f = cv2.GaussianBlur(f, (0, 0), 1.5) * np.array([0.9, 1.0, 1.1])
        f = np.clip(f + rng.normal(0, 3, f.shape), 0, 255).astype(np.uint8)
        vw.write(f)
    vw.release()


tr = json.load(open(f"{SPL}/train.json"))[:8]
va = json.load(open(f"{SPL}/val.json"))[:4]
te = json.load(open(f"{SPL}/test.json"))[:4]
base = f"{ROOT}/ffpp"
for pairs in (tr, va, te):
    for a, b in pairs:
        for v in (a, b):
            write(f"{base}/original_sequences/youtube/c23/videos/{v}.mp4", False)
        for m in ("Deepfakes", "Face2Face"):
            write(f"{base}/manipulated_sequences/{m}/c23/videos/{a}_{b}.mp4", True)
            write(f"{base}/manipulated_sequences/{m}/c23/videos/{b}_{a}.mp4", True)
c = f"{ROOT}/celeb"
lines = []
for i in range(4):
    write(f"{c}/Celeb-real/id{i}_0000.mp4", False)
    write(f"{c}/YouTube-real/{i:05d}.mp4", False)
    lines.append(f"1 Celeb-real/id{i}_0000.mp4") if i < 2 else None
for i in range(6):
    write(f"{c}/Celeb-synthesis/id{i}_id9_0000.mp4", True)
    lines.append(f"0 Celeb-synthesis/id{i}_id9_0000.mp4") if i < 3 else None
open(f"{c}/List_of_testing_videos.txt", "w").write("\n".join(lines))
d = f"{ROOT}/dfdc/train_sample_videos"
meta = {}
for i in range(8):
    fk = i % 2 == 1
    write(f"{d}/vid{i}.mp4", fk)
    meta[f"vid{i}.mp4"] = dict(label="FAKE" if fk else "REAL", split="train", original=f"vid{i-1}.mp4" if fk else None)
json.dump(meta, open(f"{d}/metadata.json", "w"))
print("synthetic data in", ROOT)
