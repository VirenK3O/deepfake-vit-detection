"""Step 1: cut out the faces of every video and save them as 224x224 PNG crops.

Each set is saved as one zip file (thousands of small files are slow to move
around on Kaggle) plus a CSV that lists every crop.

Example:
    python -m dfd.extract --input /kaggle/input --out /kaggle/working --sets ffpp_train ffpp_val
"""

import argparse
import hashlib
import os
import subprocess
import time
import zipfile

import cv2
import pandas as pd
import torch

from . import config, data
from .faces import FaceCropper, read_frames

TEST_SETS = {"ffpp_test", "ffpp_test_c40", "celeb_test", "dfdc"}


def make_c40(path, out_path):
    """Re-encode an FF++ c23 video with H.264 at CRF 40, close to the FF++ c40 setting."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-c:v", "libx264", "-crf", "40", "-an", out_path],
                   check=True)
    return out_path


def extract_set(videos, set_name, out_dir, cropper):
    frames_per_video = config.TEST_FRAMES if set_name in TEST_SETS else config.TRAIN_FRAMES
    crop_rows, video_rows = [], []
    start = time.time()
    with zipfile.ZipFile(f"{out_dir}/{set_name}.zip", "w", zipfile.ZIP_STORED) as zf:
        for n, row in enumerate(videos.itertuples()):
            t0 = time.time()
            path = row.path
            if set_name == "ffpp_test_c40":
                path = make_c40(row.path, f"/tmp/c40/{row.group}/{row.video}.mp4")
            frames = read_frames(path, frames_per_video)
            found = 0
            for i, (crop, face_height) in enumerate(cropper.crops(frames)):
                if crop is None:
                    continue
                name = f"{row.group}/{row.video}/{i:02d}.png"
                ok, png = cv2.imencode(".png", cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
                zf.writestr(name, png.tobytes())
                crop_rows.append([row.dataset, set_name, row.group, row.label, row.video, i, round(face_height, 1), name])
                found += 1
            video_rows.append([row.dataset, set_name, row.group, row.label, row.video, len(frames), found,
                               round(time.time() - t0, 2)])
            if n % 200 == 0:
                print(f"{set_name}: {n}/{len(videos)} videos, {time.time() - start:.0f} s", flush=True)

    crop_cols = ["dataset", "set", "group", "label", "video", "frame", "face_height", "file"]
    pd.DataFrame(crop_rows, columns=crop_cols).to_csv(f"{out_dir}/{set_name}.csv", index=False)
    video_cols = ["dataset", "set", "group", "label", "video", "frames_read", "faces_found", "seconds"]
    pd.DataFrame(video_rows, columns=video_cols).to_csv(f"{out_dir}/{set_name}_videos.csv", index=False)
    print(f"{set_name}: done, {len(crop_rows)} crops from {len(videos)} videos in {(time.time() - start) / 60:.1f} min")


def hash_check(videos, out_dir):
    """MD5 of every video file, to find the same video in two datasets or two splits."""
    videos = videos.copy()
    videos["md5"] = [hashlib.md5(open(p, "rb").read()).hexdigest() for p in videos.path]
    dupes = videos[videos.md5.duplicated(keep=False)].sort_values("md5")
    dupes.to_csv(f"{out_dir}/duplicate_videos.csv", index=False)
    print("Duplicate video files:", len(dupes))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="/kaggle/input")
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--sets", nargs="+", required=True,
                        help="any of: ffpp_train ffpp_val ffpp_test ffpp_test_c40 celeb_test celeb_rest dfdc")
    parser.add_argument("--hash-check", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="only this many videos per set (quick test)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    videos = data.all_videos(args.input)
    if args.limit:
        videos = videos.sample(frac=1, random_state=0).groupby("set").head(args.limit)
    videos.to_csv(f"{args.out}/all_videos.csv", index=False)
    print(videos.groupby(["set", "label"]).size())

    missing = [p for p in videos.path if not os.path.exists(p)]
    print("Missing files:", len(missing))
    assert not missing, missing[:5]
    if args.hash_check:
        hash_check(videos, args.out)

    cropper = FaceCropper("cuda" if torch.cuda.is_available() else "cpu")
    for set_name in args.sets:
        source = "ffpp_test" if set_name == "ffpp_test_c40" else set_name
        extract_set(videos[videos.set == source], set_name, args.out, cropper)


if __name__ == "__main__":
    main()
