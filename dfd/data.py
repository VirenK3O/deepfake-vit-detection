"""Lists of videos (path, label, split) for FF++, Celeb-DF v2 and DFDC."""

import glob
import json
import os
import urllib.request

import pandas as pd

from . import config

COLUMNS = ["dataset", "set", "group", "label", "video", "path"]


def find_dir(root, marker):
    """Find the folder that contains `marker` anywhere under root (Kaggle input paths change)."""
    found = glob.glob(f"{root}/**/{marker}", recursive=True)
    if not found:
        raise FileNotFoundError(f"{marker} not found under {root}")
    return os.path.dirname(found[0])


def ffpp_splits():
    """Official FF++ split: each pair (target, source) belongs to one of train/val/test."""
    split_of, partner = {}, {}
    for name in ["train", "val", "test"]:
        for a, b in json.load(urllib.request.urlopen(config.FF_SPLIT_URL.format(name))):
            split_of[a], split_of[b] = name, name
            partner[a], partner[b] = b, a
    return split_of, partner


def ffpp_videos(root):
    """5,000 FF++ c23 videos: 1,000 originals and 1,000 per method, labelled with their split."""
    ff_dir = find_dir(root, "Deepfakes")
    split_of, partner = ffpp_splits()
    rows = []
    for video, split in sorted(split_of.items()):
        rows.append(["FF++", f"ffpp_{split}", "original", 0, video, f"{ff_dir}/original/{video}.mp4"])
        fake = f"{video}_{partner[video]}"
        for method in config.FF_METHODS:
            rows.append(["FF++", f"ffpp_{split}", method, 1, fake, f"{ff_dir}/{method}/{fake}.mp4"])
    return pd.DataFrame(rows, columns=COLUMNS)


def celeb_videos(root):
    """Celeb-DF v2: the official 518-video test list ('celeb_test') and all other videos ('celeb_rest')."""
    celeb_dir = find_dir(root, "List_of_testing_videos.txt")
    test = {line.split()[1] for line in open(f"{celeb_dir}/List_of_testing_videos.txt") if line.strip()}
    rows = []
    for folder, label in [("Celeb-real", 0), ("YouTube-real", 0), ("Celeb-synthesis", 1)]:
        for name in sorted(os.listdir(f"{celeb_dir}/{folder}")):
            if name.endswith(".mp4"):
                key = f"{folder}/{name}"
                rows.append(["Celeb-DF", "celeb_test" if key in test else "celeb_rest", folder, label,
                             name[:-4], f"{celeb_dir}/{key}"])
    return pd.DataFrame(rows, columns=COLUMNS)


def dfdc_videos(root):
    """DFDC public sample: 400 labelled clips from train_sample_videos/metadata.json."""
    dfdc_dir = find_dir(root, "train_sample_videos/metadata.json")   # the train_sample_videos folder
    meta = json.load(open(f"{dfdc_dir}/metadata.json"))
    rows = [["DFDC", "dfdc", "DFDC " + info["label"].lower(), int(info["label"] == "FAKE"), name[:-4], f"{dfdc_dir}/{name}"]
            for name, info in sorted(meta.items())]
    return pd.DataFrame(rows, columns=COLUMNS)


def all_videos(root):
    return pd.concat([ffpp_videos(root), celeb_videos(root), dfdc_videos(root)], ignore_index=True)
