"""Step 1: list every video of the three datasets with label, split and group.

Output columns: dataset, video_id, path, label (0 real / 1 fake), split, group,
source_id, comp, official_test.

FF++  : label and method from the folder names; split from the official JSON lists
        (splits/train|val|test.json, 720/140/140 source videos).
Celeb-DF v2 : Celeb-real, YouTube-real (real), Celeb-synthesis (fake); the official
        test list List_of_testing_videos.txt marks the 518 official test videos.
DFDC  : label from metadata.json of train_sample_videos (REAL/FAKE).
Celeb-DF and DFDC are used for testing only.
"""
import argparse
import json
import os

import pandas as pd

from .common import FF_METHODS

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_DIR = os.path.join(os.path.dirname(HERE), "splits")


def _walk_mp4(root):
    for r, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith((".mp4", ".avi", ".mov")):
                yield os.path.join(r, f)


def index_ffpp(root, compression="c23"):
    split_of = {}
    for s in ("train", "val", "test"):
        with open(os.path.join(SPLIT_DIR, f"{s}.json")) as fh:
            for a, b in json.load(fh):
                split_of[a] = s
                split_of[b] = s
    methods_lc = {m.lower(): m for m in FF_METHODS}
    rows, skipped, leak = [], 0, 0
    for p in _walk_mp4(root):
        parts = [x.lower() for x in p.replace("\\", "/").split("/")]
        comps = [c for c in ("raw", "c23", "c40") if c in parts]
        if comps and compression not in comps:
            continue
        stem = os.path.splitext(os.path.basename(p))[0]
        method = next((methods_lc[x] for x in parts if x in methods_lc), None)
        is_orig = any(x.startswith("original") for x in parts)
        if any(x in ("deepfakedetection", "faceshifter", "actors") for x in parts):
            continue           
        if method is None and not is_orig:
            skipped += 1
            continue
        if method is None:
            vid, group, label, src = f"ffpp__original__{stem}", "FF++ original", 0, stem
            split = split_of.get(stem)
        else:
            vid, group, label = f"ffpp__{method}__{stem}", f"FF++ {method}", 1
            a, _, b = stem.partition("_")
            src, split = a, split_of.get(a)
            if b and split_of.get(b) != split:
                leak += 1       
        if split is None:
            skipped += 1
            continue
        rows.append(dict(dataset="ffpp", video_id=vid, path=p, label=label, split=split,
                         group=group, source_id=src, comp=compression, official_test=False))
    print(f"[ffpp] {len(rows)} videos, skipped {skipped}, split-leak violations {leak}")
    return rows


def index_celebdf(root):
    test_list = set()
    for r, _, files in os.walk(root):
        for f in files:
            if f == "List_of_testing_videos.txt":
                with open(os.path.join(r, f)) as fh:
                    for line in fh:
                        if line.strip():
                            test_list.add(line.split()[-1].replace("\\", "/"))
    rows = []
    for p in _walk_mp4(root):
        parts = p.replace("\\", "/").split("/")
        folder = next((x for x in parts if x in ("Celeb-real", "YouTube-real", "Celeb-synthesis")), None)
        if folder is None:
            continue
        stem = os.path.splitext(parts[-1])[0]
        label = 1 if folder == "Celeb-synthesis" else 0
        rel = f"{folder}/{parts[-1]}"
        rows.append(dict(dataset="celebdf", video_id=f"celebdf__{folder}__{stem}", path=p, label=label,
                         split="test", group=f"Celeb-DF {folder}", source_id=stem, comp="",
                         official_test=rel in test_list))
    n_off = sum(r["official_test"] for r in rows)
    print(f"[celebdf] {len(rows)} videos, official test list matches {n_off} (expect 518)")
    return rows


def index_dfdc(root):
    meta_path = None
    for r, _, files in os.walk(root):
        if "metadata.json" in files and "train_sample_videos" in r:
            meta_path = os.path.join(r, "metadata.json")
            break
    if meta_path is None:
        raise FileNotFoundError("DFDC train_sample_videos/metadata.json not found under " + root)
    with open(meta_path) as fh:
        meta = json.load(fh)
    vdir = os.path.dirname(meta_path)
    rows = []
    for name, m in meta.items():
        p = os.path.join(vdir, name)
        if not os.path.exists(p):
            continue
        stem = os.path.splitext(name)[0]
        label = 1 if m["label"] == "FAKE" else 0
        rows.append(dict(dataset="dfdc", video_id=f"dfdc__{stem}", path=p, label=label, split="test",
                         group="DFDC fake" if label else "DFDC real",
                         source_id=str(m.get("original") or stem), comp="", official_test=False))
    print(f"[dfdc] {len(rows)} videos (expect 400)")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ffpp-root")
    ap.add_argument("--celebdf-root")
    ap.add_argument("--dfdc-root")
    ap.add_argument("--ffpp-compression", default="c23")
    ap.add_argument("--out", default="work/videos.csv")
    a = ap.parse_args()
    rows = []
    if a.ffpp_root:
        rows += index_ffpp(a.ffpp_root, a.ffpp_compression)
    if a.celebdf_root:
        rows += index_celebdf(a.celebdf_root)
    if a.dfdc_root:
        rows += index_dfdc(a.dfdc_root)
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(df.groupby(["dataset", "group", "split"]).size().to_string())
    print("duplicate video ids:", int(df.video_id.duplicated().sum()))
    print("saved", a.out)


if __name__ == "__main__":
    main()
