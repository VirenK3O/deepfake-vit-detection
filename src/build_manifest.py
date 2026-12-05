"""Step 3: join videos.csv with extract_log.jsonl into crops.csv (one row per crop; "rel" is the path inside the crops folder)
and write an extraction report (face-detection rate, excluded videos, quality gate)."""
import argparse
import json
import os

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="work/videos.csv")
    ap.add_argument("--log", default="work/extract_log.jsonl")
    ap.add_argument("--out", default="work/crops.csv")
    ap.add_argument("--report", default="results/extraction_report.csv")
    a = ap.parse_args()

    vids = pd.read_csv(a.videos).set_index("video_id")
    recs, status = [], []
    seen = {}
    with open(a.log) as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                seen[r["video_id"]] = r          
    for vid, r in seen.items():
        if vid not in vids.index:
            continue
        v = vids.loc[vid]
        status.append(dict(video_id=vid, dataset=v.dataset, group=v.group, status=r["status"],
                           n_frames=len(r["frames"])))
        for f in r["frames"]:
            recs.append(dict(video_id=vid, dataset=v.dataset, group=v.group, label=int(v.label),
                             split=v.split, comp=v.comp, official_test=bool(v.official_test),
                             frame_k=f["k"], frame_idx=f["frame_idx"], n_faces=f["n_faces"],
                             face_h=f["face_h"], rel=f["rel"]))
    crops = pd.DataFrame(recs)
    crops.to_csv(a.out, index=False)
    st = pd.DataFrame(status)
    rep = st.groupby(["dataset", "group"]).agg(
        videos=("video_id", "count"),
        excluded=("status", lambda s: int((s != "ok").sum())),
        mean_frames=("n_frames", "mean")).reset_index()
    rep["excluded_pct"] = (100 * rep.excluded / rep.videos).round(2)
    os.makedirs(os.path.dirname(a.report) or ".", exist_ok=True)
    rep.to_csv(a.report, index=False)
    print(rep.to_string(index=False))
    print(f"{len(crops)} crops from {crops.video_id.nunique()} videos -> {a.out}")
    worst = rep.groupby("dataset").apply(lambda d: 100 * d.excluded.sum() / d.videos.sum())
    for ds, pct in worst.items():
        if pct > 10:
            print(f"QUALITY GATE: {ds} excludes {pct:.1f}% of videos (>10%) -> use the fallback detector")


if __name__ == "__main__":
    main()
