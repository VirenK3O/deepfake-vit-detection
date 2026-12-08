"""Web demo: upload a video (or a photo) and get REAL / UNCERTAIN / FAKE.

It uses the same steps as src/demo.py: 16 evenly spaced frames -> MTCNN face crop
(confidence >= 0.9, largest face, 20 % margin, 224x224) -> model -> fake probability
per frame -> mean over frames -> verdict.

Verdict: FAKE if the mean is at or above the threshold frozen on FF++ validation
(from run.json), UNCERTAIN if it is between 0.5 and that threshold, REAL otherwise.
The threshold comes from FF++ only, so on videos from other sources it is often too
strict; the UNCERTAIN band makes that visible.

Run from the repository folder (needs runs/<model>_s<seed>/best.pt and run.json):
    pip install gradio facenet-pytorch pillow-heif
    python app/app.py
then open http://127.0.0.1:7860 in a browser.
"""
import glob
import json
import os
import sys
import time

import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

try:                                  # lets Pillow open iPhone photos (.heic)
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.common import N_FRAMES                     # noqa: E402
from src.data import make_transform                 # noqa: E402
from src.demo import get_crops                      # noqa: E402
from src.extract_faces import crop_face             # noqa: E402
from src.models import Logit, build_model           # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
NAMES = {"deit_small": "DeiT-Small (ViT)", "mobilevit_s": "MobileViT-S (hybrid ViT)", "xception": "XceptionNet (CNN baseline)"}
DEFAULT = "mobilevit_s_s0"        # best balance of fake and real recall on unseen data

from facenet_pytorch import MTCNN                    # noqa: E402
mtcnn = MTCNN(keep_all=True, device="cpu", post_process=False)   # small; CPU avoids MPS issues
transform = make_transform(train=False)
loaded = {}


def available_runs():
    runs = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{ROOT}/runs/*/best.pt"))
    return {f"{NAMES.get(r.rsplit('_s', 1)[0], r)}  [{r}]": r for r in runs}


def load(run):
    if run not in loaded:
        info = json.load(open(f"{ROOT}/runs/{run}/run.json"))
        model = Logit(build_model(info["model"], pretrained=False))
        model.load_state_dict(torch.load(f"{ROOT}/runs/{run}/best.pt", map_location="cpu"))
        model = model.to(DEVICE).eval()
        with torch.no_grad():         # warm-up, so the first video's speed is not misleading
            model(torch.zeros(N_FRAMES, 3, 224, 224, device=DEVICE))
        loaded[run] = (model, info["threshold"])
    return loaded[run]


@torch.no_grad()
def score_faces(run, faces):
    model, threshold = load(run)
    x = torch.stack([transform(Image.fromarray(f)) for f in faces]).to(DEVICE)
    start = time.time()
    scores = torch.sigmoid(model(x)).float().cpu().numpy()
    if DEVICE == "mps":
        torch.mps.synchronize()
    return scores, threshold, time.time() - start


def verdict_of(score, threshold):
    if score >= threshold:
        return "FAKE"
    if score >= 0.5:
        return "UNCERTAIN (leans fake)"
    return "REAL"


def compare_all(faces):
    """Verdict of every trained model on the same face crops."""
    rows = ["| Model | Mean fake score | Threshold | Frames above threshold | Verdict |", "|---|---|---|---|---|"]
    for label, run in available_runs().items():
        scores, t, _ = score_faces(run, faces)
        rows.append(f"| {label} | {scores.mean():.2f} | {t:.2f} | {(scores >= t).sum()} of {len(scores)} | "
                    f"{verdict_of(float(scores.mean()), t)} |")
    return "\n".join(rows)


def analyse(faces, frame_ids, n_frames, detect_time, model_label):
    if not faces:
        return "No face found.", None, None, "", ""
    run = available_runs()[model_label]
    scores, threshold, model_time = score_faces(run, faces)
    mean = float(scores.mean())
    verdict = (f"## {verdict_of(mean, threshold)}\n"
               f"Mean fake probability: **{mean:.2f}** (FAKE at {threshold:.2f} or above, "
               f"UNCERTAIN from 0.50 to {threshold:.2f}, REAL otherwise)  \n"
               f"Frames that look fake: **{int((scores >= threshold).sum())} of {len(faces)}**  \n"
               f"Frames with a face: {len(faces)} of {n_frames}")

    gallery = [(f, f"frame {i}: {s:.2f}") for f, i, s in zip(faces, frame_ids, scores)]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(range(len(scores)), scores, color=["#eb6834" if s >= threshold else "#2a78d6" for s in scores])
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("face frame")
    ax.set_ylabel("fake probability")
    fig.tight_layout()

    speed = (f"Model: {len(faces) / model_time:.0f} face crops per second on {DEVICE.upper()}  \n"
             f"Face detection (MTCNN, CPU): {n_frames / detect_time:.1f} frames per second  \n"
             f"End to end: {n_frames / (detect_time + model_time):.1f} frames per second")
    return verdict, gallery, fig, speed, compare_all(faces)


def analyse_video(video, model_label):
    if video is None:
        return "Upload a video first.", None, None, "", ""
    t0 = time.time()
    try:
        faces, frame_ids = get_crops(video, mtcnn)
    except SystemExit as e:           # get_crops stops this way when no frame can be read
        return str(e), None, None, "", ""
    return analyse(faces, frame_ids, N_FRAMES, time.time() - t0, model_label)


def analyse_image(image, model_label):
    if image is None:
        return "Upload a photo first.", None, None, "", ""
    img = np.array(image.convert("RGB"))
    t0 = time.time()
    boxes, probs = mtcnn.detect(Image.fromarray(img))
    faces = []
    if boxes is not None:
        ok = [b for b, p in zip(boxes, probs) if p is not None and p >= 0.9]
        if ok:
            box = max(ok, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            crop = crop_face(img, box, 0.2)
            faces = [crop] if crop is not None else []
    return analyse(faces, [0] * len(faces), 1, time.time() - t0, model_label)


runs = available_runs()
with gr.Blocks(title="Deepfake detector") as demo:
    gr.Markdown("# Real-time deepfake detection with vision transformers\nCECS 551 project. "
                "Upload a short video or a photo of a face.")
    if not runs:
        gr.Markdown("**No trained models found.** Put `best.pt` and `run.json` in `runs/<model>_s<seed>/`.")
    default = next((label for label, r in runs.items() if r == DEFAULT), next(iter(runs), None))
    choice = gr.Dropdown(list(runs), value=default, label="Model")
    with gr.Tab("Video"):
        video = gr.Video(label="Video")
        video_button = gr.Button("Analyse video", variant="primary")
    with gr.Tab("Photo"):
        image = gr.Image(type="pil", label="Photo")
        image_button = gr.Button("Analyse photo", variant="primary")
    verdict = gr.Markdown()
    with gr.Row():
        chart = gr.Plot(label="Fake probability per frame")
        speed = gr.Markdown()
    compare = gr.Markdown(label="All models")
    gallery = gr.Gallery(label="Face crops the model saw", columns=8, height="auto")
    outputs = [verdict, gallery, chart, speed, compare]
    video_button.click(analyse_video, [video, choice], outputs)
    image_button.click(analyse_image, [image, choice], outputs)

if __name__ == "__main__":
    demo.launch(footer_links=[])          # hide the Gradio footer links
