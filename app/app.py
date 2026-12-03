"""Demo: upload a video (or a photo) and get REAL / FAKE with a confidence score.

Pipeline (the same as training): 16 evenly spaced frames -> MTCNN face crop
-> model -> fake probability per frame -> mean over frames -> verdict.

Verdict: FAKE if the mean is above the model's threshold (chosen on FF++
validation), UNCERTAIN if it is between 0.5 and that threshold, REAL below 0.5.
The threshold was chosen on FF++ only, so for videos from other sources it is
often too strict; the UNCERTAIN band makes that visible instead of hiding it.

Run from the repository folder:
    python app/app.py
then open http://127.0.0.1:7860 in a browser.
Model weights (<run>.pt files from the Kaggle training jobs) go in models/.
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
import timm
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dfd import config                                  # noqa: E402
from dfd.faces import FaceCropper, read_frames          # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
NAMES = {"deit_small": "DeiT-Small (ViT)", "mobilevit_s": "MobileViT-S (ViT)", "xception": "XceptionNet (CNN baseline)"}
DEFAULT = "mobilevit_s_s0"            # best model on unseen datasets (Celeb-DF v2, DFDC)

cropper = FaceCropper("cpu")          # MTCNN is small; the CPU is fine and avoids MPS issues
thresholds = {}
if os.path.exists(f"{ROOT}/results/thresholds.json"):
    thresholds = json.load(open(f"{ROOT}/results/thresholds.json"))
loaded = {}


def available_models():
    runs = sorted(os.path.basename(p)[:-3] for p in glob.glob(f"{ROOT}/models/*.pt"))
    return {f"{NAMES.get(r.rsplit('_s', 1)[0], r)}  [{r}]": r for r in runs}


def load(run):
    if run not in loaded:
        name = run.rsplit("_s", 1)[0]
        model = timm.create_model(config.MODELS[name], pretrained=False, num_classes=1)
        model.load_state_dict(torch.load(f"{ROOT}/models/{run}.pt", map_location="cpu"))
        model = model.to(DEVICE).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1)
        std = torch.tensor(cfg["std"]).view(1, 3, 1, 1)
        with torch.no_grad():                     # warm-up, so the first video's speed is not misleading
            model(torch.zeros(16, 3, config.IMG_SIZE, config.IMG_SIZE, device=DEVICE))
        loaded[run] = (model, mean, std)
    return loaded[run]


@torch.no_grad()
def score_faces(run, faces):
    model, mean, std = load(run)
    x = torch.from_numpy(np.stack(faces)).permute(0, 3, 1, 2).float() / 255
    x = ((x - mean) / std).to(DEVICE)
    start = time.time()
    scores = torch.sigmoid(model(x)).squeeze(1).float().cpu().numpy()
    if DEVICE == "mps":
        torch.mps.synchronize()
    return scores, time.time() - start


def verdict_of(score, threshold):
    if score >= threshold:
        return "FAKE"
    if score >= 0.5:
        return "UNCERTAIN (leans fake)"
    return "REAL"


def compare_all(faces):
    """Verdict of every downloaded model on the same face crops."""
    rows = ["| Model | Mean fake score | Threshold | Frames above threshold | Verdict |", "|---|---|---|---|---|"]
    for label, run in available_models().items():
        scores, _ = score_faces(run, faces)
        t = thresholds.get(run, 0.5)
        rows.append(f"| {label} | {scores.mean():.2f} | {t:.2f} | {(scores >= t).sum()} of {len(scores)} | "
                    f"{verdict_of(float(scores.mean()), t)} |")
    return "\n".join(rows)


def analyse(frames, model_label):
    if not frames:
        return "Could not read the file.", None, None, "", ""
    run = available_models()[model_label]
    t0 = time.time()
    crops = [(c, i) for i, (c, _) in enumerate(cropper.crops(frames)) if c is not None]
    detect_time = time.time() - t0
    if not crops:
        return "No face found.", None, None, "", ""

    faces = [c for c, _ in crops]
    scores, model_time = score_faces(run, faces)
    threshold = thresholds.get(run, 0.5)
    fake_prob = float(scores.mean())
    flagged = int((scores >= threshold).sum())
    verdict = (f"## {verdict_of(fake_prob, threshold)}\n"
               f"Mean fake probability: **{fake_prob:.2f}** (FAKE above {threshold:.2f}, "
               f"UNCERTAIN from 0.50 to {threshold:.2f}, REAL below 0.50)  \n"
               f"Frames that look fake: **{flagged} of {len(faces)}**  \n"
               f"Frames with a face: {len(faces)} of {len(frames)}")

    gallery = [(face, f"frame {i}: {s:.2f}") for (face, i), s in zip(crops, scores)]
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.bar(range(len(scores)), scores, color=["#eb6834" if s >= threshold else "#2a78d6" for s in scores])
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("face frame")
    ax.set_ylabel("fake probability")
    fig.tight_layout()

    speed = (f"Model: {len(faces) / model_time:.0f} face crops per second on {DEVICE.upper()}  \n"
             f"Face detection (MTCNN, CPU): {len(frames) / detect_time:.1f} frames per second  \n"
             f"End to end: {len(frames) / (detect_time + model_time):.1f} frames per second")
    return verdict, gallery, fig, speed, compare_all(faces)


def analyse_video(video, model_label):
    if video is None:
        return "Upload a video first.", None, None, "", ""
    return analyse(read_frames(video, config.TRAIN_FRAMES), model_label)


def analyse_image(image, model_label):
    if image is None:
        return "Upload a photo first.", None, None, "", ""
    return analyse([np.array(image.convert("RGB"))], model_label)


models = available_models()
with gr.Blocks(title="Deepfake detector") as demo:
    gr.Markdown("# Real-time deepfake detection with vision transformers\nCECS 551 project. "
                "Upload a short video or a photo of a face.")
    if not models:
        gr.Markdown("**No model weights found.** Put the .pt files from training in the `models/` folder.")
    default = next((label for label, run in models.items() if run == DEFAULT), next(iter(models), None))
    choice = gr.Dropdown(list(models), value=default, label="Model")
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
    demo.launch()
