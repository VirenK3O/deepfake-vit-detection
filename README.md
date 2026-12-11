# Real-Time Deepfake Detection Using Vision Transformers

CECS 551 term project (team: Yuktha, Sri Sai Peddi, Viren Kadam, Anikait Komatireddy).

We compare a CNN baseline (**XceptionNet**) with two lightweight transformers (**DeiT-Small** and **MobileViT-S**) for
video-level deepfake detection on face crops. All models are fine-tuned from ImageNet weights on **FaceForensics++ (c23)** only and then
tested, without retraining, on FF++ (in-dataset) and on **Celeb-DF v2** and the **DFDC public sample** (cross-dataset).
The question is whether a transformer matches or beats the CNN on unseen datasets while meeting a real-time speed target.

This repository holds the code, the exact commands and the result files.

![Video-level AUC of the three models on each test set](results/fig_video_auc.png)

## How it works

1. Take 16 evenly spaced frames from each video.
2. Find the face in each frame with MTCNN and crop it to 224 x 224.
3. Score each face crop with the model (probability that it is fake).
4. Average the 16 scores into one video score and compare it with a threshold chosen on FF++ validation.
5. Train on FaceForensics++ only, then test on Celeb-DF and DFDC, which the models never saw.

**Main finding:** every model loses 0.13 to 0.19 AUC on unseen datasets. The transformers beat the CNN on DFDC and tie on Celeb-DF,
and MobileViT-S does this with 4.9 M parameters at 20.8 face crops per second on CPU.

## Repository layout

```
src/
  common.py          constants (224 px crops, 16 frames, ImageNet mean/std), seeding
  index_videos.py    step 1  list all videos with label, split, group (official FF++ splits in splits/)
  extract_faces.py   step 2  16 evenly spaced frames -> MTCNN (conf >= 0.9) -> largest face, 20 % margin -> 224x224 PNG
  build_manifest.py  step 3  crops.csv + extraction report (detection rate, quality gate)
  data.py            crop dataset, augmentation (training only), class-weighted sampler
  models.py          XceptionNet, DeiT-Small (+ linear probe), MobileViT-S through timm
  train.py           step 4  fine-tune on FF++ train, select on FF++ val, freeze the decision threshold on val
  evaluate.py        step 5  one evaluation per test set: AUC, balanced acc., precision, recall, F1, PR-AUC, bootstrap CI
  demo.py            score one video: verdict, timing, contact sheet
app/app.py           web app for the live demo (Gradio)
  speed.py           parameters, FLOPs, latency, FPS (CPU and GPU)
  aggregate.py       step 6  tables and figures from results/
splits/              official FaceForensics++ train/val/test source-video lists (from ondyari/FaceForensics)
notebooks/deepfake_detection_kaggle.ipynb   the same steps as one Kaggle notebook
tests/               synthetic-data smoke test (no real data needed)
results/             result files produced by the runs (CSV / JSON / PNG; no model weights)
```

## Data (not stored here; use under each dataset's terms of use)

| Dataset | Role | Where we read it (Kaggle) | Videos (real / fake) |
|---|---|---|---|
| FaceForensics++ c23 | train / val / in-dataset test | dataset `xdxd003/ff-c23`; official source: https://github.com/ondyari/FaceForensics (access form) | 1,000 / 4,000 (Deepfakes, Face2Face, FaceSwap, NeuralTextures) |
| Celeb-DF v2 | unseen test | dataset `reubensuju/celeb-df-v2`; official source: https://github.com/yuezunli/celeb-deepfakeforensics | 890 / 5,639 in total; we extract and use only the 518 official test videos (178 / 340) |
| DFDC public sample | unseen test | competition `deepfake-detection-challenge`, folder `train_sample_videos` (accept the rules) | 77 / 323 (76 / 314 after face filtering) |

Splits: FF++ uses the official 720 / 140 / 140 split by source video (`splits/*.json`), so a source video and every fake made from it stay in one split. Celeb-DF and DFDC are never used for training, tuning or threshold choice.

## Setup

Kaggle (what we used): create a notebook, accelerator **GPU T4**, internet **on**, add the three inputs above.

```bash
git clone https://github.com/VirenK3O/deepfake-vit-detection.git && cd deepfake-vit-detection
pip install -r requirements.txt
pip install --no-deps facenet-pytorch      # MTCNN; --no-deps keeps the installed torch
```

Python 3.10+, PyTorch 2.x, timm 1.x. A CUDA GPU is needed for face extraction and training at the planned scale; everything also runs on CPU for small tests.

## Reproduce

Paths below assume Kaggle inputs under `/kaggle/input`. `notebooks/deepfake_detection_kaggle.ipynb` runs exactly these commands.

```bash
# 1. index (prints counts: expect FF++ 5000, Celeb-DF 6529 with 518 official-test matches, DFDC 400)
python -m src.index_videos --ffpp-root <ff-c23> --celebdf-root <celeb-df-v2> --dfdc-root <dfdc> --out work/videos.csv
# keep only the 518 official Celeb-DF test videos (saves about 2 GPU hours)
python -c "import pandas as pd; v=pd.read_csv('work/videos.csv'); v=v[(v.dataset!='celebdf')|v.official_test]; v.to_csv('work/videos.csv',index=False)"

# 2. face crops: 16 frames per video, resumable (about 2.3 hours on a T4 for 5,918 videos, 1.3 s per video)
python -m src.extract_faces --videos work/videos.csv --out work/crops

# 3. manifest + extraction report
python -m src.build_manifest --videos work/videos.csv --log work/extract_log.jsonl --out work/crops.csv --report results/extraction_report.csv

# 4. train (repeat for xception, deit_small, mobilevit_s and seeds 0 1); we used 5 epochs
python -m src.train --model deit_small --seed 0 --epochs 5 --crops work/crops.csv --out runs/deit_small_s0

# 5. evaluate once on every test set (frozen validation threshold)
python -m src.evaluate --run runs/deit_small_s0 --crops work/crops.csv --out results/deit_small_s0

# 6. speed and summary tables / figures
python -m src.speed --out results/speed.json
python -m src.aggregate --results results
python -m src.compare --results results --out results/paired_bootstrap.csv   # paired bootstrap of AUC differences
```

Training settings (defaults in `src/train.py`): AdamW, lr 1e-4, weight decay 0.05, batch 32, 5 epochs (the code default is 10), 1 warm-up epoch then cosine decay,
binary cross-entropy, mixed precision, class-weighted sampling, early stopping after 3 epochs without validation-AUC gain; checkpoint with the best FF++ validation frame AUC is kept.
Augmentation (training only, both classes): horizontal flip, colour jitter, random JPEG quality 40-95, Gaussian blur, random erasing. Video score = mean frame probability.

Ablations (planned in Phase 2; the code supports them but they were **not run** for the reported results):

```bash
python -m src.train --model deit_small --seed 0 --frames 4  --crops work/crops.csv --out runs/deit_small_f4_s0   # also 8
python -m src.train --model deit_small --seed 0 --no-pretrained --crops work/crops.csv --out runs/deit_small_scratch_s0
python -m src.train --model deit_small_linear --seed 0 --crops work/crops.csv --out runs/deit_small_linear_s0
```

Time on a free Kaggle T4 (measured): extraction 135 min once; training per epoch about 4.1 min (DeiT-Small), 5.0 min (MobileViT-S) and 6.7 min (XceptionNet), so 5 epochs take 20 to 35 min per model and seed.

## Expected outputs

* `work/crops.csv` (94,353 crops from 5,908 videos), `results/extraction_report.csv` (faces found per dataset; datasets above 10 % excluded videos trigger the fallback detector).
* `runs/<model>_s<seed>/` with `best.pt`, `history.json`, `run.json` (validation AUC and the frozen threshold). Weights are not committed.
* `results/<model>_s<seed>/metrics.json` and `<set>_video_preds.csv` for `ff_test_c23`, `celebdf_official`, `dfdc_sample` (`celebdf_all` repeats `celebdf_official` here because only the 518 official videos were extracted).
* `results/summary.md`, `summary.csv`, `all_runs.csv`, `fig_video_auc.png`, `fig_roc_*.png`, `speed.json`.

## Smoke test (no data needed)

```bash
bash tests/smoke_test.sh     # builds a tiny synthetic dataset and runs all steps on CPU in a few minutes
```

The numbers it prints are not results: the synthetic fakes are trivially separable.

## Demo

Score one video with a trained model (needs `runs/<model>_s<seed>/best.pt` and `run.json` from step 4):

```bash
python -m src.demo --video clip.mp4 --run runs/mobilevit_s_s0 [runs/deit_small_s0 runs/xception_s0] --out demo.png
```

It samples 16 frames, crops faces with MTCNN, scores each crop, prints the verdict (mean frame probability against the threshold frozen on FF++ validation: FAKE or REAL), the model time and crops/s, and saves a contact sheet of the crops (`demo.png`). The same cell is at the end of the Kaggle notebook.

Web app (the live demo in class): upload a video or a photo in the browser.

```bash
pip install gradio facenet-pytorch pillow-heif
python app/app.py          # then open http://127.0.0.1:7860
```

It uses the same frames, face crops and models as `src.demo` (all runs found in `runs/`, MobileViT-S seed 0 by default) and shows the verdict, the fake probability of every frame, the face crops, the speed, and a table with the verdict of every model. Because the threshold is frozen on FF++ validation and is often too strict on other sources, a mean between 0.5 and the threshold is shown as UNCERTAIN instead of REAL.

## Results

Mean of two seeds (0 and 1), 5 epochs, trained on FF++ c23 only. Full tables: `results/summary.md`, `results/all_runs.csv`, `results/paired_bootstrap.csv`.

| Model | FF++ test (video AUC) | Celeb-DF v2 official (video AUC) | DFDC sample (video AUC) | Params (M) | GFLOPs | GPU FPS b1 / b32 | CPU FPS b1 (2 threads) |
|---|---|---|---|---|---|---|---|
| XceptionNet | 0.988 | 0.843 | 0.801 | 20.8 | 9.1 | 147 / 165 | 8.7 |
| DeiT-Small | 0.981 | 0.833 | 0.848 | 21.7 | 8.5 | 132 / 264 | 16.5 |
| MobileViT-S | 0.990 | 0.857 | 0.840 | 4.9 | 2.8 | 114 / 395 | 20.8 |

Both transformers are about 0.04 to 0.05 AUC above the CNN on DFDC. On Celeb-DF, MobileViT-S is slightly above the CNN and DeiT-Small slightly below; these gaps are within seed noise. At the threshold frozen on FF++ validation, MobileViT-S catches 74 % of Celeb-DF fakes, against 39 % for XceptionNet and 44 % for DeiT-Small. With two seeds and 390 to 518 test videos the differences are small relative to the uncertainty, so we do not claim a general advantage. Primary metric is AUC-ROC with a 95 % bootstrap confidence interval over videos; accuracy alone is not used because an always-"fake" detector already scores 65.6 % to 80.5 % on these test sets.

## Limitations

* DFDC is the 400-clip public sample (76 real clips after face filtering), so its AUC is noisy; comparison with DeepfakeBench is approximate.
* FF++ and Celeb-DF both draw on YouTube footage; a shared source cannot be fully ruled out.
* Single-frame models with no temporal module, no ensembles and no distillation, on purpose.
* Training budget is limited to the free Kaggle GPU quota: two seeds, 5 epochs, no ablations, FF++ c40 not evaluated.
* Only the 518 official Celeb-DF test videos were used.

## Ethics and licence

The datasets contain real people's faces and are used under their terms of use; they are not redistributed here and the Kaggle notebooks stay private.
Code is released under the MIT licence (see `LICENSE`).
