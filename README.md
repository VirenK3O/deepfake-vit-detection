# Real-Time Deepfake Detection Using Vision Transformers

CECS 551 (CSULB) course project. Team: Yuktha, Sri Sai Peddi, Viren Kadam, Anikait Komatireddy.

We train two small vision transformers (DeiT-Small and MobileViT-S) and a CNN baseline (XceptionNet)
to tell real face videos from deepfakes. All models are trained on FaceForensics++ (c23) only and then
tested, without retraining, on FaceForensics++, Celeb-DF v2 and DFDC. This cross-dataset test shows
whether a detector works on deepfakes it has never seen. We also measure speed, to check whether the
models are fast enough for real-time use.

```
video -> 16 evenly spaced frames -> MTCNN face crop (224x224) -> model -> fake probability per frame
      -> mean over frames -> REAL / FAKE
```

## Results

<!-- RESULTS -->
Results are filled in from `results/metrics_summary.csv` once training has finished.
<!-- /RESULTS -->

## Repository layout

| Path | What it is |
|---|---|
| `dfd/config.py` | All settings in one place (frames, crop size, learning rate, models) |
| `dfd/data.py` | Builds the list of videos with labels and splits for each dataset |
| `dfd/faces.py` | Reads frames from a video and crops the face with MTCNN |
| `dfd/extract.py` | Step 1: face crops for every video, saved as zip + CSV |
| `dfd/train.py` | Step 2: trains one model and scores every test crop |
| `dfd/evaluate.py` | Step 3: AUC, balanced accuracy, F1, bootstrap intervals, frames ablation |
| `dfd/speed.py` | Step 4: parameters, GFLOPs and speed (face crops per second) |
| `dfd/figures.py` | Step 5: figures for the paper |
| `app/app.py` | Demo web app (Gradio) |
| `kaggle/` | Kaggle job definitions (we trained on a free Kaggle T4 GPU) |
| `results/` | Result tables, figures and the per-video scores of every run |
| `models/` | Trained weights go here (not in git, see below) |

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision timm opencv-python pandas scikit-learn pillow matplotlib requests gradio
pip install --no-deps facenet-pytorch   # --no-deps stops it from downgrading torch
```

## Data

The datasets are not in this repository (size and license). All three are on Kaggle:

| Dataset | Use | Kaggle source | How to get access |
|---|---|---|---|
| FaceForensics++ c23 | train / validation / test | [`xdxd003/ff-c23`](https://www.kaggle.com/datasets/xdxd003/ff-c23) | Kaggle account. Official release: request form at [github.com/ondyari/FaceForensics](https://github.com/ondyari/FaceForensics) |
| Celeb-DF v2 | test only | [`reubensuju/celeb-df-v2`](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2) | Kaggle account. Official release: [github.com/yuezunli/celeb-deepfakeforensics](https://github.com/yuezunli/celeb-deepfakeforensics) |
| DFDC public sample (400 labelled clips) | test only | [Deepfake Detection Challenge](https://www.kaggle.com/competitions/deepfake-detection-challenge/data) | Join the competition (accept the rules) |

Splits: FF++ uses the official 720/140/140 split by source video (downloaded by `dfd/data.py` from the
FF++ GitHub repository), so all four fakes of a video stay in the same split. Celeb-DF uses the official
518-video test list; the other 6,011 videos are reported as a secondary "all videos" test. DFDC uses all
400 labelled clips of the public sample. FF++ c40 is simulated by re-encoding the c23 test videos with
H.264 at CRF 40, because the Kaggle copy only has c23.

## How to reproduce

### Option A: on Kaggle (what we did)

1. Get a Kaggle API token (Kaggle > Settings > API) and `pip install kaggle`.
2. Change `USER` in `kaggle/make_kernels.py` and `kaggle/upload_code.sh` to your Kaggle user name.
3. Upload the code and create the job folders:
   ```bash
   sh kaggle/upload_code.sh create
   python kaggle/make_kernels.py
   ```
4. Run the face extraction jobs (Kaggle allows two GPU jobs at a time):
   ```bash
   kaggle kernels push -p kaggle/kernels/dfd-extract-trainval
   kaggle kernels push -p kaggle/kernels/dfd-extract-test
   kaggle kernels push -p kaggle/kernels/dfd-extract-celeb-rest
   ```
5. When they finish, run the training jobs:
   ```bash
   kaggle kernels push -p kaggle/kernels/dfd-train-deit
   kaggle kernels push -p kaggle/kernels/dfd-train-mobilevit
   kaggle kernels push -p kaggle/kernels/dfd-train-xception
   kaggle kernels push -p kaggle/kernels/dfd-train-ablations
   ```
6. Download the small output files of each training job into `results/predictions/`:
   ```bash
   kaggle kernels output virenkadam/dfd-train-deit -p results/predictions --file-pattern '.*\.(csv|json)$'
   ```
   and the weights of seed 0 into `models/` (for the demo):
   ```bash
   kaggle kernels output virenkadam/dfd-train-deit -p models --file-pattern 'deit_small_s0\.pt$'
   ```

### Option B: on your own GPU

```bash
python -m dfd.extract --input data --out crops --sets ffpp_train ffpp_val ffpp_test ffpp_test_c40 celeb_test celeb_rest dfdc --hash-check
python -m dfd.train --crops crops --out results/predictions --model deit_small --seeds 0 1 2 --save-model
python -m dfd.train --crops crops --out results/predictions --model mobilevit_s --seeds 0 1 2 --save-model
python -m dfd.train --crops crops --out results/predictions --model xception --seeds 0 1 2 --save-model
python -m dfd.train --crops crops --out results/predictions --model deit_small --probe --seeds 0
python -m dfd.train --crops crops --out results/predictions --model deit_small --scratch --seeds 0
python -m dfd.train --crops crops --out results/predictions --model mobilevit_s --scratch --seeds 0
```
`data/` is the folder where the three datasets are unpacked (any layout; the scripts search for the
folder names). For a quick test on a few videos, add `--limit 10` to `extract` and `--limit 64 --epochs 1`
to `train`.

### Evaluation, figures and speed (any computer, a few minutes)

```bash
python -m dfd.evaluate --preds results/predictions --out results
python -m dfd.figures --results results
python -m dfd.speed --out results/speed_cpu.csv --devices cpu
```

Expected outputs in `results/`:

| File | Content |
|---|---|
| `metrics_summary.csv` | One row per model and test set: AUC (frame, video), 95% bootstrap interval, balanced accuracy, F1, mean and std over seeds |
| `metrics_per_run.csv` | The same for every single run (seed) |
| `frames_ablation.csv` | Video AUC with 4, 8, 16 and 32 frames per video |
| `training_runs.csv` | Best epoch, validation AUC, training time and size of every run |
| `thresholds.json` | Decision threshold of each run, chosen on FF++ validation only |
| `speed_*.csv` | Parameters, GFLOPs, latency and crops per second |
| `figures/` | Figures used in the paper |

## Demo

Put the weights (`deit_small_s0.pt`, `mobilevit_s_s0.pt`, `xception_s0.pt`) in `models/`, then:

```bash
python app/app.py
```

Open http://127.0.0.1:7860, pick a model, and upload a short video or a photo with a face. The app shows
REAL or FAKE with the fake probability, the score of every frame, the face crops the model saw, and the speed.

## Training details

AdamW, learning rate 1e-4 (1e-3 for the linear probe), weight decay 0.05, batch size 32, up to 10 epochs
with one warm-up epoch and cosine decay, early stopping after 3 epochs without a better validation AUC,
binary cross-entropy with weighted sampling (real crops are 1 in 5), mixed precision, seeds 0, 1 and 2.
Training augmentation: horizontal flip, color jitter, random JPEG quality 40-95, Gaussian blur and random
erasing, on both classes. The checkpoint with the best FF++ validation AUC is used for all tests, and the
REAL/FAKE threshold is chosen on FF++ validation, then kept fixed for every test set.

## Notes

- No dataset files, face crops or model weights are committed. The Kaggle token stays in `~/.kaggle/`.
- The Phase 3 exploratory analysis notebook is in `notebooks/phase3_eda.ipynb`.
