"""Builds the IEEE-style paper (two columns, Times 10 pt) as paper/paper.docx.
Text in {{...}} is a highlighted placeholder for numbers that must come from results/ after the runs."""
import re, os, json
import numpy as np
import pandas as pd
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

REFS = {
 "rossler": "A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, and M. Nießner, “FaceForensics++: Learning to detect manipulated facial images,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2019, pp. 1–11.",
 "li_celeb": "Y. Li, X. Yang, P. Sun, H. Qi, and S. Lyu, “Celeb-DF: A large-scale challenging dataset for DeepFake forensics,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2020, pp. 3204–3213.",
 "dfdc": "B. Dolhansky, J. Bitton, B. Pflaum, J. Lu, R. Howes, M. Wang, and C. Canton Ferrer, “The DeepFake Detection Challenge (DFDC) dataset,” arXiv:2006.07397, 2020.",
 "xception": "F. Chollet, “Xception: Deep learning with depthwise separable convolutions,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2017, pp. 1251–1258.",
 "deepfakebench": "Z. Yan, Y. Zhang, X. Yuan, S. Lyu, and B. Wu, “DeepfakeBench: A comprehensive benchmark of deepfake detection,” in Adv. Neural Inf. Process. Syst. (NeurIPS), Datasets and Benchmarks Track, vol. 36, 2023.",
 "xray": "L. Li, J. Bao, T. Zhang, H. Yang, D. Chen, F. Wen, and B. Guo, “Face X-ray for more general face forgery detection,” in Proc. IEEE/CVF CVPR, 2020, pp. 5000–5009.",
 "sbi": "K. Shiohara and T. Yamasaki, “Detecting deepfakes with self-blended images,” in Proc. IEEE/CVF CVPR, 2022, pp. 18720–18729.",
 "latent": "Z. Yan, Y. Luo, S. Lyu, Q. Liu, and B. Wu, “Transcending forgery specificity with latent space augmentation for generalizable deepfake detection,” in Proc. IEEE/CVF CVPR, 2024, pp. 8984–8994.",
 "vit": "A. Dosovitskiy et al., “An image is worth 16×16 words: Transformers for image recognition at scale,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2021.",
 "deit": "H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, and H. Jégou, “Training data-efficient image transformers & distillation through attention,” in Proc. Int. Conf. Mach. Learn. (ICML), PMLR 139, 2021, pp. 10347–10357.",
 "mobilevit": "S. Mehta and M. Rastegari, “MobileViT: Light-weight, general-purpose, and mobile-friendly vision transformer,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2022.",
 "cvit": "D. Wodajo and S. Atnafu, “Deepfake video detection using convolutional vision transformer,” arXiv:2102.11126, 2021.",
 "coccomini": "D. A. Coccomini, N. Messina, C. Gennaro, and F. Falchi, “Combining EfficientNet and vision transformers for video deepfake detection,” in Proc. Int. Conf. Image Anal. Process. (ICIAP), 2022, pp. 219–229.",
 "heo": "Y.-J. Heo, W. Yeo, and B.-G. Kim, “Deepfake detection scheme based on vision transformer and distillation,” arXiv:2104.01353, 2021.",
 "mtcnn": "K. Zhang, Z. Zhang, Z. Li, and Y. Qiao, “Joint face detection and alignment using multitask cascaded convolutional networks,” IEEE Signal Process. Lett., vol. 23, no. 10, pp. 1499–1503, 2016.",
 "timm": "R. Wightman, “PyTorch Image Models,” GitHub repository, 2019. doi: 10.5281/zenodo.4414861.",
 "adamw": "I. Loshchilov and F. Hutter, “Decoupled weight decay regularization,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
 "imagenet": "J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “ImageNet: A large-scale hierarchical image database,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2009, pp. 248–255.",
}
order = []
def cite(m):
    nums = []
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in order:
            order.append(k)
        nums.append(order.index(k) + 1)
    return ", ".join(f"[{n}]" for n in sorted(nums))

FONT = "Times New Roman"
doc = Document()
st = doc.styles["Normal"]; st.font.name = FONT; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
st.paragraph_format.space_after = Pt(0); st.paragraph_format.space_before = Pt(0)
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(0.625); sec.top_margin = Inches(0.75); sec.bottom_margin = Inches(1.0)

def runs(p, text, size=10, bold=False, italic=False, smallcaps=False):
    text = re.sub(r"\[\[(.+?)\]\]", cite, text)
    for part in re.split(r"(\{\{.+?\}\}|\*\*.+?\*\*)", text):
        if not part:
            continue
        hl = part.startswith("{{")
        it2 = part.startswith("**")
        r = p.add_run(part[2:-2] if (hl or it2) else part)
        r.font.name = FONT; r.font.size = Pt(size); r.bold = bold; r.italic = italic or it2
        r.font.small_caps = smallcaps
        r._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        if hl:
            r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    return p

def para(text, size=10, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, bold=False, italic=False, after=0, before=0, keep=False):
    p = doc.add_paragraph(); p.alignment = align
    if indent: p.paragraph_format.first_line_indent = Inches(0.2)
    p.paragraph_format.space_after = Pt(after); p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.keep_with_next = keep
    return runs(p, text, size, bold, italic)

def H1(num, text):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8); p.paragraph_format.space_after = Pt(4); p.paragraph_format.keep_with_next = True
    runs(p, f"{num}. {text.upper()}" if num else text.upper(), 10, smallcaps=False)
def H2(letter, text):
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(2); p.paragraph_format.keep_with_next = True
    runs(p, f"{letter}. {text}", 10, italic=True)

def set_cols(section, n, space=360):
    sp = section._sectPr
    for c in sp.findall(qn("w:cols")): sp.remove(c)
    cols = OxmlElement("w:cols"); cols.set(qn("w:num"), str(n)); cols.set(qn("w:space"), str(space)); sp.append(cols)

def cell_borders(table):
    tbl = table._tbl; pr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        e = OxmlElement(f"w:{edge}"); e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "808080"); b.append(e)
    pr.append(b)

def table(roman, caption, rows, widths):
    p = para(f"TABLE {roman}", 8, WD_ALIGN_PARAGRAPH.CENTER, False, before=6, keep=True)
    p = para(caption, 8, WD_ALIGN_PARAGRAPH.CENTER, False, after=3, keep=True)
    t = doc.add_table(rows=len(rows), cols=len(rows[0])); t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    cell_borders(t)
    for j, col in enumerate(t.columns):
        col.width = Inches(widths[j])
    for i, row in enumerate(rows):
        for j, txt in enumerate(row):
            c = t.cell(i, j); c.width = Inches(widths[j])
            cp = c.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            runs(cp, txt, 7.5, bold=(i == 0))
            cp.paragraph_format.keep_with_next = i < len(rows) - 1
    para("", 4, indent=False)

def figure(path, caption, width=3.4):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before = Pt(4); p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Inches(width))
    para(caption, 8, WD_ALIGN_PARAGRAPH.JUSTIFY, False, after=6)

p = para("Real-Time Deepfake Detection Using Vision Transformers: A Cross-Dataset Comparison with a CNN Baseline", 22, WD_ALIGN_PARAGRAPH.CENTER, False, after=8)
for r in p.runs: r.font.name = FONT
at = doc.add_table(rows=1, cols=4); at.autofit = False
names = ["Yuktha", "Sri Sai Peddi", "Viren Kadam", "Anikait Komatireddy"]
for j, n in enumerate(names):
    c = at.cell(0, j); c.width = Inches(1.82)
    cp = c.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(cp, n, 11)
    for line, it in (("Dept. of Computer Engineering and Computer Science", True), ("{{University, City, Country}}", True), ("{{email address}}", False)):
        q = c.add_paragraph(); q.alignment = WD_ALIGN_PARAGRAPH.CENTER; runs(q, line, 9, italic=it)
para("", 6, indent=False)
sec2 = doc.add_section(WD_SECTION.CONTINUOUS)
set_cols(doc.sections[0], 1); set_cols(sec2, 2)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.first_line_indent = Inches(0.2); p.paragraph_format.space_after = Pt(4)
runs(p, "Abstract—", 9, bold=True, italic=True)
runs(p, "Deepfake detectors that score well on the data they were trained on often fail on videos from other sources. We ask whether lightweight vision transformers generalize better than a convolutional baseline while staying fast enough for real-time use. We fine-tune XceptionNet, DeiT-Small and MobileViT-S, all pretrained on ImageNet, on FaceForensics++ (c23) only, using 16 face crops per video, and test them without retraining on FaceForensics++, Celeb-DF v2 and the DFDC public sample. Splits follow the source videos, the decision threshold is fixed on validation data, and we report AUC with bootstrap confidence intervals over videos. Averaged over two seeds, all three models reach a video-level AUC of 0.98 to 0.99 on FaceForensics++, but this falls to 0.84 to 0.86 on Celeb-DF v2 and 0.80 to 0.85 on DFDC. Both transformers are at least as good as XceptionNet on the unseen sets (DFDC: 0.846 for DeiT-Small and 0.841 for MobileViT-S against 0.801), although on Celeb-DF the differences are within the noise. MobileViT-S needs 2.8 GFLOPs against 9.1 for XceptionNet, and every model runs above 25 frames per second on a T4 GPU and above 8 on two CPU threads for face crops. All code and result files are public in the project repository.", 9, bold=True)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY; p.paragraph_format.first_line_indent = Inches(0.2); p.paragraph_format.space_after = Pt(4)
runs(p, "Index Terms—", 9, bold=True, italic=True)
runs(p, "deepfake detection, vision transformer, cross-dataset generalization, FaceForensics++, Celeb-DF, DFDC", 9, bold=True)


H1("I", "Introduction")
para("Face-swap and face-reenactment videos can now be produced with little effort, which makes automatic detection important for journalism, security and trust in online video. Modern detectors reach high accuracy on the benchmark they were trained on, but accuracy drops sharply when the test videos come from a different generator, compression level or source [[dfdc,deepfakebench]]. A detector is only useful if it also works on videos it has not seen.")
para("Vision transformers (ViTs) split an image into patches and relate all patches with self-attention [[vit]]. Because attention is global, they may pick up inconsistencies between distant face regions that a convolutional network with local filters can miss. Small ViTs such as DeiT-Small [[deit]] and MobileViT-S [[mobilevit]] are cheap enough to be considered for real-time use. Whether they actually generalize better than a strong CNN on deepfakes is an open question that we can test with a controlled comparison.")
para("**Objective.** We compare a CNN baseline (XceptionNet [[xception]]) with two lightweight transformers (DeiT-Small and MobileViT-S) under identical data, splits and training settings. All models are trained on FaceForensics++ only and tested on three sets, two of them unseen. **Contributions.** (1) A reproducible face-crop pipeline and training protocol with source-aware splits and a frozen decision threshold. (2) A cross-dataset comparison with confidence intervals, placed next to published numbers under the same protocol. (3) A measurement of parameters, FLOPs and FPS to test the real-time claim. (4) A data analysis showing that image sharpness differs strongly between datasets, which is a shortcut risk. Code and results are in the project repository (Section III-G).")

H1("II", "Related Work")
para("**Datasets.** FaceForensics++ (FF++) contains 1,000 real YouTube videos and 4,000 fakes made with four methods (Deepfakes, Face2Face, FaceSwap, NeuralTextures) at three compression levels [[rossler]]. Celeb-DF v2 has 590 real celebrity videos, 300 additional real YouTube videos and 5,639 higher-quality fakes [[li_celeb]]. The DFDC dataset was collected with paid actors and many manipulation methods [[dfdc]]. Together they cover different identities, compression and generators.")
para("**CNN detectors and generalization.** XceptionNet is the strongest detector in the FF++ paper and is the reference model of the DeepfakeBench benchmark [[xception,deepfakebench]]. DeepfakeBench trains detectors on FF++ c23 and tests them on Celeb-DF v2 and DFDC; the frame-level AUC of Xception falls from 0.964 in-dataset to about 0.74 on Celeb-DF and 0.71 on DFDC [[deepfakebench]]. Several methods try to close this gap by learning blending artifacts or augmenting the latent space instead of the identity of a generator [[xray,sbi,latent]]. We do not propose a new training trick; we ask how the backbone itself matters.")
para("**Transformers for deepfakes.** Wodajo and Atnafu combine a CNN feature extractor with a ViT classifier [[cvit]], Coccomini et al. combine EfficientNet and ViT branches [[coccomini]], and Heo et al. add distillation to a ViT [[heo]]. These hybrids add components and are usually evaluated on one or two datasets. We instead test small, standard transformers fine-tuned in exactly the same way as the CNN baseline and evaluate on two unseen datasets with uncertainty estimates. **Gap.** Under one protocol, with a speed measurement and confidence intervals, it is not clear whether a plain lightweight ViT beats a CNN baseline across datasets; this paper provides that comparison.")

H1("III", "Methods")
H2("A", "Data and access")
para("TABLE I lists the sets. FF++ c23 is the only training source; Celeb-DF v2 and DFDC are used for testing only. We read FF++ c23, Celeb-DF v2 and the DFDC public sample (the 400-clip train_sample_videos folder) from Kaggle copies, after accepting the competition rules; FF++ and Celeb-DF are used under their terms of use and are not redistributed. The always-“fake” accuracy shows why accuracy is not a sufficient metric: it is 65.6 % to 80.5 % on our test sets.")
table("I", "DATA SETS, SPLITS AND CLASS BALANCE (VIDEOS)", [
    ["Set", "Role", "Real / fake", "Always-fake acc."],
    ["FF++ c23 train", "Train", "720 / 2,880", "80.0 %"],
    ["FF++ c23 val", "Select, threshold", "140 / 560", "80.0 %"],
    ["FF++ c23 test", "In-dataset test", "140 / 560", "80.0 %"],
    ["Celeb-DF v2 official", "Unseen test", "178 / 340", "65.6 %"],
    ["DFDC public sample*", "Unseen test", "76 / 314", "80.5 %"]], [1.2, 0.95, 0.75, 0.55])
para("*After face filtering: 10 of the 400 DFDC clips (2.5 %) had no face at confidence 0.9 and were excluded. For Celeb-DF we extracted only the 518 official test videos.", 8, indent=False, after=2)
H2("B", "Face extraction and preprocessing")
para("For every video we take 16 evenly spaced frames, independent of its length and frame rate. MTCNN [[mtcnn]] detects faces; detections with confidence below 0.9 are dropped, the largest remaining face is kept, its box is enlarged by 20 % of its width and height on every side, and the crop is resized to 224×224 and saved as a lossless PNG. A video is excluded only if no frame has a face, and every exclusion is logged; if a dataset loses more than 10 % of its videos, a stronger detector is the planned fallback. Extraction gave 94,353 crops from 5,908 videos (on average 15.1 to 16.0 face frames per video). No FF++ or Celeb-DF video was excluded, and 10 of the 400 DFDC clips (2.5 %) had no face, so the 10 % quality gate was not triggered. Inputs are normalized with the fixed ImageNet mean and standard deviation [[imagenet]].")
para("Our exploratory analysis of 50 videos per group found that detected faces are large (median height 154 to 219 px), that 13 % of FF++ and 14 % to 18 % of DFDC frames show more than one face (which motivates keeping the largest), and that Celeb-DF crops are about three times blurrier than FF++ crops (median Laplacian variance 17 to 22 against 47 to 72). A model could therefore learn “blurry means fake”, so training augmentation applies random JPEG compression (quality 40 to 95) and Gaussian blur to both classes.")
H2("C", "Splits and leakage control")
para("FF++ uses the official 720/140/140 split by source video, so a real video and all fakes made from it stay in the same split (0 violations found). Hyperparameters, early stopping and the decision threshold are chosen on the FF++ validation split only. The threshold is then frozen and used unchanged on every test set, and each test set is evaluated once after all settings are fixed. Celeb-DF and DFDC are never used for training or tuning. Duplicate files were checked by MD5 hash on 500 sampled videos from all three datasets (0 duplicates). FF++ and Celeb-DF both draw on YouTube footage, so a shared source cannot be fully excluded; we treat this as a limitation.")
H2("D", "Models")
para("All backbones come from the timm library [[timm]] with ImageNet-pretrained weights and a single-logit head: XceptionNet (baseline), DeiT-Small (22 M parameters, pure ViT [[deit]]) and MobileViT-S (5 M parameters, convolution plus transformer blocks [[mobilevit]]). No ensembles, temporal modules or distillation are used, on purpose. The video score is the mean of the frame probabilities.")
figure("fig_pipeline.png", "Fig. 1. Pipeline: frame sampling, face cropping, one of three backbones, and frame-to-video aggregation. Only FF++ is used for training and threshold selection.", 3.4)
H2("E", "Training")
para("Models are fine-tuned with AdamW [[adamw]] (learning rate 1e-4, weight decay 0.05), batch size 32, binary cross-entropy, mixed precision, one warm-up epoch and cosine decay, for 5 epochs with early stopping after 3 epochs without gain in validation AUC. Sampling weights are inversely proportional to class frequency (real is only 1 in 5 videos). Augmentation, used only for training, is horizontal flip, colour jitter, random JPEG, Gaussian blur and random erasing. The checkpoint with the best FF++ validation frame AUC is kept. Each model is trained with two random seeds (0 and 1) on a free Kaggle T4 GPU; one epoch takes about 4 minutes for DeiT-Small, 5 for MobileViT-S and 6.7 for XceptionNet. The ablations planned in Phase 2 (frames per video, random initialization, linear probe) were not run in the time available, although the code supports them.")
H2("F", "Evaluation")
para("The primary metric is AUC-ROC, which does not depend on the threshold or the real/fake ratio. We report it per frame, to compare with DeepfakeBench [[deepfakebench]], and per video, which is what a user needs. At the frozen threshold we also report balanced accuracy, precision, recall of the fake class, F1, recall of the real class and PR-AUC. Confidence intervals (95 %) come from 1,000 bootstrap resamples of videos; this matters most for DFDC, which has only 76 real clips after face filtering. To compare two models we also use a paired bootstrap of the AUC difference on the same videos (2,000 resamples, per seed). Video-level AUC is usually higher than frame-level AUC and is never compared with frame-level numbers from the literature. Speed is measured as parameters, FLOPs, and FPS for batch size 1 on CPU and for batch sizes 1 and 32 on GPU, using random weights.")
H2("G", "Implementation and reproducibility")
para("The code is in Python with PyTorch, timm and facenet-pytorch. The repository ({{GitHub URL}}) contains one script per step (indexing, face extraction, manifest, training, evaluation, speed, aggregation), the official split files, a README with exact commands and expected counts, a Kaggle notebook that runs all steps, and a synthetic-data smoke test. Random seeds are fixed and every result table is generated from the files in results/. Model weights and the datasets are not committed.")

RES = os.environ.get("RESULTS_DIR", "../results")
RUNS = pd.read_csv(f"{RES}/all_runs.csv")
speed = json.load(open(f"{RES}/speed.json"))
main = RUNS[(RUNS.frames == 16) & (RUNS.pretrained) & (RUNS.set != "celebdf_all")]
MODELS3 = [("xception", "XceptionNet"), ("deit_small", "DeiT-Small"), ("mobilevit_s", "MobileViT-S")]
SETS3 = ["ff_test_c23", "celebdf_official", "dfdc_sample"]
def vals(model, s, col, df=None):
    d = main if df is None else df
    return d[(d.model == model) & (d.set == s)][col]
def ms(model, s, col, sd=True):
    v = vals(model, s, col)
    if v.empty: return "{{TBD}}"
    return f"{v.mean():.3f}" + (f" ± {v.std():.3f}" if (len(v) > 1 and sd) else "")
def ci(model, s):
    v = vals(model, s, "video_auc"); lo = vals(model, s, "video_ci_lo"); hi = vals(model, s, "video_ci_hi")
    if v.empty: return "{{TBD}}"
    return f"{v.mean():.3f} [{lo.mean():.3f}, {hi.mean():.3f}]"
nseeds = int(main.groupby("model").seed.nunique().min())
SEEDTXT = f"{nseeds} seed{'s' if nseeds > 1 else ''}"

para(f"All numbers are the mean over {SEEDTXT} (± standard deviation across seeds when there is more than one), produced by the scripts in the repository. TABLE II compares frame-level AUC with published numbers trained and tested under the same protocol [[deepfakebench]].")
table("II", "FRAME-LEVEL AUC (TRAINED ON FF++ C23)", [
    ["Detector", "FF++ c23", "Celeb-DF v2", "DFDC"],
    ["Xception [[deepfakebench]]", "0.9637", "0.7365", "0.7077"],
    ["EfficientNet-B4 [[deepfakebench]]", "0.9567", "0.7487", "0.6955"]] +
    [[f"Ours: {nm}"] + [ms(m, s, "frame_auc") for s in SETS3] for m, nm in MODELS3], [1.15, 0.7, 0.85, 0.7])
para("The DFDC column is only approximately comparable: DeepfakeBench uses the full DFDC test set and we use the 400-clip public sample. TABLE III gives video-level AUC with 95 % bootstrap intervals (mean of the per-seed interval bounds).")
table("III", "VIDEO-LEVEL AUC [95 % CI]", [["Model", "FF++ test", "Celeb-DF off.", "DFDC sample"]] +
    [[nm] + [ci(m, s) for s in SETS3] for m, nm in MODELS3], [0.85, 0.85, 0.85, 0.85])
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(3.4, 2.1)); w = 0.26
for i, (m, nm) in enumerate(MODELS3):
    mu = [vals(m, x, "video_auc").mean() for x in SETS3]
    lo = [mu[j] - vals(m, x, "video_ci_lo").mean() for j, x in enumerate(SETS3)]
    hi = [vals(m, x, "video_ci_hi").mean() - mu[j] for j, x in enumerate(SETS3)]
    ax.bar(np.arange(3) + (i - 1) * w, mu, w, yerr=[lo, hi], capsize=2, label=nm, error_kw=dict(lw=0.7))
ax.set_xticks(range(3)); ax.set_xticklabels(["FF++ test", "Celeb-DF", "DFDC"], fontsize=7)
ax.set_ylim(0.5, 1.0); ax.set_ylabel("Video AUC", fontsize=7); ax.tick_params(labelsize=7); ax.legend(fontsize=6, loc="upper right", ncol=3)
fig.tight_layout(); fig.savefig("fig_video_auc.png", dpi=300); plt.close(fig)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(3.4, 2.1)); w = 0.26
for i, (m, nm) in enumerate(MODELS3):
    y = [vals(m, st, "video_auc").mean() for st in SETS3]
    lo = [vals(m, st, "video_ci_lo").mean() for st in SETS3]; hi = [vals(m, st, "video_ci_hi").mean() for st in SETS3]
    ax.bar(np.arange(3) + (i - 1) * w, y, w, yerr=[np.array(y) - lo, np.array(hi) - np.array(y)], capsize=2, label=nm, error_kw=dict(lw=0.8))
ax.set_xticks(range(3)); ax.set_xticklabels(["FF++ test", "Celeb-DF", "DFDC"], fontsize=7)
ax.set_ylim(0.5, 1.13); ax.set_ylabel("Video AUC", fontsize=7); ax.tick_params(labelsize=7)
ax.legend(fontsize=6, loc="upper center", ncol=3, frameon=False); fig.tight_layout(); fig.savefig("fig_video_auc.png", dpi=300); plt.close(fig)
figure("fig_video_auc.png", "Fig. 2. Video-level AUC with 95 % bootstrap interval for each model and test set.", 3.4)
def thr(model, s):
    v = vals(model, s, "balanced_acc")
    if v.empty: return "{{TBD}}"
    return f"{v.mean():.2f} ({vals(model, s, 'recall_fake').mean():.2f} / {vals(model, s, 'recall_real').mean():.2f})"
para("TABLE IV shows what happens at the decision threshold fixed on FF++ validation data: balanced accuracy, with the recall of fake and real videos in brackets.")
table("IV", "BALANCED ACC. (RECALL FAKE / RECALL REAL) AT FROZEN THRESHOLD", [["Model", "FF++ test", "Celeb-DF off.", "DFDC sample"]] +
    [[nm] + [thr(m, s) for s in SETS3] for m, nm in MODELS3], [0.85, 0.85, 0.85, 0.85])
para("TABLE V tests the real-time claim. Parameters and FLOPs are counted for a 224×224 input and a one-logit head (FLOPs counted as 2 per multiply-accumulate). FPS is measured with random weights on a Kaggle T4 GPU and 2 CPU threads; FPS columns are frames per second; “b1” is batch size 1 and “b32” is batch size 32.")
table("V", "MODEL SIZE AND SPEED", [["Model", "Params (M)", "GFLOPs", "GPU b1", "GPU b32", "CPU b1"]] +
    [[nm, f"{speed[m]['params_m']:.1f}", f"{speed[m]['gflops']:.1f}", f"{speed[m]['gpu_fps_bs1']:.0f}", f"{speed[m]['gpu_fps_bs32']:.0f}", f"{speed[m]['cpu_fps_bs1']:.1f}"] for m, nm in MODELS3], [0.85, 0.55, 0.55, 0.5, 0.5, 0.45])
para("**In-dataset.** On FF++ the three models are close: MobileViT-S and XceptionNet are equal (video AUC 0.990 and 0.988), and DeiT-Small is 0.007 lower (0.981; the paired interval excludes zero in both seeds). The in-dataset test therefore says little about which model is better on new data.")
para("**Cross-dataset.** Every model loses a lot on videos from another source: video AUC falls by 0.13 to 0.14 on Celeb-DF and by 0.14 to 0.19 on DFDC. On Celeb-DF, MobileViT-S (0.857 ± 0.011) and DeiT-Small (0.851 ± 0.022) are slightly above XceptionNet (0.844 ± 0.007), but the gaps are about as large as the spread between seeds, the intervals overlap almost completely, and the paired difference to XceptionNet excludes zero in only 1 of 4 seed pairs. On DFDC both transformers are about 0.04 above XceptionNet (0.846 and 0.841 against 0.801) with the same ordering in both seeds, and the paired difference excludes zero in 2 of 4 seed pairs (seed 1 for each transformer). Frame-level AUC shows the same pattern (TABLE II), and our XceptionNet is close to the published DeepfakeBench values, which supports the pipeline.")
para("**Frozen threshold.** At the threshold chosen on FF++ validation, XceptionNet and DeiT-Small label most unseen fakes as real (fake recall 0.39 and 0.46 on Celeb-DF) while real recall stays high (0.97 and 0.94). MobileViT-S is better balanced (fake recall 0.73, real recall 0.80, balanced accuracy 0.77 against 0.68 and 0.70), but this depends on one validation set and two seeds and should not be over-read. Ranking quality (AUC) transfers much better than a fixed threshold.")
para("**Speed.** All three models are far above the targets (TABLE V). MobileViT-S needs 2.8 GFLOPs against 9.1 for XceptionNet and 8.5 for DeiT-Small, is the fastest on CPU (20.9 FPS, 2.6 times XceptionNet) and at batch size 32 (492 against 226 FPS). At batch size 1 on the GPU XceptionNet is fastest (157 FPS) because small batches are limited by kernel-launch overhead, not arithmetic. End-to-end speed including MTCNN was not measured.")

H1("V", "Discussion")
para("Our question was whether lightweight transformers match or beat a CNN baseline across datasets at real-time speed. The answer from these results is a qualified yes: they match XceptionNet in-dataset (DeiT-Small slightly lower) and on Celeb-DF, and are about 0.04 AUC better on the DFDC sample, and MobileViT-S does this with a third of the compute. We do not claim a general advantage, because the gaps are small compared with the uncertainty from two seeds and 390 to 518 test videos. A possible reason for the DFDC gain is that ImageNet-pretrained transformers rely less on local texture; we did not test this.")
para("The large drop for every model (0.13 to 0.19 AUC) shows that the training data and the shift between datasets matter more than the backbone. Part of the shift is image quality: Celeb-DF crops are about three times blurrier than FF++ crops in our data analysis, and blur and JPEG augmentation may reduce this gap but cannot remove it. The frozen-threshold results show that a deployed detector would need recalibration on a small sample from the target domain.")
para("**Limitations.** (i) The DFDC sample has only 76 real clips after face filtering, so its AUC is noisy and the comparison with the full-test-set benchmark is approximate. (ii) FF++ and Celeb-DF share YouTube as a source, so a small amount of source overlap cannot be excluded. (iii) The sharpness gap between datasets (Section III-B) may still influence results despite blur and JPEG augmentation; we did not evaluate sharpness-matched subsets. (iv) Models score single frames and the video score is a plain mean, with no temporal modelling. (v) Training used the free Kaggle quota, so only two seeds and 5 epochs were run, the ablations were not run, and FF++ c40 was not evaluated, so robustness to heavier compression is untested. (vi) Only the four FF++ manipulation methods are used, so unseen generators are represented by Celeb-DF and DFDC only.")


H1("VI", "Conclusion and Future Work")
para("We compared XceptionNet, DeiT-Small and MobileViT-S under one protocol: training on FaceForensics++ c23 only and testing on FF++, Celeb-DF v2 and the DFDC sample. All models are nearly equal in-dataset (video AUC 0.98 to 0.99) and all lose 0.13 to 0.19 AUC on unseen datasets. The transformers are at least as good as the CNN on both unseen sets (DFDC about 0.04 AUC better, Celeb-DF within noise), and MobileViT-S combines this with the lowest cost: 4.9 M parameters, 2.8 GFLOPs and 21 FPS on two CPU threads. Realistic next steps are: more seeds and the planned ablations, sharpness-matched evaluation subsets, a temporal module over frame features, evaluation on the full DFDC test set and on FF++ c40, and combining a small transformer with a blending-artifact training objective [[xray,sbi]].")
para("Acknowledgment: this work was done for CECS 551; the datasets belong to their authors and were used under their terms of use.", 9, indent=False, before=4, italic=True)


H1("", "References")
for i, k in enumerate(order, 1):
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.3); p.paragraph_format.first_line_indent = Inches(-0.3); p.paragraph_format.space_after = Pt(2)
    runs(p, f"[{i}]\t{REFS[k]}", 8)
missing = [k for k in REFS if k not in order]
print("unused refs:", missing)
doc.save("paper.docx"); print("saved", len(order), "references")
