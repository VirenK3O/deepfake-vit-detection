"""Crop dataset, augmentation (training only, both classes) and weighted sampling."""
import io
import random

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms as T

from .common import IMAGENET_MEAN, IMAGENET_STD, N_FRAMES


class RandomJPEG:
    """Re-encode as JPEG with quality in [lo, hi] (compression-shift augmentation)."""
    def __init__(self, lo=40, hi=95, p=0.5):
        self.lo, self.hi, self.p = lo, hi, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=random.randint(self.lo, self.hi))
        buf.seek(0)
        return Image.open(buf).convert("RGB")


class RandomBlur:
    def __init__(self, lo=0.1, hi=2.0, p=0.3):
        self.lo, self.hi, self.p = lo, hi, p

    def __call__(self, img):
        if random.random() > self.p:
            return img
        return img.filter(ImageFilter.GaussianBlur(random.uniform(self.lo, self.hi)))


def make_transform(train: bool):
    norm = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
    if not train:                       
        return T.Compose([T.ToTensor(), norm])
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.2, 0.2, 0.2, 0.05)], p=0.8),
        RandomBlur(), RandomJPEG(),
        T.ToTensor(), norm,
        T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])


def load_crops(csv_path: str, crops_dir: str = None) -> pd.DataFrame:
    """Read crops.csv and add the absolute 'path' column. crops_dir defaults to <csv folder>/crops."""
    import os
    df = pd.read_csv(csv_path)
    root = crops_dir or os.path.join(os.path.dirname(os.path.abspath(csv_path)), "crops")
    df["path"] = [os.path.join(root, r) for r in df["rel"]]
    return df


def select_frames(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Keep n of the 16 stored frames per video (evenly spaced), for the frames ablation."""
    if n >= N_FRAMES:
        return df
    keep = set(np.linspace(0, N_FRAMES - 1, n).round().astype(int).tolist())
   
    def pick(g):
        pos = np.linspace(0, N_FRAMES - 1, len(g)).round().astype(int)
        return g[[p in keep for p in pos]]
    return df.groupby("video_id", group_keys=False).apply(pick)


class CropDataset(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.df = df.reset_index(drop=True)
        self.tf = make_transform(train)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.tf(img), torch.tensor(float(r["label"])), i


def weighted_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    """Sample weights inversely proportional to class frequency (training split only)."""
    counts = df.label.value_counts()
    w = df.label.map(lambda y: 1.0 / counts[y]).values
    return WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(df), replacement=True)
