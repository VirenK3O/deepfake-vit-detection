"""Shared constants and helpers."""
import os
import random

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)   
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP_SIZE = 224
N_FRAMES = 16          
FF_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]

MODEL_NAMES = {
   
    "xception": "legacy_xception",
    "deit_small": "deit_small_patch16_224",
    "deit_small_linear": "deit_small_patch16_224",   
    "mobilevit_s": "mobilevit_s",
}


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def first_existing(paths):
    for p in paths:
        if p and os.path.isdir(p):
            return p
    return None


def kaggle_find(name_part: str, base="/kaggle/input"):
    """Return the first directory under /kaggle/input whose path contains name_part."""
    if not os.path.isdir(base):
        return None
    for root, dirs, _ in os.walk(base):
        for d in dirs:
            if name_part.lower() in d.lower():
                return os.path.join(root, d)
        if root.count(os.sep) - base.count(os.sep) >= 3:
            dirs[:] = []
    return None
