"""Step 4: size and speed of each model (the "real-time" part of the project).

Measures parameters, GFLOPs, latency for one face crop, and throughput (face
crops per second) on the GPU and the CPU. Random weights are fine here,
because speed does not depend on the weights.

Example:
    python -m dfd.speed --out results/speed_kaggle_t4.csv
"""

import argparse
import time

import pandas as pd
import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

from . import config


def gflops(model):
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(torch.randn(1, 3, config.IMG_SIZE, config.IMG_SIZE))
    return counter.get_total_flops() / 2 / 1e9     # multiply-adds, the number papers usually report


def sync(device):
    """Wait until the GPU has really finished, otherwise the time is too short."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def crops_per_second(model, device, batch, repeats):
    x = torch.randn(batch, 3, config.IMG_SIZE, config.IMG_SIZE, device=device)
    for _ in range(3):                              # warm-up
        model(x)
    sync(device)
    start = time.time()
    for _ in range(repeats):
        model(x)
    sync(device)
    seconds = (time.time() - start) / repeats
    return batch / seconds, seconds * 1000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--devices", nargs="+", default=None)
    args = parser.parse_args()

    devices = args.devices or (["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    torch.set_num_threads(max(1, torch.get_num_threads()))
    rows = []
    for name, timm_name in config.MODELS.items():
        model = timm.create_model(timm_name, pretrained=False, num_classes=1).eval()
        info = {"model": name, "params_m": sum(p.numel() for p in model.parameters()) / 1e6, "gflops": gflops(model)}
        for device in devices:
            model = model.to(device)
            fps1, ms1 = crops_per_second(model, device, batch=1, repeats=50 if device != "cpu" else 20)
            fps32, _ = crops_per_second(model, device, batch=32, repeats=10 if device != "cpu" else 3)
            rows.append({**info, "device": device, "latency_ms_batch1": ms1, "fps_batch1": fps1, "fps_batch32": fps32})
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(2).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
