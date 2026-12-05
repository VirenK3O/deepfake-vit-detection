"""Parameters, FLOPs, latency and FPS of every model (random weights are enough for speed).

  python -m src.speed --out results/speed.json
"""
import argparse
import json
import time

import torch
from torch.utils.flop_counter import FlopCounterMode

from .common import MODEL_NAMES
from .models import Logit, build_model


def timeit(model, x, n=20, warm=3, sync=False):
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        if sync:
            torch.cuda.synchronize()
        t = time.time()
        for _ in range(n):
            model(x)
        if sync:
            torch.cuda.synchronize()
    return (time.time() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/speed.json")
    ap.add_argument("--models", default="xception,deit_small,mobilevit_s")
    ap.add_argument("--cpu-threads", type=int, default=0)
    a = ap.parse_args()
    if a.cpu_threads:
        torch.set_num_threads(a.cpu_threads)
    res = {}
    for name in a.models.split(","):
        m = Logit(build_model(name, pretrained=False)).eval()
        x1 = torch.randn(1, 3, 224, 224)
        with FlopCounterMode(display=False) as fc:
            with torch.no_grad():
                m(x1)
        r = dict(params_m=sum(p.numel() for p in m.parameters()) / 1e6, gflops=fc.get_total_flops() / 1e9,
                 cpu_fps_bs1=1 / timeit(m, x1), cpu_threads=torch.get_num_threads())
        if torch.cuda.is_available():
            g = m.cuda()
            r["gpu_fps_bs1"] = 1 / timeit(g, x1.cuda(), sync=True)
            r["gpu_fps_bs32"] = 32 / timeit(g, torch.randn(32, 3, 224, 224).cuda(), sync=True)
        res[name] = r
        print(name, {k: round(v, 2) for k, v in r.items()}, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
