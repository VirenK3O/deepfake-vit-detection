"""Step 2: train one model on FF++ face crops and score every test set.

The checkpoint with the best FF++ validation AUC is kept. After training, the
model scores every validation and test crop, and the scores are saved to a
CSV. All metrics are computed later from these CSVs (dfd/evaluate.py), so the
test sets are never used to make training decisions.

Example:
    python -m dfd.train --crops /kaggle/input --out /kaggle/working --model deit_small --seeds 0 1 2
"""

import argparse
import glob
import json
import math
import os
import random
import shutil
import time
import zipfile

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2

from . import config

EVAL_SETS = ["ffpp_val", "ffpp_test", "ffpp_test_c40", "celeb_test", "celeb_rest", "dfdc"]


# ---------- data ----------

def unzip_crops(crops_dir, work_dir="/tmp/crops"):
    """Unzip every <set>.zip found under crops_dir once, and return a table of all crops."""
    tables = []
    for csv_path in glob.glob(f"{crops_dir}/**/*.csv", recursive=True):
        set_name = os.path.basename(csv_path)[:-4]
        zip_path = csv_path[:-4] + ".zip"
        if os.path.isdir(zip_path) or os.path.isdir(csv_path[:-4]):
            # Kaggle sometimes unzips attached files into a folder already
            target = zip_path if os.path.isdir(zip_path) else csv_path[:-4]
        elif os.path.isfile(zip_path):
            target = f"{work_dir}/{set_name}"
            if not os.path.exists(target):
                print("Unzipping", set_name, flush=True)
                zipfile.ZipFile(zip_path).extractall(target)
        else:
            continue          # e.g. the *_videos.csv summaries
        table = pd.read_csv(csv_path)
        table["path"] = target + "/" + table.file
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


class CropDataset(Dataset):
    def __init__(self, table, transform):
        self.paths = table.path.tolist()
        self.labels = table.label.tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        return self.transform(image), torch.tensor(self.labels[i], dtype=torch.float32)


def make_transforms(mean, std):
    # Augmentation only for training, on both classes, so blur or compression
    # cannot become a shortcut for "fake" (Phase 3 EDA finding).
    train = v2.Compose([
        v2.ToImage(),
        v2.RandomHorizontalFlip(),
        v2.RandomApply([v2.ColorJitter(0.2, 0.2, 0.2, 0.02)], p=0.5),
        v2.RandomApply([v2.JPEG((40, 95))], p=0.5),
        v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean, std),
        v2.RandomErasing(p=0.25),
    ])
    test = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), v2.Normalize(mean, std)])
    return train, test


# ---------- model ----------

def build_model(name, pretrained=True, probe=False):
    """One output (the 'fake' logit). probe=True freezes everything except the last layer."""
    model = timm.create_model(config.MODELS[name], pretrained=pretrained, num_classes=1)
    if probe:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    scores = []
    for images, _ in loader:
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
            logits = model(images.to(device, non_blocking=True))
        scores.append(torch.sigmoid(logits.float()).squeeze(1).cpu())
    return torch.cat(scores).numpy()


# ---------- training ----------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one(args, crops, seed, device):
    run = args.model + ("_probe" if args.probe else "") + ("_scratch" if args.scratch else "") + f"_s{seed}"
    print(f"\n===== {run} =====", flush=True)
    set_seed(seed)

    model = build_model(args.model, pretrained=not args.scratch, probe=args.probe).to(device)
    cfg = timm.data.resolve_data_config({}, model=model)
    train_tf, test_tf = make_transforms(cfg["mean"], cfg["std"])

    train_table = crops[crops.set == "ffpp_train"]
    val_table = crops[crops.set == "ffpp_val"]
    # Weighted sampling: real crops are 1 in 5, so they are drawn more often
    class_count = train_table.label.value_counts()
    weights = train_table.label.map(lambda l: 1.0 / class_count[l]).values
    sampler = WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(weights), replacement=True)
    loader_args = dict(batch_size=config.BATCH_SIZE, num_workers=args.workers, pin_memory=True)
    train_loader = DataLoader(CropDataset(train_table, train_tf), sampler=sampler, drop_last=True, **loader_args)
    val_loader = DataLoader(CropDataset(val_table, test_tf), shuffle=False, **loader_args)

    lr = config.LR * (10 if args.probe else 1)     # a single linear layer can learn faster
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr,
                                  weight_decay=config.WEIGHT_DECAY)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch

    def lr_factor(step):            # 1 warm-up epoch, then cosine decay
        if step < steps_per_epoch:
            return (step + 1) / steps_per_epoch
        progress = (step - steps_per_epoch) / max(1, total_steps - steps_per_epoch)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best_auc, best_epoch, history, bad_epochs = -1, -1, [], 0
    ckpt = f"/tmp/{run}.pt"
    start = time.time()
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device == "cuda"):
                loss = loss_fn(model(images).squeeze(1).float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()

        val_auc = roc_auc_score(val_table.label, predict(model, val_loader, device))
        history.append({"epoch": epoch + 1, "train_loss": total_loss / steps_per_epoch, "val_auc": val_auc,
                        "minutes": (time.time() - start) / 60})
        print(f"epoch {epoch + 1}: loss {total_loss / steps_per_epoch:.4f}, val AUC {val_auc:.4f}, "
              f"{(time.time() - start) / 60:.1f} min", flush=True)
        if val_auc > best_auc:
            best_auc, best_epoch, bad_epochs = val_auc, epoch + 1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad_epochs += 1
            if bad_epochs >= config.PATIENCE:
                print("Early stopping")
                break

    # Score every validation and test crop with the best checkpoint
    model.load_state_dict(torch.load(ckpt, map_location=device))
    eval_table = crops[crops.set.isin(EVAL_SETS)].copy()
    eval_loader = DataLoader(CropDataset(eval_table, test_tf), shuffle=False, **loader_args)
    eval_table["score"] = predict(model, eval_loader, device)
    eval_table.drop(columns=["path", "file"]).to_csv(f"{args.out}/pred_{run}.csv", index=False)

    pd.DataFrame(history).to_csv(f"{args.out}/history_{run}.csv", index=False)
    info = {"run": run, "model": args.model, "seed": seed, "probe": args.probe, "pretrained": not args.scratch,
            "best_epoch": best_epoch, "best_val_auc": best_auc, "train_minutes": (time.time() - start) / 60,
            "params_total": sum(p.numel() for p in model.parameters()),
            "params_trained": sum(p.numel() for p in model.parameters() if p.requires_grad)}
    json.dump(info, open(f"{args.out}/info_{run}.json", "w"), indent=1)
    if args.save_model:
        shutil.copy(ckpt, f"{args.out}/{run}.pt")    # copy, not move: /tmp and the output folder are different disks
    print(info, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--crops", default="/kaggle/input", help="folder that contains the <set>.zip/.csv files")
    parser.add_argument("--out", default="/kaggle/working")
    parser.add_argument("--model", choices=list(config.MODELS), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--probe", action="store_true", help="freeze the backbone, train only the last layer")
    parser.add_argument("--scratch", action="store_true", help="random initial weights instead of ImageNet")
    parser.add_argument("--save-model", action="store_true", help="keep the weights of seed 0 (for the demo)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="use only this many crops per set (quick test)")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    crops = unzip_crops(args.crops)
    if args.limit:
        crops = crops.sample(frac=1, random_state=0).groupby("set").head(args.limit)
    print(crops.groupby(["set", "label"]).size(), flush=True)

    for seed in args.seeds:
        save = args.save_model and seed == args.seeds[0]
        args_for_run = argparse.Namespace(**{**vars(args), "save_model": save})
        train_one(args_for_run, crops, seed, device)


if __name__ == "__main__":
    main()
