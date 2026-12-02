"""Train one model with a reproducible, documented protocol.

Usage:
    python -m tsr.train --model baseline_cnn --epochs 12
    python -m tsr.train --model resnet18 --epochs 5
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from .config import MODELS_DIR, NUM_CLASSES, REPORTS_DIR, SEED, seed_everything
from .data import ArrayDataset, augment_image, class_weights, load_cached
from .models import DEFAULT_IMG_SIZE, build_model, count_parameters, save_checkpoint
from .preprocess import to_tensor

DEFAULT_LR = {"baseline_cnn": 2e-3, "resnet18": 1e-3, "mobilenet_v2": 1e-3}


class BatchIterator:
    """Shuffled mini-batches with augmentation applied per batch (much faster than a
    per-sample DataLoader on CPU: one tensor conversion per batch)."""

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int, augment: bool, seed: int = SEED):
        self.x, self.y, self.bs, self.augment = x, y.astype(np.int64), batch_size, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return int(np.ceil(len(self.y) / self.bs))

    def __iter__(self):
        order = self.rng.permutation(len(self.y))
        for i in range(0, len(order), self.bs):
            idx = order[i:i + self.bs]
            xb = np.stack([augment_image(self.x[j], self.rng) for j in idx]) if self.augment else self.x[idx]
            yield to_tensor(xb), torch.from_numpy(self.y[idx])


@torch.no_grad()
def evaluate_loader(model, loader, criterion=None):
    model.eval()
    preds, targets, loss_sum, n = [], [], 0.0, 0
    device = next(model.parameters()).device
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        n += len(y)
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(y.cpu().numpy())
    p, t = np.concatenate(preds), np.concatenate(targets)
    return {
        "loss": loss_sum / max(n, 1),
        "acc": float((p == t).mean()),
        "macro_f1": float(f1_score(t, p, average="macro")),
    }


def train(args) -> dict:
    seed_everything(SEED)
    torch.set_num_threads(os.cpu_count() or 4)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    img_size = args.img_size or DEFAULT_IMG_SIZE[args.model]
    data = load_cached(img_size)

    train_dl = BatchIterator(data["x_train"], data["y_train"], args.batch_size, augment=True)
    val_ds = ArrayDataset(data["x_val"], data["y_val"], augment=False)
    val_dl = DataLoader(val_ds, batch_size=512, shuffle=False)

    # Leakage check: no physical-sign track may appear in both train and validation.
    overlap = set(data["g_train"]) & set(data["g_val"])
    assert not overlap, f"Track leakage detected: {list(overlap)[:5]}"

    model = build_model(args.model, NUM_CLASSES, pretrained=not args.no_pretrained).to(device)
    weights = class_weights(data["y_train"], NUM_CLASSES).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    lr = args.lr or DEFAULT_LR[args.model]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = args.epochs * (len(train_dl) if not args.max_batches else min(args.max_batches, len(train_dl)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=lr, total_steps=steps, pct_start=0.2)

    print(f"[train] model={args.model} params={count_parameters(model):,} img={img_size} "
          f"train={len(data['y_train'])} val={len(val_ds)} lr={lr} epochs={args.epochs} device={device}", flush=True)
    ckpt_path = MODELS_DIR / f"{args.model}.pt"
    history, best_f1, bad_epochs, t0 = [], -1.0, 0, time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        for b, (x, y) in enumerate(train_dl):
            if args.max_batches and b >= args.max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        val = evaluate_loader(model, val_dl, criterion)
        row = {"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "val_loss": val["loss"], "val_acc": val["acc"], "val_macro_f1": val["macro_f1"],
               "epoch_seconds": round(time.time() - te, 1)}
        history.append(row)
        print("[train] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
              flush=True)
        if val["macro_f1"] > best_f1:
            best_f1, bad_epochs = val["macro_f1"], 0
            save_checkpoint(ckpt_path, model, args.model, img_size,
                            {"best_epoch": epoch, "val_macro_f1": best_f1, "val_acc": val["acc"]})
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[train] early stopping at epoch {epoch}")
                break

    summary = {
        "model": args.model, "img_size": img_size, "params": count_parameters(model), "lr": lr,
        "batch_size": args.batch_size, "epochs_run": len(history), "best_val_macro_f1": best_f1,
        "train_minutes": round((time.time() - t0) / 60, 2), "seed": SEED,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "finished": datetime.now().isoformat(timespec="seconds"), "checkpoint": ckpt_path.name,
    }
    (REPORTS_DIR / f"history_{args.model}.json").write_text(json.dumps({"summary": summary, "history": history}, indent=2))
    log = REPORTS_DIR / "experiments.csv"
    new = not log.exists()
    with log.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary))
        if new:
            w.writeheader()
        w.writerow(summary)
    print(f"[train] done: {summary}")
    return summary


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="baseline_cnn", choices=list(DEFAULT_IMG_SIZE))
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--img-size", type=int, default=None)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-batches", type=int, default=0, help="limit batches per epoch (smoke tests)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    return ap.parse_args(argv)


if __name__ == "__main__":
    train(parse_args())
