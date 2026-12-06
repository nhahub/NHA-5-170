"""Robustness study on the official GTSRB test set (B5).

1. Accuracy by condition of the ORIGINAL test image: brightness bin (mean pixel value; dark < 50,
   as in the EDA) and size bin (shorter side; small < 35 px, large >= 60 px).
2. Accuracy under synthetic corruptions applied to the raw image BEFORE preprocessing:
   Gaussian blur, Gaussian noise and darkening, each at three strengths. To keep the CPU run short,
   corruptions use a fixed stratified subset of the test set (up to 70 images per class, seed 42).
3. The same for the no-CLAHE ablation model, so the effect of CLAHE can be read per condition.

Usage:  python -m tsr.robustness [--models baseline_cnn resnet18 ...]
Writes: reports/robustness.json, reports/robustness_bins.csv, reports/robustness_corruptions.csv,
        reports/figures/robustness_bins.png, reports/figures/robustness_corruptions.png
"""
from __future__ import annotations

import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402
from .data import build_test_index  # noqa: E402
from .models import load_checkpoint  # noqa: E402
from .preprocess import preprocess_array, read_image, to_tensor  # noqa: E402

MODELS = ["baseline_cnn", "resnet18", "mobilenet_v2", "baseline_cnn_noclahe"]
BRIGHTNESS_BINS = [(0, 50, "dark (<50)"), (50, 120, "medium (50-120)"), (120, 256, "bright (>=120)")]
SIZE_BINS = [(0, 35, "small (<35 px)"), (35, 60, "medium (35-59 px)"), (60, 10_000, "large (>=60 px)")]
CORRUPTIONS = {
    "clean": [None],
    "gaussian_blur": [1.0, 2.0, 3.0],      # sigma in pixels of the original image
    "gaussian_noise": [10.0, 20.0, 30.0],  # std on the 0-255 scale
    "darkening": [0.6, 0.4, 0.2],          # pixel values multiplied by this factor
}
SUBSET_PER_CLASS = 70


def corrupt(img: np.ndarray, kind: str, level, rng: np.random.Generator) -> np.ndarray:
    if kind == "clean":
        return img
    if kind == "gaussian_blur":
        return cv2.GaussianBlur(img, (0, 0), sigmaX=level)
    if kind == "gaussian_noise":
        return np.clip(img.astype(np.float32) + rng.normal(0, level, img.shape), 0, 255).astype(np.uint8)
    if kind == "darkening":
        return np.clip(img.astype(np.float32) * level, 0, 255).astype(np.uint8)
    raise ValueError(kind)


@torch.no_grad()
def predict(model, imgs: list[np.ndarray], size: int, clahe: bool, batch: int = 1024) -> np.ndarray:
    out = []
    for i in range(0, len(imgs), batch):
        x = np.stack([preprocess_array(im, size, clahe) for im in imgs[i:i + batch]])
        out.append(model(to_tensor(x)).argmax(1).numpy())
    return np.concatenate(out)


def bin_of(values: np.ndarray, bins) -> np.ndarray:
    labels = np.empty(len(values), dtype=object)
    for lo, hi, name in bins:
        labels[(values >= lo) & (values < hi)] = name
    return labels


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args(argv)
    names = args.models or [m for m in MODELS if (MODELS_DIR / f"{m}.pt").exists()]
    torch.set_num_threads(max(1, (torch.get_num_threads())))

    df = build_test_index()
    y = df["ClassId"].to_numpy()
    raw = [read_image(p) for p in df["path"]]
    brightness = np.array([im.mean() for im in raw])
    short_side = np.minimum(df["Width"].to_numpy(), df["Height"].to_numpy())
    b_lab, s_lab = bin_of(brightness, BRIGHTNESS_BINS), bin_of(short_side, SIZE_BINS)

    rng0 = np.random.default_rng(SEED)
    subset = np.sort(np.concatenate([rng0.choice(np.where(y == c)[0], min(SUBSET_PER_CLASS, int((y == c).sum())),
                                                 replace=False) for c in range(43)]))
    raw_sub, y_sub = [raw[i] for i in subset], y[subset]
    bin_rows, cor_rows = [], []
    for name in names:
        model, ckpt = load_checkpoint(MODELS_DIR / f"{name}.pt")
        size, clahe = ckpt["img_size"], ckpt.get("clahe", True)
        pred = predict(model, raw, size, clahe)  # full test set, original images
        print(f"[robust] {name:22s} full test set acc={(pred == y).mean():.4f}", flush=True)
        for group, labels, bins in (("brightness", b_lab, BRIGHTNESS_BINS), ("size", s_lab, SIZE_BINS)):
            for _, _, bname in bins:
                m = labels == bname
                bin_rows.append({"model": name, "group": group, "bin": bname, "images": int(m.sum()),
                                 "accuracy": float((pred[m] == y[m]).mean()),
                                 "errors": int((pred[m] != y[m]).sum())})
        for kind, levels in CORRUPTIONS.items():
            for level in levels:
                rng = np.random.default_rng(SEED)
                imgs = raw_sub if kind == "clean" else [corrupt(im, kind, level, rng) for im in raw_sub]
                p_sub = pred[subset] if kind == "clean" else predict(model, imgs, size, clahe)
                acc = float((p_sub == y_sub).mean())
                cor_rows.append({"model": name, "corruption": kind, "level": level, "accuracy": acc})
                print(f"[robust] {name:22s} {kind:15s} {level!s:5s} acc={acc:.4f}", flush=True)
    bins_df, cor_df = pd.DataFrame(bin_rows), pd.DataFrame(cor_rows)
    bins_df.to_csv(REPORTS_DIR / "robustness_bins.csv", index=False)
    cor_df.to_csv(REPORTS_DIR / "robustness_corruptions.csv", index=False)
    (REPORTS_DIR / "robustness.json").write_text(json.dumps({
        "test_images": int(len(y)), "corruption_subset_images": int(len(subset)), "models": names,
        "brightness_bins": [b[2] for b in BRIGHTNESS_BINS], "size_bins": [b[2] for b in SIZE_BINS],
        "corruptions": {k: v for k, v in CORRUPTIONS.items() if k != "clean"},
        "note": ("Bins use the full test set. Corruptions are applied to the original-size test image before "
                 "CLAHE/resize, on a stratified subset of up to 70 images per class; subset and noise use seed 42."),
        "bins": bin_rows, "corruption_results": cor_rows}, indent=2))
    plot(bins_df, cor_df, names)


def plot(bins_df: pd.DataFrame, cor_df: pd.DataFrame, names: list[str]) -> None:
    colors = {"baseline_cnn": "#2b6cb0", "resnet18": "#2f855a", "mobilenet_v2": "#c05621",
              "baseline_cnn_noclahe": "#718096"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, group in zip(axes, ["brightness", "size"]):
        sub = bins_df[bins_df.group == group]
        bins = list(dict.fromkeys(sub["bin"]))
        w = 0.8 / len(names)
        for k, n in enumerate(names):
            vals = [sub[(sub.model == n) & (sub["bin"] == b)]["accuracy"].iloc[0] for b in bins]
            ax.bar(np.arange(len(bins)) + (k - (len(names) - 1) / 2) * w, vals, w, label=n, color=colors.get(n))
        counts = [int(sub[sub["bin"] == b]["images"].iloc[0]) for b in bins]
        ax.set_xticks(range(len(bins))); ax.set_xticklabels([f"{b}\nn={c}" for b, c in zip(bins, counts)])
        ax.set_ylim(max(0.85, sub["accuracy"].min() - 0.02), 1.0)
        ax.set_title(f"Test accuracy by {group} of the original image"); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "robustness_bins.png", dpi=130); plt.close(fig)

    kinds = [k for k in CORRUPTIONS if k != "clean"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(15, 4.2))
    for ax, kind in zip(axes, kinds):
        for n in names:
            clean = cor_df[(cor_df.model == n) & (cor_df.corruption == "clean")]["accuracy"].iloc[0]
            sub = cor_df[(cor_df.model == n) & (cor_df.corruption == kind)]
            ax.plot(range(len(sub) + 1), [clean] + sub["accuracy"].tolist(), marker="o", label=n, color=colors.get(n))
        ax.set_xticks(range(len(CORRUPTIONS[kind]) + 1))
        ax.set_xticklabels(["none"] + [str(v) for v in CORRUPTIONS[kind]])
        ax.set_title(kind.replace("_", " ")); ax.set_ylim(0, 1.0); ax.grid(alpha=0.3)
        ax.set_xlabel({"gaussian_blur": "sigma (px)", "gaussian_noise": "noise std", "darkening": "brightness factor"}[kind])
    axes[0].set_ylabel("Test accuracy"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "robustness_corruptions.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
