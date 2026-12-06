"""GTSRB indexing, leakage-safe track-level splitting, caching and Datasets.

GTSRB training images come in *tracks*: ~30 consecutive frames of the same
physical sign (file name ``<track>_<frame>.ppm``). Splitting at image level
would put near-identical frames in train and validation, so validation is
built from whole tracks. The official test set is kept untouched and is used
only for the final evaluation (objective O-01).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import (PROCESSED_DIR, SEED, TEST_GT_CANDIDATES, TEST_IMAGES_DIR,
                     TRAIN_IMAGES_DIR, VAL_TRACK_FRACTION)
from .preprocess import preprocess_array, read_image, to_tensor


# --------------------------------------------------------------------------- indexing
def build_train_index(images_dir: Path = TRAIN_IMAGES_DIR) -> pd.DataFrame:
    frames = []
    for class_dir in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        gt = next(class_dir.glob("GT-*.csv"))
        df = pd.read_csv(gt, sep=";")
        df["path"] = [str(class_dir / f) for f in df["Filename"]]
        df["track"] = df["Filename"].str.split("_").str[0].astype(int)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["group"] = df["ClassId"].astype(str) + "_" + df["track"].astype(str)
    return df


def build_test_index(images_dir: Path = TEST_IMAGES_DIR) -> pd.DataFrame:
    gt_path = next((p for p in TEST_GT_CANDIDATES if p.exists()), None)
    if gt_path is None:
        raise FileNotFoundError("GT-final_test.csv not found. Run scripts/download_data.py first.")
    df = pd.read_csv(gt_path, sep=";")
    df["path"] = [str(images_dir / f) for f in df["Filename"]]
    return df


def track_level_split(df: pd.DataFrame, val_fraction: float = VAL_TRACK_FRACTION,
                      seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean masks (train, val); every class keeps >=1 track in each part."""
    rng = np.random.default_rng(seed)
    val_groups: set[str] = set()
    for _, sub in df.groupby("ClassId"):
        groups = np.array(sorted(sub["group"].unique()))
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_fraction)))
        n_val = min(n_val, len(groups) - 1)
        val_groups.update(groups[:n_val])
    val_mask = df["group"].isin(val_groups).to_numpy()
    return ~val_mask, val_mask


# --------------------------------------------------------------------------- caching
def _load_many(paths, img_size: int, clahe: bool = True) -> np.ndarray:
    out = np.empty((len(paths), img_size, img_size, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        out[i] = preprocess_array(read_image(p), img_size, clahe)
    return out


def load_cached(img_size: int, rebuild: bool = False, clahe: bool = True) -> dict[str, np.ndarray]:
    """Preprocess every image once and cache arrays in data/processed/gtsrb_<size>[_noclahe].npz."""
    cache = PROCESSED_DIR / f"gtsrb_{img_size}{'' if clahe else '_noclahe'}.npz"
    if cache.exists() and not rebuild:
        return dict(np.load(cache))
    train_df = build_train_index()
    test_df = build_test_index()
    tr_mask, va_mask = track_level_split(train_df)
    print(f"[data] preprocessing {len(train_df)} train + {len(test_df)} test images at {img_size}px ...")
    x_all = _load_many(train_df["path"], img_size, clahe)
    x_test = _load_many(test_df["path"], img_size, clahe)
    arrays = {
        "x_train": x_all[tr_mask], "y_train": train_df["ClassId"].to_numpy()[tr_mask],
        "g_train": train_df["group"].to_numpy()[tr_mask].astype(str),
        "x_val": x_all[va_mask], "y_val": train_df["ClassId"].to_numpy()[va_mask],
        "g_val": train_df["group"].to_numpy()[va_mask].astype(str),
        "x_test": x_test, "y_test": test_df["ClassId"].to_numpy(),
    }
    np.savez(cache, **arrays)
    return arrays


# --------------------------------------------------------------------------- augmentation
def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Fast OpenCV augmentation for one HxWx3 uint8 image.

    Random rotation (+-12 deg), scale (0.85-1.15), shift (10%), shear (6 deg),
    brightness/contrast jitter and occasional blur. No horizontal flips: they
    would turn "keep left" into "keep right".
    """
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-12, 12), rng.uniform(0.85, 1.15))
    m[0, 1] += np.tan(np.deg2rad(rng.uniform(-6, 6)))
    m[:, 2] += rng.uniform(-0.1, 0.1, 2) * (w, h)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    alpha, beta = rng.uniform(0.65, 1.35), rng.uniform(-35, 35)
    out = cv2.convertScaleAbs(out, alpha=alpha, beta=beta)
    if rng.random() < 0.2:
        out = cv2.GaussianBlur(out, (3, 3), rng.uniform(0.1, 1.2))
    return out


class ArrayDataset(Dataset):
    """Wraps cached uint8 arrays; applies augmentation then normalisation."""

    def __init__(self, x: np.ndarray, y: np.ndarray, augment: bool = False, seed: int = SEED):
        self.x = x
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        img = augment_image(self.x[i], self.rng) if self.augment else self.x[i]
        return to_tensor(img[None])[0], self.y[i]


def class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """Inverse-frequency weights (normalised to mean 1) for weighted cross-entropy."""
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    w = counts.sum() / (num_classes * np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)
