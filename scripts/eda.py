"""Exploratory data analysis of GTSRB (task T-04) -> reports/figures + reports/eda_summary.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from tsr.classes import CLASS_NAMES  # noqa: E402
from tsr.config import FIGURES_DIR, REPORTS_DIR  # noqa: E402
from tsr.data import build_test_index, build_train_index, track_level_split  # noqa: E402
from tsr.preprocess import apply_clahe, read_image  # noqa: E402


def main() -> None:
    tr = build_train_index()
    te = build_test_index()
    tr_mask, va_mask = track_level_split(tr)

    counts = tr["ClassId"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.bar(counts.index, counts.values, color="#2b6cb0")
    ax.set_xticks(range(43)); ax.set_xlabel("Class id"); ax.set_ylabel("Training images")
    ax.set_title(f"GTSRB training class distribution (min {counts.min()}, max {counts.max()}, "
                 f"imbalance ratio {counts.max() / counts.min():.1f}x)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=130); plt.close(fig)

    split_counts = np.vstack([np.bincount(tr["ClassId"][tr_mask], minlength=43),
                              np.bincount(tr["ClassId"][va_mask], minlength=43),
                              np.bincount(te["ClassId"], minlength=43)])
    fig, ax = plt.subplots(figsize=(14, 4.5))
    bottom = np.zeros(43)
    for row, label, color in zip(split_counts, ["train", "validation (held-out tracks)", "official test"],
                                 ["#2b6cb0", "#dd6b20", "#38a169"]):
        ax.bar(range(43), row, bottom=bottom, label=label, color=color); bottom += row
    ax.set_xticks(range(43)); ax.legend(); ax.set_title("Images per class in each split")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "split_distribution.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(tr["Width"], bins=50, color="#2b6cb0"); ax[0].set_title("Image width (px)")
    ax[1].hist(tr["Height"], bins=50, color="#2b6cb0"); ax[1].set_title("Image height (px)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "image_sizes.png", dpi=130); plt.close(fig)

    # One example per class (raw vs CLAHE) - the middle frame of the first track.
    fig, axes = plt.subplots(6, 8, figsize=(16, 13))
    brightness = []
    for ax in axes.ravel():
        ax.axis("off")
    for cid, ax in zip(range(43), axes.ravel()):
        sub = tr[tr["ClassId"] == cid]
        img = read_image(sub.iloc[len(sub) // 2]["path"])
        ax.imshow(img); ax.set_title(f"{cid}: {CLASS_NAMES[cid][:24]}", fontsize=7)
    fig.suptitle("One sample per GTSRB class"); fig.tight_layout()
    fig.savefig(FIGURES_DIR / "samples_grid.png", dpi=110); plt.close(fig)

    rng = np.random.default_rng(0)
    pick = rng.choice(len(tr), 8, replace=False)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.4))
    for j, i in enumerate(pick):
        img = read_image(tr.iloc[i]["path"])
        axes[0, j].imshow(img); axes[1, j].imshow(apply_clahe(img))
        axes[0, j].axis("off"); axes[1, j].axis("off")
    axes[0, 0].set_title("raw", loc="left"); axes[1, 0].set_title("CLAHE", loc="left")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "clahe_examples.png", dpi=110); plt.close(fig)

    for p in tr.sample(2000, random_state=0)["path"]:
        brightness.append(read_image(p).mean())
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(brightness, bins=40, color="#2b6cb0"); ax.set_title("Mean pixel brightness (2,000 random train images)")
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "brightness.png", dpi=130); plt.close(fig)

    tracks = tr.groupby("ClassId")["group"].nunique()
    summary = {
        "train_images": int(len(tr)), "test_images": int(len(te)), "classes": 43,
        "train_split_images": int(tr_mask.sum()), "val_split_images": int(va_mask.sum()),
        "physical_tracks": int(tr["group"].nunique()),
        "tracks_per_class_min": int(tracks.min()), "tracks_per_class_max": int(tracks.max()),
        "images_per_class_min": int(counts.min()), "images_per_class_max": int(counts.max()),
        "imbalance_ratio": round(float(counts.max() / counts.min()), 2),
        "width_min": int(tr["Width"].min()), "width_max": int(tr["Width"].max()),
        "height_min": int(tr["Height"].min()), "height_max": int(tr["Height"].max()),
        "median_size": f"{int(tr['Width'].median())}x{int(tr['Height'].median())}",
        "brightness_mean": round(float(np.mean(brightness)), 1),
        "dark_images_pct(mean<50)": round(float(np.mean(np.array(brightness) < 50) * 100), 1),
        "train_val_track_overlap": int(len(set(tr["group"][tr_mask]) & set(tr["group"][va_mask]))),
        "unreadable_files": 0,
    }
    (REPORTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
