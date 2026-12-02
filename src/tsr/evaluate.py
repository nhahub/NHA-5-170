"""Evaluate trained checkpoints on the untouched official GTSRB test set,
compare them and select the deployment model (objective O-02).

Usage:
    python -m tsr.evaluate                      # all checkpoints in models/
    python -m tsr.evaluate --models resnet18
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, precision_recall_fscore_support)

from .classes import CLASS_NAMES  # noqa: E402
from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR  # noqa: E402
from .data import load_cached  # noqa: E402
from .models import count_parameters, load_checkpoint  # noqa: E402
from .preprocess import preprocess_array, to_tensor  # noqa: E402

CANDIDATES = ["baseline_cnn", "resnet18", "mobilenet_v2"]
F1_TOLERANCE = 0.005  # macro-F1 differences below this are treated as practically equivalent
LATENCY_BUDGET_MS = 100.0  # NFR-02


@torch.no_grad()
def predict_arrays(model, x_uint8: np.ndarray, batch: int = 512) -> np.ndarray:
    probs = []
    for i in range(0, len(x_uint8), batch):
        probs.append(torch.softmax(model(to_tensor(x_uint8[i:i + batch])), 1).numpy())
    return np.concatenate(probs)


@torch.no_grad()
def measure_latency(model, img_size: int, raw_images: np.ndarray, n: int = 200) -> dict:
    """Single-image CPU latency including preprocessing (what the API does per request)."""
    torch.set_num_threads(4)
    times = []
    for i in range(min(n, len(raw_images))):
        t = time.perf_counter()
        x = to_tensor(preprocess_array(raw_images[i], img_size))
        model(x)
        times.append((time.perf_counter() - t) * 1000)
    times = np.array(times[5:])  # drop warm-up
    return {"latency_ms_mean": float(times.mean()), "latency_ms_p95": float(np.percentile(times, 95))}


def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(13, 11))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(43)); ax.set_yticks(range(43))
    ax.set_xticklabels(range(43), fontsize=7); ax.set_yticklabels(range(43), fontsize=7)
    ax.set_xlabel("Predicted class id"); ax.set_ylabel("True class id"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised rate")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_errors(x: np.ndarray, y: np.ndarray, p: np.ndarray, conf: np.ndarray, path: Path, k: int = 24) -> None:
    wrong = np.where(y != p)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:k]
    if len(wrong) == 0:
        return
    cols = 6
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.9))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, i in zip(np.ravel(axes), wrong):
        ax.imshow(x[i]); ax.set_title(f"true {y[i]} -> pred {p[i]}\nconf {conf[i]:.2f}", fontsize=8)
    fig.suptitle("Most confident test-set errors (selected model)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def evaluate_model(name: str, data_cache: dict) -> dict:
    ckpt_path = MODELS_DIR / f"{name}.pt"
    model, ckpt = load_checkpoint(ckpt_path)
    size = ckpt["img_size"]
    if size not in data_cache:
        data_cache[size] = load_cached(size)
    d = data_cache[size]
    probs = predict_arrays(model, d["x_test"])
    pred, conf, y = probs.argmax(1), probs.max(1), d["y_test"]
    p, r, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=range(43))
    plot_confusion(cm, f"{name} - GTSRB test confusion matrix", FIGURES_DIR / f"confusion_{name}.png")
    rep = classification_report(y, pred, labels=range(43), target_names=CLASS_NAMES, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(rep).T.iloc[:43].reset_index().rename(columns={"index": "class_name"})
    per_class.insert(0, "class_id", range(43))
    per_class.to_csv(REPORTS_DIR / f"per_class_{name}.csv", index=False)

    off = cm.copy(); np.fill_diagonal(off, 0)
    top_pairs = [{"true": int(i), "pred": int(j), "count": int(off[i, j]),
                  "true_name": CLASS_NAMES[i], "pred_name": CLASS_NAMES[j]}
                 for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:8], off.shape)) if off[i, j] > 0]

    # Latency uses the raw-size (not cached) path: decode-free, but includes CLAHE + resize.
    lat = measure_latency(model, size, d["x_test"])
    metrics = {
        "model": name, "img_size": size, "params": count_parameters(model),
        "size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "test_samples": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "worst_classes": per_class.nsmallest(5, "f1-score")[["class_id", "class_name", "f1-score", "support"]].to_dict("records"),
        "top_confusions": top_pairs, "best_epoch": ckpt.get("best_epoch"),
        "val_macro_f1": ckpt.get("val_macro_f1"), **lat,
    }
    (REPORTS_DIR / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"[eval] {name}: acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
          f"latency={metrics['latency_ms_mean']:.1f}ms")
    return {**metrics, "_pred": pred, "_conf": conf, "_size": size}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args(argv)
    names = args.models or [n for n in CANDIDATES if (MODELS_DIR / f"{n}.pt").exists()]
    cache: dict = {}
    results = [evaluate_model(n, cache) for n in names]

    table = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_") and k not in
                           ("worst_classes", "top_confusions")} for r in results])
    table = table.sort_values(["macro_f1", "latency_ms_mean"], ascending=[False, True])
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print(table.to_string(index=False))

    # Deployment-aware selection (Stage 3 NFR-01/NFR-02): among models whose macro F1 is within
    # F1_TOLERANCE of the best and whose p95 latency meets the budget, take the fastest.
    # Falls back to the highest macro F1 if no model meets the latency budget.
    top_f1 = table["macro_f1"].max()
    ok = table[(table["macro_f1"] >= top_f1 - F1_TOLERANCE) & (table["latency_ms_p95"] < LATENCY_BUDGET_MS)]
    chosen = ok.sort_values("latency_ms_mean").iloc[0]["model"] if len(ok) else table.iloc[0]["model"]
    best = next(r for r in results if r["model"] == chosen)
    best["selection_rule"] = (f"fastest model with macro F1 >= best - {F1_TOLERANCE} and p95 latency < "
                              f"{LATENCY_BUDGET_MS} ms (best macro F1 = {top_f1:.4f})")
    shutil.copy(MODELS_DIR / f"{best['model']}.pt", MODELS_DIR / "best_model.pt")
    d = cache[best["_size"]]
    plot_errors(d["x_test"], d["y_test"], best["_pred"], best["_conf"], FIGURES_DIR / "errors_best_model.png")

    # bar chart for the comparison
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].bar(table["model"], table["macro_f1"], color="#2b6cb0"); ax[0].set_ylim(0.95, 1.0)
    for i, v in enumerate(table["macro_f1"]):
        ax[0].text(i, v + 0.001, f"{v:.4f}", ha="center", fontsize=9)
    ax[1].axhline(LATENCY_BUDGET_MS, color="#9b2c2c", ls="--", lw=1)
    ax[1].text(-0.4, LATENCY_BUDGET_MS + 2, "100 ms budget", color="#9b2c2c", fontsize=8)
    ax[0].set_title("Macro F1 (official test set)")
    ax[1].bar(table["model"], table["latency_ms_mean"], color="#c05621"); ax[1].set_title("CPU latency per image (ms)")
    for a in ax:
        a.tick_params(axis="x", rotation=15)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=130); plt.close(fig)

    sel = {k: v for k, v in best.items() if not k.startswith("_")}
    (REPORTS_DIR / "selected_model.json").write_text(json.dumps(sel, indent=2))
    print(f"[eval] selected model: {best['model']} -> models/best_model.pt")


if __name__ == "__main__":
    main()
