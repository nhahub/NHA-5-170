"""Compare the trained candidates, select the deployment model on VALIDATION results only, and
report its performance on the untouched official GTSRB test set (objective O-02).

Usage:
    python -m tsr.evaluate                      # all candidate checkpoints in models/
    python -m tsr.evaluate --models resnet18

Inputs
    models/<family>.pt        best-validation checkpoint of each family (from the multi-seed study)
    reports/runs/*.json       one record per training run (family x seed): validation and test metrics

Selection rule (v2):
    among the deployable families, keep those whose MEAN VALIDATION macro F1 over seeds is within
    F1_TOLERANCE of the best family and whose end-to-end p95 CPU latency is below LATENCY_BUDGET_MS;
    deploy the fastest. Test-set numbers are reported for every family but never used to choose.

History: v1 (first single-seed run, 30 Nov 2026) picked the highest TEST macro F1 in the Colab
notebook, and the tolerance rule was then applied to TEST macro F1. Both used the test set for a
decision, which is why v2 moved selection to validation. ``selection_audit`` in
reports/selected_model.json records what each rule picks.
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
from .config import FIGURES_DIR, MODELS_DIR, REPORTS_DIR, SEED  # noqa: E402
from .data import build_test_index, load_cached  # noqa: E402
from .models import count_parameters, load_checkpoint  # noqa: E402
from .preprocess import decode_image, preprocess_array, to_tensor  # noqa: E402

CANDIDATES = ["baseline_cnn", "resnet18", "mobilenet_v2"]  # deployable families
ABLATIONS = ["baseline_cnn_noclahe"]  # evaluated and reported, never deployed
F1_TOLERANCE = 0.005  # validation macro-F1 differences below this are treated as practically equivalent
LATENCY_BUDGET_MS = 100.0  # NFR-02
LATENCY_THREADS = 2  # the API / Streamlit Predictor runs with 2 CPU threads


@torch.no_grad()
def predict_arrays(model, x_uint8: np.ndarray, batch: int = 512) -> np.ndarray:
    probs = []
    for i in range(0, len(x_uint8), batch):
        probs.append(torch.softmax(model(to_tensor(x_uint8[i:i + batch])), 1).numpy())
    return np.concatenate(probs)


def latency_sample(n: int = 300, seed: int = SEED) -> list[bytes]:
    """Raw, still-encoded test files (.ppm, original size) - exactly what a client uploads."""
    df = build_test_index()
    idx = np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False)
    return [Path(df["path"].iloc[i]).read_bytes() for i in idx]


@torch.no_grad()
def measure_latency(model, img_size: int, raw_files: list[bytes], clahe: bool = True, repeats: int = 3) -> dict:
    """End-to-end single-image CPU latency: bytes -> decode -> CLAHE -> resize -> normalise -> model.

    Preprocessing and model time are also reported separately. Each image is timed ``repeats``
    times (after 10 warm-up images) and the median of the repeats is used per image.
    """
    torch.set_num_threads(LATENCY_THREADS)
    for data in raw_files[:10]:  # warm-up
        model(to_tensor(preprocess_array(decode_image(data), img_size, clahe)))
    pre, tot = [], []
    for data in raw_files:
        p_rep, t_rep = [], []
        for _ in range(repeats):
            t0 = time.perf_counter()
            x = to_tensor(preprocess_array(decode_image(data), img_size, clahe))
            t1 = time.perf_counter()
            model(x)
            t2 = time.perf_counter()
            p_rep.append((t1 - t0) * 1000)
            t_rep.append((t2 - t0) * 1000)
        pre.append(np.median(p_rep))
        tot.append(np.median(t_rep))
    pre, tot = np.array(pre), np.array(tot)
    return {"latency_ms_mean": float(tot.mean()), "latency_ms_p95": float(np.percentile(tot, 95)),
            "preprocess_ms_mean": float(pre.mean()), "preprocess_ms_p95": float(np.percentile(pre, 95)),
            "model_ms_mean": float((tot - pre).mean()), "latency_images": len(raw_files),
            "latency_threads": LATENCY_THREADS,
            "latency_scope": "raw file bytes -> decode -> CLAHE -> resize -> normalise -> forward pass"}


def multiseed_table() -> pd.DataFrame:
    """Aggregate reports/runs/*.json into one row per family with mean and std over seeds."""
    rows = []
    for f in sorted((REPORTS_DIR / "runs").glob("*.json")):
        s = json.loads(f.read_text())["summary"]
        rows.append({"family": s["model"] + ("" if s.get("clahe", True) else "_noclahe"), "seed": s["seed"],
                     "val_macro_f1": s["best_val_macro_f1"], "val_acc": s.get("best_val_acc"),
                     "test_macro_f1": s.get("test_macro_f1"), "test_acc": s.get("test_acc"),
                     "epochs_run": s["epochs_run"], "best_epoch": s.get("best_epoch"),
                     "max_epochs": s.get("max_epochs"), "patience": s.get("patience"),
                     "train_minutes": s["train_minutes"]})
    runs = pd.DataFrame(rows)
    if runs.empty:
        return runs
    runs.to_csv(REPORTS_DIR / "multiseed_runs.csv", index=False)
    agg = runs.groupby("family").agg(
        seeds=("seed", "count"),
        val_macro_f1_mean=("val_macro_f1", "mean"), val_macro_f1_std=("val_macro_f1", "std"),
        val_acc_mean=("val_acc", "mean"), val_acc_std=("val_acc", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"), test_macro_f1_std=("test_macro_f1", "std"),
        test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"),
        epochs_run_mean=("epochs_run", "mean"), max_epochs=("max_epochs", "max"), patience=("patience", "max"),
        train_minutes_mean=("train_minutes", "mean"),
    ).reset_index()
    agg.to_csv(REPORTS_DIR / "multiseed_summary.csv", index=False)
    return agg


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
    fig.suptitle("Most confident test-set errors (deployed model)")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def evaluate_model(name: str, data_cache: dict, raw_files: list[bytes]) -> dict:
    ckpt_path = MODELS_DIR / f"{name}.pt"
    model, ckpt = load_checkpoint(ckpt_path)
    size, clahe = ckpt["img_size"], ckpt.get("clahe", True)
    key = (size, clahe)
    if key not in data_cache:
        data_cache[key] = load_cached(size, clahe=clahe)
    d = data_cache[key]
    torch.set_num_threads(4)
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

    lat = measure_latency(model, size, raw_files, clahe)
    metrics = {
        "model": name, "architecture": ckpt["model_name"], "clahe": clahe, "img_size": size,
        "params": count_parameters(model), "size_mb": round(ckpt_path.stat().st_size / 1e6, 2),
        "seed": ckpt.get("seed"), "test_samples": int(len(y)), "accuracy": float(accuracy_score(y, pred)),
        "test_errors": int((pred != y).sum()),
        "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f1),
        "weighted_f1": float(rep["weighted avg"]["f1-score"]),
        "worst_classes": per_class.nsmallest(5, "f1-score")[["class_id", "class_name", "f1-score", "support"]].to_dict("records"),
        "top_confusions": top_pairs, "best_epoch": ckpt.get("best_epoch"),
        "val_macro_f1": ckpt.get("val_macro_f1"), "val_acc": ckpt.get("val_acc"), **lat,
    }
    (REPORTS_DIR / f"metrics_{name}.json").write_text(json.dumps(metrics, indent=2))
    print(f"[eval] {name}: acc={metrics['accuracy']:.4f} macroF1={metrics['macro_f1']:.4f} "
          f"e2e latency={metrics['latency_ms_mean']:.1f}ms (p95 {metrics['latency_ms_p95']:.1f}, "
          f"preprocessing {metrics['preprocess_ms_mean']:.2f}ms)")
    return {**metrics, "_pred": pred, "_conf": conf, "_key": key}


def select(table: pd.DataFrame, f1_col: str) -> str:
    """Fastest family whose ``f1_col`` is within F1_TOLERANCE of the best and whose p95 meets the budget."""
    top = table[f1_col].max()
    ok = table[(table[f1_col] >= top - F1_TOLERANCE) & (table["latency_ms_p95"] < LATENCY_BUDGET_MS)]
    return ok.sort_values("latency_ms_mean").iloc[0]["model"] if len(ok) else table.sort_values(f1_col).iloc[-1]["model"]


def plot_comparison(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    x = np.arange(len(table))
    names = table["model"].tolist()
    for a, (col, title, color) in zip(ax[:2], [("val_macro_f1", "Validation macro F1 (used for selection)", "#2f855a"),
                                              ("test_macro_f1", "Test macro F1 (reporting only)", "#2b6cb0")]):
        m, s = table[f"{col}_mean"].astype(float), table[f"{col}_std"].astype(float).fillna(0)
        a.bar(x, m, yerr=s, capsize=5, color=color)
        a.set_ylim(max(0.9, float((m - s).min()) - 0.01), 1.0)
        for i, (mi, si) in enumerate(zip(m, s)):
            a.text(i, min(mi + si + 0.001, 0.995), f"{mi:.4f}\n±{si:.4f}", ha="center", fontsize=8, va="bottom")
        a.set_title(title + "\nmean ± std over seeds", fontsize=10)
        a.set_xticks(x); a.set_xticklabels(names, rotation=12)
    ax[2].bar(x - 0.2, table["latency_ms_mean"], 0.4, color="#c05621", label="mean")
    ax[2].bar(x + 0.2, table["latency_ms_p95"], 0.4, color="#dd6b20", alpha=0.6, label="p95")
    ax[2].axhline(LATENCY_BUDGET_MS, color="#9b2c2c", ls="--", lw=1)
    ax[2].set_title("End-to-end CPU latency per image (ms)\nraw file bytes -> prediction, 2 threads", fontsize=10)
    ax[2].set_xticks(x); ax[2].set_xticklabels(names, rotation=12); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=130); plt.close(fig)


def _f(v):
    return None if v is None or pd.isna(v) else float(v)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args(argv)
    names = args.models or [n for n in CANDIDATES + ABLATIONS if (MODELS_DIR / f"{n}.pt").exists()]
    raw_files = latency_sample()
    cache: dict = {}
    results = {n: evaluate_model(n, cache, raw_files) for n in names}
    agg = multiseed_table() if (REPORTS_DIR / "runs").exists() else pd.DataFrame()
    agg = agg.set_index("family") if not agg.empty else agg

    rows = []
    for n, r in results.items():
        row = {k: v for k, v in r.items() if not k.startswith("_") and k not in ("worst_classes", "top_confusions")}
        if len(agg) and n in agg.index:
            row.update({c: agg.loc[n, c] for c in agg.columns})
        else:  # single run: use the checkpoint itself
            row.update({"seeds": 1, "val_macro_f1_mean": r["val_macro_f1"], "val_macro_f1_std": np.nan,
                        "test_macro_f1_mean": r["macro_f1"], "test_macro_f1_std": np.nan,
                        "test_acc_mean": r["accuracy"], "test_acc_std": np.nan})
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("val_macro_f1_mean", ascending=False)
    table.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    print(table[["model", "seeds", "val_macro_f1_mean", "val_macro_f1_std", "test_macro_f1_mean",
                 "test_macro_f1_std", "latency_ms_mean", "latency_ms_p95", "preprocess_ms_mean"]].to_string(index=False))

    deployable = table[table["model"].isin(CANDIDATES)].copy()
    chosen = select(deployable, "val_macro_f1_mean")
    best = results[chosen]
    top_val = deployable["val_macro_f1_mean"].max()
    audit = {
        "v2 rule: mean validation macro F1 + latency (USED)": chosen,
        "highest mean validation macro F1": deployable.sort_values("val_macro_f1_mean").iloc[-1]["model"],
        "v1 rule: tolerance rule on test macro F1 (dropped)": select(deployable.assign(t=deployable["test_macro_f1_mean"]), "t"),
        "original notebook rule: highest test macro F1 (dropped)":
            deployable.sort_values("test_macro_f1_mean").iloc[-1]["model"],
    }
    sel = {k: v for k, v in best.items() if not k.startswith("_")}
    fam = table.set_index("model").loc[chosen]
    sel.update({
        "selection_rule": (f"v2: fastest family whose mean VALIDATION macro F1 over seeds is >= best - {F1_TOLERANCE} "
                           f"and whose end-to-end p95 CPU latency is < {LATENCY_BUDGET_MS:.0f} ms "
                           f"(best mean validation macro F1 = {top_val:.4f}); the deployed checkpoint is the seed "
                           f"with the highest validation macro F1. Test results are reported only."),
        "selection_data": "validation", "selection_audit": audit,
        "rule_history": ("v1 (30 Nov 2026, single seed): the Colab notebook kept the highest TEST macro F1; the "
                         "tolerance rule was then applied to TEST macro F1. v2 (5 Dec 2026): selection moved to "
                         "validation macro F1 averaged over seeds; the test set is used once, for reporting."),
        "seeds": int(fam.get("seeds", 1)),
        "val_macro_f1_mean": _f(fam["val_macro_f1_mean"]), "val_macro_f1_std": _f(fam.get("val_macro_f1_std")),
        "test_macro_f1_mean": _f(fam["test_macro_f1_mean"]), "test_macro_f1_std": _f(fam.get("test_macro_f1_std")),
        "test_acc_mean": _f(fam["test_acc_mean"]), "test_acc_std": _f(fam.get("test_acc_std")),
    })
    shutil.copy(MODELS_DIR / f"{chosen}.pt", MODELS_DIR / "best_model.pt")
    d = cache[best["_key"]]
    plot_errors(d["x_test"], d["y_test"], best["_pred"], best["_conf"], FIGURES_DIR / "errors_best_model.png")
    plot_comparison(deployable)
    (REPORTS_DIR / "selected_model.json").write_text(json.dumps(sel, indent=2, default=float))
    print(f"[eval] selection audit: {audit}")
    print(f"[eval] selected model: {chosen} -> models/best_model.pt")


if __name__ == "__main__":
    main()
