"""Regenerate the results section of README.md (between the RESULTS markers) from reports/.

    python scripts/update_readme.py
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
README = ROOT / "README.md"
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
NAMES = {"baseline_cnn": "Baseline CNN (custom)", "resnet18": "ResNet-18 (transfer)", "mobilenet_v2": "MobileNetV2 (transfer)",
         "baseline_cnn_noclahe": "Baseline CNN without CLAHE (ablation)"}


def load(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else (default if default is not None else {})


def pm(m, s, pct=False):
    if pd.isna(m):
        return "-"
    if pct:
        return f"{m:.2%}" + ("" if pd.isna(s) else f" ± {s:.2%}")
    return f"{m:.4f}" + ("" if pd.isna(s) else f" ± {s:.4f}")


def block() -> str:
    sel, vid = load("selected_model.json"), load("video_benchmark.json")
    comp = pd.read_csv(REP / "model_comparison.csv")
    seeds = sel.get("seeds", 1)
    rows = []
    for r in comp.sort_values("val_macro_f1_mean", ascending=False).itertuples():
        name = NAMES.get(r.model, r.model) + (" — **deployed**" if r.model == sel["model"] else "")
        rows.append(f"| {name} | {int(r.img_size)} px | {r.params / 1e6:.2f} M | {pm(r.val_macro_f1_mean, r.val_macro_f1_std)} | "
                    f"{pm(r.test_acc_mean, r.test_acc_std, True)} | {pm(r.test_macro_f1_mean, r.test_macro_f1_std)} | "
                    f"{r.latency_ms_mean:.1f} / {r.latency_ms_p95:.1f} | {r.size_mb:.1f} |")
    tests = ""
    xml = REP / "test_results.xml"
    if xml.exists():
        root = ET.parse(xml).getroot()
        s = root if root.tag == "testsuite" else root.find("testsuite")
        t, f, e, sk = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        manual = load("manual_tests.json", [])
        tests = (f"- **Tests:** {t - f - e - sk}/{t} automated tests pass ({sk} skipped) + "
                 f"{sum(m['status'] == 'PASS' for m in manual)}/{len(manual)} manual system tests.")
    rb = pd.read_csv(REP / "robustness_bins.csv") if (REP / "robustness_bins.csv").exists() else pd.DataFrame()
    rob = ""
    if not rb.empty:
        d = rb[rb.model == sel["model"]].set_index("bin")["accuracy"]
        rob = ("- **Robustness** (`python -m tsr.robustness`): deployed model "
               + ", ".join(f"{b} {d[b]:.2%}" for b in d.index) + ". Blur / noise / darkening curves and the no-CLAHE "
               "ablation are in `reports/robustness_*.csv` and the Model performance tab.")
    return "\n".join([
        START,
        f"## Results (official GTSRB test set, 12,630 images — mean ± std over {seeds} training seeds)",
        "",
        "| Model | Input | Params | Val macro F1 (used to select) | Test accuracy | Test macro F1 | CPU latency ms (mean / p95) | Size MB |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"- **One protocol for every model:** max 20 epochs, early-stopping patience 5, AdamW + One-Cycle, batch 128, "
        f"same augmentation, loss and track-level split; only the training seed changes ({seeds} seeds, trained on a free "
        f"Google Colab T4 GPU).",
        f"- **Selection on validation only:** {sel.get('selection_rule', '')}",
        f"- **Deployed checkpoint** (seed {sel.get('seed')}): {sel['accuracy']:.2%} accuracy, {sel['macro_f1']:.4f} macro F1 on the test set.",
        "- **Latency** is end-to-end on a laptop CPU (Intel i7-10810U, 2 threads): raw file bytes → decode → CLAHE → resize → "
        f"model. Preprocessing alone: {sel.get('preprocess_ms_mean', 0):.2f} ms.",
        f"- **Video demo** (computed against the clip's ground truth): {vid.get('processing_fps', '-')} processed FPS at "
        f"{vid.get('resolution', '-')}; {vid.get('signs_recognised', '-')} of {vid.get('signs_in_clip', '-')} signs recognised "
        f"(correct in ≥ 3 frames), {vid.get('signs_with_wrong_label', '-')} with a wrong label, "
        f"{vid.get('false_positive_detections', '-')} false-positive boxes.",
        rob, tests,
        "- **Corrections after review (v2, 5 Dec 2026):** selection moved from test to validation, one training budget for "
        "all models, several seeds, end-to-end latency, robustness + CLAHE ablation, scripted video scoring. Details: "
        "Stage 5 §9 and `reports/selected_model.json` (`selection_audit`).",
        "",
        "| | |",
        "|---|---|",
        f"| ![confusion](reports/figures/confusion_{sel['model']}.png) | ![comparison](reports/figures/model_comparison.png) |",
        END,
    ])


def main() -> None:
    text = README.read_text(encoding="utf-8")
    a, b = text.index(START), text.index(END) + len(END)
    README.write_text(text[:a] + block() + text[b:], encoding="utf-8")
    print("README results section updated")


if __name__ == "__main__":
    main()
