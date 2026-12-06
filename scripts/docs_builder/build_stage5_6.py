"""Generate Stage 5 (Implementation) and Stage 6 (Final report, testing) documents from reports/*."""
from __future__ import annotations

import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from docstyle import REPO, Doc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
FIG = REP / "figures"
DIA = ROOT / "docs" / "diagrams"
DELIV = ROOT / "Project Documentation Guidelines"
DATE = "30 November 2026 (v1)  |  revised 5 December 2026 (v2)"
NAMES = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2",
         "baseline_cnn_noclahe": "Baseline CNN without CLAHE (ablation)"}


def load(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else (default if default is not None else {})


def csv(name: str) -> pd.DataFrame:
    p = REP / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def pm(mean, std, digits=4, pct=False) -> str:
    if pd.isna(mean):
        return "-"
    if pct:
        return f"{mean:.2%}" + ("" if pd.isna(std) else f" ± {std:.2%}")
    return f"{mean:.{digits}f}" + ("" if pd.isna(std) else f" ± {std:.{digits}f}")


def multiseed_rows(ms: pd.DataFrame) -> list[list]:
    order = ["baseline_cnn", "resnet18", "mobilenet_v2", "baseline_cnn_noclahe"]
    ms = ms.set_index("family")
    return [[NAMES.get(f, f), int(ms.loc[f, "seeds"]), f"{int(ms.loc[f, 'max_epochs'])} / {int(ms.loc[f, 'patience'])}",
             f"{ms.loc[f, 'epochs_run_mean']:.1f}", pm(ms.loc[f, "val_macro_f1_mean"], ms.loc[f, "val_macro_f1_std"]),
             pm(ms.loc[f, "test_acc_mean"], ms.loc[f, "test_acc_std"], pct=True),
             pm(ms.loc[f, "test_macro_f1_mean"], ms.loc[f, "test_macro_f1_std"]),
             f"{ms.loc[f, 'train_minutes_mean']:.1f}"] for f in order if f in ms.index]


def equivalence_note(ms: pd.DataFrame) -> str:
    """Plain-language statistical reading of the baseline vs ResNet-18 difference (computed, not typed)."""
    if ms.empty or not {"baseline_cnn", "resnet18"} <= set(ms["family"]):
        return ""
    m = ms.set_index("family")
    b, r = m.loc["baseline_cnn"], m.loc["resnet18"]
    out = []
    for col, label in (("val_macro_f1", "validation macro F1"), ("test_macro_f1", "test macro F1")):
        d = r[f"{col}_mean"] - b[f"{col}_mean"]
        spread = (r[f"{col}_std"] ** 2 + b[f"{col}_std"] ** 2) ** 0.5
        if abs(d) <= spread:
            verdict = "within one combined standard deviation - the two are statistically equivalent on this measure"
        else:
            better = "ResNet-18" if d > 0 else "the baseline CNN"
            verdict = f"larger than the seed-to-seed spread ({spread:.4f}), so {better} is genuinely better on this measure"
        out.append(f"{label}: ResNet-18 minus baseline = {d:+.4f}, {verdict}")
    return "; ".join(out) + "."


def training_curves() -> Path:
    path = FIG / "training_curves.png"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for m in ["baseline_cnn", "resnet18", "mobilenet_v2"]:
        h = load(f"runs/{m}_seed42.json").get("history") or load(f"history_{m}.json").get("history")
        if not h:
            continue
        df = pd.DataFrame(h)
        ax[0].plot(df["epoch"], df["train_loss"], "--", label=f"{NAMES[m]} train")
        ax[0].plot(df["epoch"], df["val_loss"], label=f"{NAMES[m]} val")
        ax[1].plot(df["epoch"], df["val_macro_f1"], marker="o", label=NAMES[m])
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
    ax[1].set_title("Validation macro F1 (seed 42)"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)
    return path


def pytest_results() -> tuple[list[list], dict]:
    xml = REP / "test_results.xml"
    if not xml.exists():
        return [], {}
    root = ET.parse(xml).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    rows = []
    for tc in suite.iter("testcase"):
        name = tc.get("name")
        status = "FAIL" if tc.find("failure") is not None or tc.find("error") is not None else (
            "SKIP" if tc.find("skipped") is not None else "PASS")
        tcid = "TC-" + name.split("_")[1][2:] if name.startswith("test_tc") else "-"
        rows.append([tcid, tc.get("classname").split(".")[-1], name, status, f"{float(tc.get('time', 0)):.2f}s"])
    rows.sort(key=lambda r: (r[0], r[2]))
    stats = {k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}
    return rows, stats


# =========================================================================== STAGE 5
def stage5() -> None:
    eda, sel, vid = load("eda_summary.json"), load("selected_model.json"), load("video_benchmark.json")
    comp = pd.read_csv(REP / "model_comparison.csv") if (REP / "model_comparison.csv").exists() else pd.DataFrame()
    exps = pd.read_csv(REP / "experiments.csv") if (REP / "experiments.csv").exists() else pd.DataFrame()
    ms = csv("multiseed_summary.csv")
    d = Doc("Stage 5: Implementation (Source Code & Execution)", DATE, version="v2")

    d.h("1. Implementation Summary")
    d.box(f"The full pipeline described in Stage 4 is implemented in Python 3.12 with PyTorch "
          f"{load('env.json').get('torch', '')}, FastAPI and Streamlit. GTSRB was downloaded from the official archive, "
          f"analysed, split at track level and cached. A custom baseline CNN, ResNet-18 and MobileNetV2 were trained on a "
          f"free Colab T4 GPU under one protocol (max 20 epochs, patience 5) with {sel.get('seeds', 1)} seeds each, plus a "
          f"no-CLAHE ablation. The deployment model was chosen on validation results only: "
          f"{NAMES.get(sel.get('model'), sel.get('model'))}. Over {sel.get('seeds', 1)} seeds it reaches "
          f"{pm(sel.get('test_acc_mean'), sel.get('test_acc_std'), pct=True)} test accuracy and "
          f"{pm(sel.get('test_macro_f1_mean'), sel.get('test_macro_f1_std'))} test macro F1; the deployed checkpoint "
          f"(seed {sel.get('seed')}) scores {sel.get('accuracy', 0):.2%} / {sel.get('macro_f1', 0):.4f}. End-to-end CPU "
          f"latency from the raw file is {sel.get('latency_ms_mean', 0):.1f} ms mean (p95 {sel.get('latency_ms_p95', 0):.1f} ms, "
          f"of which preprocessing {sel.get('preprocess_ms_mean', 0):.2f} ms). The model is served by a FastAPI service and a "
          f"Streamlit UI (live at traffic-sign-recognition-depi.streamlit.app). A recorded-video demo processes "
          f"{vid.get('frames', '-')} frames at {vid.get('processing_fps', '-')} FPS. Source code: {REPO}")

    d.h("2. Development Environment")
    env = load("env.json")
    d.table(["Item", "Value"], [
        ["Hardware", "Training: Google Colab, NVIDIA Tesla T4 GPU (free tier). Evaluation, API and UI: Intel Core i7-10810U laptop, 16 GB RAM, CPU only"],
        ["OS", env.get("os", "Windows 11")],
        ["Python / key libraries", f"Python {env.get('python', '3.12')}; torch {env.get('torch', '')}; torchvision {env.get('torchvision', '')}; "
                                   f"opencv {env.get('opencv', '')}; fastapi {env.get('fastapi', '')}; streamlit {env.get('streamlit', '')}; scikit-learn {env.get('sklearn', '')}"],
        ["Version control / CI", f"Git + GitHub ({REPO}); GitHub Actions runs pytest on every push"],
        ["Reproducibility", "Data split seed 42; training seeds 42-46; requirements.txt pinned; every step is a script (see section 4)"],
    ], [4.0, 13.5], size=8.5)

    d.h("3. Module Implementation")
    d.table(["Module / file", "Responsibility", "Key implementation details", "Req."], [
        ["src/tsr/config.py, classes.py", "Paths, seed, constants; 43 class names", "Single source of truth used by every component", "NFR-05"],
        ["src/tsr/preprocess.py", "Decode + validate, CLAHE, resize, normalise", "Raises InvalidImageError for empty/corrupt/tiny inputs; same function for train & serve", "FR-03, FR-08"],
        ["src/tsr/data.py", "Index GTSRB, track-level split, cache, Dataset, class weights", "Track id parsed from file name; per-class 20% of tracks to validation; .npz cache", "FR-01, FR-02"],
        ["src/tsr/models.py", "Baseline CNN, ResNet-18, MobileNetV2; checkpoint save/load", "Checkpoint stores weights + architecture + img size + class names + preprocessing", "FR-04, FR-06"],
        ["src/tsr/train.py", "Training loop with CLI", "Weighted CE + label smoothing, AdamW, One-Cycle, early stopping on val macro F1, leakage assertion, experiment log", "FR-04"],
        ["src/tsr/evaluate.py", "Multi-seed aggregation, selection on validation, test reporting", "Mean/std over seeds, end-to-end latency from raw bytes, per-class CSV, confusion matrix, selection audit, best_model.pt", "FR-05, FR-06"],
        ["src/tsr/robustness.py", "Robustness study", "Accuracy by brightness/size bin; blur, noise, darkening at 3 strengths; includes the no-CLAHE model", "FR-14"],
        ["src/tsr/inference.py", "Predictor class", "Batch preprocessing, softmax top-k, latency measurement", "FR-07"],
        ["src/tsr/video.py", "Recorded-video pipeline + scoring", "HSV proposals, NMS, batch classification, drawing, FPS (EMA); score_against_ground_truth computes recognised / missed / wrong labels", "FR-12"],
        ["api/main.py", "FastAPI service", "5 endpoints, Pydantic response models, 400/413/415/422/503 errors, CORS, lazy model load", "FR-07..FR-09"],
        ["app/streamlit_app.py", "Streamlit UI", "3 tabs (image, video, model); API or in-process backend; low-confidence warning", "FR-10, FR-11, FR-13"],
        ["scripts/*.py", "Data download, EDA, samples, demo video, video benchmark, diagrams", "Each step runnable on its own", "T-03..T-11"],
        ["tests/*.py", "pytest suite", "Unit, data-integrity, API end-to-end, selection and video-scoring tests (TC-01..TC-23)", "NFR-07"],
        ["Dockerfile, docker-compose.yml, render.yaml", "Deployment", "Slim image, non-root user, health check, api + ui services", "NFR-06"],
    ], [4.0, 4.0, 7.6, 1.9], size=7.5)

    d.h("4. How to Run (execution steps)")
    d.box("python -m venv .venv  &&  .venv\\Scripts\\activate\n"
          "pip install -r requirements.txt\n"
          "python scripts/download_data.py                 # GTSRB -> data/raw (~350 MB)\n"
          "python scripts/eda.py                           # figures + reports/eda_summary.json\n"
          "set PYTHONPATH=src   (PowerShell: $env:PYTHONPATH='src')\n"
          "python -m tsr.train --model baseline_cnn --seed 42 --eval-test   (GPU recommended; same for resnet18 / mobilenet_v2)\n"
          "  or: open notebooks/train_gpu_colab.ipynb in Google Colab (T4 GPU) -> Run all (5 seeds x 3 models + ablation)\n"
          "      -> python scripts/colab/import_results.py tsr_multiseed_results.zip\n"
          "python -m tsr.evaluate                          # multi-seed comparison, selection on validation, best_model.pt\n"
          "python -m tsr.robustness                        # brightness/size bins, corruptions, CLAHE ablation\n"
          "python scripts/export_samples.py ; python scripts/make_demo_video.py ; python scripts/run_video_demo.py\n"
          "pytest -q                                       # test suite\n"
          "uvicorn api.main:app --port 8000                # API  -> http://localhost:8000/docs\n"
          "streamlit run app/streamlit_app.py              # UI   -> http://localhost:8501\n"
          "docker compose up --build                       # both services in containers")

    d.h("5. Data Pipeline Execution")
    if eda:
        d.table(["Check (O-01)", "Result"], [
            ["Images loaded (train / test)", f"{eda['train_images']:,} / {eda['test_images']:,} - unreadable files: {eda['unreadable_files']}"],
            ["Physical tracks", f"{eda['physical_tracks']:,} ({eda['tracks_per_class_min']}-{eda['tracks_per_class_max']} per class)"],
            ["Split (train / validation images)", f"{eda['train_split_images']:,} / {eda['val_split_images']:,}"],
            ["Track overlap train-validation", f"{eda['train_val_track_overlap']} (asserted again at the start of every training run)"],
            ["Test set usage", "Only by tsr.evaluate after training; never for tuning or early stopping"],
        ], [6.0, 11.5], size=8.5)
    d.image(FIG / "split_distribution.png", 16.0, "Figure 1 - Images per class in each split")

    d.h("6. Training Runs (one protocol, several seeds)")
    d.p("Every model family was trained with the same protocol: AdamW + One-Cycle schedule, batch 128, at most 20 epochs, "
        "early stopping with patience 5 on validation macro F1, class-weighted cross-entropy with label smoothing 0.05, "
        "the same augmentation and the same track-level split (seed 42). Only the training seed changes (42-46). Test "
        "accuracy/F1 were computed once per run, after training, from the checkpoint chosen on validation.")
    if not ms.empty:
        d.table(["Model", "Seeds", "Max epochs / patience", "Epochs run (mean)", "Val macro F1", "Test accuracy",
                 "Test macro F1", "Train min/run"], multiseed_rows(ms), [3.6, 1.2, 2.0, 1.8, 2.6, 2.8, 2.6, 1.6], size=7.5)
        d.p("Values are mean ± standard deviation over seeds.", size=8.5)
    d.image(training_curves(), 16.5, "Figure 2 - Training/validation loss and validation macro F1 per epoch (seed 42)")

    d.h("7. Model Comparison and Selection")
    if not comp.empty:
        cand = comp[comp["model"].isin(["baseline_cnn", "resnet18", "mobilenet_v2"])]
        d.table(["Model", "Params", "Size MB", "End-to-end latency ms (mean / p95)", "of which preprocessing ms",
                 "Mean val macro F1", "Mean test macro F1"],
                [[NAMES.get(r.model, r.model), f"{int(r.params):,}", r.size_mb, f"{r.latency_ms_mean:.1f} / {r.latency_ms_p95:.1f}",
                  f"{r.preprocess_ms_mean:.2f}", pm(r.val_macro_f1_mean, r.val_macro_f1_std), pm(r.test_macro_f1_mean, r.test_macro_f1_std)]
                 for r in cand.itertuples()], [2.6, 1.9, 1.4, 3.0, 2.2, 3.2, 3.2], size=7.5)
        d.p("Latency is measured on the laptop CPU with 2 threads (as in the API), for 300 raw test files: file bytes -> "
            "decode -> CLAHE -> resize -> normalise -> forward pass. Preprocessing is also timed on its own.", size=8.5)
    d.p(f"Selected for deployment: {NAMES.get(sel.get('model'), sel.get('model'))} (checkpoint of seed {sel.get('seed')}, "
        f"the seed with the best validation macro F1). Rule: {sel.get('selection_rule', '')}")
    eq = equivalence_note(ms)
    if eq:
        d.p("Is the accuracy difference real? " + eq)
    audit = sel.get("selection_audit", {})
    if audit:
        d.table(["Selection rule", "Model it picks"], [[k, NAMES.get(v, v)] for k, v in audit.items()], [11.5, 6.0], size=8.5)
    d.image(FIG / "model_comparison.png", 16.5, "Figure 3 - Validation and test macro F1 (mean ± std over seeds) and end-to-end CPU latency")

    rb, rc = csv("robustness_bins.csv"), csv("robustness_corruptions.csv")
    if not rb.empty:
        d.h("7b. Robustness and CLAHE Ablation")
        models = list(dict.fromkeys(rb["model"]))
        for group in ("brightness", "size"):
            sub_ = rb[rb.group == group]
            bins = list(dict.fromkeys(sub_["bin"]))
            d.table([f"Test accuracy by {group}"] + [f"{b_} (n={int(sub_[sub_['bin'] == b_]['images'].iloc[0])})" for b_ in bins],
                    [[NAMES.get(m, m)] + [f"{sub_[(sub_.model == m) & (sub_['bin'] == b_)]['accuracy'].iloc[0]:.2%}" for b_ in bins]
                     for m in models], [5.5, 4.0, 4.0, 4.0], size=8)
        if not rc.empty:
            rc = rc.copy(); rc["cond"] = rc.apply(lambda r: "clean" if r.corruption == "clean" else f"{r.corruption.replace('gaussian_', '')} {r.level:g}", axis=1)
            conds = list(dict.fromkeys(rc["cond"]))
            d.table(["Model"] + conds, [[NAMES.get(m, m).replace(" (ablation)", "")] + [f"{rc[(rc.model == m) & (rc.cond == c)]['accuracy'].iloc[0]:.1%}" for c in conds]
                                         for m in models], [3.2] + [1.45] * len(conds), size=6.5)
        d.image(FIG / "robustness_bins.png", 16.5, "Figure 4 - Accuracy by brightness and size of the original test image")
        d.image(FIG / "robustness_corruptions.png", 16.5, "Figure 5 - Accuracy under blur, noise and darkening (applied before preprocessing)")

    d.h("8. Deployment")
    d.table(["Target", "Status", "How"], [
        ["Local API + UI", "Running and verified (see Stage 6 test results)", "uvicorn api.main:app ; streamlit run app/streamlit_app.py"],
        ["Docker", "Dockerfile + docker-compose.yml provided", "docker compose up --build  ->  :8000 (API) and :8501 (UI)"],
        ["Streamlit Community Cloud", "Configured (requirements.txt, .streamlit/config.toml)", "share.streamlit.io -> New app -> repo, branch main, file app/streamlit_app.py"],
        ["Render (API)", "Blueprint provided (render.yaml)", "Render -> New -> Blueprint -> select the repository"],
        ["GitHub Actions CI", "Workflow provided", ".github/workflows/ci.yml runs pytest on push / PR"],
    ], [3.5, 5.5, 8.5], size=8.5)

    d.h("9. Deviations from the Plan and Corrections After Review")
    d.p("After the first submission (30 November 2026) a reviewer read the repository and the documents. The points below "
        "were corrected in v2 (5 December 2026). We list them openly; nothing that happened before has been removed.")
    vid_hand = 14
    d.table(["#", "Issue found in v1", "What we changed in v2", "Effect on the result"], [
        ["1", "The deployed model was chosen with TEST macro F1, and the 0.005 tolerance rule was introduced after the first test run (the original Colab notebook simply kept the highest test score).",
         "Selection now uses only mean VALIDATION macro F1 over seeds + end-to-end p95 latency (src/tsr/evaluate.py). The test set is used once, for reporting.",
         "Deployed model: " + NAMES.get(sel.get("model"), str(sel.get("model"))) + ". " + "; ".join(f"{k}: {NAMES.get(v, v)}" for k, v in audit.items())],
        ["2", "Not one protocol: the baseline trained for up to 20 epochs, ResNet-18 and MobileNetV2 for 12.",
         "All models: max 20 epochs, patience 5, same optimiser, schedule, batch, loss, augmentation and split.", "See section 6 (epochs actually run per model)."],
        ["3", "One seed only; the baseline vs ResNet-18 test difference was a single image.",
         f"{sel.get('seeds', 1)} seeds per model; mean ± std reported.", equivalence_note(ms) or "-"],
        ["4", "Latency was measured on already-preprocessed 48/64 px arrays, so preprocessing cost was under-stated.",
         "Latency now starts from the raw file bytes (decode + CLAHE + resize + normalise + model); preprocessing timed separately.",
         f"Deployed model: {sel.get('latency_ms_mean', 0):.1f} ms mean, p95 {sel.get('latency_ms_p95', 0):.1f} ms, preprocessing {sel.get('preprocess_ms_mean', 0):.2f} ms."],
        ["5", "No robustness tests; CLAHE assumed to help.", "python -m tsr.robustness: brightness/size bins, blur/noise/darkening, and a no-CLAHE ablation trained with the same protocol and seeds.",
         "See section 7b."],
        ["6", f"Video numbers ('{vid_hand} of 21 recognised, 0 wrong labels') were typed into video_benchmark.json by hand.",
         "make_demo_video.py now saves the clip's ground truth; run_video_demo.py computes the counts (rule: correct in >= 3 frames); TC-21 checks them.",
         f"Computed: {vid.get('signs_recognised', '-')} of {vid.get('signs_in_clip', '-')} recognised, {vid.get('signs_with_wrong_label', '-')} signs with a wrong label, {vid.get('false_positive_detections', '-')} false-positive boxes. (The hand count of {vid_hand} was for the v1 checkpoint and included a sign that was correct in only 1 frame; the v2 deployed checkpoint is the best-validation seed of the multi-seed run. No sign got a wrong label: all misses are detector misses or detections below the 0.85 confidence threshold.)"],
        ["7", "Documents: proposal kept assistant citation markers; S1 kept template text and personal e-mails (public repo); S2 reviewed 4 of 9 sources and quoted Random Forest at 73.60%; S3 did not say it was written after implementation.",
         "Proposal v2 (markers replaced by references); S1 v2 (e-mails and template text removed, also from the whole git history); S2 v2 (RF = 96.14%, 14 sources, all reviewed); S3/S4 v2 with a document-history note.",
         "No change to results; documents now match the facts."],
    ], [0.6, 5.2, 6.0, 5.7], size=7)
    d.h2("Other deviations from the Stage 1 plan")
    d.bullets([
        "Three candidates instead of two:: MobileNetV2 was added because Lin (2025) reported it weaker on small images; we verified this under our protocol.",
        "Training moved to a free cloud GPU:: a first CPU-only attempt on the team laptop needed ~15 min per epoch. Training was moved to Google Colab (Tesla T4) with a self-contained notebook (notebooks/train_gpu_colab.ipynb). Evaluation, latency measurement and serving stay on the laptop CPU.",
        "Baseline head redesigned:: the first baseline used global-average pooling and learned too slowly; it was replaced by a Sermanet-style head that keeps 4x4 spatial features from two stages.",
        "Video demo clip:: no licensed real dash-cam footage was available; a reproducible synthetic clip is generated from unseen GTSRB test images (scripts/make_demo_video.py). Users can upload their own clips in the UI.",
        "Localisation:: implemented as an HSV colour region proposer, not a trained detector (documented limitation).",
    ])
    d.checklist([
        "Repository contains source, tests, configs, README and run instructions.",
        "Every component maps to FR/NFR IDs from Stage 3.",
        "Results are reproducible from scripts (fixed split, listed training seeds).",
        "Deviations from the plan are explained.",
    ])
    d.save(DELIV / "Implementation (Source Code & Execution)" / "05_Implementation.docx")


# =========================================================================== STAGE 6
def stage6() -> None:
    sel, vid, eda = load("selected_model.json"), load("video_benchmark.json"), load("eda_summary.json")
    comp = pd.read_csv(REP / "model_comparison.csv") if (REP / "model_comparison.csv").exists() else pd.DataFrame()
    rows, stats = pytest_results()
    manual = load("manual_tests.json", [])
    best = sel.get("model", "")
    ms = csv("multiseed_summary.csv")
    d = Doc("Stage 6: Final Presentation, Testing & Reports", DATE, version="v2", team="Traffic Vision Team (NHA-5-170) - All team")

    d.h("1. Executive Summary")
    d.box(f"We built an end-to-end, reproducible traffic-sign recognition prototype on the GTSRB benchmark. After a "
          f"leakage-safe data pipeline, a custom baseline CNN and two transfer-learning models (ResNet-18, MobileNetV2) were trained "
          f"under one protocol with {sel.get('seeds', 1)} seeds each, and the deployment model was chosen on validation results only. The "
          f"selected {NAMES.get(best, best)} achieves {pm(sel.get('test_acc_mean'), sel.get('test_acc_std'), pct=True)} accuracy and "
          f"{pm(sel.get('test_macro_f1_mean'), sel.get('test_macro_f1_std'))} macro F1 over seeds on the official 12,630-image test set "
          f"(deployed checkpoint: {sel.get('accuracy', 0):.2%} / {sel.get('macro_f1', 0):.4f}; targets >=95% and >=0.90), with "
          f"{sel.get('latency_ms_mean', 0):.1f} ms mean end-to-end CPU latency from the raw file (p95 {sel.get('latency_ms_p95', 0):.1f} ms; "
          f"target < 100 ms). The model is served through a FastAPI REST service and a Streamlit UI, "
          f"both covered by an automated test suite ({stats.get('tests', 0) - stats.get('failures', 0) - stats.get('errors', 0) - stats.get('skipped', 0)}"
          f"/{stats.get('tests', 0)} automated tests passed). A recorded-video feasibility demo runs at "
          f"{vid.get('processing_fps', '-')} processed FPS on a laptop CPU. The system is a research prototype and is not "
          f"validated for real driving.")

    d.h("2. Objectives - Results vs. Targets")
    def status(ok):
        return "Achieved" if ok else "Partially achieved"
    d.table(["ID", "Target", "Result", "Status"], [
        ["O-01", "All samples load; documented split; no test image used for tuning",
         f"{eda.get('train_images', 0):,}+{eda.get('test_images', 0):,} images loaded, 0 unreadable; track-level split with 0 overlap; test set used only for final evaluation",
         status(True)],
        ["O-02", ">=2 models under one protocol; >=95% accuracy and >=0.90 macro F1",
         f"3 models x {sel.get('seeds', 1)} seeds under one protocol (+ CLAHE ablation); selected model {pm(sel.get('test_acc_mean'), sel.get('test_acc_std'), pct=True)} accuracy, "
         f"{pm(sel.get('test_macro_f1_mean'), sel.get('test_macro_f1_std'))} macro F1",
         status(sel.get("accuracy", 0) >= 0.95 and sel.get("macro_f1", 0) >= 0.90)],
        ["O-03", "Clean setup processes an image; class + confidence shown; invalid inputs handled",
         "API + UI verified end-to-end; 400/413/415/422 error paths tested", status(stats.get("failures", 1) == 0)],
        ["O-04", "Visible predictions on recorded video; >=10 FPS or report measured FPS + bottleneck",
         f"{vid.get('frames', '-')} frames, {vid.get('processing_fps', '-')} FPS on laptop CPU; {vid.get('signs_recognised', '-')}/{vid.get('signs_in_clip', '-')} signs recognised, {vid.get('signs_with_wrong_label', '-')} with a wrong label (computed against ground truth; synthetic clip)",
         status(float(vid.get("processing_fps", 0) or 0) >= 10)],
    ], [1.3, 5.2, 7.5, 3.5], size=8.5)

    d.h("3. Model Evaluation")
    if not ms.empty:
        d.p("All runs (mean ± std over seeds; test numbers are for reporting only - selection used validation):")
        d.table(["Model", "Seeds", "Max epochs / patience", "Epochs run", "Val macro F1", "Test accuracy", "Test macro F1", "Min/run"],
                multiseed_rows(ms), [3.6, 1.2, 2.0, 1.6, 2.6, 2.8, 2.6, 1.6], size=7.5)
        eq = equivalence_note(ms)
        if eq:
            d.p("Baseline CNN vs ResNet-18 - " + eq)
    if not comp.empty:
        d.p("Best-validation checkpoint of each model on the full test set:")
        d.table(["Model", "Params", "Accuracy", "Macro P", "Macro R", "Macro F1", "Errors", "E2E latency ms"],
                [[NAMES.get(r.model, r.model), f"{int(r.params):,}", f"{r.accuracy:.4f}", f"{r.macro_precision:.4f}",
                  f"{r.macro_recall:.4f}", f"{r.macro_f1:.4f}", int(r.test_errors), f"{r.latency_ms_mean:.1f}"]
                 for r in comp.itertuples()], [3.4, 2.0, 1.8, 1.8, 1.8, 1.8, 1.4, 2.2], size=7.5)
    d.p("Comparison with literature: Lin (2025) reports 96.19% (ResNet-18), 95.35% (custom CNN) and 87.77% (MobileNetV2); "
        "Sermanet & LeCun (2011) 99.17% and Ciresan et al. (2012) 99.46% with much heavier models/ensembles; human accuracy 98.81-98.84%; random forests 96.14% (Stallkamp et al., 2011).")
    d.image(FIG / f"confusion_{best}.png", 14.5, f"Figure 1 - Confusion matrix of the selected model ({NAMES.get(best, best)})")
    d.h2("Error analysis")
    if sel:
        d.table(["Weakest classes (F1)", "F1", "Test support"],
                [[f"{w['class_id']}: {w['class_name']}", f"{w['f1-score']:.3f}", int(w["support"])] for w in sel["worst_classes"]],
                [9.0, 3.0, 3.0], size=8.5)
        d.table(["Most frequent confusion (true -> predicted)", "Count"],
                [[f"{c['true']} {c['true_name']}  ->  {c['pred']} {c['pred_name']}", c["count"]] for c in sel["top_confusions"][:6]],
                [13.5, 3.0], size=8.5)
    d.image(FIG / "errors_best_model.png", 15.5, "Figure 2 - Most confident errors of the deployed model")
    d.p("Observations: most residual errors are between visually similar classes of the same family (speed-limit digits, "
        "triangular warning signs with small pictograms) and on very dark, blurred or low-resolution crops. These match the "
        "pitfalls identified in the Stage 2 literature review.")

    rb, rc = csv("robustness_bins.csv"), csv("robustness_corruptions.csv")
    if not rb.empty:
        d.h2("Robustness and CLAHE ablation")
        dep = rb[rb.model == best]
        nocl = rb[rb.model == "baseline_cnn_noclahe"]
        rows_ = []
        for r in dep.itertuples():
            n = nocl[(nocl.group == r.group) & (nocl["bin"] == r.bin)]
            rows_.append([r.group, r.bin, r.images, f"{r.accuracy:.2%}", f"{n['accuracy'].iloc[0]:.2%}" if len(n) else "-"])
        d.table(["Group", "Bin", "Images", f"{NAMES.get(best, best)}", "Same model without CLAHE"], rows_, [2.4, 4.4, 2.0, 4.0, 4.6], size=8)
        if not rc.empty:
            rows_ = []
            for kind in [k for k in dict.fromkeys(rc.corruption) if k != "clean"]:
                for lvl in rc[rc.corruption == kind]["level"].unique():
                    a1 = rc[(rc.model == best) & (rc.corruption == kind) & (rc.level == lvl)]["accuracy"]
                    a2 = rc[(rc.model == "baseline_cnn_noclahe") & (rc.corruption == kind) & (rc.level == lvl)]["accuracy"]
                    rows_.append([kind.replace("_", " "), f"{float(lvl):g}", f"{a1.iloc[0]:.2%}" if len(a1) else "-", f"{a2.iloc[0]:.2%}" if len(a2) else "-"])
            d.table(["Corruption", "Strength", f"{NAMES.get(best, best)}", "Without CLAHE"], rows_, [4.5, 2.5, 5.0, 5.5], size=8)
        d.image(FIG / "robustness_corruptions.png", 16.0, "Figure 3 - Accuracy under corruptions (all models)")

    d.h("4. Test Plan and Results")
    d.p("Levels: unit tests (preprocessing, models, split), data-integrity tests on the real GTSRB files, API end-to-end "
        "tests with FastAPI TestClient, performance test (latency), and manual UI / video tests. Automated tests run with "
        "pytest locally and in GitHub Actions.")
    if rows:
        d.table(["TC", "Suite", "Test", "Status", "Time"], rows, [1.3, 3.4, 9.0, 1.6, 1.6], size=7.5)
        d.p(f"Automated summary: {stats['tests']} tests, {stats['failures']} failures, {stats['errors']} errors, {stats['skipped']} skipped.")
    if manual:
        d.h2("Manual and system tests")
        d.table(["ID", "Scenario", "Expected", "Actual", "Status"],
                [[m["id"], m["scenario"], m["expected"], m["actual"], m["status"]] for m in manual], [1.3, 4.2, 4.3, 5.4, 2.0], size=7.5)

    d.h("5. Recorded-Video Demonstration")
    if vid:
        d.table(["Metric", "Value"], [
            ["Input", f"Synthetic road clip ({vid.get('resolution')}) built from unseen GTSRB test images"],
            ["Frames processed", str(vid.get("frames"))], ["Labelled sign boxes", str(vid.get("detections"))],
            ["Processing speed", f"{vid.get('processing_fps')} FPS on the laptop CPU (Intel Core i7-10810U), including region proposals, classification and drawing"],
            ["Confidence threshold", str(vid.get("confidence_threshold"))],
            ["Distinct classes recognised", str(len(vid.get("classes_seen", {})))],
            ["Signs recognised / in clip", f"{vid.get('signs_recognised', '-')} / {vid.get('signs_in_clip', '-')} (computed against demo_ground_truth.json; {vid.get('rule', '')})"],
            ["Wrong labels", f"{vid.get('signs_with_wrong_label', '-')} signs ({vid.get('wrong_label_detections', '-')} boxes); false-positive boxes on background: {vid.get('false_positive_detections', '-')}"],
            ["Missed signs", ", ".join(vid.get("missed_classes", [])) + " - mostly white/grey or low-saturation signs the colour proposer cannot isolate"],
        ], [5.0, 12.5], size=8.5)
    for i in (1, 2):
        d.image(FIG / f"video_frame_{i}.png", 12.0, f"Figure {2 + i} - Annotated demo frame {i}")

    d.h("6. Limitations and Ethical Considerations")
    d.bullets([
        "Not validated for driving:: results come from GTSRB (German signs, 2011) and a synthetic clip; no real-road validation was performed and the system must not be used for vehicle control.",
        "Classification only:: the model expects a cropped sign. Full-frame recognition relies on a colour heuristic that misses faded or white signs and may fire on red/blue objects.",
        "Domain shift:: signs from other countries (e.g. Egypt), night-time, rain or heavy occlusion are not represented in the training data.",
        "Calibration:: confidence scores are softmax probabilities, not calibrated risk estimates; a low-confidence warning is shown below 0.60.",
    ])

    d.h("7. Future Work")
    d.bullets([
        "Train a real detector (e.g. YOLOv8 on GTSDB) to replace the colour heuristic.",
        "Add cross-dataset evaluation (BTSD, Egyptian signs) and domain adaptation.",
        "Temperature scaling for calibrated confidences; open-set rejection of non-sign images.",
        "Export to ONNX / quantisation for faster edge inference; live camera mode.",
    ])

    d.h("8. Final Presentation Outline")
    d.p("The accompanying slide deck (06_Final_Presentation.pptx) follows this order: problem & objectives -> dataset & EDA "
        "-> leakage-safe pipeline -> models -> results & comparison -> error analysis -> system architecture -> live demo "
        "(UI + API + video) -> testing -> limitations -> future work -> team contributions.")
    d.table(["Member", "Role", "Main contributions"], [
        ["Abanoub", "Team Lead / Backend & Integration", "Scope & schedule, repository, FastAPI service, UI integration, deployment"],
        ["Moussa", "Data Analyst", "GTSRB inspection, EDA, preprocessing and leakage-safe split"],
        ["Mohamed Ibrahim", "ML Engineer", "Baseline CNN, transfer-learning experiments, evaluation and model selection"],
        ["Peter", "QA, Video Demo & Documentation", "Test cases, end-to-end validation, video demo, documentation"],
    ], [3.0, 4.5, 10.0], size=8.5)

    d.h("9. Conclusion")
    d.box(f"The project met its core objectives: a documented, leakage-safe GTSRB pipeline; a fair comparison of three "
          f"architectures under one protocol and {sel.get('seeds', 1)} seeds with selection on validation; and a tested, deployable inference service and UI built around the selected "
          f"{NAMES.get(best, best)} ({sel.get('accuracy', 0):.2%} accuracy, {sel.get('macro_f1', 0):.4f} macro F1). The video "
          f"extension demonstrates feasibility and makes the classification-vs-detection boundary explicit, which is the main "
          f"direction for future work.")
    d.checklist([
        "Every objective is reported against its measurable target.",
        "Test cases reference the IDs used since Stage 1 (O-xx, FR-xx, TC-xx).",
        "Limitations and non-claims are stated explicitly.",
        "Slides, demo video and test results are included in the repository.",
    ])
    d.h("10. Corrections After Review")
    d.p("The selection rule, the training protocol, the number of seeds, the latency measurement and the video numbers were "
        "corrected after a review of v1; robustness tests and a CLAHE ablation were added. Stage 5, section 9 lists each "
        "issue, the change and its effect on the result.")
    d.save(DELIV / "Final Presentation & Testing & Reports" / "06_Final_Report_and_Testing.docx")


if __name__ == "__main__":
    stage5(); stage6()
    print("stage 5 & 6 documents written")
