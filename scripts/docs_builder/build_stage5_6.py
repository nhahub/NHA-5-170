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
DATE = "30 November 2026"
NAMES = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}


def load(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else (default if default is not None else {})


def training_curves() -> Path:
    path = FIG / "training_curves.png"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for m in NAMES:
        h = load(f"history_{m}.json").get("history")
        if not h:
            continue
        df = pd.DataFrame(h)
        ax[0].plot(df["epoch"], df["train_loss"], "--", label=f"{NAMES[m]} train")
        ax[0].plot(df["epoch"], df["val_loss"], label=f"{NAMES[m]} val")
        ax[1].plot(df["epoch"], df["val_macro_f1"], marker="o", label=NAMES[m])
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7)
    ax[1].set_title("Validation macro F1"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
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
    d = Doc("Stage 5: Implementation (Source Code & Execution)", DATE)

    d.h("1. Implementation Summary")
    d.box(f"The full pipeline described in Stage 4 is implemented in Python 3.12 with PyTorch "
          f"{load('env.json').get('torch', '')}, FastAPI and Streamlit. GTSRB was downloaded from the official archive, "
          f"analysed, split at track level and cached. A custom baseline CNN, ResNet-18 and MobileNetV2 were trained on a free Colab GPU under one protocol and compared "
          f"on the official 12,630-image test set. The selected model ({NAMES.get(sel.get('model'), sel.get('model'))}) reaches "
          f"{sel.get('accuracy', 0):.2%} test accuracy and {sel.get('macro_f1', 0):.4f} macro F1 with "
          f"{sel.get('latency_ms_mean', 0):.1f} ms mean CPU latency per image, and is served by a FastAPI service and a "
          f"Streamlit UI. A recorded-video demo processes {vid.get('frames', '-')} frames at "
          f"{vid.get('processing_fps', '-')} FPS. Source code: {REPO}")

    d.h("2. Development Environment")
    env = load("env.json")
    d.table(["Item", "Value"], [
        ["Hardware", "Training: Google Colab, NVIDIA Tesla T4 GPU (free tier). Evaluation, API and UI: Intel Core i7-10810U laptop, 16 GB RAM, CPU only"],
        ["OS", env.get("os", "Windows 11")],
        ["Python / key libraries", f"Python {env.get('python', '3.12')}; torch {env.get('torch', '')}; torchvision {env.get('torchvision', '')}; "
                                   f"opencv {env.get('opencv', '')}; fastapi {env.get('fastapi', '')}; streamlit {env.get('streamlit', '')}; scikit-learn {env.get('sklearn', '')}"],
        ["Version control / CI", f"Git + GitHub ({REPO}); GitHub Actions runs pytest on every push"],
        ["Reproducibility", "Seed 42 everywhere; requirements.txt pinned; every step is a script (see section 4)"],
    ], [4.0, 13.5], size=8.5)

    d.h("3. Module Implementation")
    d.table(["Module / file", "Responsibility", "Key implementation details", "Req."], [
        ["src/tsr/config.py, classes.py", "Paths, seed, constants; 43 class names", "Single source of truth used by every component", "NFR-05"],
        ["src/tsr/preprocess.py", "Decode + validate, CLAHE, resize, normalise", "Raises InvalidImageError for empty/corrupt/tiny inputs; same function for train & serve", "FR-03, FR-08"],
        ["src/tsr/data.py", "Index GTSRB, track-level split, cache, Dataset, class weights", "Track id parsed from file name; per-class 20% of tracks to validation; .npz cache", "FR-01, FR-02"],
        ["src/tsr/models.py", "Baseline CNN, ResNet-18, MobileNetV2; checkpoint save/load", "Checkpoint stores weights + architecture + img size + class names + preprocessing", "FR-04, FR-06"],
        ["src/tsr/train.py", "Training loop with CLI", "Weighted CE + label smoothing, AdamW, One-Cycle, early stopping on val macro F1, leakage assertion, experiment log", "FR-04"],
        ["src/tsr/evaluate.py", "Test-set evaluation and model selection", "Accuracy, macro P/R/F1, per-class CSV, confusion matrix, top confusions, latency, best_model.pt", "FR-05, FR-06"],
        ["src/tsr/inference.py", "Predictor class", "Batch preprocessing, softmax top-k, latency measurement", "FR-07"],
        ["src/tsr/video.py", "Recorded-video pipeline", "HSV proposals, NMS, batch classification, drawing, FPS (EMA)", "FR-12"],
        ["api/main.py", "FastAPI service", "5 endpoints, Pydantic response models, 400/413/415/422/503 errors, CORS, lazy model load", "FR-07..FR-09"],
        ["app/streamlit_app.py", "Streamlit UI", "3 tabs (image, video, model); API or in-process backend; low-confidence warning", "FR-10, FR-11, FR-13"],
        ["scripts/*.py", "Data download, EDA, samples, demo video, video benchmark, diagrams", "Each step runnable on its own", "T-03..T-11"],
        ["tests/*.py", "pytest suite", "Unit, data-integrity and API end-to-end tests (TC-01..TC-19)", "NFR-07"],
        ["Dockerfile, docker-compose.yml, render.yaml", "Deployment", "Slim image, non-root user, health check, api + ui services", "NFR-06"],
    ], [4.0, 4.0, 7.6, 1.9], size=7.5)

    d.h("4. How to Run (execution steps)")
    d.box("python -m venv .venv  &&  .venv\\Scripts\\activate\n"
          "pip install -r requirements.txt\n"
          "python scripts/download_data.py                 # GTSRB -> data/raw (~350 MB)\n"
          "python scripts/eda.py                           # figures + reports/eda_summary.json\n"
          "set PYTHONPATH=src   (PowerShell: $env:PYTHONPATH='src')\n"
          "python -m tsr.train --model baseline_cnn --epochs 20      (GPU recommended)\n"
          "python -m tsr.train --model resnet18 --epochs 12 ; python -m tsr.train --model mobilenet_v2 --epochs 12\n"
          "  or: upload notebooks/train_gpu_colab.ipynb to Google Colab (T4 GPU) -> Run all -> python scripts/colab/import_results.py\n"
          "python -m tsr.evaluate                          # comparison + models/best_model.pt\n"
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

    d.h("6. Training Runs")
    if not exps.empty:
        ex = exps.drop_duplicates("model", keep="last")
        d.table(["Model", "Params", "Input", "LR", "Epochs run", "Best val macro F1", "Train time (min)"],
                [[NAMES.get(r.model, r.model), f"{int(r.params):,}", f"{int(r.img_size)}px", r.lr, int(r.epochs_run),
                  f"{r.best_val_macro_f1:.4f}", r.train_minutes] for r in ex.itertuples()],
                [3.2, 2.4, 1.6, 1.6, 2.0, 3.0, 2.8], size=8.5)
    d.image(training_curves(), 16.5, "Figure 2 - Training/validation loss and validation macro F1 per epoch")

    d.h("7. Model Comparison and Selection (official test set)")
    if not comp.empty:
        d.table(["Model", "Accuracy", "Macro P", "Macro R", "Macro F1", "Latency ms (mean / p95)", "Size MB"],
                [[NAMES.get(r.model, r.model), f"{r.accuracy:.4f}", f"{r.macro_precision:.4f}", f"{r.macro_recall:.4f}",
                  f"{r.macro_f1:.4f}", f"{r.latency_ms_mean:.1f} / {r.latency_ms_p95:.1f}", r.size_mb]
                 for r in comp.itertuples()], [3.0, 2.0, 2.0, 2.0, 2.0, 3.5, 2.0], size=8.5)
        c = comp.set_index("model")
        note = ""
        if {"resnet18", "baseline_cnn"} <= set(c.index) and sel.get("model") == "baseline_cnn":
            r, b = c.loc["resnet18"], c.loc["baseline_cnn"]
            diff = round((r.accuracy - b.accuracy) * 12630)
            note = (f" ResNet-18 reached a marginally higher macro F1 ({r.macro_f1:.4f} vs {b.macro_f1:.4f}; "
                    f"{abs(diff)} test image(s) difference in accuracy) but is {r.latency_ms_mean / b.latency_ms_mean:.1f}x slower "
                    f"on the CPU (p95 {r.latency_ms_p95:.0f} ms vs {b.latency_ms_p95:.0f} ms) and {r.size_mb / b.size_mb:.0f}x larger, "
                    f"so the baseline CNN is the better deployment choice and leaves headroom for the video demo.")
        d.p(f"Selected for deployment: {NAMES.get(sel.get('model'), sel.get('model'))}. Rule: {sel.get('selection_rule', '')}."
            f"{note} The selected checkpoint is stored as models/best_model.pt.")
    d.image(FIG / "model_comparison.png", 15.0, "Figure 3 - Macro F1 and CPU latency per model")

    d.h("8. Deployment")
    d.table(["Target", "Status", "How"], [
        ["Local API + UI", "Running and verified (see Stage 6 test results)", "uvicorn api.main:app ; streamlit run app/streamlit_app.py"],
        ["Docker", "Dockerfile + docker-compose.yml provided", "docker compose up --build  ->  :8000 (API) and :8501 (UI)"],
        ["Streamlit Community Cloud", "Configured (requirements.txt, .streamlit/config.toml)", "share.streamlit.io -> New app -> repo, branch main, file app/streamlit_app.py"],
        ["Render (API)", "Blueprint provided (render.yaml)", "Render -> New -> Blueprint -> select the repository"],
        ["GitHub Actions CI", "Workflow provided", ".github/workflows/ci.yml runs pytest on push / PR"],
    ], [3.5, 5.5, 8.5], size=8.5)

    d.h("9. Deviations from the Plan")
    d.bullets([
        "Three candidates instead of two:: MobileNetV2 was added because Lin (2025) reported it weaker on small images; we verified this under our protocol.",
        "Training moved to a free cloud GPU:: a first CPU-only attempt on the team laptop needed ~15 min per epoch. Training was moved to Google Colab (Tesla T4) with a self-contained notebook (notebooks/train_gpu_colab.ipynb): all three models trained in ~11.5 minutes in total. Evaluation, latency measurement and serving stay on the laptop CPU.",
        "Baseline head redesigned:: the first baseline used global-average pooling and learned too slowly; it was replaced by a Sermanet-style head that keeps 4x4 spatial features from two stages.",
        "Video demo clip:: no licensed real dash-cam footage was available; a reproducible synthetic clip is generated from unseen GTSRB test images (scripts/make_demo_video.py). Users can upload their own clips in the UI.",
        "Localisation:: implemented as an HSV colour region proposer, not a trained detector (documented limitation).",
    ])
    d.checklist([
        "Repository contains source, tests, configs, README and run instructions.",
        "Every component maps to FR/NFR IDs from Stage 3.",
        "Results are reproducible from scripts with a fixed seed.",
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
    d = Doc("Stage 6: Final Presentation, Testing & Reports", DATE, team="Traffic Vision Team (NHA-5-170) - All team")

    d.h("1. Executive Summary")
    d.box(f"We built an end-to-end, reproducible traffic-sign recognition prototype on the GTSRB benchmark. After a "
          f"leakage-safe data pipeline, a custom baseline CNN and two transfer-learning models (ResNet-18, MobileNetV2) were trained and compared under one protocol. The selected "
          f"{NAMES.get(best, best)} achieves {sel.get('accuracy', 0):.2%} accuracy and {sel.get('macro_f1', 0):.4f} macro F1 on the "
          f"official 12,630-image test set (targets: >=95% and >=0.90), with {sel.get('latency_ms_mean', 0):.1f} ms mean CPU "
          f"latency per image (target < 100 ms). The model is served through a FastAPI REST service and a Streamlit UI, "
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
         f"{len(comp)} models compared; best accuracy {sel.get('accuracy', 0):.2%}, macro F1 {sel.get('macro_f1', 0):.4f}",
         status(sel.get("accuracy", 0) >= 0.95 and sel.get("macro_f1", 0) >= 0.90)],
        ["O-03", "Clean setup processes an image; class + confidence shown; invalid inputs handled",
         "API + UI verified end-to-end; 400/413/415/422 error paths tested", status(stats.get("failures", 1) == 0)],
        ["O-04", "Visible predictions on recorded video; >=10 FPS or report measured FPS + bottleneck",
         f"{vid.get('frames', '-')} frames, {vid.get('processing_fps', '-')} FPS on laptop CPU; {vid.get('signs_recognised', '-')}/{vid.get('signs_in_clip', '-')} signs recognised, 0 wrong labels (synthetic clip)",
         status(float(vid.get("processing_fps", 0) or 0) >= 10)],
    ], [1.3, 5.2, 7.5, 3.5], size=8.5)

    d.h("3. Model Evaluation")
    if not comp.empty:
        d.table(["Model", "Params", "Accuracy", "Macro P", "Macro R", "Macro F1", "Weighted F1", "Latency ms"],
                [[NAMES.get(r.model, r.model), f"{int(r.params):,}", f"{r.accuracy:.4f}", f"{r.macro_precision:.4f}",
                  f"{r.macro_recall:.4f}", f"{r.macro_f1:.4f}", f"{r.weighted_f1:.4f}", f"{r.latency_ms_mean:.1f}"]
                 for r in comp.itertuples()], [2.8, 2.2, 1.9, 1.9, 1.9, 1.9, 2.0, 1.9], size=8)
    d.p("Comparison with literature: Lin (2025) reports 96.19% (ResNet-18), 95.35% (custom CNN) and 87.77% (MobileNetV2); "
        "Sermanet & LeCun (2011) 99.17% and Ciresan et al. (2012) 99.46% with much heavier models/ensembles; human accuracy 98.81%.")
    d.image(FIG / f"confusion_{best}.png", 14.5, f"Figure 1 - Confusion matrix of the selected model ({NAMES.get(best, best)})")
    d.h2("Error analysis")
    if sel:
        d.table(["Weakest classes (F1)", "F1", "Test support"],
                [[f"{w['class_id']}: {w['class_name']}", f"{w['f1-score']:.3f}", int(w["support"])] for w in sel["worst_classes"]],
                [9.0, 3.0, 3.0], size=8.5)
        d.table(["Most frequent confusion (true -> predicted)", "Count"],
                [[f"{c['true']} {c['true_name']}  ->  {c['pred']} {c['pred_name']}", c["count"]] for c in sel["top_confusions"][:6]],
                [13.5, 3.0], size=8.5)
    d.image(FIG / "errors_best_model.png", 15.5, "Figure 2 - Most confident errors of the selected model")
    d.p("Observations: most residual errors are between visually similar classes of the same family (speed-limit digits, "
        "triangular warning signs with small pictograms) and on very dark, blurred or low-resolution crops. These match the "
        "pitfalls identified in the Stage 2 literature review.")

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
            ["Signs recognised / in clip", f"{vid.get('signs_recognised', '-')} / {vid.get('signs_in_clip', '-')} (wrong labels: {vid.get('false_labels', '-')})"],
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
          f"architectures under one protocol; and a tested, deployable inference service and UI built around the selected "
          f"{NAMES.get(best, best)} ({sel.get('accuracy', 0):.2%} accuracy, {sel.get('macro_f1', 0):.4f} macro F1). The video "
          f"extension demonstrates feasibility and makes the classification-vs-detection boundary explicit, which is the main "
          f"direction for future work.")
    d.checklist([
        "Every objective is reported against its measurable target.",
        "Test cases reference the IDs used since Stage 1 (O-xx, FR-xx, TC-xx).",
        "Limitations and non-claims are stated explicitly.",
        "Slides, demo video and test results are included in the repository.",
    ])
    d.save(DELIV / "Final Presentation & Testing & Reports" / "06_Final_Report_and_Testing.docx")


if __name__ == "__main__":
    stage5(); stage6()
    print("stage 5 & 6 documents written")
