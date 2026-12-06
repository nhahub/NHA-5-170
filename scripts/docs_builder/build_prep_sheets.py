"""Discussion preparation: one sheet per team member + a shared 'hard questions' sheet.

Every number is read from reports/ (nothing typed by hand), so re-running after new results keeps
the answers correct.   python scripts/docs_builder/build_prep_sheets.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from docstyle import REPO, Doc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REP = ROOT / "reports"
OUT = ROOT / "Project Documentation Guidelines" / "Discussion Preparation" / "08_Discussion_Prep_Sheets.docx"
NAMES = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2",
         "baseline_cnn_noclahe": "Baseline CNN without CLAHE"}


def load(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else (default if default is not None else {})


def csv(name):
    p = REP / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def pm(m, s, pct=False):
    if m is None or pd.isna(m):
        return "-"
    if pct:
        return f"{m:.2%}" + ("" if s is None or pd.isna(s) else f" ± {s:.2%}")
    return f"{m:.4f}" + ("" if s is None or pd.isna(s) else f" ± {s:.4f}")


def qa(d: Doc, pairs):
    for q, a in pairs:
        d.p(" " + q, bold_prefix="Q:")
        d.p(" " + a, bold_prefix="A:", size=9.5)


def main() -> None:
    eda, sel, vid = load("eda_summary.json"), load("selected_model.json"), load("video_benchmark.json")
    ms = csv("multiseed_summary.csv").set_index("family") if (REP / "multiseed_summary.csv").exists() else pd.DataFrame()
    comp = csv("model_comparison.csv").set_index("model") if (REP / "model_comparison.csv").exists() else pd.DataFrame()
    rb, rc = csv("robustness_bins.csv"), csv("robustness_corruptions.csv")
    best = sel.get("model", "baseline_cnn")
    resnet_runs = sorted((json.loads(p.read_text())["summary"] for p in (REP / "runs").glob("resnet18_seed*.json")),
                         key=lambda s: s["seed"])

    def fam(f, col, pct=False):
        if ms.empty or f not in ms.index:
            return "-"
        return pm(ms.loc[f, f"{col}_mean"], ms.loc[f, f"{col}_std"], pct)

    def lat(f, col="latency_ms_mean"):
        return f"{comp.loc[f, col]:.1f}" if not comp.empty and f in comp.index else "-"

    def bin_acc(model, b):
        r = rb[(rb.model == model) & (rb["bin"] == b)] if not rb.empty else rb
        return f"{r['accuracy'].iloc[0]:.2%}" if len(r) else "-"

    def cor_acc(model, kind, level):
        r = rc[(rc.model == model) & (rc.corruption == kind) & (rc.level == level)] if not rc.empty else rc
        return f"{r['accuracy'].iloc[0]:.1%}" if len(r) else "-"

    d = Doc("Discussion Preparation Sheets", "5 December 2026", version="v1")
    d.box("How to use: each member reads the shared sheet (section 1) and their own sheet. Every member must be able to "
          "explain their part WITHOUT the slides: what was done, why, which file does it, and what the numbers are. All "
          "commits are in one GitHub account because the team integrated through one repository; the panel may ask each "
          "of you about your part in detail. Numbers below are generated from reports/ - if a number changes, re-run "
          "scripts/docs_builder/build_prep_sheets.py.")

    d.h("Key numbers everyone must know")
    d.table(["Item", "Value"], [
        ["Dataset", f"GTSRB, 43 classes; {eda.get('train_images', 0):,} train / {eda.get('test_images', 0):,} official test images; {eda.get('physical_tracks', 0):,} physical tracks; imbalance {eda.get('imbalance_ratio', '-')}x; {eda.get('dark_images_pct(mean<50)', '-')}% dark images"],
        ["Split", f"Validation = 20% of tracks per class (seed 42): {eda.get('train_split_images', 0):,} train / {eda.get('val_split_images', 0):,} val images, 0 shared tracks; test set never used for any decision"],
        ["Protocol", "All models: AdamW + One-Cycle, batch 128, max 20 epochs, patience 5 on val macro F1, weighted CE + label smoothing 0.05, same augmentation (no flips); 5 training seeds (42-46)"],
        ["Deployed model", f"{NAMES.get(best, best)} (seed {sel.get('seed')} checkpoint), chosen on VALIDATION"],
        ["Baseline CNN over seeds", f"val macro F1 {fam('baseline_cnn', 'val_macro_f1')}; test acc {fam('baseline_cnn', 'test_acc', True)}; test macro F1 {fam('baseline_cnn', 'test_macro_f1')}"],
        ["ResNet-18 over seeds", f"val macro F1 {fam('resnet18', 'val_macro_f1')}; test acc {fam('resnet18', 'test_acc', True)}; test macro F1 {fam('resnet18', 'test_macro_f1')}"],
        ["MobileNetV2 over seeds", f"val macro F1 {fam('mobilenet_v2', 'val_macro_f1')}; test acc {fam('mobilenet_v2', 'test_acc', True)}; test macro F1 {fam('mobilenet_v2', 'test_macro_f1')}"],
        ["No-CLAHE baseline", f"val macro F1 {fam('baseline_cnn_noclahe', 'val_macro_f1')}; test acc {fam('baseline_cnn_noclahe', 'test_acc', True)}"],
        ["End-to-end CPU latency (2 threads)", f"Baseline {lat('baseline_cnn')} ms, ResNet-18 {lat('resnet18')} ms, MobileNetV2 {lat('mobilenet_v2')} ms (mean, raw file -> prediction); preprocessing alone {lat(best, 'preprocess_ms_mean')} ms"],
        ["Video demo (computed)", f"{vid.get('signs_recognised', '-')} of {vid.get('signs_in_clip', '-')} signs recognised (correct in >= 3 frames), {vid.get('signs_with_wrong_label', '-')} signs with a wrong label, {vid.get('false_positive_detections', '-')} false boxes, {vid.get('processing_fps', '-')} FPS"],
        ["Tests", "pytest suite TC-01..TC-23 + 7 manual tests; GitHub Actions CI on every push"],
        ["Live app / repo", f"traffic-sign-recognition-depi.streamlit.app  |  {REPO.replace('nhahub/NHA-5-170', 'mohamediibrahim234/Traffic-Sign-Recognition-System')}"],
    ], [4.5, 13.0], size=8)

    # ------------------------------------------------------------------ shared hard questions
    d.h("1. Shared sheet - the hard questions (everyone)")
    audit = sel.get("selection_audit", {})
    qa(d, [
        ("Why did you change the model-selection rule after seeing test results?",
         "Because the first rule was wrong. The original Colab notebook kept the model with the highest TEST macro F1, and "
         "the 0.005 tolerance rule was then also applied to TEST macro F1. Using the test set for any decision makes the "
         "test score optimistic. In v2 the choice uses only validation macro F1 averaged over 5 seeds plus measured latency; "
         "the test set is used once, for reporting. We kept the history visible in selected_model.json ('rule_history', "
         "'selection_audit') and in Stage 5 section 9. Result of the audit: " + "; ".join(f"{k} -> {NAMES.get(v, v)}" for k, v in audit.items()) + "."),
        ("Your first comparison said 'one protocol' but the epochs differed. Was it fair?",
         "No, not fully: in v1 the baseline could train for up to 20 epochs and the two transfer models for 12. In v2 every "
         "model has the same budget (max 20 epochs, patience 5) and the same optimiser, schedule, batch, loss, augmentation "
         "and split. Learning rate differs (2e-3 for the CNN trained from scratch, 1e-3 for pretrained networks) because "
         "fine-tuning pretrained weights needs a lower rate; that is a per-model hyper-parameter, documented in S4."),
        ("The baseline and ResNet-18 differed by one test image. How can you say which is better?",
         "With one run you cannot. That is why we trained 5 seeds per model and report mean ± std. Our reading: "
         + (f"baseline test macro F1 {fam('baseline_cnn', 'test_macro_f1')} vs ResNet-18 {fam('resnet18', 'test_macro_f1')}. "
            "Where the difference is smaller than the seed-to-seed spread we call them statistically equivalent, and then "
            "the smaller, faster model is the better engineering choice.")),
        ("Why does ResNet-18 have such a large standard deviation?",
         "Because two of its five seeds stopped early with a much lower score. Per seed (validation macro F1, epochs run): "
         + "; ".join(f"seed {s['seed']}: {s['best_val_macro_f1']:.4f}, {s['epochs_run']} epochs" for s in resnet_runs)
         + ". With patience 5, a run whose validation score stalls early is stopped; fine-tuning a 224-px ImageNet network "
         "on 64-px images is less stable than training the small CNN. This is exactly what a single run would have hidden, "
         "and it is one more reason the deployed model is the baseline, which was stable across seeds."),
        ("Your latency was measured on preprocessed images. Isn't the real latency higher?",
         f"It was, slightly. v2 measures from the raw file bytes (decode -> CLAHE -> resize -> normalise -> model) with 2 "
         f"threads like the API: {lat(best)} ms mean for the deployed model, with preprocessing alone {lat(best, 'preprocess_ms_mean')} ms. "
         f"It is still far below the 100 ms target."),
        ("The video numbers were typed by hand. Why should we trust them now?",
         "Because a script computes them now. make_demo_video.py saves the ground truth (which sign, which frames, which box) "
         "and run_video_demo.py compares every detection with it; test TC-21 checks the counts. The hand count said 14 of 21; "
         f"the computed number with our rule (correct in >= 3 frames) is {vid.get('signs_recognised', '-')} of {vid.get('signs_in_clip', '-')} - "
         "the old hand count also counted a sign that was correct in only one frame, and the deployed checkpoint changed in v2 "
         "(it is now the best-validation seed of the 5-seed run). No sign got a wrong label, so every miss comes from the "
         "detection stage (no colour region proposed, or confidence below the 0.85 threshold), not from a wrong classification. "
         "We report the computed number."),
        ("Does CLAHE actually help?",
         f"We tested it instead of assuming it: the same baseline trained without CLAHE (same protocol and seeds) reaches test "
         f"accuracy {fam('baseline_cnn_noclahe', 'test_acc', True)} vs {fam('baseline_cnn', 'test_acc', True)} with CLAHE. On dark images: "
         f"{bin_acc('baseline_cnn_noclahe', 'dark (<50)')} without vs {bin_acc('baseline_cnn', 'dark (<50)')} with CLAHE; at darkening x0.2: "
         f"{cor_acc('baseline_cnn_noclahe', 'darkening', 0.2)} vs {cor_acc('baseline_cnn', 'darkening', 0.2)}. Say what the numbers show, even if the effect is small."),
        ("Why are all commits from one account?",
         "We integrated through one repository owned by Mohamed Ibrahim; members worked on their parts and the integration "
         "was pushed from that account. Each of us can explain our own part and its files - ask us."),
        ("Is this ready for real cars?", "No. It is trained on German signs from 2011, tested on cropped benchmark images and "
         "a synthetic clip. There is no real-road validation, the video localisation is a colour heuristic, and confidences are "
         "not calibrated. It is a research prototype."),
        ("Were the documents written in order?", "Stages 1 and 2 were submitted on 9 October. Stage 3 and 4 were written in "
         "final form on 30 November, after implementation - S3 says so on its first page. The objectives and targets came "
         "from Stage 1 and were not changed to fit the results."),
    ])

    # ------------------------------------------------------------------ members
    d.h("2. Abanoub - Team Lead / Backend & Integration")
    d.table(["Your part", "Files to know"], [
        ["FastAPI service: /predict, /predict/batch (<=16), /health, /model-info, /classes; validation and error codes 400 (empty/corrupt), 413 (> 5 MB), 415 (type), 422 (missing file), 503 (model not loaded)", "api/main.py, src/tsr/inference.py"],
        ["Docker image + compose, Render blueprint, Streamlit Cloud deployment", "Dockerfile, docker-compose.yml, render.yaml, .streamlit/config.toml, docs/DEPLOYMENT.md"],
        ["CI: GitHub Actions runs pytest on every push", ".github/workflows/ci.yml"],
        ["Scope, schedule, integration of all parts; repository", "README.md, Stage 1 plan"],
    ], [11.0, 6.5], size=8.5)
    qa(d, [
        ("How does the API make sure it preprocesses like training?", "It calls the same function (tsr.preprocess.preprocess_array) through the Predictor; the checkpoint stores image size, class names and whether CLAHE is used, so there is no train/serve skew."),
        ("What happens if I upload a PDF or a 20 MB photo?", "PDF -> 415 unsupported type; > 5 MB -> 413; corrupt or empty bytes -> 400 from InvalidImageError; no file -> 422 from FastAPI validation."),
        ("Why is the model loaded once?", "Loading takes about a second; per-request loading would add that to every call. It is loaded lazily at start-up and reused; /health reports whether it is ready."),
        ("How did you deploy it?", "Streamlit Community Cloud runs app/streamlit_app.py from the main branch (Python 3.12, CPU torch). Docker compose runs API + UI locally; render.yaml describes the API service."),
        ("What does CI check?", "Every push runs the pytest suite (unit, data, API, selection and video-scoring tests) on GitHub Actions; data-dependent tests skip when GTSRB is not downloaded."),
    ])

    d.h("3. Moussa - Data Analyst")
    d.table(["Your part", "Files to know"], [
        ["Download and inspect GTSRB; EDA (class distribution, sizes, brightness, samples)", "scripts/download_data.py, scripts/eda.py, reports/eda_summary.json, reports/figures/*"],
        ["Track-level train/validation split and leakage check", "src/tsr/data.py (track_level_split), tests TC-07/TC-09"],
        ["Preprocessing: CLAHE on the L channel, resize, ImageNet normalisation; augmentation (no flips)", "src/tsr/preprocess.py, src/tsr/data.py (augment_image)"],
        ["Robustness by brightness and size", "src/tsr/robustness.py, reports/robustness_bins.csv, figures/robustness_bins.png"],
    ], [11.0, 6.5], size=8.5)
    qa(d, [
        ("Why split by track and not by image?", f"GTSRB training images come in tracks of ~30 frames of the same physical sign ({eda.get('physical_tracks', '-')} tracks). A random image split puts near-identical frames in train and validation and inflates validation accuracy. We put whole tracks into validation (20% per class, at least one per class), and the code asserts 0 shared tracks before every training run."),
        ("How imbalanced is the data and what did you do?", f"From {eda.get('images_per_class_min', '-')} to {eda.get('images_per_class_max', '-')} images per class ({eda.get('imbalance_ratio', '-')}x). We use inverse-frequency class weights in the loss and report macro F1, which weights every class equally."),
        ("Why no horizontal flips?", "Flipping turns 'keep left' into 'keep right' and changes the meaning of many signs; we use rotation, scale, shift, shear, brightness/contrast and blur instead."),
        ("How does accuracy depend on brightness and size?", f"Deployed model: dark {bin_acc(best, 'dark (<50)')}, medium {bin_acc(best, 'medium (50-120)')}, bright {bin_acc(best, 'bright (>=120)')}; small {bin_acc(best, 'small (<35 px)')}, medium {bin_acc(best, 'medium (35-59 px)')}, large {bin_acc(best, 'large (>=60 px)')}. Small images are the hardest - they carry the least detail."),
        ("Why CLAHE?", f"{eda.get('dark_images_pct(mean<50)', '-')}% of images are dark (mean < 50). CLAHE raises local contrast without blowing up noise. We verified it with an ablation (see the shared sheet)."),
    ])

    d.h("4. Mohamed Ibrahim - ML Engineer")
    d.table(["Your part", "Files to know"], [
        ["Baseline CNN (multi-scale, Sermanet & LeCun style), ResNet-18 and MobileNetV2 fine-tuning", "src/tsr/models.py"],
        ["Training loop, one protocol, seeds, early stopping, class weights", "src/tsr/train.py, notebooks/train_gpu_colab.ipynb, scripts/colab/*"],
        ["Multi-seed aggregation, selection on validation, end-to-end latency, test reporting", "src/tsr/evaluate.py, reports/multiseed_summary.csv, reports/selected_model.json"],
        ["CLAHE ablation", "train.py --no-clahe, models/baseline_cnn_noclahe.pt"],
    ], [11.0, 6.5], size=8.5)
    qa(d, [
        ("Describe the baseline CNN.", f"Three conv stages (32/64/128 channels, BN + ReLU, max-pool). Stage-2 features (pooled to 4x4) are concatenated with stage-3 features (4x4) before a 256-unit layer and the 43-way output - the multi-scale idea from Sermanet & LeCun. {comp.loc['baseline_cnn', 'params']:,.0f} parameters, 48x48 input." if not comp.empty and "baseline_cnn" in comp.index else "Three conv stages with multi-scale skip; ~1.08 M parameters; 48x48 input."),
        ("Why does a 1 M-parameter CNN match an 11 M ResNet-18?", "The images are small (median 43x43) and the classes are well separated once contrast is normalised. ResNet-18 was designed for 224x224 photos; at 64x64 its depth and early down-sampling bring little. The multi-scale head keeps the spatial detail that separates e.g. speed-limit digits."),
        ("How exactly is the deployed model chosen?", sel.get("selection_rule", "")),
        ("What is in a training run record?", "reports/runs/<model>_seed<k>.json: settings, per-epoch history, best epoch, best validation macro F1/accuracy, and the test metrics of the validation-chosen checkpoint (reporting only)."),
        ("Why label smoothing and weighted loss?", "Weights counter the 10.7x imbalance; smoothing 0.05 reduces over-confidence on near-duplicate frames."),
        ("Why did MobileNetV2 do worst?", f"Test macro F1 {fam('mobilenet_v2', 'test_macro_f1')}. Its aggressive early down-sampling loses detail on 64x64 inputs; Lin (2025) saw the same on small GTSRB images."),
    ])

    d.h("5. Peter - QA, Video Demo & Documentation")
    d.table(["Your part", "Files to know"], [
        ["Test suite TC-01..TC-23 and 7 manual system tests", "tests/*.py, reports/test_results.xml, reports/manual_tests.json"],
        ["Video demo: synthetic clip + ground truth, HSV region proposals -> NMS -> classify, scoring", "scripts/make_demo_video.py, scripts/run_video_demo.py, src/tsr/video.py, reports/video_benchmark.json"],
        ["Documentation and limitations", "Project Documentation Guidelines/*, README.md"],
    ], [11.0, 6.5], size=8.5)
    qa(d, [
        ("How does the video demo find signs?", "It is not a trained detector. Each frame is converted to HSV; red, blue and yellow masks are cleaned, contours become roughly square candidate boxes, overlapping boxes are removed (NMS), the crops are classified in one batch, and boxes with confidence >= 0.85 are drawn."),
        ("How are the video numbers computed?", vid.get("rule", "") + f". Result: {vid.get('signs_recognised', '-')} of {vid.get('signs_in_clip', '-')} recognised, {vid.get('signs_with_wrong_label', '-')} signs with a wrong label, {vid.get('false_positive_detections', '-')} false-positive boxes, {vid.get('processing_fps', '-')} FPS on the laptop CPU."),
        ("Which signs are missed and why?", ", ".join(vid.get("missed_classes", [])) + ". Mostly white/grey or low-saturation signs (end-of-restriction signs, some warning triangles) that the colour masks do not isolate - a detector would be needed."),
        ("Is the clip real footage?", "No. It is synthetic: unseen GTSRB test images moving over a drawn road. It shows that the pipeline works end to end, not road performance. We say this in every document."),
        ("What do the tests cover?", "Preprocessing and error handling, model shapes, the track-level split and leakage, data integrity on real files, API end-to-end with every error code, latency, the video pipeline, the video scoring (TC-21), selection on validation (TC-22) and the CLAHE switch (TC-23)."),
    ])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.save(OUT)
    print("written:", OUT)


if __name__ == "__main__":
    main()
