"""Generate Stage 3 (Requirements Gathering) and Stage 4 (System Analysis & Design) documents."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from docstyle import REPO, Doc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
DELIV = ROOT / "Project Documentation Guidelines"
FIG = ROOT / "reports" / "figures"
DIA = ROOT / "docs" / "diagrams"
DATE = "30 November 2026 (v1)  |  revised 5 December 2026 (v2)"


def load(name: str, default=None):
    p = ROOT / "reports" / name
    return json.loads(p.read_text()) if p.exists() else (default or {})


# =========================================================================== STAGE 3
def stage3() -> None:
    d = Doc("Stage 3: Requirements Gathering", DATE, version="v2")

    d.h("Document history - please read first")
    d.box("This document was due on 16 October 2026 but was written down in its final form on 30 November 2026, AFTER "
          "the system had been implemented. We state this openly. What came before implementation: the objectives and "
          "targets (O-01..O-04, >= 95% accuracy, >= 0.90 macro F1, < 100 ms, >= 10 FPS) from the Stage 1 plan, the scope, "
          "and the decisions from the Stage 2 literature review. What was written with knowledge of the implementation: "
          "the detailed wording of the requirements (exact endpoints, error codes, file names) and the test-case links. "
          "No target was lowered to match a result.\n"
          "v2 (5 December 2026) changes: FR-06 now selects the deployment model on VALIDATION results averaged over "
          "several training seeds (v1 used TEST macro F1 - a reviewer correctly pointed out that this uses the test set "
          "for a decision); NFR-05 now requires several seeds; FR-12 now requires the video numbers to be computed "
          "against the clip's ground truth; FR-14 (robustness study) was added.")

    d.h("1. Problem Statement")
    d.box("Drivers and driver-assistance prototypes need to recognise traffic signs reliably, but commercial ADAS "
          "recognition stacks are closed and tied to proprietary hardware, and academic GTSRB models are usually "
          "published as offline scores without a usable service. The project must deliver an open, reproducible "
          "prototype that (1) classifies a cropped traffic-sign image into one of the 43 GTSRB classes with a "
          "confidence score, (2) exposes the model through a REST API and a simple web UI, and (3) demonstrates "
          "feasibility on a recorded video while stating clearly that it is not validated for real driving.")

    d.h("2. Stakeholders and Users")
    d.table(["Stakeholder", "Role / interest", "Main needs"], [
        ["DEPI instructor / evaluator", "Grades every stage; approves scope", "Traceable requirements, measurable targets, reproducible results, working demo"],
        ["Project team (4 members)", "Builds and maintains the system", "Clear acceptance criteria, task ownership, stable API contract"],
        ["Demo user (non-technical)", "Uses the Streamlit UI during the presentation", "Upload an image or video and understand the prediction and its confidence"],
        ["Developer / client application", "Integrates through the REST API", "Documented endpoints, JSON schema, clear error codes"],
        ["ML engineer (future maintainer)", "Retrains / compares models", "One-command training & evaluation, logged experiments, saved configs"],
    ], [4.2, 5.4, 8.0])

    d.h("3. Requirements Elicitation Method")
    d.bullets([
        "Approved proposal & Stage 1 plan:: objectives O-01..O-04, scope and WBS tasks T-01..T-12.",
        "Literature review (Stage 2):: metrics (macro F1, confusion matrix), leakage risk, latency target <100 ms on CPU, classification-vs-localisation boundary.",
        "Instructor guidance:: video recognition is an optional extension; image classification is the core deliverable.",
        "Team workshop (T-01):: user stories written per role, then converted to FR/NFR with MoSCoW priority and acceptance criteria.",
        "Dataset inspection (T-03):: data requirements derived from the actual GTSRB structure (tracks, ROI, class imbalance).",
    ])

    d.h("4. Functional Requirements")
    frs = [
        ["FR-01", "The system shall download/load GTSRB and index all 39,209 training and 12,630 test images with their class ids.", "Must", "O-01", "Loader smoke test reads every file; counts match the official numbers."],
        ["FR-02", "The system shall split training data into train/validation at physical-sign track level with no track in both parts.", "Must", "O-01", "Automated check reports 0 overlapping tracks (TC-07, TC-09)."],
        ["FR-03", "The system shall apply identical preprocessing (CLAHE, resize, normalisation) in training and inference.", "Must", "O-01", "One shared function used by train, API and UI (TC-04)."],
        ["FR-04", "The system shall train a baseline CNN and at least one transfer-learning model with logged, reproducible settings.", "Must", "O-02", "Checkpoints + experiments.csv + history json exist for each model."],
        ["FR-05", "The system shall evaluate every model on the untouched official test set and report accuracy, macro precision/recall/F1, per-class metrics and a confusion matrix.", "Must", "O-02", "metrics_<model>.json, per_class_<model>.csv, confusion_<model>.png generated."],
        ["FR-06", "The system shall select the deployment model with a documented rule - the fastest model family whose MEAN VALIDATION macro F1 over seeds is within 0.005 of the best and whose end-to-end p95 CPU latency is < 100 ms - and save it with metadata. Test results are only reported, never used to choose.", "Must", "O-02", "models/best_model.pt contains class names, image size, preprocessing."],
        ["FR-07", "The API shall expose POST /predict that accepts one image and returns class id, class name, confidence, top-k and latency.", "Must", "O-03", "TC-12 returns 200 with the documented JSON schema."],
        ["FR-08", "The API shall reject invalid inputs with clear errors: unsupported type (415), corrupt/empty (400), oversize >5 MB (413), missing file (422).", "Must", "O-03", "TC-14..TC-18 return the specified codes."],
        ["FR-09", "The API shall expose /health, /model-info, /classes and POST /predict/batch (<=16 images).", "Should", "O-03", "TC-10, TC-11, TC-18 pass."],
        ["FR-10", "The UI shall let a user upload an image (or choose a sample) and display the predicted class, confidence and top-5 chart.", "Must", "O-03", "Manual UI test MT-01 passes."],
        ["FR-11", "The UI shall show model comparison metrics and the confusion matrix of the selected model.", "Should", "O-02", "Model tab renders comparison table and figures (MT-03)."],
        ["FR-12", "The system shall process a recorded video: propose sign regions, classify crops, draw labels and report processed FPS.", "Could", "O-04", "demo_output.mp4 + video_benchmark.json produced; recognised / missed / wrong-label counts computed against demo_ground_truth.json (TC-20, TC-21)."],
        ["FR-14", "The system shall report robustness: accuracy by brightness and size of the test image, accuracy under blur, noise and darkening, and a CLAHE ablation.", "Should", "O-02", "robustness.json + figures generated by python -m tsr.robustness."],
        ["FR-13", "The system shall warn the user when confidence is below 0.60.", "Should", "O-03", "Low-confidence warning visible in UI (MT-02)."],
    ]
    d.table(["ID", "Requirement", "Priority", "Objective", "Acceptance criterion"], frs, [1.3, 7.0, 1.4, 1.5, 6.0], size=8)

    d.h("5. Non-Functional Requirements")
    nfrs = [
        ["NFR-01", "Accuracy", "Selected model: >=95% test accuracy and >=0.90 macro F1 on the official GTSRB test set.", "O-02"],
        ["NFR-02", "Performance", "Median single-image API latency (preprocess + inference) < 100 ms on a laptop CPU.", "O-03"],
        ["NFR-03", "Throughput", "Video demo target >= 10 processed FPS at 640x360 on demo hardware; otherwise report measured FPS and bottleneck.", "O-04"],
        ["NFR-04", "Reliability", "No unhandled exception for malformed input; every error returns JSON with a 'detail' message.", "O-03"],
        ["NFR-05", "Reproducibility", "Fixed data split (seed 42); every model trained with 5 seeds and reported as mean +/- std; versioned requirements; results regenerable with one command per step.", "O-01, O-02"],
        ["NFR-06", "Portability", "Runs on Windows/Linux with Python 3.12; Docker image provided for deployment.", "O-03"],
        ["NFR-07", "Maintainability", "Modular package (src/tsr), automated pytest suite run in GitHub Actions CI.", "All"],
        ["NFR-08", "Security", "Upload size limit (5 MB), content-type allow-list, no files written to disk by the API, non-root container user.", "O-03"],
        ["NFR-09", "Usability", "A first-time user can obtain a prediction in <= 3 clicks; UI states the prototype limitation.", "O-03"],
        ["NFR-10", "Ethics / honesty", "No claim of real-road validation; limitations documented in UI, README and final report.", "O-04"],
    ]
    d.table(["ID", "Category", "Requirement (measurable)", "Objective"], nfrs, [1.5, 2.6, 11.0, 2.0], size=8.5)

    d.h("6. User Stories")
    d.table(["ID", "As a ...", "I want to ...", "So that ...", "Acceptance (Given / When / Then)"], [
        ["US-01", "demo user", "upload a sign photo", "I see what sign it is", "Given a PNG/JPEG crop, when I upload it, then the class name and confidence appear in < 2 s."],
        ["US-02", "demo user", "see the top-5 alternatives", "I can judge uncertainty", "Given a prediction, then a bar chart of the 5 most likely classes is shown."],
        ["US-03", "developer", "call a REST endpoint", "my app can use the model", "Given POST /predict with an image, then I receive 200 JSON matching the documented schema."],
        ["US-04", "developer", "get clear errors", "I can handle bad input", "Given a text file, then the API returns 415 with a 'detail' message."],
        ["US-05", "instructor", "compare models fairly", "I can trust the selection", "Given the model tab, then all candidates are listed with the same test-set metrics."],
        ["US-06", "presenter", "run the model on a recorded clip", "I can demonstrate video feasibility", "Given an mp4, when processed, then an annotated video and FPS figure are produced."],
    ], [1.3, 2.0, 3.2, 3.2, 7.6], size=8)

    d.h("7. Data Requirements")
    d.table(["Item", "Requirement"], [
        ["Source", "GTSRB official archives (INI, Ruhr-Universitaet Bochum); public academic licence; dataset version 'Final' (IJCNN 2011)."],
        ["Volume", "39,209 training images (1,307 tracks x ~30 frames), 12,630 test images, 43 classes."],
        ["Format", "PPM RGB images 15x15 .. 250x250 px with CSV annotations (filename, size, ROI, ClassId)."],
        ["Split", "Validation = 20% of tracks per class (seed 42); official test set used only for final evaluation."],
        ["Quality checks", "All files decodable; class ids within 0..42; no train/validation track overlap; class imbalance quantified."],
        ["Storage", "Raw data excluded from Git (data/raw, ~350 MB); script scripts/download_data.py recreates it."],
    ], [3.5, 14.0])

    d.h("8. Constraints and Assumptions")
    d.bullets([
        "Hardware:: development and serving on a CPU-only laptop (Intel Core i7-10810U, 16 GB RAM); model training on a free Google Colab GPU (NVIDIA Tesla T4).",
        "Time:: DEPI track deadlines - implementation 30 Nov 2026, final presentation 4 Dec 2026; feature freeze 24 Nov 2026.",
        "Scope:: classification of cropped signs is the core; full-frame detection is out of scope (no trained detector).",
        "Data:: only GTSRB is used for training; no private or newly collected road data.",
        "Assumption:: users upload reasonably cropped single-sign images; the UI warns when confidence is low.",
    ])

    d.h("9. Traceability Matrix")
    d.table(["Objective", "Requirements", "Tasks (WBS)", "Test cases"], [
        ["O-01 Data preparation", "FR-01, FR-02, FR-03, NFR-05", "T-03, T-04, T-05", "TC-01..TC-05, TC-07, TC-09"],
        ["O-02 Model training & comparison", "FR-04, FR-05, FR-06, FR-11, FR-14, NFR-01", "T-06, T-07, T-08", "TC-06, TC-08, TC-13, TC-22, TC-23, MT-03"],
        ["O-03 API + UI", "FR-07..FR-10, FR-13, NFR-02, NFR-04, NFR-06, NFR-08, NFR-09", "T-09, T-10", "TC-10..TC-19, MT-01, MT-02"],
        ["O-04 Video demo", "FR-12, NFR-03, NFR-10", "T-11, T-12", "TC-20, TC-21, MT-04"],
    ], [4.0, 6.0, 3.0, 4.5])

    d.checklist([
        "Every requirement has an ID, a priority and a measurable acceptance criterion.",
        "Every objective (O-01..O-04) is covered by at least one requirement and one test case.",
        "Non-functional requirements include performance, reliability and security targets.",
        "Constraints, assumptions and out-of-scope items are stated.",
    ])
    d.save(DELIV / "Requirements Gathering" / "03_Requirements_Gathering.docx")


# =========================================================================== STAGE 4
def stage4() -> None:
    eda = load("eda_summary.json")
    d = Doc("Stage 4: System Analysis & Design", DATE, version="v2")
    d.h("Document history")
    d.box("v1 (30 November 2026) was finalised after implementation, like Stage 3. v2 (5 December 2026): the training "
          "protocol is now the same for every model (v1 trained the CNN for up to 20 epochs and the transfer models for "
          "12), every model is trained with 5 seeds, the deployment model is chosen on validation results only, latency "
          "is measured end-to-end from the raw file, and a CLAHE ablation and robustness study were added.")

    d.h("1. System Overview")
    d.box("The system has an offline part (data preparation, training, evaluation, model selection) and an online part "
          "(FastAPI inference service, Streamlit UI and a video-processing module). Both parts share one Python package "
          "(src/tsr) so that preprocessing, class names and model loading are identical everywhere. The selected model is "
          "saved as a single checkpoint (models/best_model.pt) that carries its own metadata (architecture, input size, "
          "class names, preprocessing), which makes the serving side independent of the training code path.")
    d.image(DIA / "architecture.png", 17.0, "Figure 1 - System architecture (offline training vs. online serving)")

    d.h("2. Use Cases")
    d.image(DIA / "use_cases.png", 15.0, "Figure 2 - Use-case diagram")
    d.table(["ID", "Use case", "Actor", "Main flow", "Related FR"], [
        ["UC-01", "Classify a sign image", "Demo user", "Upload / pick sample -> UI sends to predictor -> label + confidence", "FR-07, FR-10"],
        ["UC-02", "View top-5 + confidence", "Demo user", "UI renders bar chart; warns if confidence < 0.60", "FR-10, FR-13"],
        ["UC-03", "Process recorded video", "Demo user", "Upload mp4 -> region proposals -> classify crops -> annotated mp4 + FPS", "FR-12"],
        ["UC-04", "View model metrics", "Instructor", "Model tab shows comparison table, confusion matrix", "FR-11"],
        ["UC-05", "Call REST API", "Developer", "POST /predict or /predict/batch, receives JSON", "FR-07..FR-09"],
        ["UC-06", "Train / evaluate models", "ML engineer", "python -m tsr.train / tsr.evaluate", "FR-04..FR-06"],
    ], [1.3, 3.2, 2.0, 8.0, 2.5], size=8)

    d.h("3. Data Design")
    d.p("Dataset analysis (from scripts/eda.py):", bold_prefix="")
    d.table(["Property", "Value"], [
        ["Training images / physical tracks", f"{eda.get('train_images', 39209):,} / {eda.get('physical_tracks', 1307):,}"],
        ["Official test images", f"{eda.get('test_images', 12630):,}"],
        ["Images per class (min - max)", f"{eda.get('images_per_class_min', 210)} - {eda.get('images_per_class_max', 2250)} (imbalance ratio {eda.get('imbalance_ratio', 10.7)}x)"],
        ["Image size range / median", f"{eda.get('width_min', 25)}-{eda.get('width_max', 243)} px wide, median {eda.get('median_size', '43x44')}"],
        ["Train / validation split (images)", f"{eda.get('train_split_images', '-'):,} / {eda.get('val_split_images', '-'):,}  (20% of tracks per class, seed 42)" if eda else "80% / 20% of tracks"],
        ["Train-validation track overlap", str(eda.get("train_val_track_overlap", 0))],
        ["Dark images (mean brightness < 50)", f"{eda.get('dark_images_pct(mean<50)', '-')}%"],
    ], [6.5, 11.0])
    d.image(FIG / "class_distribution.png", 16.5, "Figure 3 - Class imbalance in the training set")
    d.image(FIG / "samples_grid.png", 15.5, "Figure 4 - One example per class")
    d.h2("Preprocessing pipeline (shared by training and serving)")
    d.bullets([
        "Decode:: bytes -> RGB uint8 with OpenCV; reject empty, non-image and < 8x8 px inputs.",
        "Contrast:: CLAHE on the L channel of LAB (clip 2.0, 4x4 tiles) - addresses the many dark/low-contrast images found in EDA.",
        "Resize:: 48x48 (baseline CNN) or 64x64 (transfer models); INTER_AREA when shrinking, INTER_CUBIC when enlarging.",
        "Normalise:: ImageNet mean/std for every model, so a single code path serves all checkpoints.",
        "Augment (training only):: OpenCV random affine (+-12 deg, 10% shift, 0.85-1.15 scale, 6 deg shear), brightness/contrast jitter, light blur. No horizontal flip (would swap left/right signs).",
        "Cache:: preprocessed arrays stored once in data/processed/gtsrb_<size>.npz to make CPU training practical.",
    ])
    d.image(FIG / "clahe_examples.png", 16.5, "Figure 5 - Raw images (top) vs. CLAHE (bottom)")

    d.h("4. Model Design")
    d.table(["Candidate", "Input", "Design", "Why it is a candidate (literature)"], [
        ["Baseline CNN (custom)", "48x48", "3 conv stages (32/64/128 ch; 1, 2 and 2 conv + BN + ReLU, each followed by max-pool); stage-2 features (max-pooled to 4x4) and stage-3 features (4x4) flattened and concatenated (multi-scale, 3,072 features) -> dropout -> FC256 -> FC43. ~1.08 M parameters. A first version with global-average pooling learned too slowly (spatial layout lost) and was replaced", "Sermanet & LeCun (2011) multi-scale features; Lin (2025) shows lightweight CNNs are fast and competitive"],
        ["ResNet-18 (transfer)", "64x64", "ImageNet-pretrained, full fine-tuning, new dropout + FC43 head", "Lin (2025): best accuracy of the compared models (96.19%)"],
        ["MobileNetV2 (transfer)", "64x64", "ImageNet-pretrained, full fine-tuning, new FC43 head", "Lightweight deployment option; Lin (2025) reports weaker results on small images (87.77%) - verified under our protocol"],
    ], [3.2, 1.4, 7.0, 5.9], size=8)
    d.image(DIA / "baseline_cnn.png", 17.0, "Figure 6 - Baseline CNN with multi-scale skip")
    d.h2("Training protocol (identical for all candidates)")
    d.table(["Setting", "Value", "Reason"], [
        ["Loss", "Class-weighted cross-entropy (inverse frequency, mean 1) + label smoothing 0.05", "Class imbalance 10.7x (Stage 2 decision)"],
        ["Optimiser / schedule", "AdamW (wd 1e-4) + One-Cycle LR; lr 2e-3 (CNN) / 1e-3 (transfer)", "Fast, stable convergence on CPU"],
        ["Batch size / epochs", "128 / up to 20 for EVERY model; early stopping patience 5 on validation macro F1", "Same budget for all candidates (fair comparison); free Colab T4 GPU"],
        ["Seeds", "Data split fixed (seed 42); 5 training seeds (42-46) per model; results reported as mean +/- std", "One seed cannot show whether a 1-image difference is real (NFR-05)"],
        ["Checkpoint selection", "Best validation macro F1 epoch of each run", "No tuning on test data (O-01)"],
        ["Deployment model choice", "Fastest family whose mean validation macro F1 is within 0.005 of the best and whose end-to-end p95 CPU latency < 100 ms; deploy that family's best-validation seed", "Test set is used once, for reporting; balances accuracy against NFR-02 latency and size"],
        ["Ablation", "Baseline CNN re-trained without CLAHE (same protocol, same 5 seeds)", "Tests the CLAHE design decision instead of assuming it"],
    ], [3.5, 8.0, 6.0], size=8.5)

    d.h("5. API Design (FastAPI)")
    d.table(["Method & path", "Input", "Output (200)", "Errors"], [
        ["GET /health", "-", "{status, model}", "503 model missing"],
        ["GET /model-info", "-", "{model_name, img_size, num_classes, parameters, val_macro_f1, preprocessing}", "503"],
        ["GET /classes", "-", "[{class_id, class_name}] x 43", "-"],
        ["POST /predict?top_k=5", "multipart 'file' (PNG/JPEG/BMP/WebP/PPM, <= 5 MB)", "{filename, class_id, class_name, confidence, top_k[], latency_ms}", "400 corrupt/empty, 413 too large, 415 type, 422 missing"],
        ["POST /predict/batch?top_k=3", "multipart 'files' (<= 16)", "list of predictions", "400 >16 files or bad image; 413; 415"],
    ], [3.6, 4.2, 6.2, 3.5], size=8)
    d.p('Example response: {"filename": "stop.png", "class_id": 14, "class_name": "Stop", "confidence": 0.998, '
        '"top_k": [{"class_id": 14, "class_name": "Stop", "confidence": 0.998}, ...], "latency_ms": 4.1}', size=8.5)
    d.image(DIA / "sequence_predict.png", 16.5, "Figure 7 - Sequence diagram for an image prediction")

    d.h("6. User Interface Design (Streamlit)")
    d.table(["Tab", "Components", "Behaviour"], [
        ["Image", "File uploader, sample picker (43 GTSRB test images), image preview, result card, confidence metric, top-5 horizontal bar chart", "Calls FastAPI when TSR_API_URL is set, otherwise uses the in-process model; low-confidence warning < 0.60"],
        ["Recorded video", "Video uploader, 'use bundled demo clip', confidence slider, max-frames input, process button, annotated frames, download button, stats JSON", "Runs region proposal + classification per frame and reports processed FPS"],
        ["Model", "Comparison table, selected-model KPIs, comparison chart, confusion matrix, class distribution", "Reads reports/*.json/csv/png produced by evaluation"],
    ], [2.4, 8.0, 7.1], size=8)

    d.h("7. Video Module Design (optional extension, O-04)")
    d.box("GTSRB is a classification dataset of cropped signs, so the classifier cannot be run on full frames directly. "
          "The video module uses an explainable, training-free region proposer: HSV colour masks for red, blue and yellow "
          "sign colours -> morphological closing -> external contours -> size and aspect-ratio filters (0.6-1.6) -> 12% padding "
          "-> non-maximum suppression (IoU 0.3). Each proposal is classified in one batch; only predictions above the "
          "confidence threshold (default 0.85) are drawn. Limitations: colour heuristics miss faded/white signs and can fire "
          "on red or blue objects; a trained detector (e.g. YOLO on GTSDB) is listed as future work.")

    d.h("8. Deployment Design")
    d.table(["Option", "Artifacts", "Use"], [
        ["Local (development)", ".venv + requirements.txt; uvicorn api.main:app; streamlit run app/streamlit_app.py", "Development and live presentation"],
        ["Docker / docker-compose", "Dockerfile (python:3.12-slim, non-root user, health check); docker-compose.yml with api + ui services", "Reproducible deployment on any server"],
        ["Cloud (free tier)", "Streamlit Community Cloud (UI with in-process model) and render.yaml (API as Docker web service)", "Public demo link for evaluators"],
        ["CI", ".github/workflows/ci.yml runs the pytest suite on every push", "Quality gate (NFR-07)"],
    ], [3.5, 9.0, 5.0], size=8.5)

    d.h("9. Repository Structure")
    d.box("Project Documentation Guidelines/   DEPI submissions, one folder per item of the guidelines table\n"
          "src/tsr/                  ML core: config, classes, preprocess, data, models, train, evaluate, inference, video\n"
          "api/main.py               FastAPI service\n"
          "app/streamlit_app.py      Streamlit UI (+ app/samples: 43 test images)\n"
          "notebooks/                Google Colab GPU training notebook\n"
          "scripts/                  data download, EDA, demo video, diagrams, Colab helpers, document builders\n"
          "tests/                    pytest suite (TC-01 .. TC-23)\n"
          "models/best_model.pt      selected model checkpoint\n"
          "reports/                  metrics, figures, experiment log, demo video\n"
          "docs/                     deployment guide, architecture diagrams\n"
          f"Repository: {REPO}")

    d.h("10. Key Design Decisions")
    d.table(["Decision", "Alternatives considered", "Rationale"], [
        ["Track-level validation split", "Random image-level split", "Avoids near-duplicate frames leaking into validation (Stage 2 finding)"],
        ["Self-describing checkpoint", "Separate config files", "Serving cannot drift from training (class names, size, preprocessing inside the file)"],
        ["CLAHE preprocessing", "Plain min-max scaling, grayscale", "Many dark images; keeps colour, which is informative for sign families"],
        ["Single model, no ensemble", "MCDNN-style ensembles", "Latency target < 100 ms on CPU (Stage 2 decision)"],
        ["HSV region proposals for video", "Train YOLO detector", "Detector training is out of scope and time budget; heuristic is transparent"],
        ["UI can run without the API", "UI always calls API", "Allows one-container free cloud deployment; same Predictor code"],
    ], [4.2, 4.3, 9.0], size=8.5)

    d.checklist([
        "Architecture, data, model, API and UI designs are documented and consistent with FR/NFR IDs.",
        "Every endpoint has inputs, outputs and error codes.",
        "Design decisions state the alternatives and the reason for the choice.",
        "Diagrams: architecture, use cases, sequence, model.",
    ])
    d.save(DELIV / "System Analysis & Design" / "04_System_Analysis_and_Design.docx")


if __name__ == "__main__":
    stage3(); stage4()
    print("stage 3 & 4 documents written")
