# 🚦 Traffic Sign Recognition System Using Deep Learning

DEPI ML Diploma graduation project — **Traffic Vision Team (NHA-5-170)**
Abanoub (Team Lead / Backend) · Moussa (Data Analyst) · Mohamed Ibrahim (ML Engineer) · Peter (QA, Video Demo & Docs)

An end-to-end, reproducible prototype that classifies traffic-sign images into the 43 classes of the
**German Traffic Sign Recognition Benchmark (GTSRB)**, served through a **FastAPI** REST service and a
**Streamlit** web UI, with a recorded-video feasibility demo.

### 🌐 Live demo: **[traffic-sign-recognition-depi.streamlit.app](https://traffic-sign-recognition-depi.streamlit.app/)**

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://traffic-sign-recognition-depi.streamlit.app/)

> ⚠️ Research prototype. It is **not** validated for real driving and must not be used for vehicle control.

## 📌 Project infographic

![Project infographic](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/07_Infographic.png)

## 🖥️ Deployed app — screenshots

The Streamlit web app (dark 3D animated road-scene theme) running the deployed Baseline CNN.

**Recognize a sign** — upload a photo or pick a test-set sign; shows what the model sees (48×48, CLAHE), the prediction, confidence and top-5.

![Recognize a sign](docs/screenshots/01_recognize.png)

**Model performance** — KPIs, the three-model comparison, the selection rule, figures and the most frequent confusions.

![Model performance](docs/screenshots/03_model_performance.png)

<table>
<tr>
<td width="50%"><b>Video demo</b> — recognise signs in a recorded drive<br><img src="docs/screenshots/02_video_demo.png" alt="Video demo"></td>
<td width="50%"><b>Sign catalogue</b> — all 43 classes with per-class F1<br><img src="docs/screenshots/04_sign_catalogue.png" alt="Sign catalogue"></td>
</tr>
<tr>
<td colspan="2"><b>About the project</b><br><img src="docs/screenshots/05_about.png" alt="About the project"></td>
</tr>
</table>

<!-- RESULTS:START -->
## Results (official GTSRB test set, 12,630 images — mean ± std over 5 training seeds)

| Model | Input | Params | Val macro F1 (used to select) | Test accuracy | Test macro F1 | CPU latency ms (mean / p95) | Size MB |
|---|---|---|---|---|---|---|---|
| Baseline CNN (custom) — **deployed** | 48 px | 1.08 M | 0.9947 ± 0.0015 | 99.36% ± 0.28% | 0.9922 ± 0.0036 | 3.8 / 5.1 | 4.3 |
| Baseline CNN without CLAHE (ablation) | 48 px | 1.08 M | 0.9940 ± 0.0019 | 99.24% ± 0.16% | 0.9883 ± 0.0044 | 2.8 / 3.7 | 4.3 |
| MobileNetV2 (transfer) | 64 px | 2.28 M | 0.9875 ± 0.0031 | 98.66% ± 0.19% | 0.9827 ± 0.0019 | 10.2 / 13.7 | 9.3 |
| ResNet-18 (transfer) | 64 px | 11.20 M | 0.9821 ± 0.0129 | 98.43% ± 1.50% | 0.9808 ± 0.0175 | 26.0 / 33.2 | 44.9 |

- **One protocol for every model:** max 20 epochs, early-stopping patience 5, AdamW + One-Cycle, batch 128, same augmentation, loss and track-level split; only the training seed changes (5 seeds, trained on a free Google Colab T4 GPU).
- **Selection on validation only:** v2: fastest family whose mean VALIDATION macro F1 over seeds is >= best - 0.005 and whose end-to-end p95 CPU latency is < 100 ms (best mean validation macro F1 = 0.9947); the deployed checkpoint is the seed with the highest validation macro F1. Test results are reported only.
- **Deployed checkpoint** (seed 42): 99.35% accuracy, 0.9913 macro F1 on the test set.
- **Latency** is end-to-end on a laptop CPU (Intel i7-10810U, 2 threads): raw file bytes → decode → CLAHE → resize → model. Preprocessing alone: 0.72 ms.
- **Video demo** (computed against the clip's ground truth): 85.78 processed FPS at 640x360; 11 of 21 signs recognised (correct in ≥ 3 frames), 0 with a wrong label, 0 false-positive boxes.
- **Robustness** (`python -m tsr.robustness`): deployed model dark (<50) 98.98%, medium (50-120) 99.39%, bright (>=120) 99.77%, small (<35 px) 98.76%, medium (35-59 px) 99.54%, large (>=60 px) 99.70%. Blur / noise / darkening curves and the no-CLAHE ablation are in `reports/robustness_*.csv` and the Model performance tab.
- **Tests:** 29/29 automated tests pass (0 skipped) + 7/7 manual system tests.
- **Corrections after review (v2, 5 Dec 2026):** selection moved from test to validation, one training budget for all models, several seeds, end-to-end latency, robustness + CLAHE ablation, scripted video scoring. Details: Stage 5 §9 and `reports/selected_model.json` (`selection_audit`).

| | |
|---|---|
| ![confusion](reports/figures/confusion_baseline_cnn.png) | ![comparison](reports/figures/model_comparison.png) |
<!-- RESULTS:END -->

## Features

- **Leakage-safe data pipeline** — validation built from whole physical-sign *tracks* (no near-duplicate frames across splits); official test set untouched until the final evaluation.
- **Shared preprocessing** — CLAHE contrast enhancement → resize → normalisation, identical for training, API and UI.
- **Three models under one protocol, 5 seeds each** — multi-scale custom CNN (Sermanet & LeCun-inspired), ImageNet-pretrained ResNet-18 and MobileNetV2; class-weighted loss for the 10.7× class imbalance; deployment model chosen on validation only.
- **Full evaluation** — accuracy, macro precision/recall/F1 (mean ± std over seeds), per-class report, confusion matrix, error gallery, end-to-end CPU latency, robustness (brightness/size bins, blur/noise/darkening) and a CLAHE ablation.
- **FastAPI service** — `/predict`, `/predict/batch`, `/health`, `/model-info`, `/classes`, with input validation (400/413/415/422).
- **Streamlit UI** — image, recorded-video and model-metrics tabs; works with the API or standalone.
- **Video demo** — HSV colour region proposals → crop → classify → annotated video + FPS; scored automatically against the clip's ground truth.
- **Quality** — pytest suite and GitHub Actions CI; Docker / Streamlit Cloud / Render deployment configs.

## Quick start

**Windows, one click:** double-click **`Run_App.bat`** — it starts the web app and opens it in Google Chrome
(first start takes ~30–60 s while PyTorch loads). Keep its window open while using the app.

Manual start:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

uvicorn api.main:app --port 8000          # API -> http://localhost:8000/docs
python -m streamlit run app/streamlit_app.py        # UI  -> http://localhost:8501
```

Or with Docker: `docker compose up --build`. Cloud options are in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Reproduce the experiments

**Training on a free GPU (used for the reported results):** upload
[notebooks/train_gpu_colab.ipynb](notebooks/train_gpu_colab.ipynb) to Google Colab, choose *Runtime → Change runtime
type → T4 GPU*, then *Run all*. The notebook is self-contained (it embeds `src/tsr`, downloads GTSRB, trains the three
models with 5 seeds each plus the no-CLAHE ablation, ~2 h) and downloads `tsr_multiseed_results.zip`. Then, locally:

```powershell
pip install -r requirements-dev.txt
python scripts/download_data.py              # GTSRB -> data/raw (~350 MB), needed for evaluation
python scripts/eda.py                        # EDA figures + reports/eda_summary.json
python scripts/colab/import_results.py tsr_multiseed_results.zip
$env:PYTHONPATH = "src"
python -m tsr.evaluate                       # multi-seed comparison, selection on validation, best_model.pt
python -m tsr.robustness                     # robustness bins, corruptions, CLAHE ablation
python scripts/export_samples.py
python scripts/make_demo_video.py; python scripts/run_video_demo.py
pytest -q
```

Training locally also works (`python -m tsr.train --model baseline_cnn --epochs 20`, or `scripts/run_training.ps1`)
but is slow without a GPU (`--seed`, `--no-clahe` and `--eval-test` reproduce single runs of the study). After changing `src/tsr`, regenerate the notebook with `python scripts/colab/build_notebook.py`.

## Repository layout

```
Project Documentation Guidelines/   >>> the DEPI submissions (start here)
  Requirements Gathering/
  System Analysis & Design/
  Implementation (Source Code & Execution)/   (+ SOURCE_CODE.md: where the code is)
  Final Presentation & Testing & Reports/
  Already submitted (Stage 1-2)/

src/tsr/              ML core: preprocess, data, models, train, evaluate, inference, video
api/                  FastAPI REST service
app/                  Streamlit web app (the deployed UI) + 43 sample images
notebooks/            Google Colab GPU training notebook
models/               trained checkpoints (best_model.pt = deployed model)
reports/              results: metrics, figures, logs, test results, demo videos
tests/                pytest suite (TC-01 ... TC-23)
scripts/              data download, EDA, demo video, diagrams, Colab helpers,
                      docs_builder/ + build_deliverables.ps1 (regenerate the documents)
docs/                 DEPLOYMENT.md + architecture diagrams
Run_App.bat           one-click local launch (opens the app in Chrome)
Dockerfile, docker-compose.yml, render.yaml, requirements*.txt   deployment / environment
```

Local-only folders (not in Git): `.venv/` (Python environment), `data/` (GTSRB download + cache), `build/` (Colab results zip).

## Project documents

See [Project Documentation Guidelines/README.md](Project%20Documentation%20Guidelines/README.md) for what each document contains.

| Item (DEPI table) | Files |
|---|---|
| Project Proposal (v2, cleaned) | [PDF](Project%20Documentation%20Guidelines/Already%20submitted%20%28Stage%201-2%29/00_Project_Proposal.pdf) |
| Project Planning & Management (v2) | [PDF](Project%20Documentation%20Guidelines/Already%20submitted%20%28Stage%201-2%29/01_Project_Planning_and_Management.pdf) |
| Literature Review (v2) | [PDF](Project%20Documentation%20Guidelines/Already%20submitted%20%28Stage%201-2%29/02_Literature_Review.pdf) |
| Requirements Gathering | [PDF](Project%20Documentation%20Guidelines/Requirements%20Gathering/03_Requirements_Gathering.pdf) · [DOCX](Project%20Documentation%20Guidelines/Requirements%20Gathering/03_Requirements_Gathering.docx) |
| System Analysis & Design | [PDF](Project%20Documentation%20Guidelines/System%20Analysis%20%26%20Design/04_System_Analysis_and_Design.pdf) · [DOCX](Project%20Documentation%20Guidelines/System%20Analysis%20%26%20Design/04_System_Analysis_and_Design.docx) |
| Implementation (Source Code & Execution) | [PDF](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/05_Implementation.pdf) · [DOCX](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/05_Implementation.docx) · [source code map](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/SOURCE_CODE.md) |
| Final Presentation & Testing & Reports | [PDF](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Report_and_Testing.pdf) · [PPTX](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Presentation.pptx) · [PDF](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Presentation.pdf) · [demo video](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Video_Demo_annotated.mp4) |
| Discussion preparation | [PDF](Project%20Documentation%20Guidelines/Discussion%20Preparation/08_Discussion_Prep_Sheets.pdf) — one sheet per member + the hard questions |

## Limitations

- Trained only on German signs (GTSRB, 2011); other countries, night, rain and heavy occlusion are not represented.
- The classifier expects a cropped sign; the video demo's colour-based region proposer is a heuristic, not a trained detector, and misses white/grey signs.
- The bundled demo clip is synthetic (unseen GTSRB test images moved over a drawn road); it shows the pipeline works, not road performance.
- Confidence is an uncalibrated softmax probability.

## References

1. J. Stallkamp et al., "The German Traffic Sign Recognition Benchmark," IJCNN 2011.
2. D. Cireșan et al., "Multi-column deep neural networks for image classification," CVPR 2012.
3. P. Sermanet and Y. LeCun, "Traffic sign recognition with multi-scale convolutional networks," IJCNN 2011.
4. T. Lin, "Comparative Analysis of Deep Learning Models for Efficient Traffic Sign Recognition," ACE 2025.
5. K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," Graphics Gems IV, 1994.

Dataset: GTSRB © INI, Ruhr-Universität Bochum — free for research and educational use.
