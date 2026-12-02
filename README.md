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

## Results (official GTSRB test set, 12,630 images)

| Model | Input | Params | Accuracy | Macro F1 | CPU latency (ms) | Size (MB) |
|---|---|---|---|---|---|---|
| ResNet-18 (transfer) | 64 px | 11.20 M | 99.37% | 0.9927 | 83.8 | 44.9 |
| **Baseline CNN (custom) — deployed** | 48 px | 1.08 M | **99.37%** | **0.9915** | **27.4** | **4.3** |
| MobileNetV2 (transfer) | 64 px | 2.28 M | 98.35% | 0.9778 | 78.3 | 9.4 |

- All three models were trained on a free **Google Colab Tesla T4 GPU** (~11.5 min in total); latency is measured
  per image on a laptop CPU (Intel i7-10810U), including preprocessing.
- **Selection rule:** the fastest model whose macro F1 is within 0.005 of the best and whose p95 latency is < 100 ms.
  The baseline CNN matches ResNet-18 within 0.0012 macro F1 while being ~3× faster and ~10× smaller.
- Targets from the project plan: ≥ 95% accuracy, ≥ 0.90 macro F1, < 100 ms latency, ≥ 10 FPS video — **all met**.
- **Video demo:** 11.9 processed FPS at 640×360; 14 of 21 signs in the demo clip recognised, 0 wrong labels.
- **Tests:** 24/24 automated tests pass (unit, data integrity, API end-to-end, latency, video) + 7 manual system tests.

| | |
|---|---|
| ![confusion](reports/figures/confusion_baseline_cnn.png) | ![comparison](reports/figures/model_comparison.png) |

## Features

- **Leakage-safe data pipeline** — validation built from whole physical-sign *tracks* (no near-duplicate frames across splits); official test set untouched until the final evaluation.
- **Shared preprocessing** — CLAHE contrast enhancement → resize → normalisation, identical for training, API and UI.
- **Three models under one protocol** — multi-scale custom CNN (Sermanet & LeCun-inspired), ImageNet-pretrained ResNet-18 and MobileNetV2; class-weighted loss for the 10.7× class imbalance.
- **Full evaluation** — accuracy, macro precision/recall/F1, per-class report, confusion matrix, error gallery, CPU latency.
- **FastAPI service** — `/predict`, `/predict/batch`, `/health`, `/model-info`, `/classes`, with input validation (400/413/415/422).
- **Streamlit UI** — image, recorded-video and model-metrics tabs; works with the API or standalone.
- **Video demo** — HSV colour region proposals → crop → classify → annotated video + FPS.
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
models) and downloads `tsr_gpu_results.zip`. Then, locally:

```powershell
pip install -r requirements-dev.txt
python scripts/download_data.py              # GTSRB -> data/raw (~350 MB), needed for evaluation
python scripts/eda.py                        # EDA figures + reports/eda_summary.json
python scripts/colab/import_results.py tsr_gpu_results.zip
$env:PYTHONPATH = "src"
python -m tsr.evaluate                       # test-set comparison + models/best_model.pt
python scripts/export_samples.py
python scripts/make_demo_video.py; python scripts/run_video_demo.py
pytest -q
```

Training locally also works (`python -m tsr.train --model baseline_cnn --epochs 20`, or `scripts/run_training.ps1`)
but is slow without a GPU. After changing `src/tsr`, regenerate the notebook with `python scripts/colab/build_notebook.py`.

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
tests/                pytest suite (TC-01 ... TC-20)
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
| Project Planning & Management | [PDF](Project%20Documentation%20Guidelines/Already%20submitted%20%28Stage%201-2%29/01_Project_Planning_and_Management.pdf) |
| Literature Review | [PDF](Project%20Documentation%20Guidelines/Already%20submitted%20%28Stage%201-2%29/02_Literature_Review.pdf) |
| Requirements Gathering | [PDF](Project%20Documentation%20Guidelines/Requirements%20Gathering/03_Requirements_Gathering.pdf) · [DOCX](Project%20Documentation%20Guidelines/Requirements%20Gathering/03_Requirements_Gathering.docx) |
| System Analysis & Design | [PDF](Project%20Documentation%20Guidelines/System%20Analysis%20%26%20Design/04_System_Analysis_and_Design.pdf) · [DOCX](Project%20Documentation%20Guidelines/System%20Analysis%20%26%20Design/04_System_Analysis_and_Design.docx) |
| Implementation (Source Code & Execution) | [PDF](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/05_Implementation.pdf) · [DOCX](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/05_Implementation.docx) · [source code map](Project%20Documentation%20Guidelines/Implementation%20%28Source%20Code%20%26%20Execution%29/SOURCE_CODE.md) |
| Final Presentation & Testing & Reports | [PDF](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Report_and_Testing.pdf) · [PPTX](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Presentation.pptx) · [PDF](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Final_Presentation.pdf) · [demo video](Project%20Documentation%20Guidelines/Final%20Presentation%20%26%20Testing%20%26%20Reports/06_Video_Demo_annotated.mp4) |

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

Dataset: GTSRB © INI, Ruhr-Universität Bochum — free for research and educational use.
