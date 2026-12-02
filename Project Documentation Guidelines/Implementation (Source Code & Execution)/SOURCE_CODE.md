# Stage 5 — Where the source code is

The implementation deliverable is the repository itself. The code lives in these folders at the project root:

| Folder | What it contains |
|---|---|
| [`src/tsr/`](../../src/tsr) | The ML core: preprocessing, data pipeline + leakage-safe split, models, training, evaluation, inference, video pipeline |
| [`api/`](../../api) | FastAPI REST service (`/predict`, `/predict/batch`, `/health`, `/model-info`, `/classes`) |
| [`app/`](../../app) | Streamlit web application (the deployed user interface) |
| [`notebooks/`](../../notebooks) | Google Colab notebook used to train the models on a free T4 GPU |
| [`scripts/`](../../scripts) | Data download, EDA, demo video, diagrams, Colab helpers, document generators |
| [`tests/`](../../tests) | pytest suite (TC-01 … TC-20) |
| [`models/`](../../models) | Trained checkpoints (`best_model.pt` = deployed model) |
| [`reports/`](../../reports) | All results: metrics, figures, training logs, test results, demo videos |

**Run it:** see the *Quick start* section of the [main README](../../README.md) and
[docs/DEPLOYMENT.md](../../docs/DEPLOYMENT.md).
