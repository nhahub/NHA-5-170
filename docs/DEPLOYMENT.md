# Deployment Guide

The trained model (`models/best_model.pt`) is committed to the repository, so every
deployment option below works **without** downloading GTSRB or retraining.

## 1. Local (Windows / Linux / macOS)

```powershell
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Terminal 1 - REST API  ->  http://localhost:8000/docs
uvicorn api.main:app --host 0.0.0.0 --port 8000

# Terminal 2 - Web UI     ->  http://localhost:8501
$env:TSR_API_URL = "http://localhost:8000"   # optional; without it the UI loads the model itself
python -m streamlit run app/streamlit_app.py
```

## 2. Docker

```bash
docker compose up --build
# API: http://localhost:8000/docs     UI: http://localhost:8501
```

Single container, API only:

```bash
docker build -t traffic-sign-recognition .
docker run -p 8000:8000 traffic-sign-recognition
```

## 3. Streamlit Community Cloud (free public UI link)

1. Sign in at <https://share.streamlit.io> with the GitHub account that owns the repository.
2. **Create app → Deploy a public app from GitHub**.
3. Repository: `<your-user>/Traffic-Sign-Recognition-System`, branch `main`,
   main file path `app/streamlit_app.py`, Python version **3.12**.
4. Deploy. The UI runs the model in-process (no `TSR_API_URL` needed).

## 4. Render (free public API link)

1. Sign in at <https://render.com> with GitHub.
2. **New → Blueprint** and select the repository; Render reads `render.yaml`
   and builds the `Dockerfile`.
3. When the service is live, open `https://<service>.onrender.com/docs`.
   Optional: set `TSR_API_URL` to that URL in the Streamlit app's settings to make the UI call the API.

## 5. API quick reference

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness + model name |
| GET | `/model-info` | Architecture, input size, parameters, validation F1 |
| GET | `/classes` | The 43 GTSRB class names |
| POST | `/predict?top_k=5` | One image (`file`), returns class, confidence, top-k, latency |
| POST | `/predict/batch?top_k=3` | Up to 16 images (`files`) |

```bash
curl -F "file=@app/samples/class_14.png" http://localhost:8000/predict
```

Errors: `400` corrupt/empty image, `413` file > 5 MB, `415` unsupported type, `422` missing file, `503` model missing.
