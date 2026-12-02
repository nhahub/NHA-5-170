"""FastAPI inference service (objective O-03).

Run:  uvicorn api.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, File, HTTPException, Query, UploadFile  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from tsr import __version__  # noqa: E402
from tsr.classes import CLASS_NAMES  # noqa: E402
from tsr.config import DEFAULT_MODEL_PATH  # noqa: E402
from tsr.inference import Predictor  # noqa: E402
from tsr.preprocess import InvalidImageError, decode_image  # noqa: E402

MAX_BYTES = int(os.environ.get("TSR_MAX_UPLOAD_MB", "5")) * 1024 * 1024
MAX_BATCH = 16
ALLOWED_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/webp",
                 "image/x-portable-pixmap", "application/octet-stream"}


class TopK(BaseModel):
    class_id: int
    class_name: str
    confidence: float


class Prediction(BaseModel):
    filename: str | None = None
    class_id: int
    class_name: str
    confidence: float
    top_k: list[TopK]
    latency_ms: float


app = FastAPI(
    title="Traffic Sign Recognition API",
    description="Classifies cropped traffic-sign images into the 43 GTSRB classes. "
                "Research prototype - not validated for real driving.",
    version=__version__,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_predictor: Predictor | None = None


def get_predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        try:
            _predictor = Predictor(os.environ.get("TSR_MODEL_PATH", DEFAULT_MODEL_PATH))
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _predictor


async def _read_upload(file: UploadFile) -> bytes:
    if file.content_type and file.content_type.lower() not in ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported content type '{file.content_type}'. Upload a PNG/JPEG/BMP/WebP/PPM image.")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"File too large; limit is {MAX_BYTES // (1024 * 1024)} MB.")
    if not data:
        raise HTTPException(400, "Empty file.")
    return data


@app.get("/", tags=["meta"])
def root():
    return {"service": "traffic-sign-recognition", "version": __version__, "docs": "/docs"}


@app.get("/health", tags=["meta"])
def health():
    p = get_predictor()
    return {"status": "ok", "model": p.info["model_name"]}


@app.get("/model-info", tags=["meta"])
def model_info():
    return get_predictor().info


@app.get("/classes", tags=["meta"])
def classes():
    return [{"class_id": i, "class_name": n} for i, n in enumerate(CLASS_NAMES)]


@app.post("/predict", response_model=Prediction, tags=["inference"])
async def predict(file: UploadFile = File(..., description="Cropped traffic-sign image"),
                  top_k: int = Query(5, ge=1, le=43)):
    data = await _read_upload(file)
    p = get_predictor()
    try:
        result = p.predict_bytes(data, top_k=top_k)
    except InvalidImageError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"filename": file.filename, **result}


@app.post("/predict/batch", response_model=list[Prediction], tags=["inference"])
async def predict_batch(files: list[UploadFile] = File(...), top_k: int = Query(3, ge=1, le=43)):
    if len(files) > MAX_BATCH:
        raise HTTPException(400, f"At most {MAX_BATCH} files per request.")
    images, names = [], []
    for f in files:
        data = await _read_upload(f)
        try:
            images.append(decode_image(data))
        except InvalidImageError as exc:
            raise HTTPException(400, f"{f.filename}: {exc}") from exc
        names.append(f.filename)
    results = get_predictor().predict_arrays(images, top_k=top_k)
    return [{"filename": n, **r} for n, r in zip(names, results)]
