"""TC-10 .. TC-18: FastAPI end-to-end behaviour (requires a trained model)."""
import io

import cv2
import numpy as np
import pytest
from conftest import MODEL_PATH, SAMPLES

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="models/best_model.pt not trained yet")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from api.main import app
    return TestClient(app)


def test_tc10_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_tc11_classes_and_model_info(client):
    assert len(client.get("/classes").json()) == 43
    info = client.get("/model-info").json()
    assert info["num_classes"] == 43 and info["img_size"] in (32, 48, 64)


def test_tc12_predict_valid_image_returns_class_and_confidence(client):
    path = SAMPLES[14]  # class 14 = Stop
    r = client.post("/predict", files={"file": (path.name, path.read_bytes(), "image/png")})
    body = r.json()
    assert r.status_code == 200
    assert body["class_id"] == 14 and body["class_name"] == "Stop"
    assert 0.0 <= body["confidence"] <= 1.0 and len(body["top_k"]) == 5


def test_tc13_sample_accuracy_at_least_90_percent(client):
    correct = 0
    for p in SAMPLES:
        r = client.post("/predict", files={"file": (p.name, p.read_bytes(), "image/png")})
        correct += r.json()["class_id"] == int(p.stem.split("_")[1])
    assert correct / len(SAMPLES) >= 0.90


def test_tc14_corrupt_file_returns_400(client):
    r = client.post("/predict", files={"file": ("bad.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_tc15_wrong_content_type_returns_415(client):
    r = client.post("/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_tc16_empty_file_returns_400(client):
    r = client.post("/predict", files={"file": ("e.png", b"", "image/png")})
    assert r.status_code == 400


def test_tc17_oversized_file_returns_413(client):
    big = b"\x00" * (5 * 1024 * 1024 + 10)
    r = client.post("/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_tc18_batch_prediction_and_missing_file(client):
    files = [("files", (p.name, p.read_bytes(), "image/png")) for p in SAMPLES[:4]]
    r = client.post("/predict/batch", files=files)
    assert r.status_code == 200 and len(r.json()) == 4
    assert client.post("/predict").status_code == 422


def test_tc19_latency_under_100ms(client):
    img = cv2.imencode(".png", np.zeros((64, 64, 3), np.uint8))[1].tobytes()
    lat = [client.post("/predict", files={"file": ("z.png", io.BytesIO(img), "image/png")}).json()["latency_ms"]
           for _ in range(10)]
    assert np.median(lat) < 100
