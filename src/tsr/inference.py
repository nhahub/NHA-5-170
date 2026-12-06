"""Predictor used by the API, the Streamlit UI and the video demo."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from .config import DEFAULT_MODEL_PATH
from .models import count_parameters, load_checkpoint
from .preprocess import decode_image, preprocess_array, to_tensor


class Predictor:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, threads: int = 2):
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        torch.set_num_threads(threads)
        self.model, self.meta = load_checkpoint(path)
        self.img_size: int = self.meta["img_size"]
        self.clahe: bool = self.meta.get("clahe", True)
        self.class_names: list[str] = self.meta["class_names"]
        self.model_path = path

    @property
    def info(self) -> dict:
        return {
            "model_name": self.meta["model_name"], "img_size": self.img_size,
            "num_classes": len(self.class_names), "parameters": count_parameters(self.model),
            "val_macro_f1": self.meta.get("val_macro_f1"), "preprocessing": self.meta.get("preprocessing"),
            "checkpoint": self.model_path.name,
        }

    @torch.no_grad()
    def predict_arrays(self, images_rgb: list[np.ndarray], top_k: int = 5) -> list[dict]:
        if not images_rgb:
            return []
        t0 = time.perf_counter()
        batch = np.stack([preprocess_array(im, self.img_size, self.clahe) for im in images_rgb])
        probs = torch.softmax(self.model(to_tensor(batch)), dim=1).numpy()
        latency = (time.perf_counter() - t0) * 1000 / len(images_rgb)
        out = []
        for pr in probs:
            idx = np.argsort(-pr)[:top_k]
            out.append({
                "class_id": int(idx[0]), "class_name": self.class_names[idx[0]],
                "confidence": float(pr[idx[0]]),
                "top_k": [{"class_id": int(i), "class_name": self.class_names[i], "confidence": float(pr[i])}
                          for i in idx],
                "latency_ms": round(latency, 2),
            })
        return out

    def predict_array(self, image_rgb: np.ndarray, top_k: int = 5) -> dict:
        return self.predict_arrays([image_rgb], top_k)[0]

    def predict_bytes(self, data: bytes, top_k: int = 5) -> dict:
        return self.predict_array(decode_image(data), top_k)
