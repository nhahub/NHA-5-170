"""Recorded-video demonstration (objective O-04).

GTSRB models are *classifiers* of cropped signs; they cannot find a sign in a
full frame. The demo therefore uses a lightweight, explainable localisation
stage before classification:

    frame -> HSV colour masks (red / blue / yellow) -> contours -> candidate boxes
          -> crop + classify -> keep confident boxes -> draw

This is a heuristic region proposer, not a trained detector. It works on clear
signs with typical colours and is documented as a known limitation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .inference import Predictor


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2
    class_id: int
    class_name: str
    confidence: float


def propose_regions(frame_bgr: np.ndarray, min_side: int = 18, max_boxes: int = 8) -> list[tuple[int, int, int, int]]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    red = cv2.inRange(hsv, (0, 90, 60), (10, 255, 255)) | cv2.inRange(hsv, (165, 90, 60), (180, 255, 255))
    blue = cv2.inRange(hsv, (100, 120, 50), (130, 255, 255))
    yellow = cv2.inRange(hsv, (15, 110, 110), (35, 255, 255))
    h, w = frame_bgr.shape[:2]
    boxes = []
    kernel = np.ones((3, 3), np.uint8)
    for mask in (red, blue, yellow):
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < min_side or bh < min_side or bw > 0.6 * w or bh > 0.6 * h:
                continue
            if not 0.6 <= bw / bh <= 1.6:  # signs are roughly square in their bounding box
                continue
            pad = int(0.12 * max(bw, bh))
            boxes.append((max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)))
    boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
    return _nms(boxes)[:max_boxes]


def _nms(boxes, iou_thr: float = 0.3):
    kept = []
    for b in boxes:
        if all(_iou(b, k) < iou_thr for k in kept):
            kept.append(b)
    return kept


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def detect_frame(predictor: Predictor, frame_bgr: np.ndarray, conf_thr: float = 0.80) -> list[Detection]:
    boxes = propose_regions(frame_bgr)
    if not boxes:
        return []
    crops = [cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB) for x1, y1, x2, y2 in boxes]
    preds = predictor.predict_arrays(crops, top_k=1)
    return [Detection(b, p["class_id"], p["class_name"], p["confidence"])
            for b, p in zip(boxes, preds) if p["confidence"] >= conf_thr]


def draw(frame_bgr: np.ndarray, dets: list[Detection], fps: float | None = None) -> np.ndarray:
    out = frame_bgr.copy()
    for d in dets:
        x1, y1, x2, y2 = d.box
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{d.class_name} {d.confidence:.0%}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y1)
        cv2.rectangle(out, (x1, ty - th - 4), (x1 + tw + 4, ty), (0, 220, 0), -1)
        cv2.putText(out, label, (x1 + 2, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(out, f"{fps:.1f} FPS", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def process_video(predictor: Predictor, src: str, dst: str, conf_thr: float = 0.80,
                  max_frames: int | None = None) -> dict:
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {src}")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    n, n_det, t0, ema = 0, 0, time.perf_counter(), None
    classes_seen: dict[str, int] = {}
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        tf = time.perf_counter()
        dets = detect_frame(predictor, frame, conf_thr)
        inst = 1.0 / max(time.perf_counter() - tf, 1e-6)
        ema = inst if ema is None else 0.9 * ema + 0.1 * inst
        writer.write(draw(frame, dets, ema))
        n += 1
        n_det += len(dets)
        for d in dets:
            classes_seen[d.class_name] = classes_seen.get(d.class_name, 0) + 1
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0
    return {"frames": n, "detections": n_det, "processing_fps": round(n / elapsed, 2) if elapsed else 0.0,
            "seconds": round(elapsed, 2), "resolution": f"{w}x{h}", "classes_seen": classes_seen}
