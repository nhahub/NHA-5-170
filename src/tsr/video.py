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
                  max_frames: int | None = None, record: list | None = None) -> dict:
    """Annotate a video. If ``record`` is a list, the detections of every frame are appended to it."""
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
        if record is not None:
            record.append(dets)
        for d in dets:
            classes_seen[d.class_name] = classes_seen.get(d.class_name, 0) + 1
    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0
    return {"frames": n, "detections": n_det, "processing_fps": round(n / elapsed, 2) if elapsed else 0.0,
            "seconds": round(elapsed, 2), "resolution": f"{w}x{h}", "classes_seen": classes_seen}


MIN_CORRECT_FRAMES = 3  # a sign counts as recognised when labelled correctly in >= 3 frames (0.12 s at 25 FPS)


def _center_inside(det_box, gt_box) -> bool:
    cx, cy = (det_box[0] + det_box[2]) / 2, (det_box[1] + det_box[3]) / 2
    return gt_box[0] <= cx <= gt_box[2] and gt_box[1] <= cy <= gt_box[3]


def score_against_ground_truth(frame_dets: list[list[Detection]], gt: dict,
                               min_correct_frames: int = MIN_CORRECT_FRAMES) -> dict:
    """Compare per-frame detections with the clip's ground truth (written by make_demo_video.py).

    A detection belongs to a ground-truth sign visible in the same frame when the centre of the
    detection box lies inside the sign's box. Matched detections are correct or wrong labels;
    unmatched detections are false positives (background regions).
    """
    signs = {s["sign"]: {**s, "correct_frames": 0, "wrong_frames": 0, "wrong_labels": {}} for s in gt["signs"]}
    false_pos = 0
    for t, dets in enumerate(frame_dets):
        visible = gt["frame_boxes"][t] if t < len(gt["frame_boxes"]) else []
        for d in dets:
            match = next((v for v in visible if _center_inside(d.box, v["box"])), None)
            if match is None:
                false_pos += 1
                continue
            s = signs[match["sign"]]
            if d.class_id == match["class_id"]:
                s["correct_frames"] += 1
            else:
                s["wrong_frames"] += 1
                s["wrong_labels"][d.class_name] = s["wrong_labels"].get(d.class_name, 0) + 1
    per_sign = list(signs.values())
    in_clip = [s for s in per_sign if s["frames_visible"] > 0]
    recognised = [s for s in in_clip if s["correct_frames"] >= min_correct_frames]
    wrong = [s for s in in_clip if s["wrong_frames"] > 0]
    return {
        "signs_in_clip": len(in_clip),
        "signs_recognised": len(recognised),
        "signs_missed": len(in_clip) - len(recognised),
        "signs_with_wrong_label": len(wrong),
        "wrong_label_detections": int(sum(s["wrong_frames"] for s in in_clip)),
        "false_positive_detections": false_pos,
        "recognised_classes": [s["class_name"] for s in recognised],
        "missed_classes": sorted(s["class_name"] for s in in_clip if s["correct_frames"] < min_correct_frames),
        "rule": (f"a sign is recognised when it is labelled correctly in >= {min_correct_frames} frames; a detection "
                 f"belongs to a sign when its box centre lies inside the ground-truth box in that frame"),
        "per_sign": [{k: s[k] for k in ("sign", "class_id", "class_name", "first_frame", "last_frame",
                                         "frames_visible", "correct_frames", "wrong_frames", "wrong_labels")}
                     for s in per_sign],
    }
