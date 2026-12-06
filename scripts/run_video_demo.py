"""Run the recorded-video demo and benchmark FPS (objective O-04).

Usage: python scripts/run_video_demo.py [--src reports/demo/demo_input.mp4] [--conf 0.85]
Writes reports/demo/demo_output.mp4 and reports/video_benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from tsr.inference import Predictor  # noqa: E402
from tsr.video import detect_frame, draw, process_video, score_against_ground_truth  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "reports" / "demo" / "demo_input.mp4"))
    ap.add_argument("--dst", default=str(ROOT / "reports" / "demo" / "demo_output.mp4"))
    ap.add_argument("--conf", type=float, default=0.85)
    args = ap.parse_args()

    pred = Predictor(threads=4)
    frame_dets: list = []
    stats = process_video(pred, args.src, args.dst, conf_thr=args.conf, record=frame_dets)
    stats.update({"model": pred.info["model_name"], "confidence_threshold": args.conf,
                  "cpu": platform.processor(), "platform": platform.platform(),
                  "note": "Synthetic clip built from GTSRB test images; HSV colour region proposals + classifier."})
    gt_path = Path(args.src).with_name("demo_ground_truth.json")
    if gt_path.exists():  # every count below is computed here - nothing is typed by hand
        score = score_against_ground_truth(frame_dets, json.loads(gt_path.read_text()))
        stats.update({k: v for k, v in score.items() if k != "per_sign"})
        stats["per_sign"] = score["per_sign"]
        stats["computed_by"] = "scripts/run_video_demo.py + tsr.video.score_against_ground_truth"
    (ROOT / "reports" / "video_benchmark.json").write_text(json.dumps(stats, indent=2))

    # Save a few annotated stills for the report.
    cap = cv2.VideoCapture(args.src)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for j, idx in enumerate([int(total * f) for f in (0.2, 0.45, 0.7)]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            cv2.imwrite(str(ROOT / "reports" / "figures" / f"video_frame_{j + 1}.png"),
                        draw(frame, detect_frame(pred, frame, args.conf)))
    cap.release()
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
