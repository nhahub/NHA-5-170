"""Create a reproducible *synthetic* recorded clip for the video demo (task T-11).

No licensed real dash-cam footage is bundled with the project, so this script
composes a simple road scene and moves real GTSRB **test-set** sign images
through it (signs grow as the virtual car approaches). Test images are never
used for training, so the clip is unseen data for the model. Results on this
clip demonstrate the pipeline only - they are NOT evidence of real-road
performance.

The script also writes the ground truth of the clip (which sign, in which frames, where) to
reports/demo/demo_ground_truth.json, so scripts/run_video_demo.py can score the demo automatically.

Usage: python scripts/make_demo_video.py [--seconds 16] [--out reports/demo/demo_input.mp4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from tsr.classes import CLASS_NAMES  # noqa: E402
from tsr.data import build_test_index  # noqa: E402

W, H, FPS = 640, 360, 25


def road_background(t: int) -> np.ndarray:
    img = np.zeros((H, W, 3), np.uint8)
    img[: H // 2] = (235, 206, 170)  # sky (BGR)
    img[H // 2:] = (60, 120, 60)  # grass
    road = np.array([[W // 2 - 20, H // 2], [W // 2 + 20, H // 2], [W - 40, H], [40, H]], np.int32)
    cv2.fillPoly(img, [road], (80, 80, 80))
    for k in range(8):  # moving lane dashes
        z = ((k * 0.125 + t * 0.02) % 1.0)
        y1 = int(H // 2 + z ** 2 * H // 2)
        y2 = int(H // 2 + min(1.0, (z + 0.05)) ** 2 * H // 2)
        cv2.line(img, (W // 2, y1), (W // 2, y2), (230, 230, 230), max(1, int(1 + 5 * z)))
    noise = np.random.default_rng(t).normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "reports" / "demo" / "demo_input.mp4"))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    te = build_test_index()
    rng = np.random.default_rng(args.seed)
    big = te[(te["Width"] >= 60)]
    chosen = big.groupby("ClassId").sample(1, random_state=args.seed).sample(frac=1, random_state=args.seed)
    n_frames = args.seconds * FPS
    per_sign = 40  # frames each sign is visible
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    schedule = []  # (start_frame, image, side)
    for i, (_, row) in enumerate(chosen.iterrows()):
        start = i * 18
        if start + per_sign > n_frames:
            break
        schedule.append((start, cv2.imread(row["path"]), 1 if i % 2 == 0 else -1, int(row["ClassId"]),
                         Path(row["path"]).name))
    gt_frames: list[list[dict]] = []
    for t in range(n_frames):
        frame = road_background(t)
        visible = []
        for sign_idx, (start, sign, side, cid, _) in enumerate(schedule):
            k = t - start
            if not 0 <= k < per_sign:
                continue
            p = k / per_sign
            size = int(34 + 90 * p ** 1.5)
            cx = int(W // 2 + side * (40 + 260 * p ** 1.3))
            cy = int(H // 2 - 20 - 80 * p)
            s = cv2.resize(sign, (size, size), interpolation=cv2.INTER_CUBIC)
            x1, y1 = cx - size // 2, cy - size // 2
            x2, y2 = x1 + size, y1 + size
            if x1 < 0 or y1 < 0 or x2 > W or y2 > H:
                continue
            frame[y1:y2, x1:x2] = s
            visible.append({"sign": sign_idx, "class_id": cid, "box": [x1, y1, x2, y2]})
        gt_frames.append(visible)
        if rng.random() < 0.15:  # occasional motion blur
            frame = cv2.blur(frame, (5, 1))
        vw.write(frame)
    vw.release()
    signs = []
    for sign_idx, (start, _, side, cid, fname) in enumerate(schedule):
        frames = [t for t, vis in enumerate(gt_frames) if any(v["sign"] == sign_idx for v in vis)]
        signs.append({"sign": sign_idx, "class_id": cid, "class_name": CLASS_NAMES[cid], "test_file": fname,
                      "side": "right" if side > 0 else "left", "first_frame": frames[0] if frames else None,
                      "last_frame": frames[-1] if frames else None, "frames_visible": len(frames)})
    gt = {"video": Path(args.out).name, "frames": n_frames, "fps": FPS, "resolution": f"{W}x{H}", "seed": args.seed,
          "signs": signs, "frame_boxes": gt_frames,
          "note": "Generated together with the clip by scripts/make_demo_video.py; boxes are [x1, y1, x2, y2]."}
    gt_path = Path(args.out).with_name("demo_ground_truth.json")
    gt_path.write_text(json.dumps(gt))
    print(f"wrote {args.out}: {n_frames} frames, {len(schedule)} signs, classes={[s[3] for s in schedule]}")
    print(f"wrote {gt_path}")


if __name__ == "__main__":
    main()
