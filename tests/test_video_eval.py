"""TC-21: the video demo numbers are computed from the clip's ground truth, not typed by hand."""
import json

import pytest
from conftest import ROOT

from tsr.video import Detection, score_against_ground_truth

GT = {
    "signs": [
        {"sign": 0, "class_id": 14, "class_name": "Stop", "first_frame": 0, "last_frame": 3, "frames_visible": 4},
        {"sign": 1, "class_id": 1, "class_name": "Speed limit (30km/h)", "first_frame": 1, "last_frame": 3,
         "frames_visible": 3},
    ],
    "frame_boxes": [
        [{"sign": 0, "class_id": 14, "box": [10, 10, 50, 50]}],
        [{"sign": 0, "class_id": 14, "box": [10, 10, 50, 50]}, {"sign": 1, "class_id": 1, "box": [100, 10, 140, 50]}],
        [{"sign": 0, "class_id": 14, "box": [10, 10, 50, 50]}, {"sign": 1, "class_id": 1, "box": [100, 10, 140, 50]}],
        [{"sign": 0, "class_id": 14, "box": [10, 10, 50, 50]}, {"sign": 1, "class_id": 1, "box": [100, 10, 140, 50]}],
    ],
}


def det(box, cid, name="x"):
    return Detection(tuple(box), cid, name, 0.99)


def test_tc21_scoring_rules():
    frames = [
        [det([12, 12, 48, 48], 14)],
        [det([12, 12, 48, 48], 14), det([102, 12, 138, 48], 2, "Speed limit (50km/h)")],  # wrong label
        [det([12, 12, 48, 48], 14), det([300, 300, 340, 340], 5)],                         # false positive
        [det([12, 12, 48, 48], 14)],
    ]
    r = score_against_ground_truth(frames, GT, min_correct_frames=3)
    assert r["signs_in_clip"] == 2
    assert r["signs_recognised"] == 1 and r["recognised_classes"] == ["Stop"]
    assert r["signs_missed"] == 1 and r["missed_classes"] == ["Speed limit (30km/h)"]
    assert r["signs_with_wrong_label"] == 1 and r["wrong_label_detections"] == 1
    assert r["false_positive_detections"] == 1


BENCH = ROOT / "reports" / "video_benchmark.json"


@pytest.mark.skipif(not BENCH.exists(), reason="video benchmark not generated")
def test_tc21_benchmark_file_is_generated_and_consistent():
    b = json.loads(BENCH.read_text())
    assert b.get("computed_by"), "video_benchmark.json must be produced by run_video_demo.py"
    per = b["per_sign"]
    assert b["signs_in_clip"] == sum(1 for s in per if s["frames_visible"] > 0)
    assert b["signs_recognised"] + b["signs_missed"] == b["signs_in_clip"]
    assert b["signs_recognised"] == sum(1 for s in per if s["correct_frames"] >= 3)
    assert b["wrong_label_detections"] == sum(s["wrong_frames"] for s in per)
