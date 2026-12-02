"""TC-20: recorded-video pipeline produces an annotated video with confident, correct-looking labels."""
import cv2
import numpy as np
import pytest
from conftest import MODEL_PATH, ROOT

DEMO = ROOT / "reports" / "demo" / "demo_input.mp4"


@pytest.mark.skipif(not (MODEL_PATH.exists() and DEMO.exists()), reason="model or demo clip missing")
def test_tc20_video_pipeline(tmp_path):
    from tsr.inference import Predictor
    from tsr.video import process_video, propose_regions

    blank = np.full((360, 640, 3), 120, np.uint8)
    assert propose_regions(blank) == []  # no colour regions -> no proposals

    out = tmp_path / "out.mp4"
    stats = process_video(Predictor(MODEL_PATH), str(DEMO), str(out), conf_thr=0.85, max_frames=120)
    assert stats["frames"] == 120
    assert stats["detections"] > 0
    cap = cv2.VideoCapture(str(out))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 120
    cap.release()
