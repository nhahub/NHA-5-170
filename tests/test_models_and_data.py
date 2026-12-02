"""TC-06 .. TC-09: model shapes, leakage-safe split, class weights."""
import numpy as np
import pandas as pd
import pytest
import torch

from tsr.config import TRAIN_IMAGES_DIR
from tsr.data import class_weights, track_level_split
from tsr.models import DEFAULT_IMG_SIZE, build_model


@pytest.mark.parametrize("name", list(DEFAULT_IMG_SIZE))
def test_tc06_models_output_43_logits(name):
    m = build_model(name, 43, pretrained=False).eval()
    s = DEFAULT_IMG_SIZE[name]
    with torch.no_grad():
        out = m(torch.zeros(2, 3, s, s))
    assert tuple(out.shape) == (2, 43)


def test_tc07_track_split_is_disjoint_and_covers_all_classes():
    rows = [{"ClassId": c, "group": f"{c}_{t}"} for c in range(43) for t in range(6) for _ in range(5)]
    df = pd.DataFrame(rows)
    tr, va = track_level_split(df)
    assert not set(df["group"][tr]) & set(df["group"][va])
    assert set(df["ClassId"][tr]) == set(range(43)) == set(df["ClassId"][va])


def test_tc08_class_weights_favour_rare_classes():
    y = np.array([0] * 100 + [1] * 10)
    w = class_weights(y, 2)
    assert w[1] > w[0]
    assert abs(float(w.mean()) - 1.0) < 1e-6


@pytest.mark.skipif(not TRAIN_IMAGES_DIR.exists(), reason="GTSRB not downloaded")
def test_tc09_real_gtsrb_split_has_no_track_leakage():
    from tsr.data import build_train_index
    df = build_train_index()
    tr, va = track_level_split(df)
    assert len(df) == 39209
    assert not set(df["group"][tr]) & set(df["group"][va])
    assert 0.15 < va.mean() < 0.25
