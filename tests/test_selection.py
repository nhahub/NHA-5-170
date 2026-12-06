"""TC-22: the deployed model is chosen on validation results only; TC-23: CLAHE switch for the ablation."""
import json

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from tsr.evaluate import F1_TOLERANCE, select
from tsr.preprocess import preprocess_array


def test_tc22_selection_ignores_test_scores():
    table = pd.DataFrame([
        # family,      val F1 mean, test F1 mean, latency mean, p95
        {"model": "big", "val_macro_f1_mean": 0.990, "test_macro_f1_mean": 0.999, "latency_ms_mean": 80, "latency_ms_p95": 95},
        {"model": "small", "val_macro_f1_mean": 0.990 - F1_TOLERANCE / 2, "test_macro_f1_mean": 0.950,
         "latency_ms_mean": 20, "latency_ms_p95": 30},
        {"model": "slow", "val_macro_f1_mean": 0.995, "test_macro_f1_mean": 0.999, "latency_ms_mean": 150, "latency_ms_p95": 180},
    ])
    # 'slow' has the best validation F1 but breaks the latency budget; the band is measured from
    # 0.995, so only 'big' (0.990) is inside it and meets the budget.
    assert select(table, "val_macro_f1_mean") == "big"
    fast = table[table.model != "slow"]
    # Within tolerance on validation -> the fastest wins, even though its test score is far lower.
    assert select(fast, "val_macro_f1_mean") == "small"


SEL = ROOT / "reports" / "selected_model.json"


@pytest.mark.skipif(not SEL.exists(), reason="selection not run")
def test_tc22_selected_model_record():
    sel = json.loads(SEL.read_text())
    assert sel.get("selection_data") == "validation"
    assert "VALIDATION" in sel["selection_rule"]
    assert sel["selection_audit"]["v2 rule: mean validation macro F1 + latency (USED)"] == sel["model"]


def test_tc23_clahe_switch():
    rng = np.random.default_rng(0)
    img = (rng.random((40, 40, 3)) * 60).astype(np.uint8)  # dark image
    with_clahe = preprocess_array(img, 48)
    without = preprocess_array(img, 48, clahe=False)
    assert with_clahe.shape == without.shape == (48, 48, 3)
    assert with_clahe.mean() > without.mean()  # CLAHE brightens/contrasts dark images
