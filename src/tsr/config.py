"""Central configuration: paths, seeds and default hyper-parameters."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "GTSRB"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

TRAIN_IMAGES_DIR = RAW_DIR / "Final_Training" / "Images"
TEST_IMAGES_DIR = RAW_DIR / "Final_Test" / "Images"
# The test ground-truth zip extracts GT-final_test.csv next to the GTSRB folder.
TEST_GT_CANDIDATES = [DATA_DIR / "raw" / "GT-final_test.csv", RAW_DIR / "GT-final_test.csv"]

NUM_CLASSES = 43
SEED = 42
VAL_TRACK_FRACTION = 0.2  # fraction of physical-sign tracks per class held out for validation

# ImageNet statistics are used for every model so one preprocessing path serves all of them.
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

DEFAULT_MODEL_PATH = Path(os.environ.get("TSR_MODEL_PATH", MODELS_DIR / "best_model.pt"))

for _d in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int = SEED) -> None:
    """Make experiments reproducible (as far as CPU/GPU kernels allow)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
