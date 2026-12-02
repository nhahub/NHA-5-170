import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

__all__ = ["ROOT", "MODEL_PATH", "SAMPLES"]
MODEL_PATH = ROOT / "models" / "best_model.pt"
SAMPLES = sorted((ROOT / "app" / "samples").glob("class_*.png"))
