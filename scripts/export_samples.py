"""Export one GTSRB *test* image per class as PNG into app/samples/ (for the UI and API tests)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import cv2  # noqa: E402

from tsr.data import build_test_index  # noqa: E402


def main() -> None:
    out = ROOT / "app" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    te = build_test_index()
    for cid, sub in te[te["Width"] >= 40].groupby("ClassId"):
        row = sub.sample(1, random_state=1).iloc[0]
        cv2.imwrite(str(out / f"class_{cid:02d}.png"), cv2.imread(row["path"]))
    print(f"exported {len(list(out.glob('*.png')))} samples to {out}")


if __name__ == "__main__":
    main()
