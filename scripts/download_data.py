"""Download and extract the official GTSRB archives into data/raw/.

Source: Ruhr-Universitaet Bochum / INI benchmark mirror (https://benchmark.ini.rub.de).
Usage:  python scripts/download_data.py
"""
from __future__ import annotations

import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370"
FILES = ["GTSRB_Final_Training_Images.zip", "GTSRB_Final_Test_Images.zip", "GTSRB_Final_Test_GT.zip"]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dst = RAW / name
        if not dst.exists():
            print(f"downloading {name} ...", flush=True)
            urllib.request.urlretrieve(f"{BASE}/{name}", dst)
        print(f"extracting {name} ...", flush=True)
        with zipfile.ZipFile(dst) as zf:
            zf.extractall(RAW)
    ok = (RAW / "GTSRB" / "Final_Training" / "Images").exists() and (RAW / "GT-final_test.csv").exists()
    print("dataset ready" if ok else "dataset layout unexpected - check data/raw", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
