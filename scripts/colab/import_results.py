"""Import the Colab results zip into the project (models/ and reports/).

    python scripts/colab/import_results.py [path/to/tsr_gpu_results.zip]

Without an argument the newest tsr_gpu_results*.zip in the project folder or in
~/Downloads is used.
"""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def find_zip() -> Path:
    if len(sys.argv) > 1:
        return Path(sys.argv[1])
    cands = list(ROOT.glob("tsr_gpu_results*.zip")) + list((Path.home() / "Downloads").glob("tsr_gpu_results*.zip"))
    if not cands:
        sys.exit("tsr_gpu_results.zip not found (project folder or Downloads)")
    return max(cands, key=lambda p: p.stat().st_mtime)


def main() -> None:
    z = find_zip()
    with zipfile.ZipFile(z) as zf:
        names = [n for n in zf.namelist() if n.startswith(("models/", "reports/")) and not n.endswith("/")]
        for n in names:
            dst = ROOT / n
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(zf.read(n))
            print("imported", n)
    print(f"done ({len(names)} files from {z})")


if __name__ == "__main__":
    main()
