"""Render scripts/infographic/infographic.html to PNG and PDF with the installed Google Chrome.

Usage:  python scripts/infographic/render_infographic.py
Needs:  pip install playwright   (uses the system Chrome, no browser download)
"""
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "Project Documentation Guidelines" / "Final Presentation & Testing & Reports"
WIDTH = 1400

with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome", headless=True)
    page = browser.new_page(viewport={"width": WIDTH, "height": 1000}, device_scale_factor=2)
    page.goto((HERE / "infographic.html").as_uri(), wait_until="networkidle")
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(800)
    height = page.evaluate("document.querySelector('.page').getBoundingClientRect().height")
    page.set_viewport_size({"width": WIDTH, "height": int(height)})
    png = OUT / "07_Infographic.png"
    page.screenshot(path=str(png), full_page=True)
    pdf = OUT / "07_Infographic.pdf"
    page.pdf(path=str(pdf), width=f"{WIDTH}px", height=f"{int(height) + 2}px",
             print_background=True, margin={"top": "0", "bottom": "0", "left": "0", "right": "0"})
    browser.close()
    print(f"height={int(height)}px\n{png}\n{pdf}")
