"""Fill scripts/infographic/infographic_template.html with the numbers in reports/ and render it to
PNG and PDF with the installed Google Chrome. No number in the infographic is typed by hand.

Usage:  python scripts/infographic/render_infographic.py
Needs:  pip install playwright   (uses the system Chrome, no browser download)
"""
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REP = ROOT / "reports"
OUT = ROOT / "Project Documentation Guidelines" / "Final Presentation & Testing & Reports"
WIDTH = 1400
NAMES = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}
KIND = {"baseline_cnn": "Custom CNN", "resnet18": "Transfer learning", "mobilenet_v2": "Transfer learning"}


def load(name, default=None):
    p = REP / name
    return json.loads(p.read_text()) if p.exists() else (default if default is not None else {})


def bar(v, lo=0.95):  # accuracy / F1 bars start at 95%
    return max(2.0, min(100.0, (v - lo) / (1 - lo) * 100))


def values() -> dict:
    sel, vid = load("selected_model.json"), load("video_benchmark.json")
    comp = pd.read_csv(REP / "model_comparison.csv").set_index("model")
    best = sel["model"]
    acc = sel.get("test_acc_mean", sel["accuracy"])
    f1 = sel.get("test_macro_f1_mean", sel["macro_f1"])
    seeds = sel.get("seeds", 1)

    cards = []
    order = ["resnet18", best, "mobilenet_v2"] if best == "baseline_cnn" else ["baseline_cnn", best, "mobilenet_v2"]
    for m in dict.fromkeys(order):
        if m not in comp.index:
            continue
        r = comp.loc[m]
        win = m == best
        col = "var(--amber)" if win else "var(--blue)"
        lat_col = "var(--green)" if r.latency_ms_mean < 50 else "#fb923c"
        a, a_sd = r.get("test_acc_mean", r.accuracy), r.get("test_acc_std", float("nan"))
        f, f_sd = r.get("test_macro_f1_mean", r.macro_f1), r.get("test_macro_f1_std", float("nan"))
        sd_a = "" if pd.isna(a_sd) else f" <small style='color:var(--muted)'>± {a_sd:.2%}</small>"
        sd_f = "" if pd.isna(f_sd) else f" <small style='color:var(--muted)'>± {f_sd:.4f}</small>"
        cards.append(f'''      <div class="card model{' win' if win else ''}">
        {'<span class="ribbon">★ DEPLOYED</span>' if win else ''}
        <h3>{NAMES[m]}</h3><div class="meta">{KIND[m]} · {int(r.img_size)} px · {r.params / 1e6:.2f} M params · {r.size_mb:.1f} MB</div>
        <div class="metric"><div class="row"><span>Test accuracy</span><b>{a:.2%}{sd_a}</b></div><div class="bar"><i style="width:{bar(a):.1f}%;--c:{col}"></i></div></div>
        <div class="metric"><div class="row"><span>Test macro F1</span><b>{f:.4f}{sd_f}</b></div><div class="bar"><i style="width:{bar(f):.1f}%;--c:{col}"></i></div></div>
        <div class="metric"><div class="row"><span>E2E CPU latency (budget 100 ms)</span><b>{r.latency_ms_mean:.1f} ms</b></div><div class="bar budget"><i style="width:{min(100, r.latency_ms_mean):.1f}%;--c:{lat_col}"></i></div></div>
      </div>''')

    if best == "baseline_cnn" and "resnet18" in comp.index:
        b, r = comp.loc["baseline_cnn"], comp.loc["resnet18"]
        df = r.get("test_macro_f1_mean", r.macro_f1) - b.get("test_macro_f1_mean", b.macro_f1)
        bv, rv = b.get("val_macro_f1_mean", float("nan")), r.get("val_macro_f1_mean", float("nan"))
        quality = (f"it has the <b>highest mean validation macro F1</b> ({bv:.4f} vs ResNet-18 {rv:.4f})" if bv >= rv else
                   f"its test macro F1 is within <b>{abs(df):.4f}</b> of ResNet-18")
        why = (f"<b>Why the small model wins:</b> it was chosen on <b>validation</b> results only. Over {seeds} seeds "
               f"{quality}, while it is <b>~{r.latency_ms_mean / b.latency_ms_mean:.0f}× faster</b> "
               f"and <b>~{r.size_mb / b.size_mb:.0f}× smaller</b> — the best trade-off for a normal laptop CPU.")
    else:
        why = f"<b>Deployed:</b> {NAMES.get(best, best)} — {sel.get('selection_rule', '')}"

    conf = []
    for c in sel.get("top_confusions", [])[:3]:
        conf.append(f'''        <div class="conf"><img src="../../app/samples/class_{c['true']:02d}.png"><span class="ar">→</span><img src="../../app/samples/class_{c['pred']:02d}.png"><p><b>{c['true_name']} → {c['pred_name']}</b><br>{c['count']} of 12,630 test images</p></div>''')

    tests_total = tests_pass = auto = 0
    xml = REP / "test_results.xml"
    if xml.exists():
        root = ET.parse(xml).getroot()
        suite = root if root.tag == "testsuite" else root.find("testsuite")
        t, f_, e, sk = (int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
        auto = t
        tests_pass, tests_total = t - f_ - e - sk, t
    manual = load("manual_tests.json", [])
    m_pass = sum(1 for m in manual if m.get("status") == "PASS")
    note = ", all passing" if tests_pass == tests_total and m_pass == len(manual) else ""

    return {
        "acc_big": f"{acc * 100:.1f}", "acc": f"{acc:.2%}",
        "acc_sub": f"mean of {seeds} seeds · 12,630 test images" if seeds > 1 else "official test set · 12,630 images",
        "f1": f"{f1:.4f}", "f1_short": f"{f1:.3f}",
        "f1_sub": f"± {sel.get('test_macro_f1_std') or 0:.4f} over seeds" if seeds > 1 else "all 43 classes weighted equally",
        "lat_short": f"{sel['latency_ms_mean']:.0f}", "lat_p95": f"{sel['latency_ms_p95']:.0f}",
        "fps": f"{vid.get('processing_fps', 0):.1f}", "size_mb": f"{sel['size_mb']:.1f}", "params_m": f"{sel['params'] / 1e6:.2f}",
        "seeds": str(seeds), "model_cards": "\n".join(cards), "why": why, "confusions": "\n".join(conf),
        "vid_rec": str(vid.get("signs_recognised", "-")), "vid_in": str(vid.get("signs_in_clip", "-")),
        "vid_wrong": str(vid.get("signs_with_wrong_label", "-")),
        "tests_pass": str(tests_pass + m_pass), "tests_total": str(tests_total + len(manual)),
        "auto": str(auto), "manual": str(len(manual)), "tests_note": note,
    }


def main() -> None:
    html = (HERE / "infographic_template.html").read_text(encoding="utf-8")
    for k, v in values().items():
        html = html.replace("{{" + k + "}}", v)
    assert "{{" not in html, "unfilled placeholder"
    page_path = HERE / "infographic.html"
    page_path.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": WIDTH, "height": 1000}, device_scale_factor=2)
        page.goto(page_path.as_uri(), wait_until="networkidle")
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


if __name__ == "__main__":
    main()
