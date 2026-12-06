"""Generate the final presentation (16:9 .pptx) from reports/* and diagrams."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
REP, FIG, DIA = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "docs" / "diagrams"
OUT = ROOT / "Project Documentation Guidelines" / "Final Presentation & Testing & Reports" / "06_Final_Presentation.pptx"
NAVY, ORANGE, GREY, WHITE = RGBColor(0x1F, 0x38, 0x64), RGBColor(0xDD, 0x6B, 0x20), RGBColor(0x55, 0x5F, 0x6D), RGBColor(255, 255, 255)
NAMES = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}


def load(n, default=None):
    p = REP / n
    return json.loads(p.read_text()) if p.exists() else (default or {})


prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W, H = prs.slide_width, prs.slide_height


def bar(slide, title, num):
    s = slide.shapes.add_shape(1, 0, 0, W, Inches(1.0)); s.fill.solid(); s.fill.fore_color.rgb = NAVY; s.line.fill.background()
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.18), Inches(11.5), Inches(0.7)).text_frame
    tb.text = title; tb.paragraphs[0].runs[0].font.size = Pt(28); tb.paragraphs[0].runs[0].font.bold = True
    tb.paragraphs[0].runs[0].font.color.rgb = WHITE
    ft = slide.shapes.add_textbox(Inches(0.5), H - Inches(0.45), Inches(12.3), Inches(0.35)).text_frame
    ft.text = f"Traffic Sign Recognition | DEPI NHA-5-170          {num}"
    ft.paragraphs[0].alignment = PP_ALIGN.RIGHT
    ft.paragraphs[0].runs[0].font.size = Pt(10); ft.paragraphs[0].runs[0].font.color.rgb = GREY


def bullets(slide, items, x=0.6, y=1.3, w=6.2, h=5.5, size=18):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        sub = it.startswith("  ")
        p.text = ("– " if sub else "• ") + it.strip()
        p.level = 1 if sub else 0
        p.space_after = Pt(8)
        for r in p.runs:
            r.font.size = Pt(size - 3 if sub else size); r.font.color.rgb = GREY if sub else RGBColor(0x1A, 0x20, 0x2C)


def pic(slide, path, x, y, w=None, h=None):
    if Path(path).exists():
        slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def table(slide, headers, rows, x, y, w, size=14):
    shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(0.4 * (len(rows) + 1)))
    t = shape.table
    for j, h in enumerate(headers):
        c = t.cell(0, j); c.text = h
        c.fill.solid(); c.fill.fore_color.rgb = NAVY
        r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    for i, row in enumerate(rows, 1):
        for j, v in enumerate(row):
            c = t.cell(i, j); c.text = str(v)
            c.text_frame.paragraphs[0].runs[0].font.size = Pt(size)


def kpi(slide, x, y, value, label, color=NAVY):
    s = slide.shapes.add_shape(5, Inches(x), Inches(y), Inches(2.9), Inches(1.5))
    s.fill.solid(); s.fill.fore_color.rgb = RGBColor(0xEE, 0xF2, 0xF8); s.line.color.rgb = color
    tf = s.text_frame; tf.text = value
    tf.paragraphs[0].runs[0].font.size = Pt(30); tf.paragraphs[0].runs[0].font.bold = True; tf.paragraphs[0].runs[0].font.color.rgb = color
    p = tf.add_paragraph(); p.text = label; p.runs[0].font.size = Pt(13); p.runs[0].font.color.rgb = GREY
    for p in tf.paragraphs:
        p.alignment = PP_ALIGN.CENTER


sel, eda, vid = load("selected_model.json"), load("eda_summary.json"), load("video_benchmark.json")
comp = pd.read_csv(REP / "model_comparison.csv") if (REP / "model_comparison.csv").exists() else pd.DataFrame()
abl = comp[comp["model"].str.endswith("_noclahe")] if not comp.empty else comp
comp = comp[~comp["model"].str.endswith("_noclahe")] if not comp.empty else comp
best = NAMES.get(sel.get("model"), sel.get("model", "-"))
SEEDS = sel.get("seeds", 1)


def pm(m, sd, d=4, pct=False):
    if pd.isna(m):
        return "-"
    if pct:
        return f"{m:.2%}" + ("" if pd.isna(sd) else f" ± {sd:.2%}")
    return f"{m:.{d}f}" + ("" if pd.isna(sd) else f" ± {sd:.{d}f}")
n = 0

# 1 title
s = prs.slides.add_slide(BLANK); n += 1
bg = s.shapes.add_shape(1, 0, 0, W, H); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
tf = s.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(11.5), Inches(3.5)).text_frame; tf.word_wrap = True
tf.text = "Traffic Sign Recognition System Using Deep Learning"
tf.paragraphs[0].runs[0].font.size = Pt(40); tf.paragraphs[0].runs[0].font.bold = True; tf.paragraphs[0].runs[0].font.color.rgb = WHITE
for line, sz in [("GTSRB · PyTorch · FastAPI · Streamlit", 22), ("Traffic Vision Team (NHA-5-170) — DEPI ML Diploma Graduation Project", 18),
                 ("Abanoub · Moussa · Mohamed Ibrahim · Peter", 18), ("4 December 2026  ·  revised 5 December 2026", 16)]:
    p = tf.add_paragraph(); p.text = line; p.space_before = Pt(12)
    p.runs[0].font.size = Pt(sz); p.runs[0].font.color.rgb = RGBColor(0xCB, 0xD5, 0xE1)

# 2 problem & objectives
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Problem & Objectives", n)
bullets(s, ["Commercial ADAS sign recognition is closed and hardware-bound",
            "Academic GTSRB models stop at offline scores — no usable service",
            "Goal: open, reproducible, deployable prototype",
            "  O-01 leakage-safe, documented data pipeline",
            "  O-02 ≥2 models, ≥95% accuracy, ≥0.90 macro F1",
            "  O-03 REST API + web UI with error handling",
            "  O-04 recorded-video feasibility demo (FPS reported)",
            "Not a driving-safety system"], w=12)

# 3 dataset
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Dataset & EDA — GTSRB", n)
bullets(s, [f"{eda.get('train_images', 39209):,} train / {eda.get('test_images', 12630):,} test images, 43 classes",
            f"{eda.get('physical_tracks', 1307):,} physical sign tracks (~30 frames each)",
            f"Imbalance: {eda.get('images_per_class_min', 210)}–{eda.get('images_per_class_max', 2250)} images/class ({eda.get('imbalance_ratio', 10.7)}×)",
            f"Sizes {eda.get('width_min', 25)}–{eda.get('width_max', 243)} px; many dark, low-contrast crops"], w=5.4, size=16)
pic(s, FIG / "class_distribution.png", 5.9, 1.3, w=7.2)
pic(s, FIG / "clahe_examples.png", 5.9, 4.0, w=7.2)

# 4 pipeline
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Leakage-safe Data Pipeline", n)
bullets(s, ["Validation = 20% of tracks per class (no frame of a track on both sides)",
            "Official test set untouched until final evaluation",
            "CLAHE contrast → resize (48 / 64 px) → ImageNet normalisation",
            "Same preprocessing function for training, API and UI",
            "Augmentation: affine, colour jitter, blur — no flips",
            "Class-weighted cross-entropy for the 10.7× imbalance"], w=6.2, size=16)
pic(s, FIG / "split_distribution.png", 6.8, 1.6, w=6.2)

# 5 models
s = prs.slides.add_slide(BLANK); n += 1; bar(s, f"Models Compared — one protocol, {SEEDS} seeds each", n)
table(s, ["Model", "Input", "Idea", "Params"],
      [[NAMES.get(r.model, r.model), f"{int(r.img_size)} px", {"baseline_cnn": "Multi-scale custom CNN", "resnet18": "ImageNet transfer, fine-tuned",
                                                                  "mobilenet_v2": "Lightweight transfer"}.get(r.model, ""), f"{int(r.params):,}"]
       for r in comp.itertuples()] if not comp.empty else [], 0.6, 1.4, 12.0)
pic(s, DIA / "baseline_cnn.png", 0.8, 3.8, w=11.7)

# 6 results
s = prs.slides.add_slide(BLANK); n += 1; bar(s, f"Results — mean ± std over {SEEDS} seeds", n)
if not comp.empty:
    table(s, ["Model", "Val macro F1 (selects)", "Test accuracy", "Test macro F1", "Latency ms", "MB"],
          [[NAMES.get(r.model, r.model), pm(r.val_macro_f1_mean, r.val_macro_f1_std), pm(r.test_acc_mean, r.test_acc_std, pct=True),
            pm(r.test_macro_f1_mean, r.test_macro_f1_std), f"{r.latency_ms_mean:.1f}", r.size_mb]
           for r in comp.itertuples()], 0.4, 1.3, 8.6, size=12)
pic(s, FIG / "model_comparison.png", 0.4, 3.5, w=8.6)
kpi(s, 9.6, 1.3, f"{sel.get('test_acc_mean', sel.get('accuracy', 0)):.2%}", f"{best} test accuracy")
kpi(s, 9.6, 3.0, f"{sel.get('test_macro_f1_mean', sel.get('macro_f1', 0)):.3f}", "test macro F1", ORANGE)
kpi(s, 9.6, 4.7, f"{sel.get('latency_ms_mean', 0):.1f} ms", "raw file → prediction (CPU)")
tf = s.shapes.add_textbox(Inches(9.4), Inches(6.35), Inches(3.8), Inches(0.9)).text_frame; tf.word_wrap = True
tf.text = "Chosen on VALIDATION F1 + latency; test set used only to report."
tf.paragraphs[0].runs[0].font.size = Pt(11); tf.paragraphs[0].runs[0].font.color.rgb = GREY

# 6b robustness + ablation
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Robustness & CLAHE Ablation", n)
pic(s, FIG / "robustness_corruptions.png", 0.4, 1.2, w=12.5)
pic(s, FIG / "robustness_bins.png", 0.4, 4.35, w=8.2)
if len(abl):
    a_ = abl.iloc[0]
    bullets(s, ["CLAHE ablation (same protocol & seeds):",
                f"  with CLAHE {sel.get('test_acc_mean', sel.get('accuracy', 0)):.2%}",
                f"  without {a_.get('test_acc_mean', a_['accuracy']):.2%}",
                "Blur and noise hurt most;", "small images are hardest"], x=8.8, y=4.4, w=4.4, size=13)

# 7 errors
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Error Analysis", n)
pic(s, FIG / f"confusion_{sel.get('model', '')}.png", 0.4, 1.15, h=5.8)
items = [f"{c['true_name']} → {c['pred_name']} ({c['count']})" for c in sel.get("top_confusions", [])[:5]]
bullets(s, ["Top confusions:"] + ["  " + i for i in items] + ["Errors: similar digits / pictograms, dark & blurred crops"], x=7.2, w=5.8, size=15)

# 8 architecture
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "System Architecture", n)
pic(s, DIA / "architecture.png", 0.9, 1.15, h=6.0)

# 9 demo
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Live Demo — API, UI & Recorded Video", n)
bullets(s, ["FastAPI: /predict, /predict/batch, /health, /model-info, /classes",
            "Streamlit: image · video · model tabs",
            f"Video: {vid.get('frames', '-')} frames, {vid.get('processing_fps', '-')} FPS",
            f"{vid.get('signs_recognised', '-')}/{vid.get('signs_in_clip', '-')} signs recognised, {vid.get('signs_with_wrong_label', '-')} wrong — computed vs. ground truth",
            "HSV region proposals → crop → classify (feasibility only)"], w=5.6, size=16)
pic(s, FIG / "video_frame_1.png", 6.4, 1.3, w=6.5)
pic(s, FIG / "video_frame_2.png", 6.4, 4.3, w=4.6)

# 10 testing
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Testing & Quality", n)
mt = load("manual_tests.json", [])
try:
    import xml.etree.ElementTree as ET
    r = ET.parse(REP / "test_results.xml").getroot(); r = r if r.tag == "testsuite" else r.find("testsuite")
    t, f, e, sk = (int(r.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    auto = f"{t - f - e - sk}/{t} automated tests passed ({sk} skipped)"
except Exception:  # noqa: BLE001
    auto = "automated tests: see report"
bullets(s, [auto, "Unit: preprocessing, models, split, class weights",
            "Data integrity: 39,209 images, 0 track overlap",
            "API end-to-end: valid image, 400 / 413 / 415 / 422 errors, batch, latency < 100 ms",
            "Selection uses validation only (TC-22); video counts computed vs. ground truth (TC-21)",
            f"Manual system tests: {sum(m['status'] == 'PASS' for m in mt)}/{len(mt)} passed",
            "GitHub Actions CI runs the suite on every push"], w=12, size=18)

# 10b corrections after review
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "What We Corrected After Review", n)
table(s, ["Issue in v1", "Fix in v2"], [
    ["Model chosen with TEST macro F1; rule changed after the test run", "Selection on mean VALIDATION F1 + latency; test only reported"],
    ["CNN 20 epochs vs transfer models 12", "Same budget for all: max 20 epochs, patience 5"],
    ["One seed; 1-image difference", f"{SEEDS} seeds per model, mean ± std"],
    ["Latency on preprocessed arrays", "Measured from raw file bytes; preprocessing timed separately"],
    ["No robustness tests", "Brightness/size bins, blur/noise/darkening, CLAHE ablation"],
    ["Video counts typed by hand", "Ground truth saved; counts computed by script + test"],
    ["Docs: assistant citation tokens, template text, e-mails, wrong RF figure", "Proposal, S1, S2 v2; S3/S4 history notes"],
], 0.5, 1.3, 12.3, size=13)

# 11 limitations
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Limitations & Future Work", n)
bullets(s, ["Not validated on real roads — prototype only", "Classifier needs a crop; colour heuristic for video",
            "German signs only (domain shift)", "Uncalibrated softmax confidence"], w=6.0, size=17)
bullets(s, ["YOLO detector trained on GTSDB", "Cross-dataset tests (BTSD, Egyptian signs)",
            "Temperature scaling, open-set rejection", "ONNX / quantisation for edge devices"], x=6.9, w=6.0, size=17)

# 12 team
s = prs.slides.add_slide(BLANK); n += 1; bar(s, "Team & Thank You", n)
table(s, ["Member", "Role", "Contribution"], [
    ["Abanoub", "Team Lead / Backend", "Planning, repo, FastAPI, integration, deployment"],
    ["Moussa", "Data Analyst", "GTSRB inspection, EDA, preprocessing, split"],
    ["Mohamed Ibrahim", "ML Engineer", "Models, experiments, evaluation, selection"],
    ["Peter", "QA / Video / Docs", "Tests, video demo, documentation"]], 0.6, 1.5, 12.0, size=15)
tf = s.shapes.add_textbox(Inches(0.6), Inches(4.4), Inches(12), Inches(1.5)).text_frame
tf.text = "Questions?"; tf.paragraphs[0].runs[0].font.size = Pt(36); tf.paragraphs[0].runs[0].font.bold = True
tf.paragraphs[0].runs[0].font.color.rgb = NAVY
p = tf.add_paragraph(); p.text = "github.com/mohamediibrahim234/Traffic-Sign-Recognition-System  ·  traffic-sign-recognition-depi.streamlit.app"; p.runs[0].font.size = Pt(18); p.runs[0].font.color.rgb = GREY

OUT.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT)
print("presentation written:", OUT, f"({n} slides)")
