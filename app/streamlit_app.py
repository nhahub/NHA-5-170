"""Streamlit web application - Traffic Sign Recognition System.

Run:  python -m streamlit run app/streamlit_app.py
If TSR_API_URL is set (e.g. http://localhost:8000) predictions go through the FastAPI
service; otherwise (or if the API is unreachable) the model runs in-process, which is
how the single-container cloud deployment works.
"""
from __future__ import annotations

import html
import json
import os
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from tsr.classes import CLASS_CATEGORY, CLASS_NAMES  # noqa: E402
from tsr.config import DEFAULT_MODEL_PATH, REPORTS_DIR  # noqa: E402
from tsr.inference import Predictor  # noqa: E402
from tsr.preprocess import InvalidImageError, decode_image, preprocess_array  # noqa: E402

sys.path.insert(0, str(ROOT / "app"))
import theme  # noqa: E402

API_URL = os.environ.get("TSR_API_URL", "").rstrip("/")
SAMPLES_DIR = ROOT / "app" / "samples"
FIG = REPORTS_DIR / "figures"
DIAGRAMS = ROOT / "docs" / "diagrams"
REPO_URL = "https://github.com/nhahub/NHA-5-170"
MODEL_LABEL = {"baseline_cnn": "Baseline CNN", "resnet18": "ResNet-18", "mobilenet_v2": "MobileNetV2"}
CAT_COLOR = {  # colours taken from real sign families
    "Speed limit": "#F87171", "Prohibitory": "#FB7185", "Warning": "#FBBF24",
    "Mandatory": "#60A5FA", "Priority": "#FACC15", "End of restriction": "#9CA3AF",
}

st.set_page_config(page_title="Traffic Sign Recognition", page_icon="🚦", layout="wide",
                   initial_sidebar_state="auto")

# --------------------------------------------------------------------------- style


def md(block: str, target=None) -> None:
    """Render an HTML block; strips indentation so Markdown never turns it into a code block."""
    lines = [line.strip() for line in block.strip().splitlines() if line.strip()]
    (target or st).markdown(chr(10).join(lines), unsafe_allow_html=True)


md(theme.CSS)
md(theme.BACKGROUND)


# --------------------------------------------------------------------------- data / backend
def load_json(name: str) -> dict:
    p = REPORTS_DIR / name
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_resource(show_spinner="Loading the recognition model ...")
def get_predictor() -> Predictor:
    return Predictor(DEFAULT_MODEL_PATH)


@st.cache_data(ttl=30, show_spinner=False)
def api_status(url: str) -> bool:
    try:
        return requests.get(f"{url}/health", timeout=3).status_code == 200
    except requests.RequestException:
        return False


USE_API = bool(API_URL) and api_status(API_URL)


def predict(data: bytes, name: str) -> dict:
    if USE_API:
        r = requests.post(f"{API_URL}/predict", files={"file": (name, data, "application/octet-stream")}, timeout=30)
        if r.status_code != 200:
            raise InvalidImageError(r.json().get("detail", r.text))
        return r.json()
    return get_predictor().predict_bytes(data)


SEL = load_json("selected_model.json")
EDA = load_json("eda_summary.json")
VID = load_json("video_benchmark.json")
IMG_SIZE = SEL.get("img_size", 48)


def cat_pill(cid: int) -> str:
    cat = CLASS_CATEGORY.get(cid, "Other")
    c = CAT_COLOR.get(cat, "#4B5563")
    return f'<span class="pill" style="background:{c}1F;color:{c};border-color:{c}55">{html.escape(cat)}</span>'


def conf_color(p: float) -> str:
    return "#22C55E" if p >= 0.9 else ("#F59E0B" if p >= 0.6 else "#EF4444")


def kpi(label: str, value: str, sub: str = "", accent: bool = False) -> str:
    return (f'<div class="kpi{" accent" if accent else ""}"><div class="eyebrow">{label}</div>'
            f'<div class="v">{value}</div><div class="s">{sub}</div></div>')


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('<div class="side-brand"><span style="font-size:1.6rem">🚦</span><b>Traffic Sign Recognition</b></div>'
                '<div class="muted">DEPI graduation project · NHA-5-170</div>', unsafe_allow_html=True)
    st.divider()
    if USE_API:
        status = '<span class="dot" style="background:#16A34A"></span>FastAPI backend online'
        detail = API_URL
    elif API_URL:
        status = '<span class="dot" style="background:#D97706"></span>API offline · local model'
        detail = f"{API_URL} not reachable"
    else:
        status = '<span class="dot" style="background:#16A34A"></span>Model running in-app'
        detail = "single-container deployment"
    st.markdown(f'<div class="status">{status}</div><div class="muted">{html.escape(detail)}</div>', unsafe_allow_html=True)
    st.markdown("#### Deployed model")
    md(
        f"""<div class="card" style="padding:14px 16px">
        <div class="eyebrow">Architecture</div><div style="font-weight:800;margin-bottom:8px;color:#F3F4F6">
        {MODEL_LABEL.get(SEL.get('model'), SEL.get('model', '-'))}</div>
        <div class="muted">Input {IMG_SIZE}×{IMG_SIZE} px · {SEL.get('params', 0) / 1e6:.2f} M parameters</div>
        <div class="muted">Test accuracy <b style="color:#F3F4F6">{SEL.get('accuracy', 0):.2%}</b> ·
        macro F1 <b style="color:#F3F4F6">{SEL.get('macro_f1', 0):.3f}</b></div>
        <div class="muted">CPU latency ≈ {SEL.get('latency_ms_mean', 0):.0f} ms / image</div></div>""")
    st.markdown("#### Team")
    st.markdown('<div class="muted">Abanoub · Team lead / backend<br>Moussa · Data analyst<br>'
                'Mohamed Ibrahim · ML engineer<br>Peter · QA, video demo & docs</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("⚠️ Research prototype trained on GTSRB (German signs). Not validated for real driving.")

# --------------------------------------------------------------------------- hero
md(
    f"""<div class="hero">{theme.HERO_SIGN}<div>
    <h1>Traffic Sign Recognition System</h1>
    <p>Deep-learning classifier for the 43 sign classes of the German Traffic Sign Recognition Benchmark,
    served through a REST API, with a recorded-video demonstration.</p>
    <span class="chip"><b>43</b> sign classes</span>
    <span class="chip"><b>{SEL.get('accuracy', 0):.2%}</b> test accuracy</span>
    <span class="chip"><b>{SEL.get('macro_f1', 0):.3f}</b> macro F1</span>
    <span class="chip"><b>{SEL.get('latency_ms_mean', 0):.0f} ms</b> per image on CPU</span>
    <span class="chip"><b>{EDA.get('test_images', 12630):,}</b> test images</span>
    </div></div>""")
st.write("")

tab_rec, tab_vid, tab_perf, tab_cat, tab_about = st.tabs(
    ["🔍  Recognize a sign", "🎬  Video demo", "📊  Model performance", "🗂️  Sign catalogue", "ℹ️  About the project"])

# --------------------------------------------------------------------------- recognize
samples = {int(p.stem.split("_")[1]): p for p in sorted(SAMPLES_DIR.glob("class_*.png"))} if SAMPLES_DIR.exists() else {}
with tab_rec:
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown('<div class="eyebrow">Step 1 · Input</div>', unsafe_allow_html=True)
        st.markdown("##### Upload a cropped traffic-sign photo")
        up = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp", "webp", "ppm"], label_visibility="collapsed")
        st.markdown("##### …or try a sign from the test set")
        c1, c2 = st.columns([3, 1.4], vertical_alignment="bottom")
        if "sample_id" not in st.session_state:
            st.session_state.sample_id = 14 if 14 in samples else (next(iter(samples), None))
        with c2:
            if st.button("🎲 Random", width="stretch", disabled=not samples):
                st.session_state.sample_id = random.choice(list(samples))
        with c1:
            options = list(samples)
            sid = st.selectbox("Sample", options, index=options.index(st.session_state.sample_id) if options else None,
                               format_func=lambda c: f"{c:02d} · {CLASS_NAMES[c]}", label_visibility="collapsed")
            st.session_state.sample_id = sid
        data, name = (up.getvalue(), up.name) if up is not None else (
            (samples[sid].read_bytes(), samples[sid].name) if sid is not None else (None, None))
        rgb = None
        if data:
            try:
                rgb = decode_image(data)
            except InvalidImageError as e:
                st.error(f"Could not read this file: {e}")
        if rgb is not None:
            st.write("")
            i1, i2 = st.columns(2)
            with i1:
                st.image(rgb, caption="Your image", width="stretch")
            with i2:
                model_view = preprocess_array(rgb, IMG_SIZE)
                st.image(np.kron(model_view, np.ones((4, 4, 1), dtype=np.uint8)),
                         caption=f"What the model sees ({IMG_SIZE}×{IMG_SIZE}, CLAHE)", width="stretch")
    with right:
        st.markdown('<div class="eyebrow">Step 2 · Prediction</div>', unsafe_allow_html=True)
        if rgb is None:
            st.markdown('<div class="empty" style="margin-top:12px">Upload an image or pick a sample to see the prediction.</div>',
                        unsafe_allow_html=True)
        else:
            try:
                res = predict(data, name)
                p, cid = res["confidence"], res["class_id"]
                rows = "".join(
                    f'<div class="bar-row"><span class="rk">{k + 1}</span><span class="nm">{html.escape(t["class_name"])}</span>'
                    f'<div class="bar"><i style="width:{max(t["confidence"] * 100, 0.8):.1f}%;'
                    f'background:{"#3B82F6" if k == 0 else "#64748B"}"></i></div>'
                    f'<span class="pc">{t["confidence"]:.1%}</span></div>' for k, t in enumerate(res["top_k"]))
                warn = ('<div class="warn">⚠️ Low confidence — the image may not be a GTSRB sign, may be poorly '
                        'cropped, or may show a sign the model never saw.</div>') if p < 0.6 else ""
                md(f"""
                <div class="card" style="margin-top:12px">
                  <div class="eyebrow">Predicted sign</div>
                  <div class="result-name">{html.escape(res['class_name'])}</div>
                  {cat_pill(cid)}<span class="pill" style="background:rgba(255,255,255,.08);color:#D1D5DB">Class {cid:02d}</span>
                  <div class="conf-row"><span class="eyebrow">Confidence</span><span class="conf-val">{p:.1%}</span></div>
                  <div class="meter"><i style="width:{p * 100:.1f}%;background:{conf_color(p)}"></i></div>
                  <div class="muted">Inference {res['latency_ms']:.1f} ms · {'FastAPI' if USE_API else 'in-app model'}</div>
                  {warn}
                </div>
                <div class="card" style="margin-top:14px">
                  <div class="eyebrow" style="margin-bottom:6px">Top-5 candidates</div>{rows}
                </div>""")
            except Exception as e:  # noqa: BLE001
                st.error(f"Prediction failed: {e}")

# --------------------------------------------------------------------------- video
with tab_vid:
    st.markdown("##### Recognise signs in a recorded drive")
    st.markdown('<div class="muted">The classifier needs a cropped sign, so each frame first goes through a colour-based '
                'region finder (red / blue / yellow sign colours), every candidate is classified, and only confident '
                'predictions are drawn. This is a feasibility demo, not a trained detector.</div>', unsafe_allow_html=True)
    st.write("")
    demo = REPORTS_DIR / "demo" / "demo_input.mp4"
    c1, c2, c3 = st.columns([2.2, 1.2, 1.2], vertical_alignment="bottom")
    with c1:
        vid = st.file_uploader("Upload a short video (mp4 / avi / mov)", type=["mp4", "avi", "mov", "mkv"])
    with c2:
        conf = st.slider("Confidence threshold", 0.50, 0.99, 0.85, 0.01)
    with c3:
        max_frames = st.number_input("Max frames", 30, 3000, 300, 30)
    use_demo = vid is None and demo.exists()
    if use_demo:
        st.caption("No video uploaded — the bundled demo clip (synthetic road scene built from unseen GTSRB test signs) will be used.")
    if st.button("▶  Process video", type="primary", disabled=not (vid or use_demo)):
        from tsr.video import process_video
        with tempfile.TemporaryDirectory() as td:
            src = str(demo) if use_demo else str(Path(td) / vid.name)
            if not use_demo:
                Path(src).write_bytes(vid.getvalue())
            dst = str(Path(td) / "annotated.mp4")
            with st.spinner("Detecting and classifying signs frame by frame ..."):
                stats = process_video(get_predictor(), src, dst, conf_thr=conf, max_frames=int(max_frames))
            import cv2
            cap = cv2.VideoCapture(dst)
            frames = []
            total = stats["frames"]
            for idx in np.linspace(total * 0.1, max(total - 1, 0), 6).astype(int):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, f = cap.read()
                if ok:
                    frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            cap.release()
            video_bytes = Path(dst).read_bytes()
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Frames processed", f"{stats['frames']}", stats["resolution"]), unsafe_allow_html=True)
        k2.markdown(kpi("Processing speed", f"{stats['processing_fps']} FPS", "on this server's CPU", accent=True), unsafe_allow_html=True)
        k3.markdown(kpi("Labelled boxes", f"{stats['detections']}", f"threshold {conf:.2f}"), unsafe_allow_html=True)
        k4.markdown(kpi("Distinct signs", f"{len(stats['classes_seen'])}", "classes recognised"), unsafe_allow_html=True)
        st.write("")
        if frames:
            g = st.columns(3)
            for i, fr in enumerate(frames):
                g[i % 3].image(fr, width="stretch")
        st.download_button("⬇  Download annotated video (mp4)", video_bytes, "annotated.mp4", "video/mp4")
        if stats["classes_seen"]:
            seen = sorted(stats["classes_seen"].items(), key=lambda kv: -kv[1])
            st.markdown(" ".join(
                f'<span class="pill" style="background:rgba(99,102,241,.18);color:#C7D2FE">{html.escape(k)} · {v}</span>' for k, v in seen),
                unsafe_allow_html=True)
    elif VID:
        st.info(f"Reference run on the team laptop: {VID.get('frames')} frames at {VID.get('processing_fps')} FPS · "
                f"{VID.get('signs_recognised', '-')}/{VID.get('signs_in_clip', '-')} signs recognised, "
                f"{VID.get('signs_with_wrong_label', 0)} with a wrong label (computed against the clip's ground truth).")

# --------------------------------------------------------------------------- performance
with tab_perf:
    comp_path = REPORTS_DIR / "model_comparison.csv"
    if not comp_path.exists():
        st.info("Run `python -m tsr.evaluate` to generate the model comparison.")
    else:
        comp = pd.read_csv(comp_path)
        ablation = comp[comp["model"].str.endswith("_noclahe")]
        comp = comp[~comp["model"].str.endswith("_noclahe")]
        has_seeds = "test_acc_mean" in comp.columns
        n_seeds = SEL.get("seeds", 1)
        k = st.columns(4)
        acc_txt = (f"{SEL.get('test_acc_mean', SEL.get('accuracy', 0)):.2%}" if has_seeds else f"{SEL.get('accuracy', 0):.2%}")
        acc_sub = (f"mean of {n_seeds} seeds ± {SEL.get('test_acc_std') or 0:.2%} · official test set" if has_seeds
                   else "official GTSRB test set")
        k[0].markdown(kpi("Test accuracy", acc_txt, acc_sub, True), unsafe_allow_html=True)
        f1_txt = f"{SEL.get('test_macro_f1_mean', SEL.get('macro_f1', 0)):.4f}" if has_seeds else f"{SEL.get('macro_f1', 0):.4f}"
        k[1].markdown(kpi("Macro F1", f1_txt, f"± {SEL.get('test_macro_f1_std') or 0:.4f} over seeds" if has_seeds
                          else "all 43 classes weighted equally"), unsafe_allow_html=True)
        k[2].markdown(kpi("CPU latency", f"{SEL.get('latency_ms_mean', 0):.1f} ms",
                          f"raw file → prediction · p95 {SEL.get('latency_ms_p95', 0):.0f} ms · target < 100 ms"), unsafe_allow_html=True)
        k[3].markdown(kpi("Model size", f"{SEL.get('size_mb', 0):.1f} MB", f"{SEL.get('params', 0) / 1e6:.2f} M parameters"),
                      unsafe_allow_html=True)
        st.write("")
        st.markdown(f"##### Three architectures, one protocol, {n_seeds} seeds each")
        def pmf(m, sd, d=4):
            return f"{m:.{d}f} ± {sd:.{d}f}" if pd.notna(sd) else f"{m:.{d}f}"
        view = pd.DataFrame({
            "Model": [MODEL_LABEL.get(m, m) + ("  ✓ deployed" if m == SEL.get("model") else "") for m in comp["model"]],
            "Input": [f"{s}px" for s in comp["img_size"]], "Parameters (M)": comp["params"] / 1e6,
            "Val macro F1 (selection)": [pmf(m, sd) for m, sd in zip(comp.get("val_macro_f1_mean", comp["macro_f1"]), comp.get("val_macro_f1_std", [float("nan")] * len(comp)))],
            "Test accuracy (%)": [pmf(m * 100, sd * 100, 2) for m, sd in zip(comp.get("test_acc_mean", comp["accuracy"]), comp.get("test_acc_std", [float("nan")] * len(comp)))],
            "Test macro F1": [pmf(m, sd) for m, sd in zip(comp.get("test_macro_f1_mean", comp["macro_f1"]), comp.get("test_macro_f1_std", [float("nan")] * len(comp)))],
            "CPU latency (ms)": comp["latency_ms_mean"], "Size (MB)": comp["size_mb"]})
        st.dataframe(view, hide_index=True, width="stretch", column_config={
            "Parameters (M)": st.column_config.NumberColumn(format="%.2f"),
            "CPU latency (ms)": st.column_config.NumberColumn(format="%.1f"),
            "Size (MB)": st.column_config.NumberColumn(format="%.1f")})
        st.caption("Mean ± standard deviation over training seeds. The deployed model is chosen on validation macro F1 "
                   "and latency only; test numbers are reported, never used to choose. Latency: raw file bytes → decode → "
                   "CLAHE → resize → model on the laptop CPU (2 threads).")
        if SEL.get("selection_rule"):
            st.caption(f"Selection rule: {SEL['selection_rule']}")
        f1, f2, f3, f4, f5 = st.tabs(["Comparison", "Confusion matrix", "Training curves", "Hardest errors", "Robustness"])
        for t, fig, cap in [(f1, "model_comparison.png", "Validation / test macro F1 (mean ± std over seeds) and end-to-end CPU latency"),
                            (f2, f"confusion_{SEL.get('model', '')}.png", "Row-normalised confusion matrix of the deployed model"),
                            (f3, "training_curves.png", "Loss and validation macro F1 per epoch (Colab T4 GPU)"),
                            (f4, "errors_best_model.png", "The deployed model's most confident mistakes"),
                            (f5, "robustness_corruptions.png", "Accuracy under blur, noise and darkening; grey = same CNN trained without CLAHE")]:
            with t:
                if (FIG / fig).exists():
                    st.image(str(FIG / fig), caption=cap, width="stretch")
        with f5:
            if (FIG / "robustness_bins.png").exists():
                st.image(str(FIG / "robustness_bins.png"), caption="Accuracy by brightness and size of the test image", width="stretch")
            if len(ablation):
                a_ = ablation.iloc[0]
                st.caption(f"CLAHE ablation: the baseline CNN trained without CLAHE reaches "
                           f"{a_.get('test_acc_mean', a_['accuracy']):.2%} mean test accuracy "
                           f"(with CLAHE: {SEL.get('test_acc_mean', SEL.get('accuracy', 0)):.2%}).")
        if SEL.get("top_confusions"):
            st.markdown("##### Most frequent confusions")
            st.dataframe(pd.DataFrame([{"True sign": c["true_name"], "Predicted as": c["pred_name"], "Count": c["count"]}
                                       for c in SEL["top_confusions"][:6]]), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- catalogue
with tab_cat:
    st.markdown("##### The 43 GTSRB sign classes")
    st.markdown('<div class="muted">One unseen test image per class, grouped by sign family, with the deployed '
                "model's F1 score on that class.</div>", unsafe_allow_html=True)
    pc_path = REPORTS_DIR / f"per_class_{SEL.get('model', '')}.csv"
    f1_by_class = pd.read_csv(pc_path).set_index("class_id")["f1-score"].to_dict() if pc_path.exists() else {}
    families = list(CAT_COLOR)
    chosen = st.pills("Family", ["All"] + families, default="All", label_visibility="collapsed")
    ids = [c for c in range(43) if chosen in (None, "All") or CLASS_CATEGORY[c] == chosen]
    cols_per_row = 6
    for r in range(0, len(ids), cols_per_row):
        cols = st.columns(cols_per_row)
        for col, cid in zip(cols, ids[r:r + cols_per_row]):
            with col.container(border=True):
                if cid in samples:
                    st.image(str(samples[cid]), width="stretch")
                f1 = f1_by_class.get(cid)
                st.markdown(f'<div class="tile-name">{cid:02d} · {html.escape(CLASS_NAMES[cid])}</div>'
                            f'{cat_pill(cid)}<div class="muted" style="margin-top:4px">'
                            f'{"F1 " + format(f1, ".3f") if f1 is not None else ""}</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------- about
with tab_about:
    st.markdown("##### How it works")
    steps = [("Data", f"{EDA.get('train_images', 39209):,} training images from {EDA.get('physical_tracks', 1307):,} physical "
                      "signs, split by track so near-identical frames never leak into validation."),
             ("Preprocess", "CLAHE contrast enhancement on the luminance channel, resize, normalise — identical for "
                            "training and serving."),
             ("Train & compare", "Custom multi-scale CNN vs. ResNet-18 vs. MobileNetV2, class-weighted loss, trained on a "
                                 "free Colab T4 GPU with 5 seeds each under one protocol; the untouched official test set is used only for reporting."),
             ("Serve", "Chosen on validation only: the fastest model within 0.005 mean validation macro F1 of the best "
                       "is deployed behind FastAPI and this Streamlit app; Docker and cloud configs included.")]
    cols = st.columns(4)
    for i, (col, (title, text)) in enumerate(zip(cols, steps), 1):
        col.markdown(f'<div class="step"><div class="n">{i}</div><h4>{title}</h4><div class="muted">{text}</div></div>',
                     unsafe_allow_html=True)
    st.write("")
    if (DIAGRAMS / "architecture.png").exists():
        st.image(str(DIAGRAMS / "architecture.png"), caption="System architecture", width="stretch")
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown("##### Dataset")
        st.markdown(f"""
- **GTSRB** — German Traffic Sign Recognition Benchmark (INI, Ruhr-Universität Bochum, 2011)
- {EDA.get('train_images', 39209):,} training / {EDA.get('test_images', 12630):,} test images, 43 classes
- Class imbalance {EDA.get('images_per_class_min', 210)}–{EDA.get('images_per_class_max', 2250)} images per class
  ({EDA.get('imbalance_ratio', 10.7)}×), image sizes {EDA.get('width_min', 25)}–{EDA.get('width_max', 243)} px
- {EDA.get('dark_images_pct(mean<50)', 30)}% of images are very dark — the reason for CLAHE preprocessing
""")
    with b:
        st.markdown("##### Limitations")
        st.markdown("""
- Trained on German signs only; other countries, night, rain and heavy occlusion are not represented.
- Expects a cropped sign; the video demo's colour-based region finder misses white/grey signs.
- Confidence is an uncalibrated softmax probability.
- A research prototype — **not** validated for real driving or vehicle control.
""")
    st.markdown(f'<div class="muted">Source code and documentation: <a href="{REPO_URL}">{REPO_URL}</a> · '
                "API docs at <code>/docs</code> on the FastAPI service.</div>", unsafe_allow_html=True)
