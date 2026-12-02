"""Draw the architecture / pipeline / sequence diagrams used in the Stage 4 design document."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "diagrams"
OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GREEN, GREY, PURPLE = "#dbeafe", "#ffedd5", "#dcfce7", "#f1f5f9", "#ede9fe"


def box(ax, x, y, w, h, text, color, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#334155", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, label="", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color="#334155", lw=1.3))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=7.5, color="#1e3a8a")


def architecture():
    fig, ax = plt.subplots(figsize=(13, 7))
    ax.set_xlim(0, 13); ax.set_ylim(0, 7); ax.axis("off")
    ax.text(6.5, 6.7, "System architecture - Traffic Sign Recognition", ha="center", fontsize=13, fontweight="bold")
    # offline
    ax.add_patch(FancyBboxPatch((0.2, 0.3), 5.6, 5.9, boxstyle="round,pad=0.02", fc="white", ec="#94a3b8", ls="--"))
    ax.text(3.0, 5.95, "OFFLINE  (training & evaluation)", ha="center", fontsize=10, fontweight="bold", color="#475569")
    box(ax, 0.5, 4.8, 2.3, 0.8, "GTSRB archives\n(39,209 train / 12,630 test)", GREY)
    box(ax, 3.2, 4.8, 2.3, 0.8, "Indexing + track-level\nsplit (80/20 tracks)", BLUE)
    box(ax, 3.2, 3.5, 2.3, 0.8, "Preprocess: CLAHE,\nresize, cache .npz", BLUE)
    box(ax, 0.5, 3.5, 2.3, 0.8, "EDA report\n(figures, summary)", GREY)
    box(ax, 3.2, 2.2, 2.3, 0.8, "Train: baseline CNN\n+ ResNet-18 (transfer)", ORANGE)
    box(ax, 0.5, 2.2, 2.3, 0.8, "Augmentation +\nweighted CE loss", ORANGE)
    box(ax, 3.2, 0.7, 2.3, 0.9, "Evaluate on official\ntest set + select model", ORANGE)
    box(ax, 0.5, 0.7, 2.3, 0.9, "models/best_model.pt\n(+ metadata)", GREEN, bold=True)
    arrow(ax, 2.8, 5.2, 3.2, 5.2); arrow(ax, 4.35, 4.8, 4.35, 4.3); arrow(ax, 3.2, 3.9, 2.8, 3.9)
    arrow(ax, 4.35, 3.5, 4.35, 3.0); arrow(ax, 2.8, 2.6, 3.2, 2.6); arrow(ax, 4.35, 2.2, 4.35, 1.6)
    arrow(ax, 3.2, 1.15, 2.8, 1.15)
    # online
    ax.add_patch(FancyBboxPatch((6.3, 0.3), 6.5, 5.9, boxstyle="round,pad=0.02", fc="white", ec="#94a3b8", ls="--"))
    ax.text(9.55, 5.95, "ONLINE  (serving)", ha="center", fontsize=10, fontweight="bold", color="#475569")
    box(ax, 6.6, 4.6, 2.0, 0.9, "User\n(browser)", PURPLE, bold=True)
    box(ax, 9.3, 4.6, 3.2, 0.9, "Streamlit UI\nimage tab | video tab | model tab", BLUE)
    box(ax, 9.3, 2.9, 3.2, 1.0, "FastAPI service\n/predict  /predict/batch\n/health  /model-info  /classes", ORANGE)
    box(ax, 6.6, 2.9, 2.0, 1.0, "Input validation\n(type, size, decode)", GREY)
    box(ax, 9.3, 1.3, 3.2, 1.0, "Predictor\npreprocess -> model -> softmax top-k", GREEN)
    box(ax, 6.6, 1.3, 2.0, 1.0, "Video module\nHSV proposals ->\ncrop -> classify", GREY)
    arrow(ax, 8.6, 5.05, 9.3, 5.05, "upload")
    arrow(ax, 10.9, 4.6, 10.9, 3.9, "HTTP POST")
    arrow(ax, 9.3, 3.4, 8.6, 3.4); arrow(ax, 10.9, 2.9, 10.9, 2.3)
    arrow(ax, 8.6, 1.8, 9.3, 1.8)
    ax.plot([1.65, 1.65, 10.9], [0.7, 0.45, 0.45], color="#334155", lw=1.3)
    arrow(ax, 10.9, 0.45, 10.9, 1.3)
    ax.text(8.0, 0.52, "best_model.pt loaded at start-up", ha="center", fontsize=7.5, color="#1e3a8a")
    fig.tight_layout(); fig.savefig(OUT / "architecture.png", dpi=150); plt.close(fig)


def sequence():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set_xlim(0, 12); ax.set_ylim(0, 6.2); ax.axis("off")
    actors = ["User", "Streamlit UI", "FastAPI", "Predictor", "Model (PyTorch)"]
    xs = [1, 3.5, 6, 8.5, 11]
    for x, a in zip(xs, actors):
        box(ax, x - 0.85, 5.4, 1.7, 0.55, a, BLUE, bold=True)
        ax.plot([x, x], [0.3, 5.4], color="#94a3b8", ls="--", lw=1)
    steps = [(0, 1, "upload sign image"), (1, 2, "POST /predict (multipart)"), (2, 2, "validate type / size"),
             (2, 3, "predict_bytes()"), (3, 3, "decode, CLAHE, resize, normalise"), (3, 4, "forward pass"),
             (4, 3, "logits"), (3, 2, "class, confidence, top-k, latency"), (2, 1, "200 JSON  (or 4xx error)"),
             (1, 0, "show label, confidence bar chart")]
    y = 5.0
    for a, b, label in steps:
        if a == b:
            ax.text(xs[a] + 0.12, y, "self: " + label, fontsize=8, color="#1e3a8a", va="center",
                    bbox=dict(boxstyle="round,pad=0.25", fc="#fef9c3", ec="#a16207", lw=0.8))
        else:
            arrow(ax, xs[a], y, xs[b], y)
            ax.text((xs[a] + xs[b]) / 2, y + 0.08, label, ha="center", fontsize=8, color="#1e3a8a")
        y -= 0.46
    ax.set_title("Sequence diagram - image prediction", fontsize=12, fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "sequence_predict.png", dpi=150); plt.close(fig)


def use_cases():
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.5); ax.axis("off")
    ax.add_patch(FancyBboxPatch((2.6, 0.3), 5.8, 4.8, boxstyle="round,pad=0.02", fc="white", ec="#334155"))
    ax.text(5.5, 4.85, "Traffic Sign Recognition System", ha="center", fontweight="bold")
    ucs = ["UC-01 Classify a sign image", "UC-02 View top-5 + confidence", "UC-03 Process recorded video",
           "UC-04 View model metrics", "UC-05 Call REST API", "UC-06 Train / evaluate models"]
    for i, u in enumerate(ucs):
        ax.add_patch(matplotlib.patches.Ellipse((5.5, 4.2 - i * 0.68), 4.6, 0.52, fc=BLUE, ec="#334155"))
        ax.text(5.5, 4.2 - i * 0.68, u, ha="center", va="center", fontsize=9)
    for name, x, targets in [("Demo user /\nInstructor", 1.2, [0, 1, 2, 3]), ("Developer /\nclient app", 9.8, [4]),
                             ("ML engineer", 9.8, [5])]:
        y = 3.4 if name.startswith("Demo") else (2.2 if name.startswith("Dev") else 0.9)
        ax.add_patch(matplotlib.patches.Circle((x, y + 0.45), 0.18, fc="white", ec="#334155"))
        ax.plot([x, x], [y - 0.1, y + 0.27], color="#334155")
        ax.text(x, y - 0.45, name, ha="center", fontsize=8.5)
        for t in targets:
            ax.plot([x + (0.3 if x < 5 else -0.3), 5.5 + (-2.3 if x < 5 else 2.3)], [y + 0.2, 4.2 - t * 0.68],
                    color="#64748b", lw=0.9)
    ax.set_title("Use-case diagram", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "use_cases.png", dpi=150); plt.close(fig)


def model_diagram():
    fig, ax = plt.subplots(figsize=(13, 3.4))
    ax.set_xlim(0, 13); ax.set_ylim(0, 3.4); ax.axis("off")
    items = [("Input\n3x32x32", GREY), ("Stage 1\nConv3x3-BN-ReLU\n32 ch, MaxPool", BLUE),
             ("Stage 2\n2x(Conv3x3-BN-ReLU)\n64 ch, MaxPool", BLUE), ("Stage 3\n2x(Conv3x3-BN-ReLU)\n128 ch, MaxPool", BLUE),
             ("pool4x4(stage2) ||\npool4x4(stage3)\n3,072 features", ORANGE), ("Dropout-FC256\n-ReLU-Dropout\n-FC43", ORANGE),
             ("Softmax\n43 classes", GREEN)]
    for i, (t, c) in enumerate(items):
        box(ax, 0.2 + i * 1.83, 1.0, 1.6, 1.5, t, c, fs=8)
        if i:
            arrow(ax, 0.2 + i * 1.83 - 0.23, 1.75, 0.2 + i * 1.83, 1.75)
    ax.annotate("", xy=(0.2 + 4 * 1.83 + 0.5, 2.5), xytext=(0.2 + 2 * 1.83 + 0.8, 2.5),
                arrowprops=dict(arrowstyle="-|>", color="#c2410c", connectionstyle="arc3,rad=-0.35", lw=1.4))
    ax.text(0.2 + 3 * 1.83 + 0.8, 3.15, "multi-scale skip (Sermanet & LeCun, 2011)", ha="center", fontsize=8.5, color="#c2410c")
    ax.set_title("Baseline CNN architecture", fontweight="bold")
    fig.tight_layout(); fig.savefig(OUT / "baseline_cnn.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    architecture(); sequence(); use_cases(); model_diagram()
    print("diagrams written to", OUT)
