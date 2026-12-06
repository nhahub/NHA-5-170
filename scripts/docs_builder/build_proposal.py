"""Generate the cleaned (v2) project proposal.

v1 (the approved proposal) contained leftover chat-assistant citation markers ("cite turn0search3"
and similar) after four sentences and four references. v2 replaces each marker with the numbered
reference it pointed to ([1]-[4]); the content is otherwise unchanged.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from docstyle import Doc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Project Documentation Guidelines" / "Already submitted (Stage 1-2)" / "00_Project_Proposal.docx"


def main() -> None:
    d = Doc("DEPI Graduation Project Proposal", "Approved proposal (v1)  |  cleaned 5 December 2026 (v2)", version="v2")
    d.h("Revision note (v2)")
    d.box("The approved v1 proposal contained leftover citation markers from a writing assistant (for example "
          "'cite turn0search3') after four sentences and four references. v2 replaces each marker with the numbered "
          "reference it pointed to; no content was changed.")

    d.h("1. Abstract")
    d.box("The proposed project is an AI-powered Traffic Sign Recognition System that uses computer vision and deep "
          "learning to automatically identify traffic signs from images. The system will process a traffic-sign image, "
          "apply preprocessing, and use a trained deep learning model to predict the corresponding traffic-sign category "
          "and confidence score. The project covers an end-to-end machine-learning workflow, from data analysis and model "
          "development to evaluation and deployment through a simple application interface.\n"
          "Core scope: traffic-sign classification. Real-time detection from video is an optional extension if the core "
          "system is completed within the available time and resources.")

    d.h("2. Problem Statement & Motivation")
    d.p("Traffic signs provide important information to drivers and are essential to road safety. Recognition can become "
        "difficult because of variations in visibility, viewing conditions, image quality, and driver attention. Computer "
        "vision and deep learning can automate the recognition of traffic-sign categories from visual data. The project "
        "aims to demonstrate this capability through a measurable, deployable AI pipeline.")

    d.h("3. Objectives")
    d.bullets([
        "Analyze and prepare a suitable traffic-sign dataset.",
        "Perform exploratory data analysis (EDA), preprocessing, and data augmentation.",
        "Develop a baseline CNN and investigate transfer-learning approaches.",
        "Compare candidate models using a consistent evaluation methodology.",
        "Develop an inference API and a simple demonstration interface.",
        "Document the complete data, modeling, evaluation, and deployment workflow.",
    ])

    d.h("4. Proposed Methodology")
    d.p("The system will follow a structured pipeline. A baseline CNN will establish a reference point, followed by "
        "experiments with suitable pretrained architectures. The final model will be selected using measured performance "
        "together with practical considerations such as inference speed and model complexity.")
    d.table(["Stage", "Content"], [
        ["Data", "Traffic-sign dataset; EDA, class distribution, quality checks, label preparation"],
        ["Preprocessing", "Resize, normalize, augment; train / validation / test split"],
        ["Model", "CNN / transfer learning; training, validation, model selection"],
        ["Inference API", "FastAPI"],
        ["Interface", "Streamlit or similar"],
        ["Result", "Predicted sign + confidence"],
    ], [4.0, 13.6])
    d.p("The deployed flow is: User -> Interface -> FastAPI -> Trained Model -> Prediction -> Result.")

    d.h("5. Dataset & Data Analysis")
    d.p("The primary dataset under consideration is the German Traffic Sign Recognition Benchmark (GTSRB), an established "
        "benchmark for traffic-sign classification. The official benchmark provides the dataset and specifies the "
        "publication to reference when using it [1]. The team will analyze class distribution, image dimensions, sample "
        "images, and potential imbalance before finalizing the preprocessing pipeline.")
    d.p("Planned preprocessing: image resizing, normalization, label encoding, and appropriate data augmentation. "
        "Training, validation, and test data will be kept separated to support reliable evaluation.")

    d.h("6. Model Development")
    d.p("A baseline convolutional neural network will first be trained to provide a reference result. The team will then "
        "investigate transfer learning with suitable pretrained image-classification architectures. PyTorch's official "
        "computer-vision tutorial documents both fine-tuning a pretrained network and using a pretrained network as a "
        "fixed feature extractor [2]. Candidate approaches will be compared using the same dataset split and evaluation "
        "procedure. The final architecture will be selected based on experimental results and practical deployment "
        "considerations rather than a predefined accuracy claim.")

    d.h("7. Evaluation")
    d.table(["Metric", "Purpose"], [
        ["Accuracy", "Overall proportion of correct predictions."],
        ["Precision", "Measures correctness of positive predictions per class."],
        ["Recall", "Measures how many samples of a class are correctly identified."],
        ["F1-score", "Balances precision and recall."],
        ["Confusion matrix", "Shows class-level prediction errors and confusions."],
    ], [4.0, 13.6])
    d.p("Scikit-learn provides standard implementations for these classification metrics, including accuracy, precision, "
        "recall, F1-score, and confusion matrices [3].")

    d.h("8. Technologies")
    d.table(["Area", "Expected technology"], [
        ["Programming", "Python"], ["Data processing", "NumPy, Pandas"], ["Computer vision", "OpenCV"],
        ["Deep learning", "PyTorch / TorchVision"], ["Evaluation & visualization", "Scikit-learn, Matplotlib"],
        ["Backend", "FastAPI"], ["Interface", "Streamlit or similar framework"], ["Version control", "Git / GitHub"],
    ], [6.0, 11.6])
    d.p("OpenCV provides image-processing, video I/O, object-detection, and deep-neural-network modules relevant to the "
        "computer-vision pipeline [4].")

    d.h("9. Expected Deliverables")
    d.bullets([
        "Dataset preparation and preprocessing pipeline", "EDA and documented data findings",
        "Baseline and candidate trained models", "Model comparison and evaluation results",
        "Final inference component and API", "Demonstration interface",
        "Source-code repository and technical documentation", "Final presentation and live demonstration",
    ])

    d.h("10. Scope, Extensions & Limitations")
    d.p(" traffic-sign image classification, EDA, preprocessing, deep-learning model development, evaluation, API-based "
        "inference, and a demonstration interface.", bold_prefix="Core scope:")
    d.p(" traffic-sign detection in larger images, real-time video recognition, additional country-specific datasets, "
        "model optimization for faster inference, and deployment on an edge/mobile device. Explainability techniques such "
        "as Grad-CAM may also be investigated if time permits.", bold_prefix="Optional extensions:")
    d.p(" the initial system will rely on public benchmark data and may not represent every traffic-sign design or "
        "real-world condition. Performance on benchmark data should not be interpreted as guaranteed performance in real "
        "driving environments. A future localization step could adapt the system to traffic signs representative of "
        "Egyptian roads if an appropriate dataset becomes available.", bold_prefix="Limitations:")

    d.h("11. Team Roles")
    d.table(["Area", "Main responsibility"], [
        ["Data Analysis & Preprocessing", "EDA, data cleaning, augmentation, dataset pipeline"],
        ["Machine Learning / Deep Learning", "Model design, training, tuning, comparison"],
        ["Computer Vision", "Image processing and optional detection work"],
        ["Backend & API", "Inference service and integration"],
        ["Frontend / UI", "Demonstration interface and user workflow"],
        ["Testing & Documentation", "Testing, integration, documentation, presentation"],
    ], [6.0, 11.6])

    d.h("12. Proposed Timeline")
    d.table(["Phase", "Activities"], [
        ["1", "Requirements, research & dataset selection"], ["2", "EDA, preprocessing & augmentation"],
        ["3", "Baseline model development"], ["4", "Model experimentation & optimization"],
        ["5", "Evaluation & final model selection"], ["6", "API & application development"],
        ["7", "Integration, testing & documentation"], ["8", "Final presentation & demonstration"],
    ], [2.0, 15.6])

    d.h("13. References")
    for r in [
        "[1] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, \"The German Traffic Sign Recognition Benchmark: A "
        "multi-class classification competition,\" in Proc. IEEE International Joint Conference on Neural Networks "
        "(IJCNN), 2011. Official benchmark information and dataset: https://benchmark.ini.rub.de/",
        "[2] S. Chilamkurthy, \"Transfer Learning for Computer Vision Tutorial,\" PyTorch Tutorials, updated 2025. "
        "https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html",
        "[3] scikit-learn developers, \"sklearn.metrics - Classification metrics,\" scikit-learn documentation. "
        "https://scikit-learn.org/stable/api/sklearn.metrics.html",
        "[4] OpenCV Team, \"OpenCV documentation,\" OpenCV. https://docs.opencv.org/",
    ]:
        d.p(r, size=9)
    d.p(" the project is designed as an end-to-end AI/data-science workflow: Data -> EDA -> Preprocessing -> Deep "
        "Learning -> Evaluation -> API -> Application.", bold_prefix="Project positioning:")
    d.save(OUT)
    print("written:", OUT)


if __name__ == "__main__":
    main()
