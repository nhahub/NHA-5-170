"""Generate revised (v2) Stage 1 (Project Planning & Management) and Stage 2 (Literature Review).

v1 of both documents was submitted on 9 October 2026. v2 (5 December 2026) keeps the plan and
the review content, and:
  * S1: removes personal e-mail addresses (the repository is public) and the template's
    instructions / placeholders that were left in v1;
  * S2: corrects the Random Forest figure (73.60% -> 96.14%, final IJCNN 2011 stage) and the
    "classical methods < 75%" claim, adds the papers our design actually relies on so that more
    than half of the sources are peer-reviewed papers, and reviews every source in Section 4.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from docstyle import REPO, Doc  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Project Documentation Guidelines" / "Already submitted (Stage 1-2)"
DATE = "9 October 2026 (v1)  |  revised 5 December 2026 (v2)"


def revision(d: Doc, text: str) -> None:
    d.h("Revision note (v2)")
    d.box(text)


# =========================================================================== STAGE 1
def stage1() -> None:
    d = Doc("Stage 1: Project Planning & Management", DATE, version="v2")
    revision(d, "v1 was submitted on 9 October 2026. v2 changes only presentation, not the plan: personal e-mail "
                "addresses were removed because the project repository is public (members are reachable through "
                "the team WhatsApp group and the DEPI platform), and the template's instructions and empty "
                "placeholders were removed. Objectives, scope, tasks, dates and risks are unchanged from v1.")

    d.h("1. Project Summary")
    d.box("The project will develop a deep-learning traffic-sign recognition system using the German Traffic Sign "
          "Recognition Benchmark (GTSRB) as the primary dataset. The team will analyse and prepare the data, train a "
          "baseline CNN, compare it with suitable transfer-learning models, and evaluate the selected model using a "
          "consistent held-out test set. The deliverable will include an inference API and a simple interface that "
          "demonstrates predictions on a recorded video; this video demonstration does not establish safety or "
          "performance in real driving conditions. Because the approved proposal defines video recognition as an "
          "optional extension, the team will prioritise reliable image classification first and add video-frame "
          "processing and sign localisation only to the extent time permits.")

    d.h("2. Team and Roles")
    d.table(["Member", "Primary role", "Main responsibilities"], [
        ["Abanoub", "Team Lead / Backend & Integration", "Coordinate with the instructor; manage scope and schedule; maintain the repository and integration; implement the inference API and application integration; review deliverables."],
        ["Moussa", "Data Analyst", "Dataset inspection, class distribution and image analysis, preprocessing checks, data-split documentation and exploratory data analysis."],
        ["Mohamed Ibrahim", "ML Engineer", "Baseline CNN, transfer-learning experiments, model selection, reproducible evaluation, metrics and model-artifact documentation."],
        ["Peter", "QA, Video Demo & Documentation", "Create test cases; validate the end-to-end workflow; test recorded-video input and output; document setup, limitations and the demo procedure."],
    ], [3.2, 4.2, 10.2])

    d.h("3. Objectives and Success Criteria")
    d.table(["ID", "Objective", "How it is measured", "Target"], [
        ["O-01", "Prepare and document the GTSRB dataset for repeatable experiments.", "Verify labels, image loading, class distribution, preprocessing, and separated train/validation/test data; document the exact split and any leakage checks.", "All samples load correctly; split policy and preprocessing are documented; no image from the held-out test set is used for tuning."],
        ["O-02", "Train a baseline CNN and compare it with at least one transfer-learning candidate.", "Evaluate candidate models on the same held-out test set using accuracy, macro precision, macro recall, macro F1 and a confusion matrix.", "At least 2 models evaluated under a documented, consistent protocol; aim for >= 95% test accuracy and >= 0.90 macro F1."],
        ["O-03", "Deliver a usable inference API and demonstration interface.", "Run an end-to-end test from submitted image/frame to predicted class and confidence through the API and UI.", "A clean setup processes a test image and displays class plus confidence; API errors for invalid inputs are handled."],
        ["O-04", "Demonstrate the model on recorded video and report its limitations.", "Run a documented video demo; measure throughput on the team's demo hardware and record failures/conditions.", "Visible predictions for sign regions; target >= 10 processed frames/second if localisation and hardware permit, otherwise report measured FPS and the bottleneck. No claim of real-road validation."],
    ], [1.3, 4.3, 6.3, 5.7])

    d.h("4. Scope")
    d.table(["In scope", "Out of scope"], [
        ["GTSRB dataset inspection, EDA, preprocessing, augmentation and documented splits.", "Training on unapproved/private datasets or collecting a new road dataset."],
        ["Baseline CNN and at least one transfer-learning candidate; controlled model comparison and error analysis.", "Guaranteeing a particular benchmark score or claiming the system is safe for driving."],
        ["FastAPI inference service and a Streamlit demonstration UI.", "Production deployment, mobile/edge deployment, or integration with a vehicle control system."],
        ["Recorded-video demonstration as a stretch deliverable after image classification works; sign-localisation requirements evaluated explicitly.", "Claims of live-camera performance or real-world validation. Full-frame video recognition needs a localisation step; a classifier alone expects a sign crop."],
    ], [8.8, 8.8])

    d.h("5. Work Breakdown Structure")
    d.table(["ID", "Task", "Owner", "Start", "End", "Depends on"], [
        ["T-01", "Confirm requirements, acceptance criteria and task board", "Abanoub", "9 Oct 2026", "12 Oct 2026", "-"],
        ["T-02", "Review traffic-sign literature and finalise candidate dataset/model plan", "Mohamed Ibrahim", "9 Oct 2026", "15 Oct 2026", "T-01"],
        ["T-03", "Download/inspect GTSRB; document source, labels, licence and structure", "Moussa", "9 Oct 2026", "13 Oct 2026", "T-01"],
        ["T-04", "Run EDA: class distribution, image sizes, examples, imbalance and data quality", "Moussa", "12 Oct 2026", "16 Oct 2026", "T-03"],
        ["T-05", "Define preprocessing, augmentation and leakage-safe train/validation/test protocol", "Moussa", "13 Oct 2026", "19 Oct 2026", "T-03"],
        ["T-06", "Implement and train a baseline CNN with reproducible settings", "Mohamed Ibrahim", "19 Oct 2026", "26 Oct 2026", "T-05"],
        ["T-07", "Train/evaluate one transfer-learning candidate under the same protocol", "Mohamed Ibrahim", "26 Oct 2026", "2 Nov 2026", "T-06"],
        ["T-08", "Compare models; class metrics, confusion matrix, error analysis, model selection", "Mohamed Ibrahim", "2 Nov 2026", "6 Nov 2026", "T-07"],
        ["T-09", "Implement inference API and input validation/error handling", "Abanoub", "6 Nov 2026", "13 Nov 2026", "T-08"],
        ["T-10", "Build UI for image inference and integrate API/model", "Abanoub", "13 Nov 2026", "20 Nov 2026", "T-09"],
        ["T-11", "Add recorded-video processing and sign localisation if feasible; benchmark the demo", "Peter", "16 Nov 2026", "24 Nov 2026", "T-10"],
        ["T-12", "Feature freeze; integration tests, fixes, reproducibility check, documentation and presentation", "Peter", "24 Nov 2026", "4 Dec 2026", "T-09, T-10, T-11"],
    ], [1.2, 7.4, 2.8, 2.1, 2.1, 2.0])

    d.h("6. Milestones")
    d.table(["Milestone", "Date", "Deliverable", "Owner"], [
        ["Stage 1: Project Planning & Management", "16 Oct 2026", "Completed project plan", "Abanoub"],
        ["Stage 2: Literature Review", "16 Oct 2026", "Literature review with verified citations and design implications", "Mohamed Ibrahim"],
        ["Stage 3: Requirements Gathering", "16 Oct 2026", "Requirements and acceptance criteria", "Abanoub"],
        ["Internal: data pipeline complete", "19 Oct 2026", "Documented preprocessing and leakage-safe splits", "Moussa"],
        ["Internal: baseline model trained", "26 Oct 2026", "Baseline metrics and saved training configuration", "Mohamed Ibrahim"],
        ["Stage 4: System Analysis & Design", "6 Nov 2026", "Architecture, API/interface flow, data/model design", "Abanoub"],
        ["Internal: feature freeze", "24 Nov 2026", "No new features after this date; only tests, fixes and documentation", "Abanoub"],
        ["Stage 5: Implementation", "30 Nov 2026", "Repository + implementation document", "Abanoub"],
        ["Stage 6: Final presentation, testing & reports", "4 Dec 2026", "Report, slides, recorded-video demo and test results", "All team"],
    ], [5.8, 2.4, 6.6, 2.8])

    d.h("7. Tools and Collaboration")
    d.table(["Purpose", "Tool", "Link / location"], [
        ["Source code repository", "GitHub", REPO],
        ["Task board", "GitHub Projects", REPO + "/projects"],
        ["Shared documents", "Team Google Drive folder (instructor has access)", "Shared with the instructor through the DEPI platform"],
        ["Team communication", "WhatsApp team group", "Private group (not published)"],
        ["Experiment tracking", "CSV/JSON experiment log in the repository", "reports/ folder of the repository"],
    ], [4.4, 5.6, 7.6])

    d.h("8. Communication Plan")
    d.table(["Meeting or report", "Frequency", "Participants and purpose"], [
        ["Team sync", "Twice weekly; more often near milestones", "All members; blockers, task status, next actions. Decisions are recorded."],
        ["Progress update to instructor", "Weekly and at each stage submission", "Abanoub sends status, completed deliverables, risks and help needed."],
        ["Code review", "Every meaningful code change before merge", "At least one teammate reviews correctness, tests, reproducibility and documentation."],
        ["Experiment/results review", "Weekly during model development", "Moussa + Mohamed Ibrahim + Abanoub; data integrity, metrics, errors and model choice."],
    ], [4.4, 4.6, 8.6])

    d.h("9. Risk Register")
    d.table(["Risk", "L", "I", "Owner", "Mitigation"], [
        ["Dataset download, format or label mismatch delays preprocessing", "M", "H", "Moussa", "Verify source and structure early; keep a loading smoke test; record class mapping and dataset version."],
        ["A member becomes unavailable or misses tasks", "M", "H", "Abanoub", "Keep tasks small, document hand-offs, pair-review critical work, reassign at the weekly sync."],
        ["Final model misses the target or overfits", "M", "H", "Mohamed Ibrahim", "Held-out test set, validation-based tuning, justified augmentation, per-class metrics; never tune on test data."],
        ["Compute limits or late API/UI integration delay delivery", "M", "H", "Abanoub", "Start with a small baseline, checkpoint experiments, define API contracts early, end-to-end tests, feature freeze on 24 Nov."],
        ["Video demo requires localisation beyond classifier scope", "H", "H", "Abanoub", "Keep image classification as the core; test video feasibility early; use colour ROIs or a feasible detector only if time permits; state limitations."],
    ], [5.0, 0.8, 0.8, 2.8, 8.2])

    d.h("10. Definition of Done")
    d.box("A task is done when its acceptance criteria are met; code or documents are saved in the shared GitHub "
          "repository; another teammate reviews the change; relevant tests or validation checks pass; setup and usage "
          "instructions are updated; and known limitations are recorded. Model results must be reproducible from "
          "documented data splits and settings. No task is considered complete solely because it runs once on one sample.")
    d.save(OUT / "01_Project_Planning_and_Management.docx")


# =========================================================================== STAGE 2
PAPERS = [
    # (id, short, reference row for the summary table)
    ["[1]", "Stallkamp et al. (2011), \"The German Traffic Sign Recognition Benchmark: A multi-class classification competition\"",
     "GTSRB (43 classes; 39,209 train / 12,630 test)", "Benchmark and IJCNN 2011 competition: human test persons, CNNs, random forests, LDA on HOG features.",
     "Phase I: human 98.81%, multi-scale CNN 98.97%. Final stage: committee of CNNs 99.46%, human 98.84%, random forests 96.14%, LDA (HOG) 95.68%.",
     "Pre-cropped signs only (no detection); class imbalance (210 to 2,250 images per class); images come in tracks of ~30 frames.",
     "Primary dataset, 43-class taxonomy and the reference points for our targets."],
    ["[2]", "Stallkamp et al. (2012), \"Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition\"",
     "GTSRB", "Extended analysis of the competition: per-category errors, human study, effect of image size and track structure.",
     "Committee of CNNs 99.46% vs human test persons 98.84%; the remaining errors concentrate in a few sign families.",
     "Same cropped-image setting; analysis limited to 2011-era methods.",
     "Motivates per-class / per-family error analysis and attention to similar-looking speed-limit and warning signs."],
    ["[3]", "Cireșan et al. (2012), \"Multi-column deep neural networks for image classification\"",
     "GTSRB (and MNIST, CIFAR-10, NORB)", "Multi-column DNN: committee of deep CNNs trained on differently preprocessed 48x48 inputs (contrast normalisation variants).",
     "99.46% test accuracy on GTSRB (0.54% error), about half the error of the average human.",
     "Committee of many networks: training and inference cost grow with the number of columns.",
     "Shows the value of contrast normalisation and 48x48 inputs; we keep one network to meet the CPU latency target."],
    ["[4]", "Sermanet & LeCun (2011), \"Traffic sign recognition with multi-scale convolutional networks\"",
     "GTSRB", "Two-stage ConvNet whose first-stage features are fed to the classifier together with second-stage features (multi-scale).",
     "98.97% in competition phase I; 99.17% in post-competition grayscale experiments.",
     "Evaluated only on cropped, static images; architecture-specific skip routing.",
     "Direct inspiration for our baseline CNN (stage-2 + stage-3 feature concatenation)."],
    ["[5]", "Lin (2025), \"Comparative analysis of deep learning models for efficient traffic sign recognition\"",
     "GTSRB", "Compares fine-tuned ResNet-18, MobileNetV2 and a custom lightweight CNN.",
     "ResNet-18 96.19%, custom CNN 95.35% (about 6x faster inference), MobileNetV2 87.77%.",
     "Single run, small input resolution, inference time reported for the whole test set only.",
     "Gives our three candidates and the accuracy-vs-speed question we test."],
    ["[6]", "He et al. (2016), \"Deep residual learning for image recognition\"",
     "ImageNet, CIFAR-10", "Residual (skip) connections that make deep networks trainable.",
     "ResNet won ILSVRC 2015 classification (3.57% top-5 error, ensemble).",
     "Designed for 224x224 natural images; heavy for CPU serving at depth.",
     "ResNet-18 is our accurate-but-heavier transfer-learning candidate."],
    ["[7]", "Sandler et al. (2018), \"MobileNetV2: Inverted residuals and linear bottlenecks\"",
     "ImageNet, COCO", "Depthwise-separable convolutions with inverted residual blocks for mobile inference.",
     "72.0% ImageNet top-1 with 3.4 M parameters and ~300 M multiply-adds.",
     "Efficiency gains are largest on mobile hardware; aggressive down-sampling hurts very small inputs.",
     "Our lightweight transfer-learning candidate; tests whether 'mobile' architectures help on 64x64 crops."],
    ["[8]", "Zuiderveld (1994), \"Contrast limited adaptive histogram equalization\"",
     "General images", "CLAHE: tile-based histogram equalisation with a clip limit to avoid noise amplification.",
     "Qualitative: local contrast enhancement without the over-amplification of global equalisation.",
     "Parameters (clip limit, tile grid) must be tuned; can amplify noise in flat regions.",
     "Our preprocessing step for dark GTSRB images; we test its effect with an ablation."],
    ["[9]", "Houben et al. (2013), \"Detection of traffic signs in real-world images: The German Traffic Sign Detection Benchmark\"",
     "GTSDB (900 full road images, 1360x800)", "Detection benchmark and baseline detectors (Viola-Jones, HOG + LDA, Hough-like shape methods).",
     "Detection quality depends strongly on sign category (prohibitory / mandatory / danger); no single method is best for all.",
     "Small dataset; detection only, not the 43-class classification.",
     "Explains why our video demo needs a localisation step and why our colour heuristic is only a feasibility demo."],
]

DOCS = [
    ["[10]", "PyTorch Team (2025), \"Transfer Learning for Computer Vision Tutorial\"", "Fine-tuning pretrained backbones; replacing the classifier head; ImageNet normalisation.", "Basis of our ResNet-18 / MobileNetV2 fine-tuning code."],
    ["[11]", "scikit-learn developers (2026), \"sklearn.metrics\"", "Accuracy, precision/recall/F1 with macro averaging, confusion matrix, classification report.", "All our evaluation metrics; macro averaging for the imbalanced classes."],
    ["[12]", "OpenCV Team (2026), \"OpenCV documentation\"", "Image decoding, colour conversion, CLAHE, resizing, VideoCapture/VideoWriter.", "Preprocessing, augmentation and the video pipeline."],
    ["[13]", "S. Ramírez (2026), \"FastAPI documentation\"", "REST endpoints, request validation, automatic OpenAPI docs.", "Our inference API (/predict, /health, ...)."],
    ["[14]", "Streamlit Inc. (2026), \"Streamlit documentation\"", "Python web apps; reruns the script on every interaction (caching needed for models).", "Our demonstration UI and its Streamlit Cloud deployment."],
]

REFS = [
    "[1] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, \"The German Traffic Sign Recognition Benchmark: A multi-class classification competition,\" in Proc. IJCNN, San Jose, CA, USA, 2011, pp. 1453-1460, doi: 10.1109/IJCNN.2011.6033395.",
    "[2] J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, \"Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition,\" Neural Networks, vol. 32, pp. 323-332, 2012, doi: 10.1016/j.neunet.2012.02.016.",
    "[3] D. Cireșan, U. Meier, J. Masci, and J. Schmidhuber, \"Multi-column deep neural networks for image classification,\" in Proc. CVPR, Providence, RI, USA, 2012, pp. 3642-3649, doi: 10.1109/CVPR.2012.6248110.",
    "[4] P. Sermanet and Y. LeCun, \"Traffic sign recognition with multi-scale convolutional networks,\" in Proc. IJCNN, San Jose, CA, USA, 2011, pp. 2809-2813, doi: 10.1109/IJCNN.2011.6033589.",
    "[5] T. Lin, \"Comparative analysis of deep learning models for efficient traffic sign recognition,\" Applied and Computational Engineering, vol. 125, no. 1, pp. 247-253, 2025, doi: 10.54254/2755-2721/125/20240361.",
    "[6] K. He, X. Zhang, S. Ren, and J. Sun, \"Deep residual learning for image recognition,\" in Proc. CVPR, Las Vegas, NV, USA, 2016, pp. 770-778, doi: 10.1109/CVPR.2016.90.",
    "[7] M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, \"MobileNetV2: Inverted residuals and linear bottlenecks,\" in Proc. CVPR, Salt Lake City, UT, USA, 2018, pp. 4510-4520, doi: 10.1109/CVPR.2018.00474.",
    "[8] K. Zuiderveld, \"Contrast limited adaptive histogram equalization,\" in Graphics Gems IV, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474-485.",
    "[9] S. Houben, J. Stallkamp, J. Salmen, M. Schlipsing, and C. Igel, \"Detection of traffic signs in real-world images: The German Traffic Sign Detection Benchmark,\" in Proc. IJCNN, Dallas, TX, USA, 2013, doi: 10.1109/IJCNN.2013.6706807.",
    "[10] S. Chilamkurthy and PyTorch Team, \"Transfer learning for computer vision tutorial,\" PyTorch Documentation, 2025. [Online]. Available: https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html [Accessed: Oct. 9, 2026].",
    "[11] scikit-learn developers, \"sklearn.metrics - Classification metrics,\" scikit-learn Documentation, 2026. [Online]. Available: https://scikit-learn.org/stable/api/sklearn.metrics.html [Accessed: Oct. 9, 2026].",
    "[12] OpenCV Team, \"OpenCV documentation,\" 2026. [Online]. Available: https://docs.opencv.org/ [Accessed: Oct. 9, 2026].",
    "[13] S. Ramírez, \"FastAPI documentation,\" 2026. [Online]. Available: https://fastapi.tiangolo.com/ [Accessed: Oct. 9, 2026].",
    "[14] Streamlit Inc., \"Streamlit documentation,\" 2026. [Online]. Available: https://docs.streamlit.io/ [Accessed: Oct. 9, 2026].",
]


def stage2() -> None:
    d = Doc("Stage 2: Literature Review", DATE, version="v2")
    revision(d, "v1 was submitted on 9 October 2026. v2 corrections: (1) the Random Forest result of the GTSRB "
                "competition is 96.14% (final stage, IJCNN 2011), not 73.60%, and classical methods reached 95-96%, "
                "not '< 75%'; (2) unverified compute figures for the multi-column DNN were removed; (3) the five "
                "papers our design relies on (Man vs. computer, ResNet, MobileNetV2, CLAHE, GTSDB) were added, so "
                "9 of the 14 sources are peer-reviewed papers; (4) Section 4 now reviews every source, not only four. "
                "The research questions and the design implications are unchanged.")

    d.h("1. Research Questions")
    d.bullets([
        "RQ1 (Architectures & performance):: which architectures (custom CNNs, ResNet, MobileNet) reach the best classification accuracy on GTSRB?",
        "RQ2 (Evaluation metrics):: which metrics beyond accuracy are needed to evaluate traffic-sign classifiers under class imbalance?",
        "RQ3 (Classification vs. localisation):: what separates cropped-sign classification from full-frame video detection?",
        "RQ4 (Deployment trade-offs):: how do lightweight CNNs compare with transfer-learning backbones in size, CPU latency and suitability for a REST API?",
    ])

    d.h("2. Search Method")
    d.kv([
        ("Sources searched", "Google Scholar, IEEE Xplore, ScienceDirect, arXiv; official documentation of PyTorch, scikit-learn, OpenCV, FastAPI and Streamlit."),
        ("Keywords used", "\"traffic sign recognition\", \"GTSRB\", \"German Traffic Sign Recognition Benchmark\", \"multi-scale convolutional network\", \"transfer learning ResNet MobileNet GTSRB\", \"CLAHE\", \"traffic sign detection benchmark\", \"macro F1 class imbalance\"."),
        ("Date range", "1994-2026 (the CLAHE method paper and the 2011-2013 benchmark papers are seminal; modern comparisons and documentation up to 2026)."),
        ("Inclusion criteria", "Peer-reviewed papers reporting results on GTSRB/GTSDB or introducing a method we use (architecture or preprocessing); official framework documentation for the tools we use."),
        ("Sources found / selected", "35 sources screened; 14 selected: 9 peer-reviewed papers [1]-[9] and 5 official documentation sources [10]-[14]."),
    ])

    d.h("3. Related Work Summary (peer-reviewed papers)")
    d.table(["#", "Reference", "Dataset", "Method", "Results", "Limitations", "Relevance to us"],
            PAPERS, [0.8, 3.0, 2.0, 3.0, 3.2, 2.8, 2.8], size=7.5)
    d.h2("Technical documentation used")
    d.table(["#", "Source", "What it provides", "How we use it"], DOCS, [0.9, 5.2, 6.0, 5.5], size=8)

    d.h("4. Detailed Review of Every Source")
    reviews = [
        ("Stallkamp et al. (2011) [1]", "created GTSRB: more than 50,000 cropped images of 43 German sign classes recorded while driving, with varied illumination, blur and partial occlusion. The IJCNN 2011 competition ran in two stages. In phase I, human test persons reached 98.81% and the multi-scale CNN of Sermanet & LeCun 98.97%. In the final stage the committee of CNNs reached 99.46%, humans 98.84%, random forests 96.14% and LDA on HOG features 95.68%. Classical methods therefore performed well (95-96%), but deep CNNs closed the remaining gap to - and passed - human accuracy. The images are pre-cropped, so GTSRB measures classification, not detection, and its training images come in tracks of about 30 frames of the same physical sign. We use GTSRB, its official test set and its 43-class taxonomy; the track structure is why we split validation by track."),
        ("Stallkamp et al. (2012) [2]", "extend the competition analysis in Neural Networks. They compare the best methods with the human study (98.84%) and break errors down by sign family and image size: errors concentrate in a few visually similar groups and in small, dark or blurred images. This is why we report per-class and per-family results and test robustness by brightness and image size rather than reporting only overall accuracy."),
        ("Cireșan et al. (2012) [3]", "won the competition with a multi-column DNN: several deep CNNs trained on 48x48 inputs, each with a different contrast-normalisation preprocessing, whose outputs are averaged. It reached 99.46% (0.54% error). The lesson is that contrast normalisation and 48x48 inputs matter, but a committee multiplies training and inference cost by the number of columns. We adopt contrast normalisation (CLAHE) and 48x48 inputs for our baseline, and keep a single network to meet the < 100 ms CPU target."),
        ("Sermanet & LeCun (2011) [4]", "feed the first-stage (local, fine) features of a two-stage ConvNet to the classifier together with the second-stage (global) features. This multi-scale design reached 98.97% in phase I and 99.17% after the competition with grayscale inputs. Our baseline CNN uses the same idea: pooled stage-2 features are concatenated with stage-3 features before the classifier."),
        ("Lin (2025) [5]", "compares fine-tuned ResNet-18 (96.19%), a custom lightweight CNN (95.35%, about six times faster) and MobileNetV2 (87.77%) on GTSRB. The study reports one run, small inputs and inference time only for the whole test set. We test the same three families under one protocol, with several seeds and per-image CPU latency, to check whether the speed advantage of a small custom CNN costs accuracy."),
        ("He et al. (2016) [6]", "introduce residual connections, which let very deep networks train well; ResNets won ILSVRC 2015. ResNet-18 is the smallest standard variant and a strong ImageNet-pretrained backbone, but it was designed for 224x224 images and is heavier on a CPU. It is our accurate transfer-learning candidate."),
        ("Sandler et al. (2018) [7]", "propose MobileNetV2: inverted residual blocks with depthwise-separable convolutions and linear bottlenecks, reaching 72.0% ImageNet top-1 with 3.4 M parameters. Its efficiency is greatest on mobile hardware, and its early down-sampling can lose detail on very small inputs - consistent with Lin's weaker MobileNetV2 result. We include it to test this on 64x64 crops."),
        ("Zuiderveld (1994) [8]", "describes CLAHE: histogram equalisation computed per image tile with a clip limit, which boosts local contrast without the noise over-amplification of global equalisation. Many GTSRB images are dark, so we apply CLAHE to the luminance channel (clip 2.0, 4x4 tiles). Because the benefit is an assumption, we test it with an ablation (training without CLAHE)."),
        ("Houben et al. (2013) [9]", "introduce the German Traffic Sign Detection Benchmark (GTSDB): 900 full road images with sign bounding boxes, and baseline detectors. Detection quality varies strongly by sign category. This defines the boundary of our project (RQ3): a GTSRB classifier needs crops, so our video demo uses a colour-based region proposer, and we report it as a feasibility demo, not a validated detector."),
        ("PyTorch transfer-learning tutorial [10]", "documents loading ImageNet weights, replacing the classifier head and using ImageNet normalisation. We use this for ResNet-18 and MobileNetV2; its limitation is that it gives no guidance on small inputs or imbalanced data, which we handle ourselves (input size, class weights)."),
        ("scikit-learn metrics [11]", "provides accuracy, precision, recall, F1 with macro averaging, the confusion matrix and per-class reports. Macro averaging gives every class equal weight, which matters with a 10.7x class imbalance. The library does not choose the averaging for you, so we state 'macro' explicitly everywhere."),
        ("OpenCV documentation [12]", "covers image decoding, colour conversion, CLAHE, resizing and video input/output. OpenCV gives us preprocessing, augmentation and the video pipeline; it does not detect signs by itself, which is why the region proposer is a heuristic."),
        ("FastAPI documentation [13]", "covers typed endpoints, request validation, error responses and automatic OpenAPI documentation. We use it for /predict, /predict/batch, /health, /model-info and /classes. API latency is dominated by model execution, so the model is loaded once at start-up."),
        ("Streamlit documentation [14]", "covers building Python web apps and deploying them on Streamlit Community Cloud. Streamlit reruns the script on every interaction, so the model must be cached; it is meant for prototypes, not high-throughput production UIs, which matches our use."),
    ]
    for head, text in reviews:
        d.p(" " + text, bold_prefix=head)

    d.h("5. Existing Solutions and Products")
    d.table(["Product or tool", "What it does", "Gap our project addresses"], [
        ["Commercial ADAS sign recognition (e.g., Mobileye)", "Real-time full-frame detection and classification on proprietary vehicle hardware.", "Closed, expensive and hardware-bound; we provide an open, documented, educational end-to-end prototype."],
        ["Generic cloud vision APIs (e.g., Google Cloud Vision, AWS Rekognition)", "General object detection and OCR in the cloud.", "Not specialised for the 43 GTSRB classes and billed per call; our system is free and self-hostable."],
        ["Academic GTSRB models (MCDNN, multi-scale CNN)", "High-accuracy offline classification of cropped images.", "Published as scores, without an API, a UI or a video feasibility demo."],
    ], [4.6, 6.0, 7.0])

    d.h("6. Datasets Used in the Literature")
    d.table(["Dataset", "Source", "Size", "Licence", "Suitable for us?"], [
        ["GTSRB", "INI, Ruhr-Universität Bochum (benchmark.ini.rub.de)", "51,839 images, 43 classes (39,209 train / 12,630 test); 15x15 to 250x250 px", "Free for research and education", "Yes - primary dataset: standard, documented, manageable size."],
        ["Belgium Traffic Sign Dataset (BTSD)", "KU Leuven / ETH Zürich", "~7,000 cropped images, 62 classes", "Research use", "Optional extension for cross-country tests; out of schedule."],
        ["GTSDB [9]", "INI, Ruhr-Universität Bochum", "900 full road images (1360x800) with boxes", "Free for research and education", "Not for training: detection needs a trained detector, beyond the core timeline."],
        ["Egyptian road-sign collections", "Community collections (not a benchmark)", "Variable, no verified labels", "Unspecified", "No - no standard annotations or verified labels."],
    ], [3.2, 3.8, 4.2, 2.8, 3.6])

    d.h("7. Synthesis")
    d.bullets([
        "Baseline and best reported performance:: on GTSRB, classical methods reach 95-96% (random forests 96.14%, LDA on HOG 95.68%) [1]; humans 98.81-98.84% [1], [2]; specialised CNNs 98.97-99.46% [3], [4]; a modern comparison reports 87.8-96.2% for fine-tuned/lightweight models at small resolution [5]. Our targets: >= 95% test accuracy and >= 0.90 macro F1 (Stage 1), with the literature suggesting ~99% is reachable.",
        "Metrics:: accuracy alone hides minority-class errors under a 210-2,250 images/class imbalance [1]; we report macro precision/recall/F1, per-class results and a confusion matrix [11], plus errors by brightness and size [2].",
        "Pitfall - data leakage:: GTSRB training images come in tracks of ~30 frames of one sign [1]; an image-level random split leaks near-duplicates into validation, so our validation split is built from whole tracks and the official test set is used only for final reporting.",
        "Pitfall - illumination and size:: sizes range from 15x15 to 250x250 px and many images are dark [1], [2]; contrast normalisation helped the winning method [3], so we use CLAHE [8] and verify its effect by ablation.",
        "Pitfall - classification vs. localisation:: GTSRB is a cropped classification dataset; full frames need detection first [9]. Our video demo uses a colour-based region proposer and is reported as a feasibility demo only.",
        "Contribution:: we do not claim a new algorithm or a benchmark record; our contribution is a reproducible end-to-end prototype - data pipeline, fair model comparison, REST API [13], web UI [14] and a video feasibility demo [12].",
    ])

    d.h("8. Impact on Our Design")
    d.table(["Finding from the literature", "Decision it drives in our project"], [
        ["Severe class imbalance (210 to 2,250 images per class) [1]", "Class-weighted cross-entropy; macro F1 and per-class metrics as primary measures [11]."],
        ["Tracks of ~30 frames per physical sign [1]", "Track-level train/validation split; official test set untouched until final reporting."],
        ["Contrast normalisation and multi-scale features help [3], [4]", "CLAHE preprocessing [8] (tested by ablation); multi-scale baseline CNN at 48x48."],
        ["Committees are accurate but expensive [3]; light CNNs are faster [5]", "Single-network candidates; choose the deployed model by validation macro F1 and CPU latency (< 100 ms)."],
        ["Transfer learning from ImageNet is a strong baseline [6], [7], [10]", "Compare a custom CNN with fine-tuned ResNet-18 and MobileNetV2 under one protocol and several seeds."],
        ["Classifiers need crops; detection is a separate problem [9]", "Video demo = region proposals + classifier, documented as a feasibility demo."],
    ], [7.6, 10.0])

    d.h("9. References")
    for r in REFS:
        d.p(r, size=9)
    d.save(OUT / "02_Literature_Review.docx")


if __name__ == "__main__":
    stage1()
    stage2()
    print("written:", OUT)
