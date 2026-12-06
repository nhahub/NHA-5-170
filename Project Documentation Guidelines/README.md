# Project Documentation Guidelines

The four deliverables still due on the DEPI table each have a folder named exactly like the item in the
guidelines table. PDFs are the submission copies; `.docx` / `.pptx` are the editable sources.

| Item (DEPI table) | DEPI deadline | Folder | Files |
|---|---|---|---|
| Requirements Gathering | 16 Oct 2026 | [Requirements Gathering](Requirements%20Gathering) | `03_Requirements_Gathering.pdf` / `.docx` |
| System Analysis & Design | 6 Nov 2026 | [System Analysis & Design](System%20Analysis%20%26%20Design) | `04_System_Analysis_and_Design.pdf` / `.docx` |
| Implementation (Source Code & Execution) | 30 Nov 2026 | [Implementation (Source Code & Execution)](Implementation%20%28Source%20Code%20%26%20Execution%29) | `05_Implementation.pdf` / `.docx` + `SOURCE_CODE.md` |
| Final Presentation & Testing & Reports | 4 Dec 2026 | [Final Presentation & Testing & Reports](Final%20Presentation%20%26%20Testing%20%26%20Reports) | `06_Final_Presentation.pptx` / `.pdf`, `06_Final_Report_and_Testing.pdf` / `.docx`, `06_Video_Demo_annotated.mp4`, `07_Infographic.png` / `.pdf` |

The items already submitted (the approved proposal, Project Planning & Management, Literature Review) are kept in
[Already submitted (Stage 1-2)](Already%20submitted%20%28Stage%201-2%29) as revised **v2** copies (5 Dec 2026): personal
e-mails, template text and leftover assistant citation markers removed, the literature review corrected and extended.
Each v2 document starts with a revision note.

[Discussion Preparation](Discussion%20Preparation) holds `08_Discussion_Prep_Sheets` — one sheet per team member plus the
shared "hard questions" sheet, generated from the same result files.

## What each document contains

- **Requirements Gathering:** problem statement, stakeholders, elicitation method, 13 functional
  requirements (FR-01..FR-13), 10 non-functional requirements (NFR-01..NFR-10), user stories, data requirements,
  constraints, and a traceability matrix (objectives → requirements → tasks → test cases).
- **System Analysis & Design:** architecture, use-case and sequence diagrams, data and preprocessing design,
  model designs, API specification with error codes, UI design, video module, deployment design, design decisions.
- **Implementation (Source Code & Execution):** environment, module-by-module implementation, how to run,
  data-pipeline checks, multi-seed training runs on the Colab T4 GPU, model comparison and validation-based selection,
  robustness and CLAHE ablation, deployment, and the corrections made after review (section 9).
  The code itself is in the repository folders listed in `SOURCE_CODE.md`.
- **Final Presentation & Testing & Reports:** results against every objective, model evaluation and error analysis,
  robustness, the full test table (automated + 7 manual tests), the video demo results (computed against ground
  truth), limitations, future work; plus the presentation, the infographic and the annotated demo video.

All documents are generated from the real results in `reports/` by `scripts/build_deliverables.ps1`;
re-run it after retraining to refresh every number.
