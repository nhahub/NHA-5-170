# Regenerate every deliverable from the current results (reports/) in one go.
# Usage (from the project folder):  powershell -ExecutionPolicy Bypass -File scripts\build_deliverables.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".venv\Scripts\python.exe"
& $py scripts\make_diagrams.py
& $py scripts\docs_builder\build_proposal.py
& $py scripts\docs_builder\build_stage1_2.py
& $py scripts\docs_builder\build_stage3_4.py
& $py scripts\docs_builder\build_stage5_6.py
& $py scripts\docs_builder\build_presentation.py
& $py scripts\docs_builder\build_prep_sheets.py
& $py scripts\update_readme.py
& $py scripts\infographic\render_infographic.py
& powershell -NoProfile -ExecutionPolicy Bypass -File scripts\docs_builder\export_pdf.ps1
$s6 = "Project Documentation Guidelines\Final Presentation & Testing & Reports"
Copy-Item reports\demo\demo_output.mp4 "$s6\06_Video_Demo_annotated.mp4" -Force
"deliverables rebuilt in Project Documentation Guidelines"
