# Full training + evaluation pipeline (CPU). Usage: powershell -File scripts\run_training.ps1
$ErrorActionPreference = "Continue"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONPATH = "src"
$py = ".venv\Scripts\python.exe"
$log = "reports\training_log.txt"
"=== start $(Get-Date -Format s)" | Out-File $log -Encoding utf8
& $py -u -m tsr.train --model baseline_cnn --epochs 20 *>> $log
& $py -u -m tsr.train --model resnet18 --epochs 12 *>> $log
& $py -u -m tsr.train --model mobilenet_v2 --epochs 12 *>> $log
& $py -u -m tsr.evaluate *>> $log
"=== done $(Get-Date -Format s)" | Out-File $log -Append -Encoding utf8
