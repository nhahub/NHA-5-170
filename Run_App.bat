@echo off
REM ---------------------------------------------------------------
REM  Traffic Sign Recognition System - one-click local launch
REM  Starts the web app and opens it in Google Chrome.
REM  Keep this window open while you use the app; close it to stop.
REM ---------------------------------------------------------------
cd /d "%~dp0"
set PORT=8501

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating the Python environment - first run only, takes a few minutes...
    python -m venv .venv || (echo Python 3.12 is required: https://www.python.org/downloads/ & pause & exit /b 1)
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)

echo.
echo  Traffic Sign Recognition System
echo  Starting the app on http://localhost:%PORT%  (the first load can take ~30-60 s)
echo.

REM Open Chrome after a short delay (falls back to the default browser if Chrome is not installed)
start "" /b powershell -NoProfile -Command "Start-Sleep 12; $u='http://localhost:%PORT%'; $c=@(\"$env:ProgramFiles\Google\Chrome\Application\chrome.exe\",\"${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe\",\"$env:LocalAppData\Google\Chrome\Application\chrome.exe\") | Where-Object { Test-Path $_ } | Select-Object -First 1; if ($c) { Start-Process $c $u } else { Start-Process $u }"

".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py --server.port %PORT% --server.headless true
pause
