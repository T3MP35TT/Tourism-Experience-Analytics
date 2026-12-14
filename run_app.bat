@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Project virtual environment not found.
  echo Run: powershell -NoProfile -ExecutionPolicy Bypass -File .\fix_environment.ps1
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m streamlit run app.py
