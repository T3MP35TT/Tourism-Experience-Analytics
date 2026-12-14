$ErrorActionPreference = 'Stop'

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    py -3.11 -m venv .venv
}

$Python = '.\.venv\Scripts\python.exe'
& $Python -m pip install --upgrade pip
& $Python -m pip install -r requirements.txt
& $Python train.py
Write-Host ''
Write-Host 'Training complete. Start the dashboard with: .\run_app.bat' -ForegroundColor Green
