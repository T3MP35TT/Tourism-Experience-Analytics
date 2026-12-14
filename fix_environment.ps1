$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

# Run this script from the project root. No Activate.ps1 call is needed.
if (-not (Test-Path '.venv\Scripts\python.exe')) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the Python 3.11 virtual environment.' }
}

$Python = (Resolve-Path '.venv\Scripts\python.exe').Path
Write-Host "Using project interpreter: $Python" -ForegroundColor Cyan

& $Python -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip upgrade failed.' }

& $Python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Project dependency installation failed.' }

Write-Host ''
Write-Host 'Checking the pinned model runtime...' -ForegroundColor Cyan
& $Python -c "import sklearn, lightgbm; print('scikit-learn:', sklearn.__version__); print('LightGBM:', lightgbm.__version__); import sklearn._loss.loss; print('scikit-learn loss module: OK')"
if ($LASTEXITCODE -ne 0) { throw 'Model runtime verification failed.' }

Write-Host ''
Write-Host 'Verifying included data and model artifacts...' -ForegroundColor Cyan
& $Python scripts\verify_project.py
if ($LASTEXITCODE -ne 0) { throw 'Project artifact verification failed.' }

Write-Host ''
Write-Host 'Environment repaired. Start the dashboard with .\run_app.bat' -ForegroundColor Green
Write-Host 'No model retraining is required for normal dashboard use.' -ForegroundColor Green
