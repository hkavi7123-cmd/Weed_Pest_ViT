# ==============================================================================
# Weed & Pest ViT - Streamlit Launcher Script (PowerShell)
# Compliant with Windows Application Control (WDAC / AppLocker)
# ==============================================================================
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$venvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$appFile = Join-Path $PSScriptRoot "app.py"

if (-not (Test-Path $venvPython)) {
    Write-Error "[ERROR] Virtual environment not found at .venv\Scripts\python.exe"
    exit 1
}

$env:PYTHONIOENCODING = "utf-8"

Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host "  Weed & Pest ViT - Agricultural Edge AI Diagnostics" -ForegroundColor Green
Write-Host "  Launching Streamlit via policy-compliant .venv interpreter..." -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

& $venvPython -m streamlit run $appFile @args
