@echo off
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at %~dp0.venv
    echo Please ensure .venv is created and contains the required dependencies.
    pause
    exit /b 1
)

echo ======================================================================
echo   Weed ^& Pest ViT - Agricultural Edge AI Diagnostics
echo   Starting Streamlit using dedicated project environment (.venv)...
echo ======================================================================

"%~dp0.venv\Scripts\python.exe" -m streamlit run "%~dp0app.py" %*
