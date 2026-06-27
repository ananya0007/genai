@echo off
echo.
echo   Lumen - Document Intelligence
echo   ==============================
echo.

where python >nul 2>&1
if %errorlevel% neq 0 (
    echo   ERROR: Python 3 not found. Install from https://python.org
    pause
    exit /b 1
)

if not exist ".venv" (
    echo   Creating virtual environment...
    python -m venv .venv
)

call .venv\Scripts\activate

echo   Installing dependencies...
pip install -q -r requirements.txt

echo.
echo   Server starting at http://localhost:8000
echo   Press Ctrl+C to stop
echo.

uvicorn server:app --host 0.0.0.0 --port 8000 --reload
