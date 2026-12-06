@echo off
echo ========================================================
echo  Running Student Marks Analyzer Test Suite (Pytest)...
echo ========================================================
echo.

set PYTHONPATH=

IF EXIST ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) ELSE (
    echo [INFO] Virtual environment not detected in local folder. Using system Python...
)

pytest -v tests/test_analyzer.py
echo.
pause
