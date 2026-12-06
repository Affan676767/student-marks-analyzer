@echo off
echo ========================================================
echo  Launching Student Marks Analysing System...
echo ========================================================
echo.

set PYTHONPATH=

IF EXIST ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) ELSE (
    echo [INFO] Virtual environment not detected in local folder. Using system Python...
)

streamlit run app.py
pause
