@echo off
echo ====================================================
echo  California Housing - EDA Pipeline Setup
echo ====================================================
echo.

echo [1/2] Installing dependencies...
pip install -r requirements.txt --prefer-binary --retries 5 --timeout 120

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Some packages failed to install. Check your internet connection.
    pause
    exit /b 1
)

echo.
echo [2/2] Launching dashboard...
echo         Open http://localhost:8501 in your browser.
echo.
python -m streamlit run app.py --server.port 8501 --server.headless true

pause
