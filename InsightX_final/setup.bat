@echo off
echo [InsightX Setup] Starting setup...

:: 1. check python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [Error] Python is not installed or not in PATH. Please install Python 3.9+.
    pause
    exit /b 1
)

:: 2. Create venv if not exists
if not exist ".venv" (
    echo [InsightX Setup] Creating virtual environment...
    python -m venv .venv
) else (
    echo [InsightX Setup] Virtual environment already exists.
)

:: 3. Activate and Install
echo [InsightX Setup] Activating virtual environment and installing dependencies...
call .venv\Scripts\activate.bat
pip install -r requirements.txt

:: 4. Setup .env
if not exist ".env" (
    echo [InsightX Setup] Creating .env from template...
    copy .env.example .env
    echo [InsightX Setup] IMPORTANT: Edited .env with default settings. Update it if needed.
)

echo.
echo [InsightX Setup] Setup complete!
echo.
echo [Next Steps]
echo 1. Download 'insightx_model.gguf' from Hugging Face and place it in this folder.
echo 2. Run: ollama create insightx-model -f Modelfile
echo 3. Run: streamlit run app.py
echo.
pause