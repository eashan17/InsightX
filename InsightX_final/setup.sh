#!/bin/bash

echo "[InsightX Setup] Starting setup..."

# 1. Check Python
if ! command -v python3 &> /dev/null; then
    echo "[Error] python3 could not be found. Please install Python 3.9+."
    exit 1
fi

# 2. Create venv
if [ ! -d ".venv" ]; then
    echo "[InsightX Setup] Creating virtual environment..."
    python3 -m venv .venv
else
    echo "[InsightX Setup] Virtual environment already exists."
fi

# 3. Install dependencies
echo "[InsightX Setup] Installing dependencies..."
source .venv/bin/activate
pip install -r requirements.txt

# 4. Setup .env
if [ ! -f ".env" ]; then
    echo "[InsightX Setup] Creating .env from template..."
    cp .env.example .env
fi

echo ""
echo "[InsightX Setup] Setup complete!"
echo ""
echo "[Next Steps]"
echo "1. Download 'insightx_model.gguf' from Hugging Face and place it in this folder."
echo "2. Run: ollama create insightx-model -f Modelfile"
echo "3. Run: streamlit run app.py"