# How to Deploy InsightX on Someone Else's Machine

This guide covers everything you need to do to run the InsightX model on another machine.

## Prerequisites (for the other person)

1.  **Git**: Installed (to clone the repository).
2.  **Ollama**: Installed and running (`ollama serve`).
3.  **Python 3.9+**: Installed (check with `python --version`).

---

## Step 1: Clone the Repository

Clone this repository to your local machine:

```bash
git clone https://github.com/your-username/InsightsX.git
cd InsightsX
```

---

## Step 2: Download Model from Hugging Face

Download the `insightx_model.gguf` file from your Hugging Face repository and place it directly inside this folder (`InsightX/`).

-   **Hugging Face Link**: https://huggingface.co/eashan17/InsightX_Model
-   **Direct Download**: Go to the link above and download the `.gguf` file.

Make sure the file name is exactly `insightx_model.gguf` so the setup script finds it.

---

## Step 3: Run the Setup Script

For **Windows**: Double-click `setup.bat` or run in terminal:

```powershell
.\setup.bat
```

For **Mac/Linux**:

```bash
chmod +x setup.sh
./setup.sh
```

This will automatically create a virtual environment, install dependencies, and setup the `.env` file.

---

## Step 4: Import Model to Ollama

After downloading the model file and running setup, import it into Ollama:

```bash
ollama create insightx-finetuned -f Modelfile
```

Then pull the base narration model:

```bash
ollama pull llama3
```

---

## Step 5: Run the Application

Start the Streamlit app:

```bash
# Make sure Ollama is running in another terminal
ollama serve

# Run the app
streamlit run app.py
```

Open your browser to `http://localhost:8501`.

---

## Files Guide

| File | Purpose | Upload where? |
| :--- | :--- | :--- |
| `app.py`, `main.py`, etc. | Source Code | **GitHub** |
| `requirements.txt` | Dependency List | **GitHub** |
| `Modelfile` | Ollama Config | **GitHub** |
| `.env.example` | Config Template | **GitHub** |
| `setup.bat` / `setup.sh` | Setup Scripts | **GitHub** |
| `insightx_model.gguf` | Model Binary | **Hugging Face** |
| `.env` | Local Secrets | **Do Not Upload** |
| `.venv/` | Virtual Environment | **Do Not Upload** |
