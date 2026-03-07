# InsightX - Complete Setup & Installation Guide

Welcome! This guide will walk you through setting up **InsightX** on your laptop step by step.

---

## 📋 Prerequisites

Before you start, make sure you have:

- **Python 3.9 or higher** → [Download Python](https://www.python.org/downloads/)
- **Git** → [Download Git](https://git-scm.com/downloads)
- **Ollama** → [Download Ollama](https://ollama.ai)

Check your installations:
```bash
python --version
git --version
ollama --version
```

---

## 🚀 Quick Start (5 Minutes)

### Step 1: Clone the Repository

```bash
git clone https://github.com/eashan17/InsightX.git
cd InsightX
cd InsightX_final
```

### Step 2: Download the Model

1. Go to: **https://huggingface.co/eashan17/InsightX_Model**
2. Download the file: **`insightx_model.gguf`** (4.92 GB)
3. **IMPORTANT**: Move the downloaded file to the `InsightX_final` folder (same location as `app.py`)

### Step 3: Run Setup

**For Windows** (PowerShell):
```powershell
.\setup.bat
```

**For Mac/Linux** (Terminal):
```bash
bash setup.sh
```

### Step 4: Import Model to Ollama

```bash
ollama create insightx-finetuned -f Modelfile
ollama pull llama3
```

### Step 5: Start Ollama

Open a **new terminal** and run:
```bash
ollama serve
```

Keep this terminal open.

### Step 6: Run the Application

Open **another new terminal** and run:
```bash
streamlit run app.py
```

Your browser will automatically open to: **http://localhost:8501**

✅ **That's it! You're done!**

---

## 📚 Detailed Step-by-Step Guide

### **Step 1: Install Prerequisites**

#### Install Python
1. Download from https://www.python.org/downloads/
2. Run the installer
3. ✅ **IMPORTANT**: Check "Add Python to PATH" during installation
4. Verify:
   ```bash
   python --version
   ```

#### Install Git
1. Download from https://git-scm.com/downloads
2. Run the installer with default settings
3. Verify:
   ```bash
   git --version
   ```

#### Install Ollama
1. Download from https://ollama.ai
2. Run the installer
3. Verify:
   ```bash
   ollama --version
   ```

---

### **Step 2: Clone the Repository**

Open your terminal/PowerShell and run:

```bash
# Navigate to where you want the project
cd Documents  # or any folder you prefer

# Clone the repository
git clone https://github.com/eashan17/InsightX.git

# Enter the project directory
cd InsightX
cd InsightX_final
```

---

### **Step 3: Download the Model**

The model is hosted on Hugging Face and is 4.92 GB in size.

1. Visit: **https://huggingface.co/eashan17/InsightX_Model**
2. Click the **download icon** next to `insightx_model.gguf`
3. Wait for the download to complete (5-10 minutes depending on your internet)
4. **Move the file** to `InsightX_final` folder
   - **Windows**: Cut (`Ctrl+X`) and paste into the folder
   - **Mac/Linux**: `mv ~/Downloads/insightx_model.gguf ./`

Verify the file is in the right place:
```bash
ls insightx_model.gguf  # Should show the file
```

---

### **Step 4: Set Up Python Environment**

#### **Option A: Automatic Setup (Recommended)**

Run the setup script:

**Windows (PowerShell)**:
```powershell
.\setup.bat
```

**Mac/Linux (Terminal)**:
```bash
bash setup.sh
```

This script will:
- ✅ Create a Python virtual environment
- ✅ Install all required packages
- ✅ Create the `.env` file with default settings

#### **Option B: Manual Setup**

If the script doesn't work:

```bash
# Create virtual environment
python -m venv venv

# Activate it
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Install packages
pip install -r requirements.txt

# Copy environment file
# Windows:
copy .env.example .env
# Mac/Linux:
cp .env.example .env
```

---

### **Step 5: Import Model to Ollama**

In your terminal (with virtual environment activated):

```bash
# Create the fine-tuned model
ollama create insightx-finetuned -f Modelfile

# Pull the narration model
ollama pull llama3
```

This tells Ollama to use your downloaded model for the InsightX application.

---

### **Step 6: Start Ollama Server**

Open a **new PowerShell/Terminal window** and run:

```bash
ollama serve
```

This starts the Ollama server on `http://localhost:11434`. Keep this window open while using the application.

**You should see output like:**
```
Ollama is running on 127.0.0.1:11434
```

---

### **Step 7: Run the Streamlit Application**

Open **another new PowerShell/Terminal window** and run:

```bash
# Make sure you're in the InsightX_final folder
cd InsightX_final

# Activate virtual environment (if not already)
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate

# Run the app
streamlit run app.py
```

Your browser will automatically open to **http://localhost:8501**

---

## 🎯 Using the Application

Once the app is running:

1. **Ask a question** about UPI transaction data
2. **Click suggested queries** to try pre-made examples
3. **View statistics** in the "📊 View Relevant Statistics" dropdown
4. **Check charts** in the "📈 Chart" section
5. **Start a new conversation** with the "🔄 New Conversation" button

---

## 🐛 Troubleshooting

### Error: "Cannot reach Ollama"
**Solution**: Make sure you ran `ollama serve` in another terminal first. Keep that terminal open.

### Error: "Model not found"
**Solution**: Run these commands:
```bash
ollama create insightx-finetuned -f Modelfile
ollama pull llama3
```

### Error: "Port 8501 already in use"
**Solution**: Run Streamlit on a different port:
```bash
streamlit run app.py --server.port 8502
```

### Error: "Python not found"
**Solution**: 
- Reinstall Python from https://www.python.org/downloads
- ✅ **Make sure to check "Add Python to PATH"** during installation

### Error: "Git is not recognized"
**Solution**: 
- Reinstall Git from https://git-scm.com/downloads
- Restart your terminal after installation

### Slow startup on first run
**This is normal!** Ollama needs to load the models into memory on the first run (5-60 seconds). Subsequent requests will be faster.

### Model file won't download from Hugging Face
**Solution**: 
1. Go to https://huggingface.co/eashan17/InsightX_Model
2. Right-click on `insightx_model.gguf`
3. Select "Save link as..."
4. Save it to your `InsightX_final` folder

---

## 📁 Project Structure

After setup, your folder should look like this:

```
InsightX/
├── README.md
├── DEPLOYMENT_GUIDE.md
├── SETUP_INSTALLATION_GUIDE.md
├── insightx_model.gguf          (4.92 GB - downloaded)
└── InsightX_final/
    ├── app.py                    (Main Streamlit app)
    ├── main.py                   (CLI interface)
    ├── manager.py                (Module 1: Semantic Interpreter)
    ├── schema.py
    ├── strategy.py
    ├── utils.py
    ├── Modelfile                 (Ollama configuration)
    ├── requirements.txt          (Python dependencies)
    ├── .env.example             (Config template)
    ├── setup.bat                (Windows setup script)
    ├── setup.sh                 (Mac/Linux setup script)
    ├── engine/                  (Module 2: Insight Engine)
    │   ├── insight_engine.py
    │   ├── query_executor.py
    │   ├── baseline_calculator.py
    │   ├── structural_analyzer.py
    │   ├── relational_scanner.py
    │   └── insight_assembler.py
    ├── narrative/               (Module 3: Narrative Generator)
    │   └── narrative_generator.py
    └── data/
        └── upi_transactions_2024.csv
```

---

## 🔧 Configuration

The `.env` file contains important settings:

```env
# Ollama Connection
OLLAMA_BASE_URL=http://localhost:11434

# Models
OLLAMA_FINETUNED_MODEL=insightx-finetuned    # Module 1
OLLAMA_NARRATOR_MODEL=llama3                 # Module 3
OLLAMA_MODEL=llama3

# Optional
GEMINI_API_KEY=your-key-here
```

Most defaults are fine, but you can customize if needed.

---

## 💻 Terminal Setup (Recommended)

For best experience, set up **3 terminals**:

**Terminal 1: Ollama Server**
```bash
ollama serve
```
Keep this running always.

**Terminal 2: Streamlit App**
```bash
cd InsightX/InsightX_final
streamlit run app.py
```

**Terminal 3: Command-line interface** (Optional)
```bash
cd InsightX/InsightX_final
python main.py --demo
```

---

## 📊 First Steps

1. **Launch the app** (see Step 7 above)
2. **Click a suggested query** (e.g., "What is the total transaction amount for Delhi?")
3. **Wait for processing** (first query: 30-60 seconds)
4. **View results**:
   - Narrative explanation at top
   - Statistics dropdown
   - Charts below
5. **Try more queries**!

---

## 🆘 Need More Help?

- **GitHub Issues**: https://github.com/eashan17/InsightX/issues
- **Check Guides**: 
  - `DEPLOYMENT_GUIDE.md` (deployment details)
  - `STREAMLIT_SETUP.md` (Streamlit-specific setup)
  - `QUICKSTART.md` (quick reference)
  - `IMPLEMENTATION_NOTES.md` (technical details)

---

## ✅ Verification Checklist

Before asking for help, verify:

- [ ] Python 3.9+ installed: `python --version`
- [ ] Git installed: `git --version`
- [ ] Ollama installed: `ollama --version`
- [ ] Repository cloned
- [ ] Model downloaded (4.92 GB file in `InsightX_final/`)
- [ ] Virtual environment created and activated
- [ ] Packages installed: `pip list | grep streamlit`
- [ ] Ollama server running: `http://localhost:11434/api/tags`
- [ ] Streamlit app starting without errors

---

## 🎉 Congratulations!

You've successfully set up InsightX! 

Enjoy exploring your data with natural language queries! 🚀

---

**Questions?** Check the troubleshooting section above or refer to the GitHub repository:
https://github.com/eashan17/InsightX

