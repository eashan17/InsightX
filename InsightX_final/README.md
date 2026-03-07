# InsightX: Natural Language to Data Insight

[![Python Version](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

InsightX is a full-stack data analytics pipeline that transforms natural-language questions about a dataset into structured insights and executive-style narratives. It leverages a dual-LLM architecture to first interpret user intent and then to explain the resulting analysis in plain English.

<!-- Placeholder for a GIF demo -->
<!-- 
![InsightX Demo](docs/insightx-demo.gif) 
-->

## Core Features

-   **Natural Language Querying**: Ask questions like "What was the total transaction amount for Delhi?" or "Compare failure rates across different banks".
-   **Multi-Stage Analysis Pipeline**: A deterministic engine that executes the query, calculates a baseline, analyzes the data's structure, and scans for relational insights.
-   **Dual-LLM Architecture**:
    1.  A **fine-tuned Llama model** for robustly interpreting user queries into a structured JSON format.
    2.  A **general-purpose Llama model** for generating fluid, human-readable narratives from the structured analysis.
-   **Automated Narrative Generation**: Converts complex statistical outputs into a concise, jargon-free summary suitable for executive review.
-   **Interactive Chat UI**: A Streamlit-based interface for a conversational analytics experience, complete with charts and detailed statistics.

## Architecture

InsightX operates on a three-module pipeline, where each stage has a distinct responsibility. This modular design ensures that the system is robust, maintainable, and that each component is optimized for its specific task.

### Module 1: Semantic Interpreter

-   **Input**: A user's natural-language question.
-   **Core Logic**: Uses a fine-tuned Llama model (e.g., `insightx-finetuned`) running on a local Ollama instance. This model is specifically trained to convert questions into a strict JSON object that conforms to a predefined schema.
-   **Output**: A structured `logic` block that can be deterministically executed. It also manages conversational context, clarifications, and confidence scoring.

### Module 2: Insight Engine

-   **Input**: The `logic` JSON from Module 1.
-   **Core Logic**: A pure, deterministic Python and Pandas-based engine that performs a multi-tier analysis without any LLM involvement.
    1.  **Query Executor**: Filters, groups, and aggregates the data.
    2.  **Baseline Calculator**: Computes a meaningful baseline for comparison (e.g., global average, per-category average).
    3.  **Structural Analyzer**: Examines the distribution of the result (e.g., skewness, concentration).
    4.  **Relational Scanner**: Scans for statistically significant relationships with other data dimensions.
    5.  **Insight Assembler**: Compiles all findings into a single, structured JSON insight object.
-   **Output**: A rich, structured JSON object containing the primary metric, baseline comparison, structural insights, relational findings, and data quality warnings.

### Module 3: Narrative Generator

-   **Input**: The structured insight JSON from Module 2.
-   **Core Logic**: Uses a separate, general-purpose Llama model (e.g., `llama3`) via Ollama to translate the structured data into a fluent, executive-style text summary.
-   **Output**: A human-readable narrative explaining the key findings.

## Getting Started

### Prerequisites

-   Python 3.9+
-   Ollama installed and running.
-   A dataset named `upi_transactions_2024.csv` in the project root.

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/InsightX.git
    cd InsightX
    ```

2.  **Create a virtual environment and install dependencies:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    pip install -r requirements.txt
    ```
    *(Note: A `requirements.txt` file would need to be created from the project's dependencies, such as `streamlit`, `pandas`, `numpy`, `scipy`, `requests`, `python-dotenv`)*

### Ollama Model Setup

InsightX requires two models served by Ollama.

1.  **Narrator Model (General Purpose):**
    Pull the standard `llama3` model (or your preferred model).
    ```bash
    ollama pull llama3
    ```

2.  **Interpreter Model (Fine-Tuned):**
    This project uses a custom fine-tuned model, `insightx-finetuned`. You would need to create this model using a `Modelfile` and your training data. The system prompt used for fine-tuning is located in `strategy.py`.

    An example `Modelfile` might look like this:
    ```modelfile
    FROM llama3
    TEMPLATE """{{- if .System }}<|start_header_id|>system<|end_header_id|>

    {{ .System }}<|eot_id|>{{- end }}{{- if .Prompt }}<|start_header_id|>user<|end_header_id|>

    {{ .Prompt }}<|eot_id|>{{- end }}<|start_header_id|>assistant<|end_header_id|>

    {{ .Response }}<|eot_id|>"""
    SYSTEM """
    You are InsightX, a JSON-only analytics interpreter...
    ... (full system prompt from strategy.py) ...
    """
    ```
    You would then create the model with:
    ```bash
    ollama create insightx-finetuned -f ./Modelfile
    ```

### Configuration

Create a `.env` file in the project root and configure it with your Ollama settings.

```env
# .env
OLLAMA_BASE_URL="http://localhost:11434"
OLLAMA_FINETUNED_MODEL="insightx-finetuned"
OLLAMA_NARRATOR_MODEL="llama3"
```

## Usage

You can run InsightX in two modes:

1.  **Streamlit Web App (Recommended):**
    For the full interactive experience with charts and a user-friendly interface.
    ```bash
    streamlit run app.py
    ```

2.  **Command-Line REPL:**
    For a simple, terminal-based interaction.
    ```bash
    python main.py
    ```

## Running Tests

The project includes a test suite using `pytest`. To run the tests:

```bash
pytest
```

## Project Structure

```
.
├── engine/                # Module 2: Deterministic Insight Engine
│   ├── baseline_calculator.py
│   ├── insight_assembler.py
│   ├── insight_engine.py      # Orchestrator for Module 2
│   ├── query_executor.py
│   ├── relational_scanner.py
│   └── structural_analyzer.py
├── narrative/             # Module 3: Narrative Generator
│   └── narrative_generator.py
├── app.py                 # Streamlit UI application
├── main.py                # Command-line REPL entry point
├── manager.py             # Module 1: Orchestrator (Semantic Interpreter)
├── schema.py              # Defines the JSON schema contract between modules
├── strategy.py            # LLM strategy for Module 1
├── utils.py               # Helper functions for cleaning and validation
└── upi_transactions_2024.csv # The dataset
```

## License

This project is licensed under the MIT License.

