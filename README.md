# ⚡ Insight Engine

![Version](https://img.shields.io/badge/version-2.0.1-blue.svg)
![Status](https://img.shields.io/badge/status-Active-success.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

**Insight Engine** is an AI-powered executive analytics module that transforms structured semantic logic (derived from natural-language queries about UPI transaction data) into comprehensive, structured metrics and professional data narratives. 

As the analytical core of the stack, the Insight Engine takes parsed semantic logic and executes deep-dive data operations to generate a rich, standardized JSON insight schema, which can then be fed into visualization dashboards or narrative generators.

---

## 🏗️ Architecture & Component Breakdown

The Insight Engine is modular by design, ensuring a strict separation of concerns between data extraction, statistical comparison, pattern recognition, and payload assembly.

* **`insight_engine.py` (The Orchestrator)**
    The main entry point. It receives the structured logical query, routes it through the various analytical sub-modules, manages the overall execution sequence, and catches overarching errors.

* **`query_executor.py` (The Extractor)**
    Handles direct interactions with the underlying dataset (e.g., a Pandas DataFrame of UPI records). It dynamically applies filters, executes grouping operations, and calculates the primary mathematical aggregations (SUM, AVG, COUNT, MIN, MAX).

* **`baseline_calculator.py` (The Context Provider)**
    Because raw numbers lack meaning without context, this module computes comparative baselines—such as global averages, historical norms, or categorical medians. It calculates relative differences and multipliers to provide a clear sense of scale.

* **`structural_analyzer.py` (The Pattern Detector)**
    Conducts deep analysis on grouped data distributions. It identifies anomalies, detects Pareto distributions (e.g., identifying if the top 20% of banks account for 80% of volume), and flags statistically significant outliers.

* **`relational_scanner.py` (The Correlation Engine)**
    Scans for cross-dimensional effects and data correlations. It evaluates how the primary metric interacts with secondary variables to uncover hidden relational insights (e.g., detecting if high transaction volumes strongly correlate with specific days of the week).

* **`insight_assembler.py` (The Compiler)**
    Compiles the raw statistical and analytical results from the Executor, Calculator, Analyzer, and Scanner into a strict, unified JSON schema. It ensures formatting consistency and appends necessary system warnings or metadata before finalizing the payload.

---

## 🚀 Pipeline Flow

1. **Input Reception**: The Insight Engine receives a validated semantic logic dictionary (e.g., `{"operation": "SUM", "target": "amount", "filters": [{"column": "state", "operator": "==", "value": "Delhi"}]}`).
2. **Primary Execution**: `query_executor.py` processes the logic to isolate and calculate the exact primary metric requested by the user.
3. **Contextual Enrichment**: `baseline_calculator.py`, `structural_analyzer.py`, and `relational_scanner.py` run in sequence to build deep analytical context, baselines, and structural patterns around the primary metric.
4. **Data Assembly**: `insight_assembler.py` packages all processed data, formatting it into the final `Insight` object.
5. **Final Output**: The Insight Engine returns a comprehensive JSON payload ready for downstream LLM narration, UI rendering, and Streamlit charting.

---

## 🛠️ Setup & Installation

**Prerequisites:**
* Python 3.9+
* Pandas
* NumPy

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/insight-engine.git](https://github.com/yourusername/insight-engine.git)
   cd insight-engine
