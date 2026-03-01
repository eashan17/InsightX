# InsightX
# ⚡ InsightX: Insight Engine (Module 2)

![Version](https://img.shields.io/badge/version-2.0.1-blue.svg)
![Status](https://img.shields.io/badge/status-Active-success.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)

**InsightX** is an executive-level BI platform designed to convert natural-language questions about UPI transaction data into structured analytical insights and executive narratives. 

This repository houses **Module 2: The Insight Engine**, the analytical core of the platform. It takes semantic logic (parsed by Module 1) and executes deep-dive data operations to generate a rich, standardized JSON insight schema, which is then fed into the Narrative Generator (Module 3).

---

## 🏗️ Architecture & Component Breakdown

The Insight Engine is modular by design, ensuring separation of concerns between data extraction, statistical comparison, pattern recognition, and payload assembly.

* **`insight_engine.py` (The Orchestrator)**
    The main entry point. It receives the structured logical query, routes it through the various analytical sub-modules, handles execution sequence, and catches overarching errors.

* **`query_executor.py` (The Extractor)**
    Handles direct interactions with the underlying UPI dataset (Pandas DataFrame). It dynamically applies filters, handles grouping, and performs the primary mathematical aggregations (SUM, AVG, COUNT, MIN, MAX).

* **`baseline_calculator.py` (Context Provider)**
    Raw numbers are meaningless without context. This module computes comparative baselines—such as global averages, historical norms, or categorical medians—calculating relative differences and multipliers to provide a sense of scale.

* **`structural_analyzer.py` (Pattern Detector)**
    Conducts deep analysis on grouped data distributions. It identifies anomalies, detects Pareto distributions (e.g., "Top 20% of banks account for 80% of volume"), and flags significant outliers.

* **`relational_scanner.py` (Correlation Engine)**
    Scans for cross-dimensional effects and correlations. It evaluates how the primary metric interacts with secondary variables to uncover hidden relational insights (e.g., "High transaction volumes are strongly correlated with weekend evening hours").

* **`insight_assembler.py` (The Compiler)**
    Compiles the raw results from the Executor, Calculator, Analyzer, and Scanner into a strict, unified JSON schema. It ensures formatting consistency and appends system warnings or metadata before passing the payload to the frontend/narrator.

---

## 🚀 Data Pipeline Flow

1. **Input**: A validated semantic logic dictionary (e.g., `{"operation": "SUM", "target": "amount", "filters": [{"column": "state", "operator": "==", "value": "Delhi"}]}`).
2. **Execution**: `query_executor.py` isolates the exact metric requested.
3. **Enrichment**: `baseline_calculator.py`, `structural_analyzer.py`, and `relational_scanner.py` run in parallel or sequence to build context around the primary metric.
4. **Assembly**: `insight_assembler.py` packages everything into the final `Insight` object.
5. **Output**: A comprehensive JSON payload ready for LLM narration and Streamlit charting.

---

## 🛠️ Setup & Installation

**Prerequisites:**
* Python 3.9+
* Pandas
* NumPy

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/yourusername/insightx-engine.git](https://github.com/yourusername/insightx-engine.git)
   cd insightx-engine
