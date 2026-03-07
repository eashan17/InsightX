"""
engine — Module 2: Deterministic Insight Engine
=================================================
Accepts the structured JSON from Module 1 (Semantic Interpreter),
queries the dataset with Pandas, and returns a structured insight object.

Sub-modules
-----------
query_executor         — 2.1  filter / group / aggregate
baseline_calculator    — 2.2  compute baseline & relative difference
structural_analyzer    — 2.3  distribution / rate analysis (Tier 3)
relational_scanner     — 2.4  deterministic adaptive relational scan (Tier 4)
insight_assembler      — 2.5  assemble final insight JSON
insight_engine         — orchestrator that ties everything together
"""

from .insight_engine import InsightEngine          # noqa: F401

__all__ = ["InsightEngine"]
