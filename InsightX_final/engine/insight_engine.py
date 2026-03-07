"""
engine/insight_engine.py — Module 2 Orchestrator
==================================================
Single entry point that:
  1. Loads the dataset once.
  2. Receives a ``logic`` dict from Module 1 (Semantic Interpreter).
  3. Runs every tier sequentially, passing *only* structured data forward.
  4. Returns a deterministic insight JSON.

All five sub-modules are pure, stateless functions; the orchestrator is
the only object that holds state (the loaded DataFrame).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import pandas as pd

from .query_executor import QueryExecutor
from .baseline_calculator import BaselineCalculator
from .structural_analyzer import StructuralAnalyzer
from .relational_scanner import AdaptiveRelationalScanner
from .insight_assembler import InsightAssembler

logger = logging.getLogger(__name__)

# ── Default dataset path ─────────────────────────────────────────────────

_DEFAULT_CSV = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "upi_transactions_2024.csv",
)


class InsightEngine:
    """
    Module 2 orchestrator — deterministic insight engine.

    Parameters
    ----------
    csv_path : str, optional
        Path to the UPI transactions CSV.
        Defaults to ``<project_root>/upi_transactions_2024.csv``.
    """

    def __init__(self, csv_path: Optional[str] = None):
        self._csv_path = csv_path or _DEFAULT_CSV
        self._df: Optional[pd.DataFrame] = None

        # Sub-modules (stateless)
        self._executor = QueryExecutor()
        self._baseline = BaselineCalculator()
        self._structural = StructuralAnalyzer()
        self._relational = AdaptiveRelationalScanner()
        self._assembler = InsightAssembler()

    # ── Lazy-load dataset ────────────────────────────────────────────────

    @property
    def df(self) -> pd.DataFrame:
        """Load the CSV once on first access."""
        if self._df is None:
            logger.info("Loading dataset from %s …", self._csv_path)
            self._df = pd.read_csv(self._csv_path)
            # Post-import consistency normalization requested for transaction types:
            # - P2M rows should not carry receiver age.
            # - P2P rows should not carry merchant category.
            required_cols = {"transaction type", "receiver_age_group", "merchant_category"}
            if required_cols.issubset(set(self._df.columns)):
                tx_type = self._df["transaction type"].astype(str).str.strip()
                self._df.loc[tx_type == "P2M", "receiver_age_group"] = pd.NA
                self._df.loc[tx_type == "P2P", "merchant_category"] = pd.NA
            # Derive calendar columns from timestamp for month/year queries.
            if "timestamp" in self._df.columns:
                ts_raw = self._df["timestamp"].astype(str).str.strip()
                iso_like_ratio = ts_raw.str.match(r"^\d{4}-\d{2}-\d{2}").mean()
                dmy_like_ratio = ts_raw.str.match(r"^\d{2}-\d{2}-\d{4}$").mean()

                if iso_like_ratio >= 0.8:
                    ts = pd.to_datetime(ts_raw, errors="coerce")
                elif dmy_like_ratio >= 0.8:
                    ts = pd.to_datetime(
                        ts_raw,
                        format="%d-%m-%Y",
                        errors="coerce",
                    )
                else:
                    ts = pd.to_datetime(ts_raw, dayfirst=True, errors="coerce")
                self._df["date"] = ts.dt.day.astype("Int64")
                self._df["month"] = ts.dt.month_name()
                self._df["year"] = ts.dt.year.astype("Int64")
            logger.info(
                "Dataset loaded: %d rows × %d columns.",
                len(self._df), len(self._df.columns),
            )
        return self._df

    # ── Public API ───────────────────────────────────────────────────────

    def run(self, logic: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the full Module 2 pipeline.

        Parameters
        ----------
        logic : dict
            The ``logic`` block from Module 1's QueryResult.
            Expected keys: target_column, target_value, operation,
            group_by, filters, sort.

        Returns
        -------
        dict — structured insight JSON ready for display / Module 3.
        """
        full_df = self.df

        # ── Tier 1: Query Execution ─────────────────────────────────────
        logger.info("Tier 1 — executing query …")
        query_result = self._executor.execute(full_df, logic)

        filtered_df = query_result["filtered_dataset"]
        primary_metric = query_result["primary_metric_result"]
        grouped_data = query_result.get("grouped_data")
        operation = query_result["operation"]
        target_column = query_result["target_column"]
        sample_size = query_result["sample_size"]

        logger.info(
            "Tier 1 complete: operation=%s, sample_size=%d, result_type=%s",
            operation, sample_size,
            "grouped" if isinstance(primary_metric, dict) else "scalar",
        )

        # ── Tier 2: Baseline Comparison ─────────────────────────────────
        logger.info("Tier 2 — computing baseline …")
        filters = logic.get("filters") or []
        baseline = self._baseline.compute(
            full_df=full_df,
            filtered_df=filtered_df,
            target_column=target_column,
            operation=operation,
            filters=filters,
            primary_metric_result=primary_metric,
            group_by=logic.get("group_by") or [],
        )
        logger.info("Tier 2 complete: %s", baseline)

        # ── Tier 3: Structural Analysis ─────────────────────────────────
        logger.info("Tier 3 — structural analysis …")
        structural = self._structural.analyze(
            filtered_df=filtered_df,
            target_column=target_column,
            operation=operation,
            primary_metric_result=primary_metric,
            grouped_data=grouped_data,
        )
        logger.info("Tier 3 complete: type=%s", structural.get("type"))

        # ── Tier 4: Relational Scan ─────────────────────────────────────
        logger.info("Tier 4 — relational scan …")
        group_by = logic.get("group_by") or []
        relational = self._relational.scan(
            filtered_df=filtered_df,
            target_column=target_column,
            operation=operation,
            group_by=group_by,
            primary_metric_result=primary_metric,
        )
        logger.info(
            "Tier 4 complete: %s",
            relational["variable"] if relational else "no significant association",
        )

        # ── Tier 5: Assemble ────────────────────────────────────────────
        logger.info("Tier 5 — assembling insight …")
        insight = self._assembler.assemble(
            query_result=query_result,
            baseline=baseline,
            structural=structural,
            relational=relational,
            filters=filters,
            full_dataset_size=len(full_df),
        )

        logger.info("Insight assembly complete.")
        return insight

