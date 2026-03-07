"""
engine/baseline_calculator.py — Sub-module 2.2: BaselineCalculator
===================================================================
Compute a *meaningful* baseline for the primary metric and express the
filtered result's deviation from it.

Baseline strategy (depends on operation)
-----------------------------------------
  SUM / COUNT  → The filtered result is one category's aggregate.
                 Comparing it to the *total* is meaningless (one state
                 will always be far less than all states combined).
                 ➜  Baseline = **average per-category aggregate**.
                     e.g. avg SUM per state, avg COUNT per city.

  AVG          → Comparing a category average to the global average is
                 already fair.
                 ➜  Baseline = global AVG.

  MAX / MIN    → Comparing one category's extreme to the global extreme
                 is meaningful.
                 ➜  Baseline = global MAX / MIN.

  RATIO /
  PCTG_OF_TOTAL → Global ratio or 100%.
                 ➜  Baseline = global RATIO / 100%.

Returns
-------
- baseline_value        : float
- baseline_description  : str  (human-readable label)
- relative_difference   : float  (percentage)
- multiplier            : float
- baseline_sample_size  : int
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaselineCalculator:
    """Compare a filtered/grouped metric against a sensible baseline."""

    # Operations where comparing one category to the TOTAL is misleading;
    # we use the per-category average instead.
    _PER_CATEGORY_OPS = {"SUM", "COUNT"}

    def compute(
        self,
        full_df: pd.DataFrame,
        filtered_df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        filters: List[Dict[str, Any]],
        primary_metric_result: Any,
        group_by: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        full_df              : the unfiltered dataset
        filtered_df          : dataset after Module 1 filters applied
        target_column        : column being aggregated
        operation            : SUM / AVG / COUNT / MAX / MIN / RATIO / PERCENTAGE_OF_TOTAL
        filters              : original filter list (to determine category column)
        primary_metric_result: the value from QueryExecutor (scalar or dict)
        group_by             : columns used for grouping (if any)

        Returns
        -------
        dict with baseline_value, baseline_description,
             relative_difference, multiplier, baseline_sample_size.
        """
        group_by = group_by or []
        is_grouped = isinstance(primary_metric_result, dict) and len(group_by) > 0

        primary_scalar = self._scalar_from_metric(primary_metric_result)
        if primary_scalar is None:
            return self._empty()

        # ── Grouped queries: baseline = mean of all group values ────────
        if is_grouped:
            return self._grouped_baseline(primary_metric_result, group_by)

        # ── Scalar queries ──────────────────────────────────────────────
        # Choose which filter represents the 'category' dimension:
        # the column with more distinct values is the natural comparison
        # axis.  This prevents binary flags (fraud_flag, 2 values) from
        # being chosen over richer columns (sender_state, 10 values).
        cat_idx = self._pick_category_filter_idx(filters, full_df)
        parent_df = self._resolve_parent_scope(full_df, filters, cat_idx)
        if parent_df.empty:
            return self._empty()

        category_col = (
            filters[cat_idx]["column"]
            if cat_idx is not None
            and filters[cat_idx]["column"] in parent_df.columns
            else self._identify_category_column(filters, parent_df)
        )

        # Binary-flag COUNT queries (e.g., fraud_flag == 1) are not comparable
        # to the total transaction count; return "no baseline" to avoid
        # misleading narratives like "very close to total".
        if (
            operation == "COUNT"
            and category_col in ("fraud_flag", "transaction_status")
            and (len(filters) <= 1 or filters[cat_idx]["column"] == category_col)
        ):
            return {
                "baseline_value": None,
                "baseline_description": "baseline not applicable for binary flag counts",
                "relative_difference": None,
                "multiplier": None,
                "baseline_sample_size": len(parent_df),
            }

        if operation in self._PER_CATEGORY_OPS and category_col:
            n_cats = parent_df[category_col].nunique()

            # Binary / flag columns (e.g. fraud_flag with 2 values):
            # per-category average is meaningless when classes are
            # heavily imbalanced.  Use total count as baseline and
            # express the result as a rate.
            if n_cats <= 2 and operation == "COUNT":
                baseline_value = float(len(parent_df))
                rate_pct = (primary_scalar / baseline_value * 100
                            if baseline_value else 0)
                baseline_desc = (
                    f"total transactions ({int(baseline_value):,}); "
                    f"filtered count represents {rate_pct:.2f}% of total"
                )
                baseline_sample_size = len(parent_df)
                return {
                    "baseline_value": round(baseline_value, 4),
                    "baseline_description": baseline_desc,
                    "relative_difference": round(rate_pct, 2),
                    "multiplier": round(rate_pct / 100, 4) if rate_pct else None,
                    "baseline_sample_size": int(baseline_sample_size),
                }

            baseline_value = self._per_category_baseline(
                parent_df, target_column, operation, category_col,
            )
            baseline_desc = (
                f"average {operation.lower()} per "
                f"{category_col.replace('_', ' ')} "
                f"({n_cats} categories)"
            )
        else:
            baseline_value = self._compute_metric(
                parent_df, target_column, operation,
            )
            baseline_desc = f"global {operation.lower()}"

        baseline_sample_size = len(parent_df)

        if baseline_value is None or baseline_value == 0:
            return {
                "baseline_value": baseline_value,
                "baseline_description": baseline_desc,
                "relative_difference": None,
                "multiplier": None,
                "baseline_sample_size": baseline_sample_size,
            }

        # ── Relative difference & multiplier ────────────────────────────
        relative_difference = (
            (primary_scalar - baseline_value) / abs(baseline_value)
        ) * 100.0

        multiplier = primary_scalar / baseline_value

        return {
            "baseline_value": round(float(baseline_value), 4),
            "baseline_description": baseline_desc,
            "relative_difference": round(float(relative_difference), 2),
            "multiplier": round(float(multiplier), 4),
            "baseline_sample_size": int(baseline_sample_size),
        }

    # ── helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _scalar_from_metric(metric: Any) -> Optional[float]:
        """Extract a single float from the primary metric result."""
        if isinstance(metric, (int, float)):
            return float(metric)
        if isinstance(metric, dict) and metric:
            vals = [v for v in metric.values() if isinstance(v, (int, float))]
            if vals:
                return float(np.mean(vals))
        return None

    # ── grouped baseline ────────────────────────────────────────────────

    def _grouped_baseline(
        self,
        grouped_result: Dict[str, Any],
        group_by: List[str],
    ) -> Dict[str, Any]:
        """Baseline for grouped queries = mean across all groups.

        When the user asks "SUM of amount grouped by state", each group
        value is compared to the average group value.  This way Maharashtra
        might be +50 % above the average state, rather than a meaningless
        -90 % below the global total.
        """
        vals = [v for v in grouped_result.values() if isinstance(v, (int, float))]
        if not vals:
            return self._empty()

        baseline_value = float(np.mean(vals))
        n_groups = len(vals)
        group_label = " / ".join(
            col.replace("_", " ") for col in group_by
        )
        baseline_desc = (
            f"average across {n_groups} {group_label} groups"
        )

        # Use the top group value as the observed scalar for grouped comparisons.
        # This avoids a hardcoded 0% relative_difference and makes comparison
        # text reflect the strongest observed group vs the mean-group baseline.
        primary_scalar = float(np.max(vals))
        if baseline_value != 0:
            relative_difference = (
                (primary_scalar - baseline_value) / abs(baseline_value)
            ) * 100.0
            multiplier = primary_scalar / baseline_value
        else:
            relative_difference = None
            multiplier = None

        return {
            "baseline_value": round(baseline_value, 4),
            "baseline_description": baseline_desc,
            "relative_difference": (
                round(float(relative_difference), 2)
                if relative_difference is not None
                else None
            ),
            "multiplier": (
                round(float(multiplier), 4)
                if multiplier is not None
                else None
            ),
            "baseline_sample_size": n_groups,
        }

    @staticmethod
    def _identify_category_column(
        filters: List[Dict[str, Any]],
        parent_df: pd.DataFrame,
    ) -> Optional[str]:
        """Return the column used for the most-specific '==' filter.

        This is the column that splits the data into categories
        (e.g. ``sender_state``, ``bank_name``).
        """
        # Use the *last* equality filter as the category column
        for f in reversed(filters):
            col = f.get("column")
            op = f.get("operator", "==")
            if op == "==" and col and col in parent_df.columns:
                return col
        return None

    def _per_category_baseline(
        self,
        parent_df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        category_col: str,
    ) -> Optional[float]:
        """Compute the average per-category aggregate.

        e.g. for SUM with sender_state:
          group by sender_state → SUM per state → mean of those sums.
        """
        if operation == "COUNT":
            per_cat = parent_df.groupby(category_col).size()
        else:
            if target_column is None or target_column not in parent_df.columns:
                return None
            series = pd.to_numeric(parent_df[target_column], errors="coerce")
            agg_fn = "sum" if operation == "SUM" else operation.lower()
            per_cat = parent_df.assign(**{target_column: series}).groupby(
                category_col,
            )[target_column].agg(agg_fn)

        per_cat = per_cat.dropna()
        if per_cat.empty:
            return None
        return float(per_cat.mean())

    def _pick_category_filter_idx(
        self,
        filters: List[Dict[str, Any]],
        full_df: pd.DataFrame,
    ) -> Optional[int]:
        """Choose the equality filter whose column has the most categories.

        When multiple equality filters are present, the column with more
        unique values is the natural comparison axis.  For example, in
        ``[sender_state == 'Maharashtra', fraud_flag == 1]``:
          • sender_state has 10 unique values → good comparison axis
          • fraud_flag has 2 → binary, not a meaningful category
        We pick sender_state so the baseline becomes "average count per
        state among fraud transactions" rather than the meaningless
        "total transactions in Maharashtra".
        """
        eq_indices = [
            i for i, f in enumerate(filters)
            if f.get("operator", "==") == "=="
            and f.get("column")
            and f["column"] in full_df.columns
        ]
        if not eq_indices:
            return None
        if len(eq_indices) == 1:
            return eq_indices[0]
        # Pick the filter whose column has the most distinct values
        return max(
            eq_indices,
            key=lambda i: full_df[filters[i]["column"]].nunique(),
        )

    def _resolve_parent_scope(
        self,
        full_df: pd.DataFrame,
        filters: List[Dict[str, Any]],
        remove_idx: Optional[int] = None,
    ) -> pd.DataFrame:
        """Determine the parent scope for baseline comparison.

        Strategy: remove the filter at ``remove_idx`` (the category being
        compared) and apply all remaining filters.  If only 1 filter (or
        none), use the full dataset.
        """
        if len(filters) <= 1:
            return full_df

        if remove_idx is None:
            remove_idx = len(filters) - 1

        parent_filters = [
            f for i, f in enumerate(filters) if i != remove_idx
        ]
        result = full_df
        for f in parent_filters:
            col = f.get("column")
            op = f.get("operator", "==")
            val = f.get("value")
            if col and col in result.columns:
                result = self._apply_simple_filter(result, col, op, val)
        return result

    @staticmethod
    def _apply_simple_filter(
        df: pd.DataFrame, col: str, op: str, val: Any,
    ) -> pd.DataFrame:
        """Minimal filter application for parent scope."""
        if op == "==":
            return df[df[col] == val]
        if op == "!=":
            return df[df[col] != val]
        if op == "contains":
            return df[df[col].astype(str).str.contains(str(val), case=False, na=False)]
        if op == "IN":
            vals = val if isinstance(val, list) else [val]
            return df[df[col].isin(vals)]
        return df

    @staticmethod
    def _compute_metric(
        df: pd.DataFrame, col: Optional[str], operation: str,
    ) -> Optional[float]:
        """Compute an aggregation on a DataFrame."""
        if operation == "COUNT":
            return float(len(df))

        if col is None or col not in df.columns:
            return None

        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            return None

        ops = {
            "SUM": series.sum,
            "AVG": series.mean,
            "MEDIAN": series.median,
            "MAX": series.max,
            "MIN": series.min,
        }
        fn = ops.get(operation)
        if fn:
            return float(fn())

        if operation == "RATIO":
            total = float(series.sum())
            return float(len(series) / total) if total != 0 else None
        if operation == "PERCENTAGE_OF_TOTAL":
            return 100.0

        return None

    @staticmethod
    def _empty() -> Dict[str, Any]:
        return {
            "baseline_value": None,
            "baseline_description": None,
            "relative_difference": None,
            "multiplier": None,
            "baseline_sample_size": 0,
        }
