"""
engine/relational_scanner.py — Sub-module 2.4: AdaptiveRelationalScanner (Tier 4)
==================================================================================
Deterministic relational scan using pre-defined variable pools.

Key constraints (from spec)
---------------------------
• Do NOT scan all variables blindly.
• Use METRIC_VARIABLE_POOL to select candidate dimensions.
• Exclude variables already in group_by.
• For each candidate, compute association strength (Cramér's V, η²),
  p-value, and sample adequacy.
• Apply thresholds — select the SINGLE strongest candidate.
• If nothing passes thresholds → return null.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)

# ── Deterministic Variable Pools (MANDATORY per spec) ────────────────────

METRIC_VARIABLE_POOL: Dict[str, List[str]] = {
    "amount":       ["sender_age_group", "hour_of_day", "device_type"],
    "failure_rate": ["network_type", "device_type", "sender_bank"],
    "fraud_rate":   ["sender_bank", "sender_state"],
    "volume":       ["sender_age_group", "transaction type"],
    "time_based":   ["transaction type", "network_type"],
}

# ── Thresholds ───────────────────────────────────────────────────────────

_EFFECT_SIZE_THRESHOLD = 0.06   # minimum Cramér's V or η² to report
_P_VALUE_THRESHOLD = 0.05       # significance level
_MIN_SAMPLE_PER_GROUP = 10      # minimum rows per group level
_MIN_GROUPS = 2                 # need at least 2 groups for comparison


class AdaptiveRelationalScanner:
    """Tier 4 — deterministic adaptive relational scan."""

    def scan(
        self,
        filtered_df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        group_by: List[str],
        primary_metric_result: Any,
    ) -> Optional[Dict[str, Any]]:
        """
        Parameters
        ----------
        filtered_df          : dataset after Module 1 filters
        target_column        : column being aggregated
        operation            : aggregation operation
        group_by             : columns already grouped (to exclude)
        primary_metric_result: scalar or dict result

        Returns
        -------
        dict with variable, effect_size, p_value, description_data
        — or None if nothing passes thresholds.
        """
        if len(filtered_df) < _MIN_SAMPLE_PER_GROUP * _MIN_GROUPS:
            return None

        # ── 1. Identify metric type ─────────────────────────────────────
        metric_type = self._classify_metric_type(target_column, operation)

        # ── 2. Select candidate variables from pool ──────────────────────
        pool = METRIC_VARIABLE_POOL.get(metric_type, [])
        if not pool:
            # Fallback: try amount pool
            pool = METRIC_VARIABLE_POOL.get("amount", [])

        # Exclude variables already in group_by
        group_by_set = set(group_by)
        candidates = [v for v in pool if v not in group_by_set and v in filtered_df.columns]

        if not candidates:
            return None

        # ── 3. Evaluate each candidate ──────────────────────────────────
        results: List[Dict[str, Any]] = []

        for candidate_var in candidates:
            result = self._evaluate_candidate(
                filtered_df, target_column, operation, candidate_var,
            )
            if result is not None:
                results.append(result)

        # ── 4. Filter by thresholds ─────────────────────────────────────
        passing = [
            r for r in results
            if r["effect_size"] >= _EFFECT_SIZE_THRESHOLD
            and r["p_value"] <= _P_VALUE_THRESHOLD
            and r["sample_adequate"]
        ]

        if not passing:
            return None

        # ── 5. Select strongest candidate only ──────────────────────────
        strongest = max(passing, key=lambda r: r["effect_size"])

        return {
            "variable": strongest["variable"],
            "effect_size": round(strongest["effect_size"], 4),
            "effect_type": strongest["effect_type"],
            "p_value": round(strongest["p_value"], 6),
            "description_data": strongest["description_data"],
        }

    # ── metric type classification ───────────────────────────────────────

    @staticmethod
    def _classify_metric_type(
        target_column: Optional[str], operation: str,
    ) -> str:
        """Map target_column + operation to a METRIC_VARIABLE_POOL key."""
        if target_column == "fraud_flag":
            return "fraud_rate"
        if target_column == "transaction_status":
            return "failure_rate"
        if operation in ("RATIO", "PERCENTAGE_OF_TOTAL"):
            return "failure_rate"
        if target_column in ("amount (INR)",):
            return "amount"
        if operation == "COUNT":
            return "volume"
        if target_column in ("hour_of_day", "day_of_week", "is_weekend"):
            return "time_based"
        return "amount"  # default

    # ── candidate evaluation ─────────────────────────────────────────────

    def _evaluate_candidate(
        self,
        df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        candidate_var: str,
    ) -> Optional[Dict[str, Any]]:
        """Evaluate association between the metric and a candidate variable."""
        # Determine if candidate is categorical or numeric
        candidate_series = df[candidate_var]
        n_unique = candidate_series.nunique()

        if n_unique < _MIN_GROUPS:
            return None
        if n_unique > 50:
            # Bin high-cardinality numeric into quartiles
            candidate_series = self._bin_numeric(candidate_series)
            if candidate_series is None:
                return None

        # Check sample adequacy
        group_sizes = candidate_series.value_counts()
        if (group_sizes < _MIN_SAMPLE_PER_GROUP).any():
            # Remove small groups
            valid_groups = group_sizes[group_sizes >= _MIN_SAMPLE_PER_GROUP].index
            if len(valid_groups) < _MIN_GROUPS:
                return None
            mask = candidate_series.isin(valid_groups)
            df = df[mask]
            candidate_series = candidate_series[mask]

        sample_adequate = len(df) >= _MIN_SAMPLE_PER_GROUP * candidate_series.nunique()

        # Route to appropriate test
        if target_column and target_column in df.columns:
            metric_series = pd.to_numeric(df[target_column], errors="coerce")
            is_numeric_target = not metric_series.isna().all()
        else:
            is_numeric_target = False

        if is_numeric_target and candidate_series.nunique() >= _MIN_GROUPS:
            # ANOVA / eta-squared
            return self._anova_test(
                metric_series.dropna(), candidate_series, candidate_var, sample_adequate,
            )
        else:
            # Cramér's V (categorical × categorical or count-based)
            return self._cramers_v_test(
                df, target_column, candidate_var, candidate_series, sample_adequate,
            )

    # ── ANOVA / eta-squared ──────────────────────────────────────────────

    @staticmethod
    def _anova_test(
        metric_series: pd.Series,
        group_series: pd.Series,
        candidate_var: str,
        sample_adequate: bool,
    ) -> Optional[Dict[str, Any]]:
        """One-way ANOVA → η² (eta squared) as effect size."""
        # Align indices
        common = metric_series.index.intersection(group_series.index)
        metric_series = metric_series.loc[common]
        group_series = group_series.loc[common]

        groups = [g.values for _, g in metric_series.groupby(group_series)]
        groups = [g for g in groups if len(g) >= _MIN_SAMPLE_PER_GROUP]

        if len(groups) < _MIN_GROUPS:
            return None

        try:
            f_stat, p_value = sp_stats.f_oneway(*groups)
        except Exception:
            return None

        if np.isnan(f_stat) or np.isnan(p_value):
            return None

        # Compute eta squared
        ss_between = sum(
            len(g) * (np.mean(g) - metric_series.mean()) ** 2 for g in groups
        )
        ss_total = float(((metric_series - metric_series.mean()) ** 2).sum())
        eta_sq = ss_between / ss_total if ss_total != 0 else 0.0

        # Description data: group means
        group_means = metric_series.groupby(group_series).mean()
        desc = {
            "group_means": {str(k): round(float(v), 2) for k, v in group_means.items()},
            "group_sizes": {str(k): int(v) for k, v in group_series.value_counts().items()},
        }

        return {
            "variable": candidate_var,
            "effect_size": float(eta_sq),
            "effect_type": "eta_squared",
            "p_value": float(p_value),
            "sample_adequate": sample_adequate,
            "description_data": desc,
        }

    # ── Cramér's V ───────────────────────────────────────────────────────

    @staticmethod
    def _cramers_v_test(
        df: pd.DataFrame,
        target_column: Optional[str],
        candidate_var: str,
        candidate_series: pd.Series,
        sample_adequate: bool,
    ) -> Optional[Dict[str, Any]]:
        """Cramér's V for categorical association."""
        # For binary target columns, use the target directly
        if target_column == "fraud_flag" and "fraud_flag" in df.columns:
            target_series = df["fraud_flag"].astype(str)
        elif target_column == "transaction_status" and "transaction_status" in df.columns:
            target_series = df["transaction_status"]
        elif target_column and target_column in df.columns:
            # Bin numeric target for contingency table
            try:
                target_series = pd.qcut(
                    pd.to_numeric(df[target_column], errors="coerce"),
                    q=4, duplicates="drop", labels=False,
                ).astype(str)
            except Exception:
                return None
        else:
            return None

        # Align
        common = target_series.dropna().index.intersection(candidate_series.dropna().index)
        if len(common) < _MIN_SAMPLE_PER_GROUP * _MIN_GROUPS:
            return None

        target_aligned = target_series.loc[common]
        cand_aligned = candidate_series.loc[common]

        try:
            contingency = pd.crosstab(target_aligned, cand_aligned)
            chi2, p_value, dof, expected = sp_stats.chi2_contingency(contingency)
        except Exception:
            return None

        n = contingency.sum().sum()
        k = min(contingency.shape) - 1
        if k <= 0 or n <= 0:
            return None

        cramers_v = float(np.sqrt(chi2 / (n * k)))

        # Description data: rates per group
        if target_column in ("fraud_flag", "transaction_status"):
            if target_column == "fraud_flag":
                binary = pd.to_numeric(df.loc[common, "fraud_flag"], errors="coerce")
            else:
                binary = (df.loc[common, "transaction_status"] == "FAILED").astype(int)
            group_rates = binary.groupby(cand_aligned).mean()
            desc = {
                "group_rates": {str(k): round(float(v), 6) for k, v in group_rates.items()},
                "group_sizes": {str(k): int(v) for k, v in cand_aligned.value_counts().items()},
            }
        else:
            desc = {
                "group_sizes": {str(k): int(v) for k, v in cand_aligned.value_counts().items()},
            }

        return {
            "variable": candidate_var,
            "effect_size": cramers_v,
            "effect_type": "cramers_v",
            "p_value": float(p_value),
            "sample_adequate": sample_adequate,
            "description_data": desc,
        }

    # ── utility: bin numeric columns ─────────────────────────────────────

    @staticmethod
    def _bin_numeric(series: pd.Series) -> Optional[pd.Series]:
        """Bin a high-cardinality numeric column into quartile labels."""
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.isna().sum() > len(series) * 0.5:
            return None
        try:
            return pd.qcut(numeric, q=4, duplicates="drop", labels=False).astype(str)
        except Exception:
            return None
