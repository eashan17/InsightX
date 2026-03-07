"""
engine/structural_analyzer.py — Sub-module 2.3: StructuralAnalyzer (Tier 3)
============================================================================
Analyze distribution properties of the primary metric *without* introducing
new dimensions.  Returns the **single strongest structural signal**.

Two paths
---------
1. **Numeric / amount-based** metrics:
   mean, median, std, CV, IQR, skewness, top-10% contribution,
   bottom-50% contribution.  Flags: skew, high-dispersion,
   tight-distribution, concentration.

2. **Rate-based** metrics (failure rate, fraud rate):
   internal variability, concentration of failures,
   contribution-vs-volume imbalance, confidence interval,
   reliability score.  Returns strongest rate-based insight.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)

# ── Thresholds (configurable) ────────────────────────────────────────────

_SKEW_THRESHOLD = 1.0            # |skewness| above this → skew_flag
_HIGH_CV_THRESHOLD = 0.8         # CV above this → high_dispersion_flag
_LOW_CV_THRESHOLD = 0.15         # CV below this → tight_distribution_flag
_TOP10_CONCENTRATION = 0.40      # top 10% contributing ≥ 40% → concentration_flag
_MIN_SAMPLE_SIZE = 30            # minimum rows for meaningful analysis
_RATE_VARIABILITY_THRESHOLD = 0.3  # CoV of rates across groups


class StructuralAnalyzer:
    """Tier 3 — analyze distribution of the primary metric."""

    def analyze(
        self,
        filtered_df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        primary_metric_result: Any,
        grouped_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        filtered_df          : dataset after Module 1 filters
        target_column        : column being aggregated
        operation            : SUM / AVG / COUNT …
        primary_metric_result: scalar or grouped dict
        grouped_data         : grouped DataFrame if group_by was used

        Returns
        -------
        dict with 'type', 'details', and 'flags' — or empty dict
        if no structural signal is found.
        """
        # Fast-path: plain COUNT queries without rate columns don't need
        # numeric distribution analysis. Treat them as count metrics so we
        # avoid spurious "insufficient_numeric_data" warnings on categorical
        # counts like sender_state.
        if (
            operation == "COUNT"
            and target_column not in {"fraud_flag", "transaction_status"}
        ):
            return self._count_distribution_stub(filtered_df)

        if len(filtered_df) < _MIN_SAMPLE_SIZE:
            return {
                "type": "insufficient_data",
                "details": {
                    "sample_size": len(filtered_df),
                    "minimum_required": _MIN_SAMPLE_SIZE,
                },
            }

        metric_type = self._classify_metric(target_column, operation)

        if metric_type == "rate":
            return self._analyze_rate(
                filtered_df, target_column, operation,
                primary_metric_result, grouped_data,
            )
        else:
            return self._analyze_numeric(
                filtered_df,
                target_column,
                operation,
                primary_metric_result=primary_metric_result,
                grouped_data=grouped_data,
            )

    # ── metric classification ────────────────────────────────────────────

    @staticmethod
    def _classify_metric(
        target_column: Optional[str], operation: str,
    ) -> str:
        """Classify as 'rate' or 'numeric'."""
        rate_columns = {"fraud_flag", "transaction_status"}
        rate_ops = {"RATIO", "PERCENTAGE_OF_TOTAL"}
        if target_column in rate_columns or operation in rate_ops:
            return "rate"
        return "numeric"

    # ══════════════════════════════════════════════════════════════════════
    # PATH 1 — Numeric / amount-based analysis
    # ══════════════════════════════════════════════════════════════════════

    def _analyze_numeric(
        self,
        df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        primary_metric_result: Any = None,
        grouped_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Full distribution analysis for numeric metrics."""
        analysis_scope = "row_values"
        signal_context = f"individual {target_column or 'values'} in the filtered data"

        # For grouped queries, analyze the distribution of group-level metric values.
        grouped_series: Optional[pd.Series] = None
        if isinstance(primary_metric_result, dict) and len(primary_metric_result) >= 2:
            grouped_series = pd.to_numeric(
                pd.Series(list(primary_metric_result.values())),
                errors="coerce",
            ).dropna()
            if len(grouped_series) >= 2:
                analysis_scope = "group_aggregates"
                signal_context = (
                    f"group-level {operation.lower()} of {target_column or 'metric'}"
                )

        if analysis_scope == "group_aggregates" and grouped_series is not None:
            series = grouped_series
            min_required = 2
        else:
            # Scalar queries: analyze row-level distribution in filtered data.
            if target_column is None or target_column not in df.columns:
                if operation == "COUNT":
                    return self._count_distribution_stub(df)
                return {"type": "no_numeric_column", "details": {}}
            series = pd.to_numeric(df[target_column], errors="coerce").dropna()
            min_required = _MIN_SAMPLE_SIZE

        if len(series) < min_required:
            return {
                "type": "insufficient_numeric_data",
                "details": {
                    "valid_values": len(series),
                    "minimum_required": min_required,
                    "analysis_scope": analysis_scope,
                },
            }

        # ── Core statistics ──────────────────────────────────────────────
        mean = float(series.mean())
        median = float(series.median())
        std = float(series.std())
        cv = std / mean if mean != 0 else 0.0  # coefficient of variation
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        skewness = float(series.skew())

        # Top 10% contribution
        sorted_vals = series.sort_values(ascending=False)
        top_10_count = max(1, int(len(sorted_vals) * 0.1))
        total = float(sorted_vals.sum()) if sorted_vals.sum() != 0 else 1.0
        top_10_contribution = float(sorted_vals.head(top_10_count).sum() / total)

        # Bottom 50% contribution
        bottom_50_count = max(1, int(len(sorted_vals) * 0.5))
        bottom_50_contribution = float(
            sorted_vals.tail(bottom_50_count).sum() / total
        )

        details = {
            "mean": round(mean, 2),
            "median": round(median, 2),
            "std": round(std, 2),
            "coefficient_of_variation": round(cv, 4),
            "iqr": round(iqr, 2),
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "skewness": round(skewness, 4),
            "top_10_percent_contribution": round(top_10_contribution, 4),
            "bottom_50_percent_contribution": round(bottom_50_contribution, 4),
            "sample_size": len(series),
            "analysis_scope": analysis_scope,
        }

        # ── Flag conditions ──────────────────────────────────────────────
        flags: Dict[str, bool] = {
            "skew_flag": abs(skewness) > _SKEW_THRESHOLD,
            "high_dispersion_flag": cv > _HIGH_CV_THRESHOLD,
            "tight_distribution_flag": cv < _LOW_CV_THRESHOLD,
            "concentration_flag": top_10_contribution > _TOP10_CONCENTRATION,
        }

        # ── Select strongest structural signal ───────────────────────────
        strongest = self._select_strongest_numeric(
            details,
            flags,
            target_column,
            context=signal_context,
        )

        return {
            "type": strongest["signal_type"],
            "details": details,
            "flags": flags,
            "strongest_signal": strongest,
        }

    @staticmethod
    def _select_strongest_numeric(
        details: Dict[str, Any], flags: Dict[str, bool],
        target_column: Optional[str] = None,
        context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Pick the single strongest structural signal.

        Includes a human-readable ``context`` field so downstream consumers
        (especially the LLM narrator) know *what* the signal is about —
        e.g. "individual transactions in the filtered data", not "banks".
        """
        ctx = context or f"individual {target_column or 'values'} in the filtered data"

        if flags.get("concentration_flag"):
            return {
                "signal_type": "concentration",
                "context": ctx,
                "description_data": {
                    "top_10_percent_contribution": details["top_10_percent_contribution"],
                    "bottom_50_percent_contribution": details["bottom_50_percent_contribution"],
                },
            }
        if flags.get("skew_flag"):
            return {
                "signal_type": "skewness",
                "context": ctx,
                "description_data": {
                    "skewness": details["skewness"],
                    "mean": details["mean"],
                    "median": details["median"],
                },
            }
        if flags.get("high_dispersion_flag"):
            return {
                "signal_type": "high_dispersion",
                "context": ctx,
                "description_data": {
                    "coefficient_of_variation": details["coefficient_of_variation"],
                    "std": details["std"],
                    "mean": details["mean"],
                },
            }
        if flags.get("tight_distribution_flag"):
            return {
                "signal_type": "tight_distribution",
                "context": ctx,
                "description_data": {
                    "coefficient_of_variation": details["coefficient_of_variation"],
                    "iqr": details["iqr"],
                },
            }
        return {
            "signal_type": "no_distortion",
            "context": ctx,
            "description_data": {},
        }

    @staticmethod
    def _count_distribution_stub(df: pd.DataFrame) -> Dict[str, Any]:
        """Minimal structural info when the metric is just a COUNT."""
        return {
            "type": "count_metric",
            "details": {"total_count": len(df)},
        }

    # ══════════════════════════════════════════════════════════════════════
    # PATH 2 — Rate-based analysis (failure / fraud)
    # ══════════════════════════════════════════════════════════════════════

    def _analyze_rate(
        self,
        df: pd.DataFrame,
        target_column: Optional[str],
        operation: str,
        primary_metric_result: Any,
        grouped_data: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Analyze rate-based metrics (fraud_flag, transaction_status)."""
        # Determine the binary column
        rate_col = self._resolve_rate_column(target_column, df)
        if rate_col is None:
            return {"type": "no_rate_column", "details": {}}

        binary_series = self._to_binary(df, rate_col)
        if binary_series is None or len(binary_series) < _MIN_SAMPLE_SIZE:
            return {
                "type": "insufficient_rate_data",
                "details": {"valid_values": len(binary_series) if binary_series is not None else 0},
            }

        n = len(binary_series)
        rate = float(binary_series.mean())
        count_positive = int(binary_series.sum())

        # ── Confidence interval (Wilson score interval) ──────────────────
        ci_low, ci_high = self._wilson_ci(rate, n)

        # ── Reliability score (based on sample size + CI width) ──────────
        ci_width = ci_high - ci_low
        reliability = max(0.0, 1.0 - (ci_width / max(rate, 0.001)))
        reliability = min(reliability, 1.0)

        # ── Internal variability across a natural dimension ──────────────
        variability_info = self._rate_variability(df, binary_series, rate_col)

        # ── Concentration of failures ────────────────────────────────────
        concentration_info = self._rate_concentration(
            df, binary_series, rate_col, count_positive,
        )

        details = {
            "overall_rate": round(rate, 6),
            "positive_count": count_positive,
            "total_count": n,
            "confidence_interval": {
                "lower": round(ci_low, 6),
                "upper": round(ci_high, 6),
            },
            "reliability_score": round(reliability, 4),
            "variability": variability_info,
            "concentration": concentration_info,
        }

        # ── Select strongest rate signal ─────────────────────────────────
        strongest = self._select_strongest_rate(details)

        return {
            "type": strongest["signal_type"],
            "details": details,
            "strongest_signal": strongest,
        }

    @staticmethod
    def _resolve_rate_column(
        target_column: Optional[str], df: pd.DataFrame,
    ) -> Optional[str]:
        """Determine the binary column for rate analysis."""
        if target_column == "transaction_status" and "transaction_status" in df.columns:
            return "transaction_status"
        if target_column == "fraud_flag" and "fraud_flag" in df.columns:
            return "fraud_flag"
        # Auto-detect
        for col in ("fraud_flag", "transaction_status"):
            if col in df.columns:
                return col
        return None

    @staticmethod
    def _to_binary(
        df: pd.DataFrame, col: str,
    ) -> Optional[pd.Series]:
        """Convert column to 0/1 binary series."""
        if col == "transaction_status":
            return (df[col] == "FAILED").astype(int)
        if col == "fraud_flag":
            return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        return None

    @staticmethod
    def _wilson_ci(
        p: float, n: int, z: float = 1.96,
    ) -> tuple:
        """Wilson score confidence interval for a proportion."""
        if n == 0:
            return (0.0, 0.0)
        denom = 1 + z**2 / n
        centre = (p + z**2 / (2 * n)) / denom
        spread = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
        return (max(0.0, centre - spread), min(1.0, centre + spread))

    def _rate_variability(
        self,
        df: pd.DataFrame,
        binary_series: pd.Series,
        rate_col: str,
    ) -> Dict[str, Any]:
        """Coefficient of variation of the rate across a natural split."""
        # Pick a natural splitting variable
        split_candidates = ["sender_bank", "sender_state", "device_type"]
        for split_col in split_candidates:
            if split_col not in df.columns:
                continue
            groups = df.groupby(split_col, observed=True)
            if groups.ngroups < 3:
                continue
            rates = binary_series.groupby(df[split_col]).mean()
            if len(rates) < 3:
                continue
            rate_cv = float(rates.std() / rates.mean()) if rates.mean() != 0 else 0.0
            high_var = rate_cv > _RATE_VARIABILITY_THRESHOLD
            return {
                "split_by": split_col,
                "rate_cv": round(rate_cv, 4),
                "high_variability": high_var,
                "group_rates": {k: round(v, 6) for k, v in rates.items()},
            }
        return {"split_by": None, "rate_cv": None, "high_variability": False}

    @staticmethod
    def _rate_concentration(
        df: pd.DataFrame,
        binary_series: pd.Series,
        rate_col: str,
        total_positives: int,
    ) -> Dict[str, Any]:
        """Check whether positives are concentrated in a few groups."""
        if total_positives == 0:
            return {"concentrated": False}

        split_candidates = ["sender_state", "sender_bank", "device_type"]
        for split_col in split_candidates:
            if split_col not in df.columns:
                continue
            group_counts = binary_series.groupby(df[split_col]).sum()
            if len(group_counts) < 3:
                continue
            sorted_counts = group_counts.sort_values(ascending=False)
            top_group_share = float(sorted_counts.iloc[0]) / total_positives
            top_2_share = float(sorted_counts.head(2).sum()) / total_positives
            if top_group_share > 0.25 or top_2_share > 0.45:
                return {
                    "concentrated": True,
                    "split_by": split_col,
                    "top_group": str(sorted_counts.index[0]),
                    "top_group_share": round(top_group_share, 4),
                    "top_2_share": round(top_2_share, 4),
                }
        return {"concentrated": False}

    @staticmethod
    def _select_strongest_rate(details: Dict[str, Any]) -> Dict[str, Any]:
        """Pick strongest rate signal — priority: concentration → variability → CI."""
        conc = details.get("concentration", {})
        if conc.get("concentrated"):
            return {
                "signal_type": "rate_concentration",
                "description_data": {
                    "split_by": conc["split_by"],
                    "top_group": conc["top_group"],
                    "top_group_share": conc["top_group_share"],
                },
            }
        var = details.get("variability", {})
        if var.get("high_variability"):
            return {
                "signal_type": "rate_variability",
                "description_data": {
                    "split_by": var["split_by"],
                    "rate_cv": var["rate_cv"],
                },
            }
        # Default: report confidence interval
        return {
            "signal_type": "rate_confidence",
            "description_data": {
                "overall_rate": details["overall_rate"],
                "confidence_interval": details["confidence_interval"],
                "reliability_score": details["reliability_score"],
            },
        }
