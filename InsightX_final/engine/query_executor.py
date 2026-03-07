"""
engine/query_executor.py â€” Sub-module 2.1: QueryExecutor
=========================================================
Applies filters, group_by, and aggregation from Module 1's structured JSON.

Returns
-------
- primary_metric_result : float | dict
- grouped_data          : dict | None
- filtered_dataset      : pd.DataFrame
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# â”€â”€ Pandas-compatible operator mapping â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_OP_MAP = {
    "==": "eq",
    "!=": "ne",
    ">":  "gt",
    "<":  "lt",
    ">=": "ge",
    "<=": "le",
}


class QueryExecutor:
    """Execute a structured query against a Pandas DataFrame."""

    # â”€â”€ public API â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def execute(
        self,
        df: pd.DataFrame,
        logic: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        df    : full dataset
        logic : the ``logic`` block from Module 1 JSON

        Returns
        -------
        dict with keys:
            primary_metric_result  â€” scalar or dict of groupâ†’value
            grouped_data           â€” DataFrame with group_by result (or None)
            filtered_dataset       â€” DataFrame after filters applied
            sample_size            â€” number of rows after filtering
            operation              â€” the aggregation used
            target_column          â€” the column aggregated
        """
        target_column: Optional[str] = logic.get("target_column")
        target_value: Optional[Any] = logic.get("target_value")
        operation: str = (logic.get("operation") or "COUNT").upper()
        group_by: List[str] = logic.get("group_by") or []
        filters: List[Dict[str, Any]] = logic.get("filters") or []
        sort_spec: Optional[Dict[str, Any]] = logic.get("sort")

        # Rate mode: ratio/percentage queries where target_value defines
        # the numerator event over the current scope denominator.
        rate_mode = (
            operation in ("RATIO", "PERCENTAGE_OF_TOTAL")
            and target_column is not None
            and target_value is not None
            and target_column in df.columns
        )

        # â”€â”€ 1. Apply filters â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        filtered = self._apply_filters(df, filters)

        # â”€â”€ 1b. Apply target_value as an additional filter â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if target_column and target_value is not None and not rate_mode:
            filtered = self._apply_target_value_filter(
                filtered, target_column, target_value,
            )

        sample_size = len(filtered)

        # â”€â”€ 2. Determine the aggregation column â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        agg_col = self._resolve_agg_column(target_column, operation, filtered)

        # â”€â”€ 3. Group + Aggregate â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if group_by:
            grouped_data, primary_metric = self._grouped_agg(
                filtered,
                agg_col,
                operation,
                group_by,
                rate_mode=rate_mode,
                rate_target_column=target_column,
                rate_target_value=target_value,
            )
        else:
            grouped_data = None
            if operation in ("RATIO", "PERCENTAGE_OF_TOTAL") and not rate_mode and target_value is None:
                total_rows = float(len(df))
                scoped_rows = float(sample_size)
                ratio = (scoped_rows / total_rows) if total_rows > 0 else 0.0
                primary_metric = ratio * 100.0 if operation == "PERCENTAGE_OF_TOTAL" else ratio
            else:
                primary_metric = self._scalar_agg(
                    filtered,
                    agg_col,
                    operation,
                    rate_mode=rate_mode,
                    rate_target_column=target_column,
                    rate_target_value=target_value,
                )

        # â”€â”€ 4. Sort (optional) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        if sort_spec and grouped_data is not None:
            grouped_data = self._apply_sort(grouped_data, sort_spec)

        return {
            "primary_metric_result": primary_metric,
            "grouped_data": grouped_data,
            "filtered_dataset": filtered,
            "sample_size": sample_size,
            "operation": operation,
            "target_column": agg_col,
        }

    # â”€â”€ filter application â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    def _apply_filters(
        self, df: pd.DataFrame, filters: List[Dict[str, Any]],
    ) -> pd.DataFrame:
        """Apply a list of filter conditions sequentially."""
        result = df
        for f in filters:
            col = f.get("column")
            op = f.get("operator", "==")
            val = f.get("value")
            if col is None or col not in result.columns:
                logger.warning("Filter references unknown column '%s' â€” skipped.", col)
                continue
            result = self._apply_single_filter(result, col, op, val)
        return result

    @staticmethod
    def _apply_single_filter(
        df: pd.DataFrame, col: str, op: str, val: Any,
    ) -> pd.DataFrame:
        """Apply one filter condition and return the filtered DF."""
        series = df[col]

        if op in _OP_MAP:
            comparator = getattr(series, _OP_MAP[op])
            return df[comparator(val)]

        if op == "contains":
            return df[series.astype(str).str.contains(str(val), case=False, na=False)]

        if op == "IN":
            vals = val if isinstance(val, list) else [val]
            return df[series.isin(vals)]

        if op == "NOT_IN":
            vals = val if isinstance(val, list) else [val]
            return df[~series.isin(vals)]

        if op in ("COL_EQ", "COL_NEQ"):
            if isinstance(val, str) and val in df.columns:
                rhs = df[val]
                if op == "COL_EQ":
                    return df[series == rhs]
                return df[series != rhs]
            logger.warning(
                "Column comparison operator '%s' requires value to be a valid column name. Got: %r",
                op,
                val,
            )
            return df

        logger.warning("Unsupported operator '%s' â€” filter skipped.", op)
        return df

    @staticmethod
    def _apply_target_value_filter(
        df: pd.DataFrame, col: str, val: Any,
    ) -> pd.DataFrame:
        """Filter by target_value if present."""
        if col not in df.columns:
            return df
        return df[df[col] == val]

    # â”€â”€ aggregation helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @staticmethod
    def _resolve_agg_column(
        target_column: Optional[str], operation: str, df: pd.DataFrame,
    ) -> Optional[str]:
        """Determine which column to aggregate.

        For COUNT we may not even need a column; for numeric ops we need one.
        """
        if target_column and target_column in df.columns:
            return target_column
        # Default numeric column for amount-related ops
        if operation in ("SUM", "AVG", "MEDIAN", "MAX", "MIN") and "amount (INR)" in df.columns:
            return "amount (INR)"
        return target_column  # may be None for COUNT

    @staticmethod
    def _scalar_agg(
        df: pd.DataFrame,
        col: Optional[str],
        operation: str,
        *,
        rate_mode: bool = False,
        rate_target_column: Optional[str] = None,
        rate_target_value: Optional[Any] = None,
    ) -> Any:
        """Compute a single scalar aggregation."""
        if rate_mode and rate_target_column and rate_target_column in df.columns:
            denom = float(len(df))
            if denom == 0:
                return 0.0
            numer = float((df[rate_target_column] == rate_target_value).sum())
            ratio = numer / denom
            if operation == "PERCENTAGE_OF_TOTAL":
                return ratio * 100.0
            return ratio

        if operation == "COUNT":
            return int(len(df))

        if col is None or col not in df.columns:
            return None

        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            return None

        if operation == "SUM":
            return float(series.sum())
        if operation == "AVG":
            return float(series.mean())
        if operation == "MEDIAN":
            return float(series.median())
        if operation == "MAX":
            return float(series.max())
        if operation == "MIN":
            return float(series.min())
        if operation == "RATIO":
            total = float(series.sum())
            return float(len(series) / total) if total != 0 else None
        if operation == "PERCENTAGE_OF_TOTAL":
            return 100.0  # self-referential; real % computed vs baseline

        return None

    def _grouped_agg(
        self,
        df: pd.DataFrame,
        col: Optional[str],
        operation: str,
        group_by: List[str],
        *,
        rate_mode: bool = False,
        rate_target_column: Optional[str] = None,
        rate_target_value: Optional[Any] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Compute grouped aggregation; return (grouped_df, dict)."""
        # Validate group_by columns exist
        valid_groups = [g for g in group_by if g in df.columns]
        if not valid_groups:
            scalar = self._scalar_agg(
                df,
                col,
                operation,
                rate_mode=rate_mode,
                rate_target_column=rate_target_column,
                rate_target_value=rate_target_value,
            )
            return None, scalar

        if rate_mode and rate_target_column and rate_target_column in df.columns:
            denom_df = df.groupby(valid_groups, observed=True).size().reset_index(name="denominator")
            numer_df = (
                df[df[rate_target_column] == rate_target_value]
                .groupby(valid_groups, observed=True)
                .size()
                .reset_index(name="numerator")
            )
            result = denom_df.merge(numer_df, on=valid_groups, how="left")
            result["numerator"] = result["numerator"].fillna(0.0)
            result["value"] = result["numerator"] / result["denominator"].replace(0, np.nan)
            result["value"] = result["value"].fillna(0.0)
            if operation == "PERCENTAGE_OF_TOTAL":
                result["value"] = result["value"] * 100.0

            key_col = (
                result[valid_groups[0]].astype(str) if len(valid_groups) == 1
                else result[valid_groups].astype(str).agg(" | ".join, axis=1)
            )
            metric_dict = dict(zip(key_col, result["value"]))
            return result, metric_dict

        grouped = df.groupby(valid_groups, observed=True)

        if operation == "COUNT":
            result = grouped.size().reset_index(name="count")
            metric_dict = dict(zip(
                result[valid_groups[0]].astype(str) if len(valid_groups) == 1
                else result[valid_groups].astype(str).agg(" | ".join, axis=1),
                result["count"],
            ))
            return result, metric_dict

        if col is None or col not in df.columns:
            return None, None

        # For grouped ratio/percentage on non-numeric targets (e.g. transaction_status),
        # compute share from group counts instead of numeric sums.
        if operation in ("RATIO", "PERCENTAGE_OF_TOTAL"):
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            has_numeric = bool(numeric_series.notna().any())
            if not has_numeric:
                count_df = grouped.size().reset_index(name="count")
                total_count = float(len(df))
                if total_count == 0:
                    count_df["value"] = 0.0
                elif operation == "PERCENTAGE_OF_TOTAL":
                    count_df["value"] = (count_df["count"] / total_count) * 100.0
                else:
                    count_df["value"] = count_df["count"] / total_count

                key_col = (
                    count_df[valid_groups[0]].astype(str) if len(valid_groups) == 1
                    else count_df[valid_groups].astype(str).agg(" | ".join, axis=1)
                )
                metric_dict = dict(zip(key_col, count_df["value"]))
                return count_df, metric_dict

        agg_map = {
            "SUM": "sum", "AVG": "mean", "MEDIAN": "median", "MAX": "max", "MIN": "min",
        }
        pandas_agg = agg_map.get(operation, "sum")
        result = grouped[col].agg(pandas_agg).reset_index(name="value")

        # Handle RATIO and PERCENTAGE_OF_TOTAL
        if operation == "RATIO":
            count_series = grouped.size().reset_index(name="count")
            result = count_series.merge(
                grouped[col].sum().reset_index(name="total"),
                on=valid_groups,
            )
            result["value"] = result["count"] / result["total"].replace(0, np.nan)

        if operation == "PERCENTAGE_OF_TOTAL":
            total = pd.to_numeric(df[col], errors="coerce").sum()
            if total != 0:
                result["value"] = (result["value"] / total) * 100.0
            else:
                result["value"] = 0.0

        key_col = (
            result[valid_groups[0]].astype(str) if len(valid_groups) == 1
            else result[valid_groups].astype(str).agg(" | ".join, axis=1)
        )
        metric_dict = dict(zip(key_col, result["value"]))
        return result, metric_dict

    # â”€â”€ sort helper â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

    @staticmethod
    def _apply_sort(
        grouped_df: pd.DataFrame, sort_spec: Dict[str, Any],
    ) -> pd.DataFrame:
        """Sort grouped result and apply optional limit."""
        sort_col = sort_spec.get("column")
        order = sort_spec.get("order", "DESC").upper()
        limit = sort_spec.get("limit")

        ascending = order == "ASC"

        # Determine column to sort by
        if sort_col and sort_col in grouped_df.columns:
            by = sort_col
        elif "value" in grouped_df.columns:
            by = "value"
        elif "count" in grouped_df.columns:
            by = "count"
        else:
            by = grouped_df.columns[-1]

        result = grouped_df.sort_values(by=by, ascending=ascending)
        if limit and isinstance(limit, int) and limit > 0:
            result = result.head(limit)
        return result
