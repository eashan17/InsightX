"""
engine/insight_assembler.py — Sub-module 2.5: InsightAssembler
===============================================================
Assembles the structured output from all preceding tiers into a single,
deterministic insight JSON object.

Design rules (from spec)
------------------------
• NO narrative text generation — output is structured data only.
• Edge-case handling: small-sample warnings, missing tiers, division-by-zero.
• The assembler never invents information; it only packages what the tiers
  computed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional
import math

logger = logging.getLogger(__name__)

# ── Thresholds for warnings ──────────────────────────────────────────────

_SMALL_SAMPLE_RATIO = 0.005      # warn if sample < 0.5% of full dataset
_LOW_CONFIDENCE_SAMPLE = 10      # critical: below this, results are unreliable
_ABSOLUTE_MINIMUM = 30           # always warn below this regardless of ratio


class InsightAssembler:
    """Compose the final structured insight from all tier outputs."""

    def assemble(
        self,
        query_result: Dict[str, Any],
        baseline: Dict[str, Any],
        structural: Dict[str, Any],
        relational: Optional[Dict[str, Any]],
        filters: Optional[list] = None,
        full_dataset_size: int = 0,
    ) -> Dict[str, Any]:
        """
        Parameters
        ----------
        query_result : output of QueryExecutor.execute()
        baseline     : output of BaselineCalculator.compute()
        structural   : output of StructuralAnalyzer.analyze()
        relational   : output of AdaptiveRelationalScanner.scan() (may be None)

        Returns
        -------
        Fully assembled insight dict ready for serialisation.
        """
        sample_size = query_result.get("sample_size", 0)
        operation = query_result.get("operation", "UNKNOWN")
        target_column = query_result.get("target_column")

        # ── 1. Primary metric ───────────────────────────────────────────
        primary_metric = self._build_primary_metric(
            query_result.get("primary_metric_result"),
            sample_size,
            operation,
            target_column,
        )

        # ── 2. Baseline comparison ──────────────────────────────────────
        baseline_section = self._build_baseline(baseline)

        # ── 3. Structural insight (Tier 3) ──────────────────────────────
        structural_section = self._build_structural(structural)

        # ── 4. Relational insight (Tier 4) ──────────────────────────────
        relational_section = self._build_relational(relational)

        # ── 5. Warnings / metadata ──────────────────────────────────────
        warnings = self._generate_warnings(
            sample_size, baseline, structural, full_dataset_size,
        )

        # ── 6. Compose final object ─────────────────────────────────────
        metadata: Dict[str, Any] = {
            "sample_size": sample_size,
            "operation": operation,
            "target_column": target_column,
        }
        if filters:
            metadata["filters"] = filters

        insight: Dict[str, Any] = {
            "primary_metric": primary_metric,
            "baseline": baseline_section,
            "structural_insight": structural_section,
            "relational_insight": relational_section,
            "metadata": metadata,
        }

        if warnings:
            insight["warnings"] = warnings

        return insight

    # ── Section builders ─────────────────────────────────────────────────

    @staticmethod
    def _build_primary_metric(
        value: Any,
        sample_size: int,
        operation: str,
        target_column: Optional[str],
    ) -> Dict[str, Any]:
        """Package the primary metric result."""
        section: Dict[str, Any] = {
            "value": value,
            "sample_size": sample_size,
            "operation": operation,
        }
        if target_column:
            section["target_column"] = target_column

        # Mark grouped vs scalar
        if isinstance(value, dict):
            section["is_grouped"] = True
            section["group_count"] = len(value)
        else:
            section["is_grouped"] = False

        return section

    @staticmethod
    def _build_baseline(baseline: Dict[str, Any]) -> Dict[str, Any]:
        """Package the baseline comparison."""
        if not baseline or baseline.get("baseline_value") is None:
            return {
                "available": False,
                "reason": "baseline_not_computable",
            }
        return {
            "available": True,
            "baseline_value": baseline["baseline_value"],
            "baseline_description": baseline.get("baseline_description", "global baseline"),
            "relative_difference": baseline.get("relative_difference"),
            "multiplier": baseline.get("multiplier"),
            "baseline_sample_size": baseline.get("baseline_sample_size", 0),
        }

    @staticmethod
    def _build_structural(structural: Dict[str, Any]) -> Dict[str, Any]:
        """Package the structural analysis."""
        if not structural:
            return {
                "available": False,
                "reason": "structural_analysis_not_run",
            }

        stype = structural.get("type", "unknown")

        # Insufficient data → no real insight
        if stype in ("insufficient_data", "insufficient_numeric_data",
                      "insufficient_rate_data", "no_numeric_column",
                      "no_rate_column"):
            return {
                "available": False,
                "reason": stype,
                "details": structural.get("details", {}),
            }

        # COUNT-only metrics carry no structural signal; suppress to avoid LLM fabrication
        if stype == "count_metric":
            return {
                "available": False,
                "reason": "count_metric_no_structural",
                "details": structural.get("details", {}),
            }

        # "no_distortion" is a valid, informative result
        strongest = structural.get("strongest_signal", {})

        return {
            "available": True,
            "type": stype,
            "details": structural.get("details", {}),
            "strongest_signal": strongest,
            "flags": structural.get("flags", {}),
        }

    @staticmethod
    def _build_relational(
        relational: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Package the relational scan result."""
        if relational is None:
            return {
                "available": False,
                "reason": "no_significant_association_found",
            }
        return {
            "available": True,
            "variable": relational.get("variable"),
            "effect_size": relational.get("effect_size"),
            "effect_type": relational.get("effect_type"),
            "p_value": relational.get("p_value"),
            "description_data": relational.get("description_data", {}),
        }

    # ── Warning generator ────────────────────────────────────────────────

    @staticmethod
    def _generate_warnings(
        sample_size: int,
        baseline: Dict[str, Any],
        structural: Dict[str, Any],
        full_dataset_size: int = 0,
    ) -> list:
        """Generate data-quality warnings where applicable.

        Uses a proportional threshold — rare events like fraud naturally
        have fewer rows, so a fixed cutoff of 100 would always fire.
        """
        warnings: list = []

        # Proportional threshold: 0.5% of full dataset, but at least 30
        proportional_min = max(
            _ABSOLUTE_MINIMUM,
            int(full_dataset_size * _SMALL_SAMPLE_RATIO),
        ) if full_dataset_size > 0 else _ABSOLUTE_MINIMUM

        # Rough 95% MOE for proportions at p=0.5; used to avoid warning when
        # precision is already adequate even if sample is below the ratio.
        margin_of_error = (
            0.98 / math.sqrt(sample_size)
            if sample_size > 0 else float("inf")
        )
        precision_acceptable = margin_of_error <= 0.05

        if sample_size < _LOW_CONFIDENCE_SAMPLE:
            warnings.append({
                "code": "VERY_SMALL_SAMPLE",
                "detail": f"Only {sample_size} rows after filtering. "
                          "Results may not be statistically meaningful.",
            })
        elif sample_size < proportional_min and not precision_acceptable:
            warnings.append({
                "code": "SMALL_SAMPLE",
                "detail": f"Sample size of {sample_size} is relatively small "
                          f"({sample_size / full_dataset_size * 100:.1f}% of "
                          f"the full dataset)." if full_dataset_size > 0
                          else f"Sample size of {sample_size} is relatively small.",
            })

        # Baseline not computable
        if baseline.get("baseline_value") is None and baseline.get("baseline_sample_size", 0) == 0:
            warnings.append({
                "code": "NO_BASELINE",
                "detail": "Baseline comparison could not be computed.",
            })

        # Structural analysis returned insufficient data
        s_type = structural.get("type", "")
        if s_type.startswith("insufficient") and s_type != "count_metric":
            warnings.append({
                "code": "STRUCTURAL_INSUFFICIENT",
                "detail": f"Structural analysis limited: {s_type}.",
            })

        return warnings
