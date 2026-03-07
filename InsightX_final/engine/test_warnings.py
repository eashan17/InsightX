import pandas as pd
import pytest

from engine.insight_assembler import InsightAssembler
from engine.structural_analyzer import StructuralAnalyzer


# ---------- Helpers ----------

def build_warnings(
    sample_size: int,
    full_size: int = 50_000,
    baseline_available: bool = True,
    structural_type: str = "count_metric",
):
    """Call the private warning generator with configurable stubs."""
    assembler = InsightAssembler()
    baseline = (
        {"baseline_value": 1, "baseline_sample_size": full_size}
        if baseline_available
        else {"baseline_value": None, "baseline_sample_size": 0}
    )
    structural = {"type": structural_type}
    return assembler._generate_warnings(
        sample_size=sample_size,
        baseline=baseline,
        structural=structural,
        full_dataset_size=full_size,
    )


# ---------- Warning generation coverage ----------

def test_precision_guard_allows_subratio_sample():
    # Below 0.5% ratio but with tight MOE -> should NOT warn.
    warnings = build_warnings(sample_size=400, full_size=100_000)
    assert not any(w["code"] == "SMALL_SAMPLE" for w in warnings)


def test_small_sample_warns_when_precision_poor():
    warnings = build_warnings(sample_size=50, full_size=100_000)
    assert any(w["code"] == "SMALL_SAMPLE" for w in warnings)


def test_very_small_sample_always_warns():
    warnings = build_warnings(sample_size=5, full_size=50_000)
    assert any(w["code"] == "VERY_SMALL_SAMPLE" for w in warnings)


def test_no_baseline_triggers_warning():
    warnings = build_warnings(
        sample_size=1_000,
        full_size=50_000,
        baseline_available=False,
    )
    assert any(w["code"] == "NO_BASELINE" for w in warnings)


def test_structural_insufficient_triggers_warning():
    warnings = build_warnings(
        sample_size=1_000,
        full_size=50_000,
        structural_type="insufficient_numeric_data",
    )
    assert any(w["code"] == "STRUCTURAL_INSUFFICIENT" for w in warnings)


def test_count_metric_skips_structural_insufficient_warning():
    warnings = build_warnings(
        sample_size=1_000,
        full_size=50_000,
        structural_type="count_metric",
    )
    assert not any(w["code"] == "STRUCTURAL_INSUFFICIENT" for w in warnings)


# ---------- Structural analyzer coverage ----------

def test_count_categorical_fast_path_no_insufficient():
    df = pd.DataFrame({"sender_state": ["Delhi"] * 40})
    analyzer = StructuralAnalyzer()
    res = analyzer.analyze(
        filtered_df=df,
        target_column="sender_state",
        operation="COUNT",
        primary_metric_result=40,
    )
    assert res["type"] == "count_metric"
    assert "details" in res and res["details"]["total_count"] == 40


def test_rate_count_uses_rate_path():
    df = pd.DataFrame(
        {"transaction_status": ["FAILED"] * 40 + ["SUCCESS"] * 60}
    )
    analyzer = StructuralAnalyzer()
    res = analyzer.analyze(
        filtered_df=df,
        target_column="transaction_status",
        operation="COUNT",
        primary_metric_result=40,
    )
    assert res["type"] != "count_metric"
    assert res["details"]["total_count"] == 100
    assert res["details"]["positive_count"] == 40


def test_numeric_insufficient_data_flagged():
    df = pd.DataFrame({"amount (INR)": [10] * 10})
    analyzer = StructuralAnalyzer()
    res = analyzer.analyze(
        filtered_df=df,
        target_column="amount (INR)",
        operation="AVG",
        primary_metric_result=10,
    )
    assert res["type"] == "insufficient_data"


def test_numeric_path_returns_distribution_when_enough_rows():
    df = pd.DataFrame({"amount (INR)": list(range(40))})
    analyzer = StructuralAnalyzer()
    res = analyzer.analyze(
        filtered_df=df,
        target_column="amount (INR)",
        operation="AVG",
        primary_metric_result=sum(range(40)) / 40,
    )
    assert res["type"] in {"concentration", "skewness", "high_dispersion",
                           "tight_distribution", "no_distortion"}
    assert res["details"]["sample_size"] == 40
