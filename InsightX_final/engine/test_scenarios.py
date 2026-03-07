import pytest

from engine.insight_engine import InsightEngine


@pytest.fixture(scope="session")
def engine():
    return InsightEngine()


def _warning_codes(insight):
    return {w.get("code") for w in insight.get("warnings", [])}


@pytest.mark.parametrize(
    "name,logic,expect",
    [
        (
            "count_excluding_banks",
            {
                "target_column": None,
                "target_value": None,
                "operation": "COUNT",
                "group_by": [],
                "filters": [
                    {"column": "sender_bank", "operator": "NOT_IN", "value": ["SBI", "HDFC"]},
                ],
                "sort": None,
            },
            lambda ins: (
                ins["baseline"]["available"] is True
                and ins["structural_insight"]["available"] is False
                and "SMALL_SAMPLE" not in _warning_codes(ins)
            ),
        ),
        (
            "avg_amount_grocery",
            {
                "target_column": "amount (INR)",
                "target_value": None,
                "operation": "AVG",
                "group_by": [],
                "filters": [
                    {"column": "merchant_category", "operator": "==", "value": "Grocery"},
                ],
                "sort": None,
            },
            lambda ins: (
                ins["primary_metric"]["value"] is not None
                and ins["baseline"]["available"] is True
                and ins["structural_insight"]["available"] is True
            ),
        ),
        (
            "grouped_count_by_category",
            {
                "target_column": None,
                "target_value": None,
                "operation": "COUNT",
                "group_by": ["merchant_category"],
                "filters": [],
                "sort": None,
            },
            lambda ins: (
                ins["primary_metric"]["is_grouped"] is True
                and ins["baseline"]["available"] is True
            ),
        ),
        (
            "failed_rate_sender",
            {
                "target_column": "transaction_status",
                "target_value": "FAILED",
                "operation": "COUNT",
                "group_by": [],
                "filters": [
                    {"column": "transaction_status", "operator": "==", "value": "FAILED"},
                ],
                "sort": None,
            },
            lambda ins: (
                ins["structural_insight"]["available"] is True
                and ins["structural_insight"]["type"].startswith("rate")
                and ins["baseline"]["available"] is False
            ),
        ),
        (
            "min_amount_tamil_nadu",
            {
                "target_column": "amount (INR)",
                "target_value": None,
                "operation": "MIN",
                "group_by": [],
                "filters": [
                    {"column": "sender_state", "operator": "==", "value": "Tamil Nadu"},
                ],
                "sort": None,
            },
            lambda ins: (
                ins["primary_metric"]["value"] is not None
                and ins["baseline"]["available"] is True
            ),
        ),
    ],
)
def test_scenarios(engine, name, logic, expect):
    insight = engine.run(logic)
    assert expect(insight), f"{name} failed expectations: {insight}"
