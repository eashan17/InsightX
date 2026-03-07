from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is importable when running from training/.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strategy import FineTunedLlamaStrategy


SYSTEM_PROMPT = FineTunedLlamaStrategy._SYSTEM_PROMPT

INTENTS = [
    "AGGREGATION",
    "COMPARISON",
    "TREND",
    "SEGMENTATION",
    "CORRELATION",
    "ANOMALY_DETECTION",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]
STATES = [
    "Andhra Pradesh", "Delhi", "Gujarat", "Karnataka", "Maharashtra",
    "Rajasthan", "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal",
]
BANKS = ["Axis", "HDFC", "ICICI", "IndusInd", "Kotak", "PNB", "SBI", "Yes Bank"]
CATEGORIES = [
    "Education", "Entertainment", "Food", "Fuel", "Grocery",
    "Healthcare", "Other", "Shopping", "Transport", "Utilities",
]
AGE_GROUPS = ["18-25", "26-35", "36-45", "46-55", "56+"]
TX_TYPES = ["P2P", "P2M", "Bill Payment", "Recharge"]
DEVICES = ["Android", "iOS", "Web"]
NETWORKS = ["3G", "4G", "5G", "WiFi"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _logic(
    target_column: Optional[str],
    target_value: Any,
    operation: str,
    group_by: List[str],
    filters: List[Dict[str, Any]],
    sort: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "target_column": target_column,
        "target_value": target_value,
        "operation": operation,
        "group_by": group_by,
        "filters": filters,
        "sort": sort,
    }


def _record(
    query: str,
    intent: str,
    logic: Dict[str, Any],
    *,
    clarification_needed: bool = False,
    clarification_question: Optional[str] = None,
    confidence: int = 88,
) -> Dict[str, Any]:
    payload = {
        "intent": intent,
        "confidence_score": confidence,
        "clarification_needed": clarification_needed,
        "clarification_question": clarification_question if clarification_needed else None,
        "logic": logic,
    }
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
            {"role": "assistant", "content": json.dumps(payload, separators=(",", ":"), ensure_ascii=False)},
        ]
    }


def _add_unique(
    bucket: List[Dict[str, Any]],
    seen_queries: set[str],
    record: Dict[str, Any],
) -> None:
    query = record["messages"][1]["content"].strip().lower()
    if query not in seen_queries:
        seen_queries.add(query)
        bucket.append(record)


def _f_eq(col: str, val: Any) -> Dict[str, Any]:
    return {"column": col, "operator": "==", "value": val}


def _f_in(col: str, vals: List[Any]) -> Dict[str, Any]:
    return {"column": col, "operator": "IN", "value": vals}


def _f_ge(col: str, val: Any) -> Dict[str, Any]:
    return {"column": col, "operator": ">=", "value": val}


def _f_le(col: str, val: Any) -> Dict[str, Any]:
    return {"column": col, "operator": "<=", "value": val}


def _f_col_eq(left: str, right: str) -> Dict[str, Any]:
    return {"column": left, "operator": "COL_EQ", "value": right}


def _f_col_neq(left: str, right: str) -> Dict[str, Any]:
    return {"column": left, "operator": "COL_NEQ", "value": right}


def _gen_count_examples(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    dims = ["sender_state", "sender_bank", "merchant_category", "device_type", "network_type", "transaction type"]

    while len(out) < n:
        month = rng.choice(MONTHS)
        state = rng.choice(STATES)
        bank = rng.choice(BANKS)
        cat = rng.choice(CATEGORIES)
        age = rng.choice(AGE_GROUPS)
        tx = rng.choice(TX_TYPES)
        device = rng.choice(DEVICES)
        network = rng.choice(NETWORKS)
        date = rng.randint(1, 28)
        year = 2024
        dim = rng.choice(dims)

        mode = rng.choice(["plain", "rank", "date", "filters", "weekday"])
        if mode == "plain":
            q = f"How many {tx} transactions were made by {age} senders in {state} in {month} {year}?"
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [],
                [
                    _f_eq("transaction type", tx),
                    _f_eq("sender_age_group", age),
                    _f_eq("sender_state", state),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(86, 94))
        elif mode == "rank":
            q = f"Which {dim} has the highest number of {cat} transactions in {month} {year}?"
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [dim],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                {"column": "transaction id", "order": "DESC", "limit": 1},
            )
            rec = _record(q, "COMPARISON", logic, confidence=rng.randint(86, 94))
        elif mode == "date":
            q = f"Count transactions on {date} {month} {year} for {tx} on {network}."
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [],
                [
                    _f_eq("date", date),
                    _f_eq("month", month),
                    _f_eq("year", year),
                    _f_eq("transaction type", tx),
                    _f_eq("network_type", network),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(85, 94))
        elif mode == "filters":
            q = (
                f"Number of failed transactions by {bank} users in {state} "
                f"using {device} during {month} {year}"
            )
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [],
                [
                    _f_eq("transaction_status", "FAILED"),
                    _f_eq("sender_bank", bank),
                    _f_eq("sender_state", state),
                    _f_eq("device_type", device),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(86, 95))
        else:
            day = rng.choice(WEEKDAYS)
            q = f"How many {cat} transactions happened on {day} in {month} {year}?"
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("day_of_week", day),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "TREND", logic, confidence=rng.randint(84, 93))

        _add_unique(out, seen, rec)

    return out


def _gen_amount_examples(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    ops = [("SUM", "total"), ("AVG", "average"), ("MEDIAN", "median"), ("MAX", "maximum"), ("MIN", "minimum")]
    group_dims = ["sender_state", "sender_bank", "merchant_category", "device_type", "transaction type"]

    while len(out) < n:
        op, op_word = rng.choice(ops)
        month = rng.choice(MONTHS)
        state = rng.choice(STATES)
        bank = rng.choice(BANKS)
        cat = rng.choice(CATEGORIES)
        tx = rng.choice(TX_TYPES)
        age = rng.choice(AGE_GROUPS)
        dim = rng.choice(group_dims)
        year = 2024
        mode = rng.choice(["plain", "grouped", "threshold", "date"])
        if mode == "plain":
            q = f"What is the {op_word} amount spent on {cat} by {age} in {month} {year}?"
            logic = _logic(
                "amount (INR)",
                None,
                op,
                [],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("sender_age_group", age),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(86, 95))
        elif mode == "grouped":
            q = f"Compare {op_word} transaction amount by {dim} for {cat} in {state} during {month} {year}."
            logic = _logic(
                "amount (INR)",
                None,
                op,
                [dim],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("sender_state", state),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "COMPARISON", logic, confidence=rng.randint(86, 95))
        elif mode == "threshold":
            threshold = rng.choice([1000, 2500, 4000, 7500, 10000])
            q = f"What is the {op_word} amount for {tx} transactions above {threshold} INR in {month} {year}?"
            logic = _logic(
                "amount (INR)",
                None,
                op,
                [],
                [
                    _f_eq("transaction type", tx),
                    _f_ge("amount (INR)", threshold),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(85, 94))
        else:
            date = rng.randint(1, 28)
            q = f"On {date} {month} {year}, what was the {op_word} amount transacted via {bank}?"
            logic = _logic(
                "amount (INR)",
                None,
                op,
                [],
                [
                    _f_eq("date", date),
                    _f_eq("month", month),
                    _f_eq("year", year),
                    _f_eq("sender_bank", bank),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(85, 94))

        _add_unique(out, seen, rec)

    return out


def _gen_rate_examples(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()
    group_dims = ["sender_bank", "sender_state", "device_type", "network_type", "merchant_category"]

    while len(out) < n:
        month = rng.choice(MONTHS)
        state = rng.choice(STATES)
        cat = rng.choice(CATEGORIES)
        bank = rng.choice(BANKS)
        dim = rng.choice(group_dims)
        tx = rng.choice(TX_TYPES)
        year = 2024
        mode = rng.choice(
            [
                "failure_rate",
                "success_percent",
                "fraud_probability",
                "same_bank_percent",
                "different_bank_percent",
                "success_to_failure_ratio",
                "fraud_percent_grouped",
                "weekend_failure_fraction",
            ]
        )

        if mode == "failure_rate":
            q = f"How do failure rates compare by {dim} in {month} {year}?"
            logic = _logic(
                "transaction_status",
                "FAILED",
                "RATIO",
                [dim],
                [
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "COMPARISON", logic, confidence=rng.randint(87, 95))
        elif mode == "success_percent":
            q = f"What percentage of transactions were successful in {state} during {month} {year}?"
            logic = _logic(
                "transaction_status",
                "SUCCESS",
                "PERCENTAGE_OF_TOTAL",
                [],
                [
                    _f_eq("sender_state", state),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(88, 95))
        elif mode == "fraud_probability":
            q = f"What is the probability of transactions being flagged for review for {cat} in {month} {year}?"
            logic = _logic(
                "fraud_flag",
                1,
                "RATIO",
                [],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(88, 95))
        elif mode == "same_bank_percent":
            q = f"What percentage of transactions occurred within the same bank in {month} {year}?"
            logic = _logic(
                "transaction id",
                None,
                "PERCENTAGE_OF_TOTAL",
                [],
                [
                    _f_col_eq("sender_bank", "receiver_bank"),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(88, 95))
        elif mode == "different_bank_percent":
            q = f"What percentage of {tx} transactions were inter-bank in {month} {year}?"
            logic = _logic(
                "transaction id",
                None,
                "PERCENTAGE_OF_TOTAL",
                [],
                [
                    _f_eq("transaction type", tx),
                    _f_col_neq("sender_bank", "receiver_bank"),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(88, 95))
        elif mode == "success_to_failure_ratio":
            q = f"Which sender_bank has the highest success-to-failure ratio in {month} {year}?"
            logic = _logic(
                "transaction_status",
                "SUCCESS",
                "RATIO",
                ["sender_bank"],
                [
                    _f_in("transaction_status", ["SUCCESS", "FAILED"]),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                {"column": "transaction_status", "order": "DESC", "limit": 1},
            )
            rec = _record(q, "COMPARISON", logic, confidence=rng.randint(87, 95))
        elif mode == "fraud_percent_grouped":
            q = f"Which merchant category has the highest percentage of transactions flagged for review in {state}?"
            logic = _logic(
                "fraud_flag",
                1,
                "PERCENTAGE_OF_TOTAL",
                ["merchant_category"],
                [
                    _f_eq("sender_state", state),
                ],
                {"column": "fraud_flag", "order": "DESC", "limit": 1},
            )
            rec = _record(q, "COMPARISON", logic, confidence=rng.randint(87, 95))
        else:
            q = f"What fraction of weekend transactions failed for {bank} in {month} {year}?"
            logic = _logic(
                "transaction_status",
                "FAILED",
                "RATIO",
                [],
                [
                    _f_eq("is_weekend", 1),
                    _f_eq("sender_bank", bank),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(87, 95))

        _add_unique(out, seen, rec)

    return out


def _gen_temporal_examples(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    while len(out) < n:
        month = rng.choice(MONTHS)
        year = 2024
        date = rng.randint(1, 28)
        cat = rng.choice(CATEGORIES)
        state = rng.choice(STATES)
        bank = rng.choice(BANKS)
        op = rng.choice(["COUNT", "SUM", "AVG", "MEDIAN"])
        mode = rng.choice(["monthly_rank", "daily_trend", "date_point", "month_trend", "year_scope"])

        if mode == "monthly_rank":
            q = f"Which month in {year} saw the highest transaction count in {state}?"
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                ["month"],
                [
                    _f_eq("year", year),
                    _f_eq("sender_state", state),
                ],
                {"column": "transaction id", "order": "DESC", "limit": 1},
            )
            rec = _record(q, "TREND", logic, confidence=rng.randint(86, 94))
        elif mode == "daily_trend":
            q = f"Show daily transaction trend for {cat} in {month} {year}."
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                ["date"],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("month", month),
                    _f_eq("year", year),
                ],
                {"column": "date", "order": "ASC", "limit": None},
            )
            rec = _record(q, "TREND", logic, confidence=rng.randint(86, 94))
        elif mode == "date_point":
            q = f"On {date} {month} {year}, what was the {op.lower()} amount for {bank}?"
            logic = _logic(
                "amount (INR)",
                None,
                op if op != "COUNT" else "SUM",
                [],
                [
                    _f_eq("date", date),
                    _f_eq("month", month),
                    _f_eq("year", year),
                    _f_eq("sender_bank", bank),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(85, 94))
        elif mode == "month_trend":
            q = f"Compare average amount month-wise for {cat} in {year}."
            logic = _logic(
                "amount (INR)",
                None,
                "AVG",
                ["month"],
                [
                    _f_eq("merchant_category", cat),
                    _f_eq("year", year),
                ],
                {"column": "month", "order": "ASC", "limit": None},
            )
            rec = _record(q, "TREND", logic, confidence=rng.randint(85, 94))
        else:
            q = f"What is the total amount in {year} for {state}?"
            logic = _logic(
                "amount (INR)",
                None,
                "SUM",
                [],
                [
                    _f_eq("year", year),
                    _f_eq("sender_state", state),
                ],
                None,
            )
            rec = _record(q, "AGGREGATION", logic, confidence=rng.randint(86, 94))

        _add_unique(out, seen, rec)

    return out


def _gen_clarification_examples(rng: random.Random, n: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    seen: set[str] = set()

    vague_terms = ["high-value", "low-value", "risky", "safe", "best", "worst", "significant"]
    unsupported = ["gender", "income", "salary", "name", "address", "pincode"]
    cities = [
        ("Mumbai", "Maharashtra"),
        ("Bangalore", "Karnataka"),
        ("Chennai", "Tamil Nadu"),
        ("Hyderabad", "Telangana"),
        ("Kolkata", "West Bengal"),
    ]

    while len(out) < n:
        month = rng.choice(MONTHS)
        date = rng.randint(1, 28)
        state = rng.choice(STATES)
        term = rng.choice(vague_terms)
        bad_col = rng.choice(unsupported)
        city, mapped_state = rng.choice(cities)
        mode = rng.choice(
            [
                "metric_missing",
                "threshold_missing",
                "unsupported_col",
                "city_state",
                "ambiguous_bank",
                "ambiguous_age",
                "quarter",
                "unsupported_metric",
                "same_bank_metric_missing",
            ]
        )

        if mode == "metric_missing":
            q = f"Transactions in {state} in {month}"
            clar_q = "Do you want transaction count, total amount, average amount, or a rate metric?"
            logic = _logic(None, None, "COUNT", [], [_f_eq("sender_state", state), _f_eq("month", month)], None)
            rec = _record(
                q,
                "AGGREGATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(22, 52),
            )
        elif mode == "threshold_missing":
            q = f"Show {term} transactions by sender_bank in {month} 2024"
            clar_q = (
                f"'{term}' is subjective. Please provide an explicit amount threshold "
                "or range to define this segment."
            )
            logic = _logic("transaction id", None, "COUNT", ["sender_bank"], [_f_eq("month", month), _f_eq("year", 2024)], None)
            rec = _record(
                q,
                "SEGMENTATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(20, 48),
            )
        elif mode == "unsupported_col":
            q = f"Break down transactions by {bad_col} in {month}"
            clar_q = (
                f"The dataset does not include '{bad_col}'. Available dimensions include "
                "sender_state, sender_bank, merchant_category, age groups, device_type, and network_type."
            )
            logic = _logic(None, None, "COUNT", [], [_f_eq("month", month)], None)
            rec = _record(
                q,
                "SEGMENTATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(18, 45),
            )
        elif mode == "city_state":
            q = f"Total amount for transactions from {city} on {date} {month} 2024"
            clar_q = f"'{city}' is a city; the dataset is state-level. Did you mean '{mapped_state}'?"
            logic = _logic("amount (INR)", None, "SUM", [], [], None)
            rec = _record(
                q,
                "AGGREGATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(24, 52),
            )
        elif mode == "ambiguous_bank":
            q = f"Compare failure rate by bank in {month} 2024"
            clar_q = "Do you mean sender_bank or receiver_bank?"
            logic = _logic("transaction_status", "FAILED", "RATIO", [], [_f_eq("month", month), _f_eq("year", 2024)], None)
            rec = _record(
                q,
                "COMPARISON",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(20, 50),
            )
        elif mode == "ambiguous_age":
            q = f"What is the probability of transactions being flagged for review by age in {month} 2024?"
            clar_q = "Do you mean sender_age_group or receiver_age_group?"
            logic = _logic("fraud_flag", 1, "RATIO", [], [_f_eq("month", month), _f_eq("year", 2024)], None)
            rec = _record(
                q,
                "CORRELATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(20, 50),
            )
        elif mode == "quarter":
            q = "Which quarter had the highest transaction volume in 2024?"
            clar_q = "Quarter is unsupported directly. Please specify month range or ask month-wise for year 2024."
            logic = _logic("transaction id", None, "COUNT", [], [_f_eq("year", 2024)], None)
            rec = _record(
                q,
                "TREND",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(20, 48),
            )
        elif mode == "unsupported_metric":
            q = f"What is the 95th percentile of transaction amount in {state} for {month} 2024?"
            clar_q = "Percentile is unsupported. Use SUM, AVG, MEDIAN, COUNT, MAX, MIN, RATIO, or PERCENTAGE_OF_TOTAL."
            logic = _logic("amount (INR)", None, "MEDIAN", [], [_f_eq("sender_state", state), _f_eq("month", month), _f_eq("year", 2024)], None)
            rec = _record(
                q,
                "AGGREGATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(18, 45),
            )
        else:
            q = f"Same-bank transactions in {month} 2024"
            clar_q = "Do you want count, total amount, ratio, or percentage of total for same-bank transactions?"
            logic = _logic(
                "transaction id",
                None,
                "COUNT",
                [],
                [_f_col_eq("sender_bank", "receiver_bank"), _f_eq("month", month), _f_eq("year", 2024)],
                None,
            )
            rec = _record(
                q,
                "AGGREGATION",
                logic,
                clarification_needed=True,
                clarification_question=clar_q,
                confidence=rng.randint(22, 52),
            )

        _add_unique(out, seen, rec)

    return out


def build_dataset(seed: int = 20260302) -> List[Dict[str, Any]]:
    rng = random.Random(seed)

    # 1200 total
    count_examples = _gen_count_examples(rng, 220)
    amount_examples = _gen_amount_examples(rng, 220)
    rate_examples = _gen_rate_examples(rng, 300)
    temporal_examples = _gen_temporal_examples(rng, 220)
    clarification_examples = _gen_clarification_examples(rng, 240)

    all_examples = (
        count_examples
        + amount_examples
        + rate_examples
        + temporal_examples
        + clarification_examples
    )
    assert len(all_examples) == 1200, f"Expected 1200 examples, got {len(all_examples)}"
    rng.shuffle(all_examples)
    return all_examples


def write_splits(examples: List[Dict[str, Any]], out_dir: Path) -> None:
    train_n = int(len(examples) * 0.8)   # 960
    val_n = int(len(examples) * 0.1)     # 120
    test_n = len(examples) - train_n - val_n  # 120

    train = examples[:train_n]
    val = examples[train_n : train_n + val_n]
    test = examples[train_n + val_n :]

    assert len(train) == 960
    assert len(val) == 120
    assert len(test) == 120

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in [("train.jsonl", train), ("val.jsonl", val), ("test.jsonl", test)]:
        path = out_dir / name
        with path.open("w", encoding="utf-8") as f:
            for row in split:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "total": len(examples),
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "seed": 20260302,
    }
    (out_dir / "dataset_summary_v3.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    examples = build_dataset(seed=20260302)
    write_splits(examples, root)
    print("Generated dataset:")
    print("  total:", len(examples))
    print("  train:", 960)
    print("  val:  ", 120)
    print("  test: ", 120)


if __name__ == "__main__":
    main()
