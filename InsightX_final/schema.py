"""
schema.py — The Single Source of Truth
=======================================
Defines the global schema that governs the JSON output contract between the
Semantic Interpreter (Module 1) and the Pandas Execution Engine (Module 2).

All allowed enums and column names are defined here.  Column names match
the actual CSV headers exactly — no mapping layer needed.
"""

# ────────────────────────────────────────────────────────────────────────────
# Allowed Values  (derived from upi_transactions_2024.csv — 250 000 rows)
# ────────────────────────────────────────────────────────────────────────────

ALLOWED_INTENTS = [
    "AGGREGATION",
    "COMPARISON",
    "TREND",
    "SEGMENTATION",
    "CORRELATION",
    "ANOMALY_DETECTION",
]

ALLOWED_OPERATIONS = [
    "SUM",
    "AVG",
    "MEDIAN",
    "COUNT",
    "MAX",
    "MIN",
    "RATIO",
    "PERCENTAGE_OF_TOTAL",
]

ALLOWED_FILTER_OPERATORS = [
    "==",
    "!=",
    "COL_EQ",
    "COL_NEQ",
    ">",
    "<",
    ">=",
    "<=",
    "contains",
    "IN",
    "NOT_IN",
]

# Column names — match the actual CSV headers exactly.
ALLOWED_COLUMNS = [
    "transaction id",
    "timestamp",
    "date",
    "month",
    "year",
    "transaction type",
    "merchant_category",
    "amount (INR)",
    "transaction_status",
    "sender_age_group",
    "receiver_age_group",
    "sender_state",
    "sender_bank",
    "receiver_bank",
    "device_type",
    "network_type",
    "fraud_flag",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
]

# ────────────────────────────────────────────────────────────────────────────
# Known categorical values  (for LLM context & validation)
# ────────────────────────────────────────────────────────────────────────────
KNOWN_VALUES = {
    "date": list(range(1, 32)),
    "month": [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ],
    "year": [2024],
    "transaction type":  ["P2P", "P2M", "Bill Payment", "Recharge"],
    "merchant_category": [
        "Education", "Entertainment", "Food", "Fuel", "Grocery",
        "Healthcare", "Other", "Shopping", "Transport", "Utilities",
    ],
    "transaction_status": ["SUCCESS", "FAILED"],
    "sender_age_group":   ["18-25", "26-35", "36-45", "46-55", "56+"],
    "receiver_age_group": ["18-25", "26-35", "36-45", "46-55", "56+"],
    "sender_state": [
        "Andhra Pradesh", "Delhi", "Gujarat", "Karnataka", "Maharashtra",
        "Rajasthan", "Tamil Nadu", "Telangana", "Uttar Pradesh", "West Bengal",
    ],
    "sender_bank":   ["Axis", "HDFC", "ICICI", "IndusInd", "Kotak", "PNB", "SBI", "Yes Bank"],
    "receiver_bank": ["Axis", "HDFC", "ICICI", "IndusInd", "Kotak", "PNB", "SBI", "Yes Bank"],
    "device_type":  ["Android", "iOS", "Web"],
    "network_type": ["3G", "4G", "5G", "WiFi"],
    "fraud_flag":   [0, 1],
    "day_of_week":  ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "is_weekend":   [0, 1],
}

# ────────────────────────────────────────────────────────────────────────────
# The Master Schema Definition — passed to every LLM strategy
# ────────────────────────────────────────────────────────────────────────────
SCHEMA_DEFINITION = {
    "intent": {
        "type": "string",
        "allowed": ALLOWED_INTENTS,
        "description": "The analytical intent of the user query.",
    },
    "confidence_score": {
        "type": "integer",
        "range": [0, 100],
        "description": "How confident the model is in its interpretation (0-100).",
    },
    "clarification_needed": {
        "type": "boolean",
        "description": "True if the query is ambiguous and needs follow-up.",
    },
    "clarification_question": {
        "type": "string_or_null",
        "description": "A follow-up question for the user, or null.",
    },
    "logic": {
        "target_column": {
            "type": "string_or_null",
            "allowed": ALLOWED_COLUMNS,
            "description": "The primary column to analyse.",
        },
        "target_value": {
            "type": "any_or_null",
            "description": "An optional specific value to filter the target column on.",
        },
        "operation": {
            "type": "string",
            "allowed": ALLOWED_OPERATIONS,
            "description": "The aggregation / analytical operation.",
        },
        "group_by": {
            "type": "list_of_strings",
            "allowed_items": ALLOWED_COLUMNS,
            "description": "Columns to group the result by.",
        },
        "filters": {
            "type": "list_of_objects",
            "object_schema": {
                "column":   {"type": "string", "allowed": ALLOWED_COLUMNS},
                "operator": {"type": "string", "allowed": ALLOWED_FILTER_OPERATORS},
                "value":    {"type": "any"},
            },
            "description": "Zero or more filter conditions.",
        },
        "sort": {
            "type": "object_or_null",
            "object_schema": {
                "column": {"type": "string"},
                "order":  {"type": "string", "allowed": ["ASC", "DESC"]},
                "limit":  {"type": "integer_or_null"},
            },
            "description": "Optional sort directive with an optional row limit.",
        },
    },
    # Metadata — not part of the LLM output, but used by the Manager/Engine
    "_meta": {
        "known_values": KNOWN_VALUES,
    },
}
