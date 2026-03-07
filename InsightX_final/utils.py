"""
utils.py — Pure Helper Functions
=================================
Stateless utilities used by the Manager to clean, parse, and validate
LLM outputs.  Keeps the orchestrator lean.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from difflib import get_close_matches

from schema import (
    ALLOWED_COLUMNS,
    ALLOWED_FILTER_OPERATORS,
    ALLOWED_INTENTS,
    ALLOWED_OPERATIONS,
    KNOWN_VALUES,
)

# Month aliases used for timestamp filter normalization.
_MONTH_NAME_TO_MM: Dict[str, str] = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}


# ────────────────────────────────────────────────────────────────────────────
# 1.  Clean raw LLM text  (strip markdown fences, leading/trailing noise)
# ────────────────────────────────────────────────────────────────────────────

def clean_llm_output(raw_text: str) -> str:
    """
    Remove markdown code fences (```json … ```) and any stray whitespace
    so that only the JSON body remains.

    When the LLM emits duplicate / concatenated JSON objects, this
    extracts only the **first** complete balanced ``{ … }`` block.
    """
    text = raw_text.strip()

    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    # ── Extract the FIRST balanced { … } block ──────────────────────────
    # The old regex `\{.*\}` with DOTALL greedily matched from the first
    # '{' to the LAST '}', capturing duplicate / malformed tail output.
    start = text.find("{")
    if start != -1:
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_string:
                escape = True
                continue
            if ch == '"' and not escape:
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    text = text[start : i + 1]
                    break

    return text.strip()


# ────────────────────────────────────────────────────────────────────────────
# 2.  Safe JSON parsing
# ────────────────────────────────────────────────────────────────────────────

def parse_json_safely(text: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Try to parse *text* as JSON.

    Returns
    -------
    (parsed_dict, None)          on success
    (None, error_message_string) on failure
    """
    try:
        data = json.loads(text)
        if not isinstance(data, dict):
            return None, "Parsed JSON is not a dictionary."
        return data, None
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"


# ────────────────────────────────────────────────────────────────────────────
# 3.  Normalize LLM output  (auto-fix common quirks before validation)
# ────────────────────────────────────────────────────────────────────────────

def _fuzzy_column(name: str) -> Optional[str]:
    """Return the closest ALLOWED_COLUMNS match for *name*, or None.
    
    First checks a hand-curated alias map for common LLM hallucinations,
    then falls back to difflib fuzzy matching.
    """
    if name in ALLOWED_COLUMNS:
        return name

    # Common hallucinated column names → correct column
    _COLUMN_ALIASES: Dict[str, str] = {
        "receiver_state":    "sender_state",
        "state":             "sender_state",
        "sender_name":       "sender_state",
        "receiver_name":     "sender_state",
        "bank":              "sender_bank",
        "amount":            "amount (INR)",
        "amount_inr":        "amount (INR)",
        "amount_INR":        "amount (INR)",
        "category":          "merchant_category",
        "type":              "transaction type",
        "transaction_type":  "transaction type",
        "transaction_id":    "transaction id",
        "status":            "transaction_status",
        "age_group":         "sender_age_group",
        "age":               "sender_age_group",
        "fraud":             "fraud_flag",
        "weekend":           "is_weekend",
        "hour":              "hour_of_day",
        "day":               "day_of_week",
    }
    if name in _COLUMN_ALIASES:
        return _COLUMN_ALIASES[name]

    matches = get_close_matches(name, ALLOWED_COLUMNS, n=1, cutoff=0.6)
    return matches[0] if matches else None


# ── Age bucket definitions (hard-coded to match KNOWN_VALUES) ────────────
_AGE_BUCKETS = [
    (18, 25, "18-25"),
    (26, 35, "26-35"),
    (36, 45, "36-45"),
    (46, 55, "46-55"),
    (56, 120, "56+"),
]


def _age_to_bucket(value: Any) -> Optional[str]:
    """Convert a raw numeric age (e.g. 30) to the correct age-group bucket."""
    try:
        age = int(value)
    except (TypeError, ValueError):
        return None
    for lo, hi, label in _AGE_BUCKETS:
        if lo <= age <= hi:
            return label
    return None


def _fuzzy_value(column: str, value: Any) -> Optional[Any]:
    """Try to match *value* to a known value for *column*.

    Handles:
    - Exact match (pass-through)
    - Case-insensitive match:  "food" → "Food", "success" → "SUCCESS"
    - Fuzzy string match (difflib, cutoff=0.7)

    Returns the corrected value, or None if nothing matches.
    """
    known = KNOWN_VALUES.get(column)
    if known is None:
        return None  # column has no enum constraint (e.g. hour_of_day)
    str_val = str(value)
    # Exact
    if str_val in [str(v) for v in known]:
        for v in known:
            if str(v) == str_val:
                return v
    # Case-insensitive
    lower_val = str_val.lower()
    for v in known:
        if str(v).lower() == lower_val:
            return v
    # Fuzzy string match
    str_known = [str(v) for v in known]
    matches = get_close_matches(str_val, str_known, n=1, cutoff=0.7)
    if matches:
        # Return in original type
        for v in known:
            if str(v) == matches[0]:
                return v
    return None


# ── City-to-state / common geographic aliases ─────────────────────────
_CITY_TO_STATE: Dict[str, str] = {
    "mumbai": "Maharashtra", "pune": "Maharashtra", "nagpur": "Maharashtra",
    "bangalore": "Karnataka", "bengaluru": "Karnataka", "mysore": "Karnataka",
    "chennai": "Tamil Nadu", "coimbatore": "Tamil Nadu", "madurai": "Tamil Nadu",
    "hyderabad": "Telangana", "secunderabad": "Telangana",
    "kolkata": "West Bengal", "siliguri": "West Bengal",
    "ahmedabad": "Gujarat", "surat": "Gujarat", "vadodara": "Gujarat",
    "jaipur": "Rajasthan", "udaipur": "Rajasthan", "jodhpur": "Rajasthan",
    "lucknow": "Uttar Pradesh", "noida": "Uttar Pradesh", "agra": "Uttar Pradesh",
    "new delhi": "Delhi", "delhi ncr": "Delhi",
    "vizag": "Andhra Pradesh", "visakhapatnam": "Andhra Pradesh",
    "vijayawada": "Andhra Pradesh",
}


def _value_is_grounded(value: Any, user_query: str) -> bool:
    """Check whether *value* (or a recognisable form of it) appears in the
    user’s original query text.

    Returns True if grounded, False if the LLM likely assumed / mapped it.
    """
    if value is None:
        return True  # nothing to check
    q_lower = user_query.lower()
    val_lower = str(value).lower()

    # Direct / substring match
    if val_lower in q_lower:
        return True
    # Check each word of the value (e.g. "West Bengal" → "bengal")
    for word in val_lower.split():
        if len(word) >= 3 and word in q_lower:
            return True
    # Check numeric form inside age buckets  e.g. user says "30", LLM says "26-35"
    # → "30" is NOT in "26-35", so not grounded → good, we want to flag it.
    return False


_TOKEN_RE = re.compile(r"[a-z0-9]+")
_AMOUNT_INTENT_RE = re.compile(
    r"\b(volume|amount|spend|spent|value)\b",
    re.IGNORECASE,
)
_COUNT_INTENT_RE = re.compile(
    r"\b(count|number|how many|frequency|most common)\b",
    re.IGNORECASE,
)
_RATIO_INTENT_RE = re.compile(
    r"\b(ratio|rate|fraction|proportion|share)\b",
    re.IGNORECASE,
)
_PERCENT_INTENT_RE = re.compile(
    r"(?:\bpercent(?:age)?\b|%)",
    re.IGNORECASE,
)
_COMPARE_INTENT_RE = re.compile(
    r"\b(compare|compared|versus|vs|between)\b",
    re.IGNORECASE,
)
_MONTH_WORD_RE = re.compile(
    r"\b("
    + "|".join(
        sorted({re.escape(m) for m in _MONTH_NAME_TO_MM.keys()}, key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)


def _normalize_token(token: str) -> str:
    """Light stemming so lexical variants match (fail/failure/failed)."""
    t = token.lower()
    if not t or t.isdigit():
        return t
    for suffix in ("ures", "ure", "ings", "ing", "ied", "ies", "ed", "es", "s"):
        if len(t) > len(suffix) + 2 and t.endswith(suffix):
            if suffix == "ies":
                return t[: -len(suffix)] + "y"
            return t[: -len(suffix)]
    return t


def _query_has_time_signal(user_query: str) -> bool:
    """Return True when query text clearly contains month/day/year cues."""
    q = user_query.lower()
    if _MONTH_WORD_RE.search(q):
        return True
    if re.search(r"\b(19|20)\d{2}\b", q):
        return True
    if re.search(r"\b\d{1,2}[-/]\d{1,2}([-/]\d{2,4})?\b", q):
        return True
    return False


def _value_is_grounded_fuzzy(
    value: Any,
    user_query: str,
    column: Optional[str] = None,
    operator: Optional[str] = None,
) -> bool:
    """Generic grounding check with lexical fallback (no per-case hardcoding)."""
    if value is None:
        return True

    q_lower = user_query.lower()
    sval = str(value).strip().lower()

    # Deterministic event-value grounding for known event columns.
    if column == "fraud_flag":
        if sval in ("1", "1.0", "true") and re.search(
            r"\b(fraud|fraudulent|flagged|suspicious|scam)\b", q_lower
        ):
            return True
        if sval in ("0", "0.0", "false") and re.search(
            r"\b(non[- ]?fraud|not fraud|unflagged|clean)\b", q_lower
        ):
            return True
    if column == "transaction_status":
        if sval == "failed" and re.search(r"\b(fail|failed|failure|declined)\b", q_lower):
            return True
        if sval == "success" and re.search(
            r"\b(success|successful|succeeded)\b", q_lower
        ):
            return True
    if column == "is_weekend":
        if sval in ("1", "1.0", "true") and re.search(r"\bweekend(s)?\b", q_lower):
            return True
        if sval in ("0", "0.0", "false") and re.search(r"\bweekday(s)?\b", q_lower):
            return True

    # Timestamp contains values are normalized (e.g. -05-, 05-2024); use query cues.
    if column == "timestamp" and operator == "contains" and _query_has_time_signal(user_query):
        return True

    if _value_is_grounded(value, user_query):
        return True

    sval = str(value).strip()

    # Exact numeric mention in query text
    if re.fullmatch(r"-?\d+(?:\.\d+)?", sval):
        if re.search(rf"(?<!\d){re.escape(sval)}(?!\d)", q_lower):
            return True
        # Numeric grounding with punctuation tolerance:
        # "4000" should match "4,000" in user text.
        try:
            target_num = float(sval.replace(",", ""))
            for tok in re.findall(r"\d[\d,]*(?:\.\d+)?", q_lower):
                try:
                    q_num = float(tok.replace(",", ""))
                except ValueError:
                    continue
                if abs(q_num - target_num) < 1e-9:
                    return True
        except ValueError:
            pass

    query_stems = {_normalize_token(tok) for tok in _TOKEN_RE.findall(q_lower)}
    for tok in _TOKEN_RE.findall(sval.lower()):
        if len(tok) >= 3 and _normalize_token(tok) in query_stems:
            return True
    return False


def _column_is_grounded_in_query(column: str, user_query: str) -> bool:
    """Check whether a column is grounded by name or by mentioned known values."""
    if _value_is_grounded_fuzzy(column, user_query):
        return True
    spaced = column.replace("_", " ")
    if spaced != column and _value_is_grounded_fuzzy(spaced, user_query):
        return True
    if column == "timestamp" and _query_has_time_signal(user_query):
        return True

    known = KNOWN_VALUES.get(column)
    if known is not None:
        for kv in known:
            if _value_is_grounded_fuzzy(kv, user_query, column=column):
                return True
    return False


def find_ungrounded_logic_items(
    data: Dict[str, Any],
    user_query: str,
    is_reply: bool = False,
) -> List[str]:
    """
    Return a compact list of logic items that are not grounded in user_query.

    This is intentionally generic: it checks target/group_by/filters uniformly
    and does not encode question-specific rules.
    """
    if is_reply or not user_query or not isinstance(data, dict):
        return []

    logic = data.get("logic")
    if not isinstance(logic, dict):
        return []

    issues: List[str] = []
    seen: set[str] = set()

    def _add(issue: str) -> None:
        if issue and issue not in seen:
            seen.add(issue)
            issues.append(issue)

    target_col = logic.get("target_column")
    target_val = logic.get("target_value")
    op = str(logic.get("operation") or "").upper()
    query_has_amount = bool(_AMOUNT_INTENT_RE.search(user_query))
    query_has_count = bool(_COUNT_INTENT_RE.search(user_query))
    query_has_ratio = bool(_RATIO_INTENT_RE.search(user_query))
    query_has_percent = bool(_PERCENT_INTENT_RE.search(user_query))

    if query_has_percent and op != "PERCENTAGE_OF_TOTAL":
        _add(f"operation={op} not grounded by percentage wording")
    elif query_has_ratio and op not in ("RATIO", "PERCENTAGE_OF_TOTAL"):
        _add(f"operation={op} not grounded by ratio/rate wording")

    if query_has_count and not query_has_amount and op in ("SUM", "AVG", "MEDIAN", "MAX", "MIN"):
        _add(f"operation={op} not grounded by count wording")

    target_col_grounded = False
    if isinstance(target_col, str) and target_col:
        target_col_grounded = _column_is_grounded_in_query(target_col, user_query)
        # "transaction volume"/"total value"/"amount spent" commonly imply
        # monetary aggregation even when "amount (INR)" is not literal text.
        if (
            not target_col_grounded
            and target_col == "amount (INR)"
            and target_val is None
            and op in ("SUM", "AVG", "MEDIAN", "MAX", "MIN")
            and query_has_amount
        ):
            target_col_grounded = True

        # Generic metric-grounding guard:
        # amount-based operations must be supported by explicit amount/value
        # language in the user query. If not, force LLM correction retry.
        if (
            target_col == "amount (INR)"
            and op in ("SUM", "AVG", "MEDIAN", "MAX", "MIN")
            and not query_has_amount
        ):
            _add("target_column=amount (INR) not grounded by query metric language")

    if isinstance(target_col, str) and target_col:
        # Relaxation: target column is often inferred from question semantics.
        # Only enforce strict grounding when a concrete target_value is present.
        if target_val is not None and not target_col_grounded:
            if target_val is None or not _value_is_grounded_fuzzy(
                target_val, user_query, column=target_col
            ):
                _add(f"target_column={target_col}")

    if target_val is not None:
        if isinstance(target_val, list):
            bad = [
                v for v in target_val
                if not _value_is_grounded_fuzzy(v, user_query, column=target_col)
            ]
            if bad:
                _add(f"target_value={bad}")
        elif not _value_is_grounded_fuzzy(target_val, user_query, column=target_col):
            _add(f"target_value={target_val}")

    group_by = logic.get("group_by")
    if isinstance(group_by, list):
        for col in group_by:
            if isinstance(col, str) and col and not _column_is_grounded_in_query(col, user_query):
                _add(f"group_by={col}")

    filters = logic.get("filters")
    eq_values_by_col: Dict[str, set[str]] = {}
    if isinstance(filters, list):
        for f in filters:
            if not isinstance(f, dict):
                continue
            col = f.get("column")
            op = f.get("operator")
            val = f.get("value")

            if isinstance(col, str) and col:
                if not _column_is_grounded_in_query(col, user_query):
                    if not _value_is_grounded_fuzzy(val, user_query, column=col, operator=op):
                        _add(f"filter.column={col}")
                if op == "==" and isinstance(group_by, list) and col in group_by:
                    _add(f"filter on grouped column '{col}' constrains comparison")

            if op in ("COL_EQ", "COL_NEQ"):
                if isinstance(val, str) and not _column_is_grounded_in_query(val, user_query):
                    _add(f"filter.value_column={val}")
                continue

            if op in ("IN", "NOT_IN") and isinstance(val, list):
                bad_vals = [
                    v for v in val
                    if not _value_is_grounded_fuzzy(v, user_query, column=col, operator=op)
                ]
                if bad_vals:
                    _add(f"filter.value={bad_vals} for {col}")
                continue

            if val is not None and not _value_is_grounded_fuzzy(
                val, user_query, column=col, operator=op
            ):
                _add(f"filter.value={val} for {col}")

            if op == "==" and isinstance(col, str) and col and val is not None:
                eq_values_by_col.setdefault(col, set()).add(str(val))
                known_vals = KNOWN_VALUES.get(col)
                if isinstance(known_vals, list):
                    for kv in known_vals:
                        if str(kv) == str(val):
                            continue
                        if _value_is_grounded_fuzzy(kv, user_query, column=col, operator=op):
                            _add(
                                f"filter.value={val} for {col} excludes other query-mentioned values"
                            )
                            break

    for col, vals in eq_values_by_col.items():
        if len(vals) > 1:
            _add(f"conflicting equality filters on {col}")

    return issues


def _resolve_column_by_value(value: Any) -> Optional[str]:
    """Look up *value* in KNOWN_VALUES and return the column it belongs to.

    E.g. "Maharashtra" → "sender_state", "Grocery" → "merchant_category".
    This is the smartest resolver: instead of guessing the column from
    the column *name* the LLM used, it checks where the actual *value*
    appears in the dataset schema.
    """
    if value is None:
        return None
    str_val = str(value)
    for col, vals in KNOWN_VALUES.items():
        # Match against string representations for robustness
        if str_val in [str(v) for v in vals]:
            return col
    # Case-insensitive fallback
    lower_val = str_val.lower()
    for col, vals in KNOWN_VALUES.items():
        if lower_val in [str(v).lower() for v in vals]:
            return col
    return None


def _normalize_timestamp_contains_value(value: Any) -> Tuple[Optional[str], Optional[str]]:
    """
    Verify and normalize timestamp `contains` filter values.

    Accepted normalized formats:
    - YYYY
    - MM-YYYY
    - DD-MM-YYYY
    - -MM-   (month token)
    - DD-    (day token)
    """
    if value is None:
        return None, "timestamp contains filter value cannot be null."

    raw = str(value).strip()
    if not raw:
        return None, "timestamp contains filter value cannot be empty."

    s = raw.replace("/", "-")
    low = s.lower()

    # Month name only -> month token
    if low in _MONTH_NAME_TO_MM:
        return f"-{_MONTH_NAME_TO_MM[low]}-", None

    # Month + year text
    m = re.fullmatch(r"([A-Za-z]+)\s+(\d{4})", s)
    if m:
        mm = _MONTH_NAME_TO_MM.get(m.group(1).lower())
        if mm:
            return f"{mm}-{m.group(2)}", None
    m = re.fullmatch(r"(\d{4})\s+([A-Za-z]+)", s)
    if m:
        mm = _MONTH_NAME_TO_MM.get(m.group(2).lower())
        if mm:
            return f"{mm}-{m.group(1)}", None

    # Day + month + year text
    m = re.fullmatch(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", s)
    if m:
        dd = int(m.group(1))
        mm = _MONTH_NAME_TO_MM.get(m.group(2).lower())
        yyyy = m.group(3)
        if mm and 1 <= dd <= 31:
            return f"{dd:02d}-{mm}-{yyyy}", None
    # Year (allow leading dash variant like "-2024")
    m = re.fullmatch(r"-?(\d{4})", s)
    if m:
        return m.group(1), None

    # Month-only token
    if re.fullmatch(r"-(0[1-9]|1[0-2])-", s):
        return s, None

    # Day-only token variants: DD-, -DD, -DD-
    m = re.fullmatch(r"(0[1-9]|[12]\d|3[01])-", s)
    if m:
        return f"{m.group(1)}-", None
    m = re.fullmatch(r"-(0[1-9]|[12]\d|3[01])-?", s)
    if m:
        return f"{m.group(1)}-", None

    # Month-year variants: -MM-YYYY / MM-YYYY
    m = re.fullmatch(r"-?(0[1-9]|1[0-2])-(\d{4})", s)
    if m:
        mm, yyyy = m.group(1), m.group(2)
        return f"{mm}-{yyyy}", None

    # Year-month -> month-year
    m = re.fullmatch(r"(\d{4})-(0[1-9]|1[0-2])", s)
    if m:
        yyyy, mm = m.group(1), m.group(2)
        return f"{mm}-{yyyy}", None

    # Full date already in DD-MM-YYYY
    m = re.fullmatch(r"(0[1-9]|[12]\d|3[01])-(0[1-9]|1[0-2])-(\d{4})", s)
    if m:
        return s, None

    # Full date: YYYY-MM-DD -> DD-MM-YYYY
    m = re.fullmatch(r"(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", s)
    if m:
        yyyy, mm, dd = m.group(1), m.group(2), m.group(3)
        return f"{dd}-{mm}-{yyyy}", None

    return (
        None,
        f"timestamp contains value '{raw}' has invalid format. "
        "Use one of: YYYY, MM-YYYY, DD-MM-YYYY, -MM-, or DD-.",
    )


def _extract_column_comparison_from_query(
    user_query: str,
) -> Optional[Tuple[str, str, str]]:
    """Infer direct column-to-column equality/inequality from query text."""
    if not user_query:
        return None

    q = user_query.lower()

    def _aliases(col: str) -> List[str]:
        base = col.lower()
        return [base, base.replace(" ", "_"), base.replace("_", " ")]

    found: List[Tuple[int, str, int]] = []  # (start, col, alias_len)
    for col in ALLOWED_COLUMNS:
        best_match: Optional[Tuple[int, int]] = None
        for alias in _aliases(col):
            m = re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q)
            if not m:
                continue
            if best_match is None or m.start() < best_match[0]:
                best_match = (m.start(), len(alias))
        if best_match is not None:
            found.append((best_match[0], col, best_match[1]))

    if len(found) < 2:
        return None

    found.sort(key=lambda x: x[0])
    for i in range(len(found)):
        for j in range(i + 1, len(found)):
            p1, c1, a1 = found[i]
            p2, c2, a2 = found[j]
            if c1 == c2:
                continue
            if (p2 - p1) > 160:
                break

            span_start = p1
            span_end = p2 + a2 + 40
            span = q[span_start:span_end]

            if re.search(r"\b(not\s+equal|different\s+from|not\s+same\s+as)\b", span):
                return c1, c2, "COL_NEQ"
            if re.search(r"\b(same\s+as|equal\s+to|equals?|same)\b", span):
                return c1, c2, "COL_EQ"

    return None


def normalize_llm_output(
    data: Dict[str, Any],
    user_query: str = "",
    is_reply: bool = False,
) -> Dict[str, Any]:
    """
    Auto-fix **mechanical** LLM output quirks **in place** so that minor
    formatting issues don't cause hard validation errors.

    Semantic understanding (vague terms, subjective words, missing
    operations, unmappable concepts) is handled by the LLM itself via
    its system prompt — NOT here.

    Parameters
    ----------
    data : dict
        The parsed JSON from the LLM.
    user_query : str, optional
        The original user query text (first message, NOT the reply).
        Used for grounding checks on filter values.
    is_reply : bool
        True when this call is processing a follow-up reply.  In that
        case, grounding / assumption checks are skipped because the user
        has already been warned and is actively confirming.

    Mechanical fixes applied:
    - intent / operation wrapped in a list → unwrap to string
    - confidence_score as string → cast to int
    - clarification_needed as string → cast to bool
    - column names close but not exact → fuzzy-match to nearest allowed column
    - filter values not in KNOWN_VALUES → fuzzy-fix case or flag
    - raw numeric age → map to bucket (ask on first turn, silent on reply)
    - city name → state mapping check (flag ungrounded state values)
    """
    # ── Unwrap single-element lists ──────────────────────────────────────
    for key in ("intent", "operation"):
        val = data.get(key)
        if isinstance(val, list) and len(val) == 1:
            data[key] = val[0]

    # ── Same for nested logic keys ───────────────────────────────────────
    logic = data.get("logic")
    if isinstance(logic, dict):
        for key in ("operation", "target_column"):
            val = logic.get(key)
            if isinstance(val, list) and len(val) == 1:
                logic[key] = val[0]

        # ── Fuzzy-fix column names ───────────────────────────────────────
        tc = logic.get("target_column")
        if isinstance(tc, str) and tc not in ALLOWED_COLUMNS:
            fixed = _fuzzy_column(tc)
            if fixed:
                logic["target_column"] = fixed

        gb = logic.get("group_by")
        if isinstance(gb, list):
            logic["group_by"] = [
                _fuzzy_column(c) or c for c in gb
            ]

        # Generic operation correction from query metric wording.
        op_raw = str(logic.get("operation") or "").upper()
        has_amount = bool(_AMOUNT_INTENT_RE.search(user_query))
        has_count = bool(_COUNT_INTENT_RE.search(user_query))
        has_ratio = bool(_RATIO_INTENT_RE.search(user_query))
        has_percent = bool(_PERCENT_INTENT_RE.search(user_query))
        if has_percent and op_raw != "PERCENTAGE_OF_TOTAL":
            logic["operation"] = "PERCENTAGE_OF_TOTAL"
            op_raw = "PERCENTAGE_OF_TOTAL"
        elif has_ratio and op_raw not in ("RATIO", "PERCENTAGE_OF_TOTAL"):
            logic["operation"] = "RATIO"
            op_raw = "RATIO"
        elif has_count and not has_amount and op_raw in ("SUM", "AVG", "MEDIAN", "MAX", "MIN"):
            logic["operation"] = "COUNT"
            op_raw = "COUNT"

        # If query explicitly compares multiple known values, ensure the
        # corresponding categorical column is available in group_by.
        gb = logic.get("group_by")
        if isinstance(gb, list) and _COMPARE_INTENT_RE.search(user_query):
            for col, known_vals in KNOWN_VALUES.items():
                if col in gb:
                    continue
                mentioned = [
                    v
                    for v in known_vals
                    if _value_is_grounded_fuzzy(v, user_query, column=col)
                ]
                if len(mentioned) >= 2:
                    gb.append(col)
            logic["group_by"] = gb

        # Accumulate clarification reasons when filter values look wrong
        _clar_reasons: List[str] = []

        filters = logic.get("filters")
        if isinstance(filters, list):
            for f in filters:
                if isinstance(f, dict):
                    fcol = f.get("column")
                    if isinstance(fcol, str) and fcol not in ALLOWED_COLUMNS:
                        # 1st priority: resolve by the filter VALUE
                        #   e.g. value="Maharashtra" → column="sender_state"
                        val_col = _resolve_column_by_value(f.get("value"))
                        if val_col:
                            f["column"] = val_col
                        else:
                            # 2nd priority: alias / fuzzy match on column name
                            fixed = _fuzzy_column(fcol)
                            if fixed:
                                f["column"] = fixed

                    resolved_col = f.get("column")
                    fval = f.get("value")
                    fop = f.get("operator")

                    # Column-name values with equality ops should use
                    # column-comparison operators.
                    if (
                        fop in ("==", "!=")
                        and isinstance(fval, str)
                        and fval in ALLOWED_COLUMNS
                    ):
                        f["operator"] = "COL_EQ" if fop == "==" else "COL_NEQ"
                        fop = f["operator"]

                    # If query mentions multiple known values for the same
                    # column, expand a single equality filter into IN.
                    if (
                        resolved_col
                        and fop == "=="
                        and fval is not None
                    ):
                        known_for_col = KNOWN_VALUES.get(resolved_col)
                        if isinstance(known_for_col, list):
                            mentioned_vals = [
                                kv
                                for kv in known_for_col
                                if _value_is_grounded_fuzzy(kv, user_query, column=resolved_col)
                            ]
                            if (
                                len(mentioned_vals) >= 2
                                and any(str(v) == str(fval) for v in mentioned_vals)
                            ):
                                f["operator"] = "IN"
                                f["value"] = mentioned_vals
                                fop = "IN"
                                fval = mentioned_vals

                    if resolved_col == "timestamp" and fop == "contains":
                        normalized_ts, ts_err = _normalize_timestamp_contains_value(fval)
                        if ts_err:
                            # Recover placeholder year tokens like "-YYYY"/"YYYY"
                            # when a concrete year is present in the user query.
                            if (
                                isinstance(fval, str)
                                and re.fullmatch(r"-?[Yy]{4}-?", fval.strip())
                                and user_query
                            ):
                                ym = re.search(r"\b(19|20)\d{2}\b", user_query)
                                if ym:
                                    f["value"] = ym.group(0)
                                    continue
                            _clar_reasons.append(ts_err)
                        else:
                            f["value"] = normalized_ts
                        continue

                    # ── Age columns: ask for clarification instead of
                    #    silently mapping 30 → "26-35" ────────────────
                    if resolved_col in ("sender_age_group", "receiver_age_group"):
                        # Case A: LLM sent a raw number (e.g. 30)
                        bucket = _age_to_bucket(fval)
                        if bucket is not None and not is_reply:
                            who = "sender" if "sender" in resolved_col else "receiver"
                            _clar_reasons.append(
                                f"The dataset stores {who} ages as buckets, "
                                f"not exact ages.  Age {fval} falls in the "
                                f"'{bucket}' group — did you mean that?"
                            )
                            f["value"] = bucket
                            continue  # skip generic validation
                        elif bucket is not None and is_reply:
                            # On reply, silently accept the mapping
                            f["value"] = bucket
                            continue

                        # Case B: LLM sent a valid bucket (e.g. "18-25")
                        #   but user said a raw age (e.g. "17") → assumption
                        if (
                            not is_reply
                            and user_query
                            and isinstance(fval, str)
                            and fval in [str(v) for v in KNOWN_VALUES.get(resolved_col, [])]
                            and not _value_is_grounded(fval, user_query)
                        ):
                            who = "sender" if "sender" in resolved_col else "receiver"
                            _clar_reasons.append(
                                f"You didn't explicitly mention the '{fval}' age group.  "
                                f"The dataset uses {who} age buckets: "
                                f"{KNOWN_VALUES[resolved_col]}.  "
                                f"Which bucket did you mean?"
                            )
                            continue  # keep the value but ask

                    # ── State columns: detect city→state assumptions ─────
                    if (
                        not is_reply
                        and resolved_col in ("sender_state",)
                        and user_query
                        and isinstance(fval, str)
                        and fval in [str(v) for v in KNOWN_VALUES.get(resolved_col, [])]
                        and not _value_is_grounded(fval, user_query)
                    ):
                        # Check if the user typed a city name instead
                        q_lower = user_query.lower()
                        city_match = None
                        for city, state in _CITY_TO_STATE.items():
                            if city in q_lower and state == fval:
                                city_match = city
                                break
                        if city_match:
                            _clar_reasons.append(
                                f"'{city_match.title()}' is a city — the dataset "
                                f"only has state-level data.  Did you mean "
                                f"'{fval}' (the state)?"
                            )
                        else:
                            _clar_reasons.append(
                                f"You said something that was mapped to "
                                f"'{fval}' for '{resolved_col}'.  "
                                f"Is that correct?"
                            )
                        continue  # keep value but clarify

                    # ── Generic: ensure filter value is in KNOWN_VALUES ──
                    if (
                        resolved_col
                        and fval is not None
                        and fop not in ("COL_EQ", "COL_NEQ")
                    ):
                        known = KNOWN_VALUES.get(resolved_col)
                        if known is not None:
                            # Column has an enum — value MUST be in it
                            # IN / NOT_IN can pass a list; validate each
                            if fop in ("IN", "NOT_IN") and isinstance(fval, list):
                                corrected_list = []
                                bad_values = []
                                for item in fval:
                                    corrected = _fuzzy_value(resolved_col, item)
                                    if corrected is not None:
                                        corrected_list.append(corrected)
                                    else:
                                        bad_values.append(item)
                                if bad_values:
                                    allowed_str = ", ".join(str(v) for v in known)
                                    _clar_reasons.append(
                                        f"{bad_values} contain invalid values for "
                                        f"'{resolved_col}'. Allowed: [{allowed_str}]"
                                    )
                                else:
                                    f["value"] = corrected_list
                            else:
                                corrected = _fuzzy_value(resolved_col, fval)
                                if corrected is not None:
                                    f["value"] = corrected  # silent case fix
                                else:
                                    allowed_str = ", ".join(str(v) for v in known)
                                    _clar_reasons.append(
                                        f"'{fval}' is not a valid value for "
                                        f"'{resolved_col}'.  "
                                        f"Allowed values: [{allowed_str}]"
                                    )

        # ── If any value issues found, flag for clarification ────────────
        # If query states a column-to-column comparison, enforce COL_EQ/COL_NEQ.
        if isinstance(filters, list):
            col_cmp = _extract_column_comparison_from_query(user_query)
            if col_cmp is not None:
                left_col, right_col, cmp_op = col_cmp
                cleaned_filters = []
                for f in filters:
                    if (
                        isinstance(f, dict)
                        and f.get("operator") == "=="
                        and f.get("value") is None
                        and f.get("column") in (left_col, right_col)
                    ):
                        continue
                    cleaned_filters.append(f)

                has_cmp = any(
                    isinstance(f, dict)
                    and f.get("column") == left_col
                    and f.get("operator") == cmp_op
                    and f.get("value") == right_col
                    for f in cleaned_filters
                )
                if not has_cmp:
                    cleaned_filters.append(
                        {"column": left_col, "operator": cmp_op, "value": right_col}
                    )
                filters = cleaned_filters
                logic["filters"] = cleaned_filters

        # Merge duplicate equality filters on the same column into IN.
        # Example:
        #   status == SUCCESS AND status == FAILED
        # becomes:
        #   status IN [SUCCESS, FAILED]
        if isinstance(filters, list):
            eq_values: Dict[str, List[Any]] = {}
            for f in filters:
                if not isinstance(f, dict):
                    continue
                if f.get("operator") != "==":
                    continue
                col = f.get("column")
                val = f.get("value")
                if isinstance(col, str) and col and val is not None:
                    eq_values.setdefault(col, []).append(val)

            for col, vals in eq_values.items():
                unique_vals: List[Any] = []
                seen_vals: set[str] = set()
                for v in vals:
                    marker = str(v)
                    if marker not in seen_vals:
                        seen_vals.add(marker)
                        unique_vals.append(v)
                if len(unique_vals) <= 1:
                    continue

                merged_filters = []
                for f in filters:
                    if (
                        isinstance(f, dict)
                        and f.get("column") == col
                        and f.get("operator") == "=="
                    ):
                        continue
                    merged_filters.append(f)
                merged_filters.append(
                    {"column": col, "operator": "IN", "value": unique_vals}
                )
                filters = merged_filters
                logic["filters"] = merged_filters

        # Drop exact duplicate filters.
        if isinstance(filters, list):
            deduped: List[Dict[str, Any]] = []
            seen_filters: set[Tuple[str, str, str]] = set()
            for f in filters:
                if not isinstance(f, dict):
                    continue
                key = (
                    str(f.get("column")),
                    str(f.get("operator")),
                    json.dumps(f.get("value"), sort_keys=True, default=str),
                )
                if key in seen_filters:
                    continue
                seen_filters.add(key)
                deduped.append(f)
            filters = deduped
            logic["filters"] = deduped

        # If an inequality/list filter already constrains target_column,
        # keep target_value null for non-rate ops to avoid conflicting
        # conditions like amount>4000 AND amount==4000.
        tcol = logic.get("target_column")
        top = str(logic.get("operation") or "").upper()
        if (
            isinstance(tcol, str)
            and logic.get("target_value") is not None
            and isinstance(filters, list)
            and top not in ("RATIO", "PERCENTAGE_OF_TOTAL")
        ):
            conflicting_ops = {">", "<", ">=", "<=", "contains", "IN", "NOT_IN"}
            for f in filters:
                if (
                    isinstance(f, dict)
                    and f.get("column") == tcol
                    and f.get("operator") in conflicting_ops
                ):
                    logic["target_value"] = None
                    break

        if _clar_reasons:
            data["clarification_needed"] = True
            # Lower confidence to ensure the gatekeeper routes it
            if isinstance(data.get("confidence_score"), (int, float)):
                data["confidence_score"] = min(data["confidence_score"], 50)
            existing_q = data.get("clarification_question") or ""
            joiner = "  Also: " if existing_q else ""
            data["clarification_question"] = (
                existing_q + joiner + "  ".join(_clar_reasons)
            )

    # ── confidence_score as string → int ─────────────────────────────────
    score = data.get("confidence_score")
    if isinstance(score, str):
        try:
            data["confidence_score"] = int(score)
        except ValueError:
            pass

    # ── clarification_needed as string → bool ────────────────────────────
    clar = data.get("clarification_needed")
    if isinstance(clar, str):
        data["clarification_needed"] = clar.lower() in ("true", "1", "yes")

    return data


# ────────────────────────────────────────────────────────────────────────────
# 4.  Schema-level validation
# ────────────────────────────────────────────────────────────────────────────

def validate_schema_output(data: Dict[str, Any]) -> List[str]:
    """
    Validate a parsed LLM dict against the InsightX schema rules.

    Returns a list of human-readable error strings.  An empty list means
    the output is valid.
    """
    errors: List[str] = []

    # ── Top-level required keys ──────────────────────────────────────────
    required_top = ["intent", "confidence_score", "clarification_needed", "logic"]
    for key in required_top:
        if key not in data:
            errors.append(f"Missing required top-level key: '{key}'")

    # ── intent ───────────────────────────────────────────────────────────
    intent = data.get("intent")
    if intent is not None and intent not in ALLOWED_INTENTS:
        errors.append(
            f"Invalid intent '{intent}'. Allowed: {ALLOWED_INTENTS}"
        )

    # ── confidence_score ─────────────────────────────────────────────────
    score = data.get("confidence_score")
    if score is not None:
        if not isinstance(score, (int, float)):
            errors.append("confidence_score must be an integer (0-100).")
        elif not (0 <= int(score) <= 100):
            errors.append(f"confidence_score {score} out of range 0-100.")

    # ── clarification_needed ─────────────────────────────────────────────
    clar = data.get("clarification_needed")
    if clar is not None and not isinstance(clar, bool):
        errors.append("clarification_needed must be a boolean.")

    # ── logic block ──────────────────────────────────────────────────────
    logic = data.get("logic")
    if logic is None:
        return errors  # already flagged above

    if not isinstance(logic, dict):
        errors.append("'logic' must be a dictionary.")
        return errors

    # target_column
    tc = logic.get("target_column")
    if tc is not None and tc not in ALLOWED_COLUMNS:
        errors.append(f"Invalid target_column '{tc}'. Allowed: {ALLOWED_COLUMNS}")

    # operation
    op = logic.get("operation")
    if op is not None and op not in ALLOWED_OPERATIONS:
        errors.append(f"Invalid operation '{op}'. Allowed: {ALLOWED_OPERATIONS}")

    if op in ("RATIO", "PERCENTAGE_OF_TOTAL"):
        gb_for_rate = logic.get("group_by") or []
        filters_for_rate = logic.get("filters")
        has_scope_filter = isinstance(filters_for_rate, list) and len(filters_for_rate) > 0
        if (
            not gb_for_rate
            and logic.get("target_value") is None
            and not has_scope_filter
        ):
            errors.append(
                f"{op} requires target_value or scoped filters when group_by is empty."
            )

    # group_by
    gb = logic.get("group_by")
    if gb is not None:
        if not isinstance(gb, list):
            errors.append("group_by must be a list.")
        else:
            for col in gb:
                if col not in ALLOWED_COLUMNS:
                    errors.append(f"Invalid group_by column '{col}'.")

    # filters
    filters = logic.get("filters")
    if filters is not None:
        if not isinstance(filters, list):
            errors.append("filters must be a list.")
        else:
            group_by_set = set(gb) if isinstance(gb, list) else set()
            eq_values_by_col: Dict[str, set[str]] = {}
            for i, f in enumerate(filters):
                if not isinstance(f, dict):
                    errors.append(f"filters[{i}] is not a dict.")
                    continue
                fcol = f.get("column")
                if fcol is not None and fcol not in ALLOWED_COLUMNS:
                    errors.append(f"filters[{i}].column '{fcol}' not allowed.")
                fop = f.get("operator")
                if fop is not None and fop not in ALLOWED_FILTER_OPERATORS:
                    errors.append(f"filters[{i}].operator '{fop}' not allowed.")
                if fop not in ("COL_EQ", "COL_NEQ") and f.get("value") is None:
                    errors.append(
                        f"filters[{i}].value cannot be null for operator '{fop}'."
                    )
                if fop == "==" and isinstance(fcol, str) and fcol in group_by_set:
                    errors.append(
                        f"filters[{i}] fixes grouped column '{fcol}' with '==', which collapses comparison."
                    )
                if fop == "==" and isinstance(fcol, str) and fcol and f.get("value") is not None:
                    eq_values_by_col.setdefault(fcol, set()).add(str(f.get("value")))
                if fcol == "timestamp" and fop == "contains":
                    _, ts_err = _normalize_timestamp_contains_value(f.get("value"))
                    if ts_err:
                        errors.append(
                            f"filters[{i}].value invalid for timestamp/contains: {ts_err}"
                        )
                if fop in ("COL_EQ", "COL_NEQ"):
                    fval = f.get("value")
                    if not isinstance(fval, str) or fval not in ALLOWED_COLUMNS:
                        errors.append(
                            f"filters[{i}].value must be a valid column name for '{fop}'."
                        )
            for col, vals in eq_values_by_col.items():
                if len(vals) > 1:
                    errors.append(
                        f"Conflicting equality filters on '{col}' with multiple values: {sorted(vals)}"
                    )

    # sort
    sort = logic.get("sort")
    if sort is not None and isinstance(sort, dict):
        sorder = sort.get("order")
        if sorder is not None and sorder not in ("ASC", "DESC"):
            errors.append(f"sort.order '{sorder}' invalid; must be ASC or DESC.")

    return errors
