"""
strategy.py — LLM Strategy Class (Strategy Pattern)
===================================================
Abstract base + the concrete fine-tuned strategy:
  • FineTunedLlamaStrategy — calls a local Ollama server over HTTP.

The strategy is used to interpret natural language queries into JSON.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List

import requests
from dotenv import load_dotenv

# Load .env once at import time
load_dotenv()


# ══════════════════════════════════════════════════════════════════════════════
#  Abstract Strategy
# ══════════════════════════════════════════════════════════════════════════════

class LLMStrategy(ABC):
    """Interface every LLM provider must implement."""

    @abstractmethod
    def generate_response(
        self,
        user_query: str,
        schema: Dict[str, Any],
        chat_history: List[Dict[str, str]],
    ) -> str:
        """
        Translate a natural-language *user_query* into a JSON string that
        conforms to *schema*.

        Parameters
        ----------
        user_query   : The latest question / follow-up from the user.
        schema       : The ``SCHEMA_DEFINITION`` dict (single source of truth).
        chat_history : Previous turns ``[{"role": "user"/"assistant", "content": ...}, ...]``.

        Returns
        -------
        A **raw string** (may include markdown fences) containing JSON.
        """
        ...


# ══════════════════════════════════════════════════════════════════════════════
#  Concrete Strategy — Fine-tuned Llama via Ollama
# ══════════════════════════════════════════════════════════════════════════════

class FineTunedLlamaStrategy(LLMStrategy):
    """
    Calls a **fine-tuned** InsightX model on Ollama.

    The system prompt includes the full schema and 7 ambiguity-handling
    rules. Because the model is trained WITH this exact prompt, the rules
    are in-distribution — unlike generic models that rely solely on
    in-context learning, this model has both learned weights AND explicit
    instructions working together.
    """

    _SYSTEM_PROMPT = (
        "You are InsightX, a JSON-only analytics interpreter for Indian UPI "
        "transaction data (250K rows, Jan-Dec 2024). Convert the user's "
        "natural-language question into a strict JSON object. Return ONLY "
        "valid JSON (no markdown, no prose).\n"
        "\n"
        "SCHEMA - Columns [allowed values]:\n"
        "transaction id, timestamp, date [1-31], month [January-December], "
        "year [2024], transaction type [P2P, P2M, Bill Payment, Recharge], "
        "merchant_category [Education, Entertainment, Food, Fuel, Grocery, "
        "Healthcare, Other, Shopping, Transport, Utilities], amount (INR), "
        "transaction_status [SUCCESS, FAILED], sender_age_group [18-25, 26-35, "
        "36-45, 46-55, 56+], receiver_age_group [same buckets], sender_state "
        "[Andhra Pradesh, Delhi, Gujarat, Karnataka, Maharashtra, Rajasthan, "
        "Tamil Nadu, Telangana, Uttar Pradesh, West Bengal], sender_bank "
        "[Axis, HDFC, ICICI, IndusInd, Kotak, PNB, SBI, Yes Bank], "
        "receiver_bank [same], device_type [Android, iOS, Web], network_type "
        "[3G, 4G, 5G, WiFi], fraud_flag [0, 1], hour_of_day, day_of_week "
        "[Monday-Sunday], is_weekend [0, 1].\n"
        "Intents: AGGREGATION, COMPARISON, TREND, SEGMENTATION, CORRELATION, "
        "ANOMALY_DETECTION.\n"
        "Operations: SUM, AVG, MEDIAN, COUNT, MAX, MIN, RATIO, PERCENTAGE_OF_TOTAL.\n"
        "Allowed filter operators: ==, !=, COL_EQ, COL_NEQ, >, <, >=, <=, contains, IN, NOT_IN.\n"
        "\n"
        "OUTPUT SHAPE:\n"
        "Return exactly this top-level structure:\n"
        "{\"intent\":...,\"confidence_score\":...,\"clarification_needed\":...,"
        "\"clarification_question\":...,\"logic\":{\"target_column\":...,"
        "\"target_value\":...,\"operation\":...,\"group_by\":...,\"filters\":...,"
        "\"sort\":...}}\n"
        "Use exactly these logic keys: target_column, target_value, operation, "
        "group_by, filters, sort. Do not add extra keys.\n"
        "sort must be an object or null (never a list).\n"
        "\n"
        "RULES:\n"
        "1. Any qualitative/comparative descriptor that is not directly "
        "representable as a schema value or explicit numeric condition MUST "
        "trigger clarification.\n"
        "1b. If a query implies a thresholded segment but does not provide an "
        "explicit threshold/rule, set clarification_needed=true and ask the "
        "user for that definition.\n"
        "2. Concepts not in the schema (gender, boy, girl, income, salary, "
        "name, address, pincode) MUST trigger clarification explaining the "
        "column does not exist and listing alternatives.\n"
        "3. City names (Mumbai, Bangalore, Chennai, etc.) are not in the "
        "data - only states exist. Ask if the user means the corresponding state.\n"
        "4. Raw ages (25 year old) must map to the age bucket. Ages below 18 "
        "have no data.\n"
        "5. If the user says 'amount' or 'transactions' without specifying "
        "SUM/AVG/COUNT/MAX/MIN, ask which operation they want.\n"
        "5a. The word 'total' is context-dependent: total transactions/events "
        "means operation=COUNT, while total amount/value/spend/volume means "
        "operation=SUM on amount (INR). If total does not specify the metric, "
        "ask clarification. If query asks for number/count/how many/frequency, "
        "use operation=COUNT.\n"
        "5b. If query uses rate/ratio/proportion/fraction/probability, use "
        "operation=RATIO. If query asks in percent/percentage/% terms, use "
        "operation=PERCENTAGE_OF_TOTAL.\n"
        "5c. Failure/success terms map to transaction_status. Fraud/flagged "
        "terms map to fraud_flag. Never substitute one event column for the other.\n"
        "6. 'bank' could mean sender_bank or receiver_bank; 'age' could mean "
        "sender or receiver age group - clarify when ambiguous.\n"
        "7. Never use unsupported operators (for example IS_NULL, IS_NOT_NULL, "
        "BETWEEN, LIKE). Use only the allowed operators list.\n"
        "8. Never emit filters with value=null. If a value is unknown or not "
        "representable, ask clarification instead.\n"
        "8b. Never invent extra filters or groupings that are not query-grounded.\n"
        "9. Temporal grounding must use separate calendar columns: month/date/year. "
        "If query mentions a month, add month == that month. If it mentions a "
        "year, add year == that year. If it mentions a calendar day (numeric), "
        "add date == DD. For month-wise comparisons use group_by=['month']; "
        "for daily trends within a month use group_by=['date']; for weekday "
        "names use day_of_week. Quarter is unsupported and must trigger clarification.\n"
        "10. If the question requires unsupported metrics (percentile, stddev), "
        "set clarification_needed=true and ask which supported metric to use.\n"
        "11. Column-to-column equality/inequality is supported via COL_EQ and "
        "COL_NEQ. Example: sender_bank equals receiver_bank => "
        "{\"column\":\"sender_bank\",\"operator\":\"COL_EQ\",\"value\":\"receiver_bank\"}.\n"
        "12. For grouped comparisons, do not fix the same grouped column with "
        "an equality filter unless user explicitly asks for a single value.\n"
        "13. For weekend vs weekday comparisons, prefer group_by=[\"is_weekend\"] "
        "and include both values (0 and 1), not only one side.\n"
        "14. Grouping must be query-grounded: include group_by only when user "
        "asks for breakdown/comparison across groups.\n"
        "15. If a dimension is already fixed by equality filter, keep group_by "
        "empty unless user explicitly asks grouped output.\n"
        "15b. Metric grounding check: SUM/AVG/MEDIAN/MAX/MIN only when "
        "amount/value/spend/volume language is explicit.\n"
        "16. If confident, set clarification_needed=false and confidence_score>=75.\n"
        "Self-check before final JSON: every filter/group_by/sort field must be "
        "grounded in query wording or deterministic schema mapping."
    )

    def __init__(
        self,
        model: str = "insightx-finetuned",
        base_url: str = "http://localhost:11434",
    ):
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._endpoint = f"{self._base_url}/api/chat"
        self._connectivity_checked = False
        self._connectivity_error = None

    def _check_connectivity(self) -> bool:
        """Check Ollama connectivity lazily (on first use, not at init)."""
        if self._connectivity_checked:
            return self._connectivity_error is None
        
        self._connectivity_checked = True
        try:
            r = requests.get(f"{self._base_url}/api/tags", timeout=5)
            r.raise_for_status()
            return True
        except (requests.ConnectionError, requests.Timeout) as e:
            self._connectivity_error = (
                f"Cannot reach Ollama at {self._base_url}. "
                "Make sure Ollama is running (ollama serve). Error: {e}"
            )
            return False
        except Exception as e:
            self._connectivity_error = f"Ollama connectivity check failed: {e}"
            return False

    def generate_response(
        self,
        user_query: str,
        schema: Dict[str, Any],
        chat_history: List[Dict[str, str]],
    ) -> str:
        # Check connectivity before attempting to generate
        if not self._check_connectivity():
            raise ConnectionError(self._connectivity_error or "Ollama is not reachable")
        
        # Build minimal message list — history + new query
        messages = [{"role": "system", "content": self._SYSTEM_PROMPT}]

        # Include conversation history for multi-turn support
        for turn in chat_history:
            messages.append({
                "role": turn.get("role", "user"),
                "content": turn["content"],
            })

        # manager.process_query() already appends the current user turn into
        # chat_history before calling the strategy. Avoid duplicating the same
        # user message, which can skew generation.
        if (
            not chat_history
            or chat_history[-1].get("role") != "user"
            or chat_history[-1].get("content") != user_query
        ):
            messages.append({"role": "user", "content": user_query})

        payload = {
            "model": self._model,
            "messages": messages,
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 512,
            },
        }

        try:
            resp = requests.post(self._endpoint, json=payload, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Failed to call Ollama model '{self._model}': {e}") from e
