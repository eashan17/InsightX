"""
manager.py — The Orchestrator (InsightXManager)
=================================================
Central class that:
  1. Selects and holds the active LLM strategy.
  2. Maintains conversational state (chat_history).
  3. Runs the full logic loop:  call → clean → parse → validate → gate.

The Manager never talks to an LLM directly — it delegates through the
Strategy interface, keeping providers fully swappable.
"""

from __future__ import annotations

import copy
import json
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from schema import SCHEMA_DEFINITION
from strategy import FineTunedLlamaStrategy, LLMStrategy
from utils import (
    clean_llm_output,
    find_ungrounded_logic_items,
    normalize_llm_output,
    parse_json_safely,
    validate_schema_output,
)

load_dotenv()


# ────────────────────────────────────────────────────────────────────────────
# Result container returned by process_query()
# ────────────────────────────────────────────────────────────────────────────

class QueryResult:
    """Immutable-ish result object returned to the caller."""

    __slots__ = ("status", "logic", "clarification_question", "raw_json", "errors")

    def __init__(
        self,
        status: str,
        logic: Optional[Dict[str, Any]] = None,
        clarification_question: Optional[str] = None,
        raw_json: Optional[Dict[str, Any]] = None,
        errors: Optional[List[str]] = None,
    ):
        self.status = status                            # SUCCESS | CLARIFICATION_REQUIRED | ERROR
        self.logic = logic                              # The logic block (when status == SUCCESS)
        self.clarification_question = clarification_question
        self.raw_json = raw_json                        # Full parsed dict (for debugging)
        self.errors = errors or []

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"status": self.status}
        if self.logic is not None:
            d["logic"] = self.logic
        if self.clarification_question is not None:
            d["clarification_question"] = self.clarification_question
        if self.errors:
            d["errors"] = self.errors
        if self.raw_json is not None:
            d["raw_json"] = self.raw_json
        return d

    def __repr__(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=str)


# ────────────────────────────────────────────────────────────────────────────
# The Manager
# ────────────────────────────────────────────────────────────────────────────

class InsightXManager:
    """
    Orchestrator for Module 1 — The Semantic Interpreter.

    This class uses a fine-tuned LLM strategy to interpret user queries.
    """

    def __init__(self):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        model = os.getenv("OLLAMA_FINETUNED_MODEL", "insightx-finetuned")
        self._strategy: LLMStrategy = FineTunedLlamaStrategy(
            model=model, base_url=base_url
        )
        self._chat_history: List[Dict[str, str]] = []
        # Stores the last normalized output when normalization (not the
        # LLM) injected a clarification.  Lets us short-circuit "yes"
        # replies without re-asking the LLM.
        self._pending_output: Optional[Dict[str, Any]] = None

    # ── Public properties ────────────────────────────────────────────────

    @property
    def chat_history(self) -> List[Dict[str, str]]:
        return list(self._chat_history)

    @staticmethod
    def _normalize_query_for_llm(user_query: str) -> str:
        """Remove illustrative parenthetical examples that can bias parsing.

        Keeps semantic intent, but strips helper spans like "(e.g., ...)".
        """
        if not isinstance(user_query, str):
            return user_query
        q = re.sub(
            r"\((?:e\.?g\.?|for\s+example|i\.?e\.?)[:\s,][^)]*\)",
            "",
            user_query,
            flags=re.IGNORECASE,
        )
        q = re.sub(r"\s{2,}", " ", q).strip()
        return q or user_query

    # ── Core entry point ─────────────────────────────────────────────────

    def process_query(
        self,
        user_query: str,
        is_reply: bool = False,
    ) -> QueryResult:
        """
        Translate *user_query* into a structured analytics instruction.

        Parameters
        ----------
        user_query : str
            The natural-language question or follow-up.
        is_reply : bool
            ``True`` if this is a reply/follow-up to a previous clarification.
            ``False`` (default) starts a **new** conversation — history is reset.

        Returns
        -------
        QueryResult
            status = ``"SUCCESS"``  → ``logic`` is populated.
            status = ``"CLARIFICATION_REQUIRED"`` → ``clarification_question`` is populated.
            status = ``"ERROR"`` → ``errors`` list describes what went wrong.
        """
        # ── 0. Manage history ────────────────────────────────────────────
        if not is_reply:
            self._chat_history = []
            self._pending_output = None

        llm_user_query = self._normalize_query_for_llm(user_query)
        self._chat_history.append({"role": "user", "content": llm_user_query})

        # ── 0b. Short-circuit affirmative replies ────────────────────────
        #   If the PREVIOUS clarification was injected by the normalization
        #   layer (not the LLM), the LLM doesn't know what question was
        #   asked.  Sending "yes" back to it would just confuse it.
        #   Instead, accept the pending output directly.
        if is_reply and self._pending_output is not None:
            _AFFIRMATIVE = re.compile(
                r'^\s*(y|ye|yes|yeah|yep|yup|sure|ok|okay|correct|'
                r'confirm|confirmed|right|that\W?s right|go ahead)\s*[.!]?\s*$',
                re.IGNORECASE,
            )
            # Map reply keywords → operation overrides so the user can
            # answer "average" to an operation-ambiguity question.
            _OP_REPLY_MAP = {
                "sum": "SUM",
                "average": "AVG", "avg": "AVG", "mean": "AVG",
                "median": "MEDIAN",
                "count": "COUNT", "how many": "COUNT",
                "maximum": "MAX", "max": "MAX", "highest": "MAX",
                "minimum": "MIN", "min": "MIN", "lowest": "MIN",
            }

            reply_lower = user_query.strip().lower().rstrip(".!?")

            # Check for an operation keyword in the reply
            chosen_op = _OP_REPLY_MAP.get(reply_lower)
            if chosen_op is None and reply_lower == "total":
                pending_logic = self._pending_output.get("logic", {})
                if isinstance(pending_logic, dict):
                    target_column = pending_logic.get("target_column")
                    chosen_op = "SUM" if target_column == "amount (INR)" else "COUNT"

            if _AFFIRMATIVE.match(user_query) or chosen_op:
                output = self._pending_output
                self._pending_output = None
                # If the user specified an operation, override it
                if chosen_op and isinstance(output.get("logic"), dict):
                    output["logic"]["operation"] = chosen_op
                # Clear the clarification flags — user confirmed
                output["clarification_needed"] = False
                output.pop("clarification_question", None)
                if isinstance(output.get("confidence_score"), (int, float)):
                    output["confidence_score"] = max(output["confidence_score"], 85)
                logic_block = output.get("logic", {})
                self._chat_history.append(
                    {"role": "assistant", "content": json.dumps(logic_block)}
                )
                return QueryResult(
                    status="SUCCESS",
                    logic=logic_block,
                    raw_json=output,
                )
            else:
                # Non-affirmative reply — clear pending and let the LLM
                # re-interpret the user's follow-up normally.
                self._pending_output = None

        # ── 1. Call LLM strategy ─────────────────────────────────────────
        try:
            raw_text = self._strategy.generate_response(
                user_query=llm_user_query,
                schema=SCHEMA_DEFINITION,
                chat_history=self._chat_history,
            )
        except Exception as exc:
            return self._error(f"LLM call failed: {exc}")

        # ── 2. Clean the output ──────────────────────────────────────────
        cleaned = clean_llm_output(raw_text)

        # ── 3. Parse JSON ────────────────────────────────────────────────
        parsed, parse_err = parse_json_safely(cleaned)
        if parsed is None:
            return self._error(parse_err or "Unknown parse error.")

        # ── 4. Normalize (auto-fix common LLM quirks) ────────────────────
        # Use the ORIGINAL user query (first message) for grounding checks,
        # not the full context.  On reply turns grounding is skipped since
        # the user is actively confirming previous assumptions.
        original_query = self._chat_history[0]["content"] if self._chat_history else user_query
        llm_wanted_clarification = bool(parsed.get("clarification_needed", False))
        manager_injected_clarification = False
        parsed = normalize_llm_output(
            parsed,
            user_query=original_query,
            is_reply=is_reply,
        )

        # Generic grounding retry: keep grounding diagnostics internal and
        # send them back to the LLM for correction (never expose to user).
        if not is_reply:
            max_grounding_retries = 4
            attempt = 0

            while True:
                ungrounded_items = find_ungrounded_logic_items(
                    parsed,
                    user_query=original_query,
                    is_reply=is_reply,
                )
                if not ungrounded_items:
                    break

                if attempt >= max_grounding_retries:
                    parsed["clarification_needed"] = True
                    if isinstance(parsed.get("confidence_score"), (int, float)):
                        parsed["confidence_score"] = min(int(parsed["confidence_score"]), 50)
                    else:
                        parsed["confidence_score"] = 50
                    existing_q2 = (parsed.get("clarification_question") or "").strip()
                    manager_q = (
                        "I couldn't map all requested fields from your query. "
                        "Please restate with the exact metric, grouping, and filters."
                    )
                    parsed["clarification_question"] = (
                        f"{existing_q2}  Also: {manager_q}" if existing_q2 else manager_q
                    )
                    manager_injected_clarification = True
                    break

                preview = "; ".join(ungrounded_items[:6])
                if len(ungrounded_items) > 6:
                    preview += "; ..."
                current_json = json.dumps(parsed, ensure_ascii=False)
                metric_mismatch = any(
                    "amount (INR) not grounded by query metric language" in item
                    for item in ungrounded_items
                )
                correction_hint = (
                    "Critical correction: you returned an amount-based metric, "
                    "but the query does not contain that. "
                    "Regenerate JSON with a query-grounded metric and operation. "
                    if metric_mismatch
                    else ""
                )
                retry_query = (
                    f"{llm_user_query}\n\n"
                    f"Current JSON: {current_json}\n\n"
                    f"{correction_hint}"
                    f"Correction: this is not present in query: {preview}. "
                    "Retry and return ONLY corrected JSON. Do not add filters, "
                    "groupings, target fields, or values that are not present in "
                    "the query. Keep operation and target metric consistent with "
                    "query wording: count/number/frequency language should not use "
                    "amount-based aggregations, and amount-based aggregations should "
                    "be used only when amount/value/spend/volume language is explicit. "
                    "Map failure/success terms to transaction_status and "
                    "fraud/flagged terms to fraud_flag without substituting one for the other. "
                    "For column-to-column equality or inequality, use COL_EQ/COL_NEQ "
                    "with the right-hand side as a column name. "
                    "Do not apply equality filters on columns that are also used in group_by "
                    "for group comparisons. "
                    "If needed info is missing, set "
                    "clarification_needed=true and ask a concise "
                    "clarification_question."
                )
                try:
                    raw_text_retry = self._strategy.generate_response(
                        user_query=retry_query,
                        schema=SCHEMA_DEFINITION,
                        chat_history=[],
                    )
                except Exception as exc:
                    return self._error(f"LLM retry failed: {exc}")

                cleaned_retry = clean_llm_output(raw_text_retry)
                parsed_retry, parse_err_retry = parse_json_safely(cleaned_retry)
                if parsed_retry is None:
                    return self._error(
                        parse_err_retry or "Unknown parse error on LLM retry."
                    )

                llm_wanted_clarification = bool(
                    parsed_retry.get("clarification_needed", False)
                )
                parsed = normalize_llm_output(
                    parsed_retry,
                    user_query=original_query,
                    is_reply=is_reply,
                )
                attempt += 1

        # Generic schema retry: when structure/typing is invalid, send
        # validator diagnostics back to the LLM for a corrected retry.
        if not is_reply:
            max_schema_retries = 3
            schema_attempt = 0

            while True:
                schema_errors = validate_schema_output(parsed)
                if not schema_errors:
                    break

                if schema_attempt >= max_schema_retries:
                    break

                preview = "; ".join(schema_errors[:6])
                if len(schema_errors) > 6:
                    preview += "; ..."
                current_json = json.dumps(parsed, ensure_ascii=False)

                retry_query = (
                    f"{llm_user_query}\n\n"
                    f"Current JSON: {current_json}\n\n"
                    f"Schema correction needed: {preview}. "
                    "Retry and return ONLY corrected JSON. "
                    "Use allowed columns/operators only, do not emit null filter values, "
                    "and keep every field grounded in the user query. "
                    "For column-to-column equality or inequality, use COL_EQ/COL_NEQ "
                    "with a valid column name in value. "
                    "If query details are insufficient, set clarification_needed=true "
                    "with a concise clarification_question."
                )

                try:
                    raw_text_retry = self._strategy.generate_response(
                        user_query=retry_query,
                        schema=SCHEMA_DEFINITION,
                        chat_history=[],
                    )
                except Exception as exc:
                    return self._error(f"LLM schema-retry failed: {exc}")

                cleaned_retry = clean_llm_output(raw_text_retry)
                parsed_retry, parse_err_retry = parse_json_safely(cleaned_retry)
                if parsed_retry is None:
                    return self._error(
                        parse_err_retry or "Unknown parse error on LLM schema-retry."
                    )

                llm_wanted_clarification = bool(
                    parsed_retry.get("clarification_needed", False)
                )
                parsed = normalize_llm_output(
                    parsed_retry,
                    user_query=original_query,
                    is_reply=is_reply,
                )
                schema_attempt += 1

        # If normalization injected a clarification that the LLM did NOT
        # originally request, store the output so we can short-circuit
        # affirmative replies without going back to the LLM.
        norm_injected = (
            parsed.get("clarification_needed")
            and not llm_wanted_clarification
            and not manager_injected_clarification
        )
        if norm_injected:
            self._pending_output = copy.deepcopy(parsed)
        else:
            self._pending_output = None

        # ── 5. Validate against schema ───────────────────────────────────
        validation_errors = validate_schema_output(parsed)
        if validation_errors:
            # Treat schema violations as a clarification request rather
            # than a hard error — the LLM misunderstood, not the user.
            self._chat_history.append({
                "role": "assistant",
                "content": "I couldn't interpret that precisely. Could you rephrase or add more detail?",
            })
            return QueryResult(
                status="CLARIFICATION_REQUIRED",
                clarification_question="I couldn't interpret that precisely. Could you rephrase or add more detail?",
                raw_json=parsed,
                errors=validation_errors,
            )

        # ── 6. The Gatekeeper ────────────────────────────────────────────
        clarification_needed = parsed.get("clarification_needed", False)
        confidence_score     = int(parsed.get("confidence_score", 0))
        clarification_q      = parsed.get("clarification_question")

        if clarification_needed or confidence_score < 75:
            # Store the assistant turn for context continuity
            self._chat_history.append({
                "role": "assistant",
                "content": clarification_q or "Could you please provide more details?",
            })
            return QueryResult(
                status="CLARIFICATION_REQUIRED",
                clarification_question=(
                    clarification_q or "Could you please provide more details?"
                ),
                raw_json=parsed,
            )

        # ── 7. Success ──────────────────────────────────────────────────
        logic_block = parsed.get("logic", {})

        self._chat_history.append({
            "role": "assistant",
            "content": json.dumps(logic_block),
        })

        return QueryResult(
            status="SUCCESS",
            logic=logic_block,
            raw_json=parsed,
        )

    # ── Internal helpers ─────────────────────────────────────────────────

    @staticmethod
    def _error(message: str) -> QueryResult:
        return QueryResult(status="ERROR", errors=[message])

    @staticmethod
    def _error_multi(messages: List[str], raw: Dict[str, Any]) -> QueryResult:
        return QueryResult(status="ERROR", errors=messages, raw_json=raw)

    def reset_history(self) -> None:
        """Explicitly clear chat history."""
        self._chat_history = []
