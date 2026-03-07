"""
narrative/narrative_generator.py — Module 3: LLM-Powered Narrative Generator
==============================================================================
Converts the structured insight object from Module 2 into a natural,
executive-style textual explanation using a *separate* Llama model via Ollama.

Architecture — Two Different Llama Models
------------------------------------------
  Module 1 → insightx-finetuned  (fine-tuned Llama — JSON output)
  Module 3 → llama3              (general-purpose Llama — narrative)

Both run through Ollama.  The narrator model is configured independently
via the OLLAMA_NARRATOR_MODEL env var (default: "llama3").

The generator:
  • Receives the user's original question + Module 2 structured insight.
  • Sends both to the narrator LLM with a tightly-controlled system prompt.
  • Falls back to a deterministic template if the LLM call fails.

Language rules (baked into the system prompt)
---------------------------------------------
  • Never use "caused by" or imply causation.
  • Use: "associated with", "varies across", "is higher among".
  • Professional executive tone, avoid statistical jargon.
  • At most ONE structural + ONE relational insight.
"""

from __future__ import annotations

import json
import logging
import os
import textwrap
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── System prompt for narrative generation ────────────────────────────────

_NARRATIVE_SYSTEM_PROMPT = textwrap.dedent("""\
    You are InsightX Narrator. Write a fluent executive narrative using ONLY
    the structured insight JSON.

    OUTPUT RULES (STRICT):
    - Output ONLY narrative text.
    - No bullets, no markdown, no headers, no checklist text, no meta-comments.
    - Never output your reasoning process or any scratchpad text.
    - The literal word "baseline" is forbidden in output text.
    - Do not end with partial phrases; every paragraph must end with a complete sentence.

    PARAGRAPH STRUCTURE:
    - Write exactly one paragraph for each section where available=true:
      1) primary metric
      2) comparison (baseline)
      3) structural insight
      4) relational insight
    - If a section is unavailable, skip that paragraph.
    - Do not add introduction or conclusion paragraphs outside this structure.

    GROUNDING AND ACCURACY:
    - Use only entities and numbers present in the JSON.
    - Before finalizing, verify every numeric claim matches the JSON exactly.
    - Never invent calculations, labels, assumptions, or hypothetical scenarios.
    - Never reinterpret baseline_description beyond what it literally says.
    - Never use the word "baseline" in the narrative.
    - For grouped primary metrics (value is an object), identify the true top group using
      the provided values and name it explicitly.
    - Do not use universal claims like "all are higher/lower" unless that is true for every
      listed group value.
    - If baseline relative_difference is 0 or near 0, describe the result as in line with
      the comparison value; do not claim a large increase/decrease.
    - If baseline relative_difference is strongly negative (for example <= -95), describe it
      as substantially lower rather than "in line".
    - Direction rule for baseline comparison:
      - relative_difference > 0: observed result is higher than the comparison value.
      - relative_difference < 0: observed result is lower than the comparison value.
      - relative_difference == 0: observed result is in line with the comparison value.
    - If primary_metric.value is grouped (object/dict), treat the observed result for comparison
      as the top group value from the grouped object. Compare that top value directly with
      baseline_value (higher/lower), even if relative_difference is 0.
    - For baseline descriptions like "global max", "global median", or "global count",
      compare directly to that named statistic and do not reframe it as any other average.
    - For concentration/skewness, explain distribution shape and interpretation without claiming causation.
    - For median queries, do NOT claim concentration changes the median directly; describe
      concentration as supporting context about value distribution.
    - For count metrics, avoid terms like "anomaly", "unusual", or "rare" unless warnings
      explicitly support that claim.
    - For zero-result or zero-sample cases, state the zero result directly and, if warnings
      exist, mention the warning factually without extra interpretation.
    - Do not speculate. Avoid words like "likely", "probably", "suggests why", unless the
      exact claim is explicitly present in the JSON warnings/details.
    - Do not claim trends, behavioral preferences, "affinity", or "stability" unless those
      terms are directly supported by explicit comparative/time evidence in the JSON.
    - If top_10_percent_contribution or bottom_50_percent_contribution are fractions, you may
      express them as percentages in prose.

    STYLE:
    - Professional analyst tone.
    - Use "associated with", "varies across", "is higher among".
    - Use "flagged for review" terminology instead of "fraud"/"fraudulent".
    - Never use "caused by", "leads to", "results in".
    - No statistical jargon names (p-value, ANOVA, Cramer's V, eta-squared).
    - Use INR for currency formatting (example: INR 49.04 million).
    - Avoid filler lines such as "overall" or "this is important to consider".

    INTERNAL REASONING (DO NOT OUTPUT):
    - First reason privately step-by-step (hidden chain-of-thought):
      1) Identify available sections.
      2) Extract exact values and entities.
      3) Draft one paragraph per available section.
      4) Verify no forbidden wording (including the word "baseline"), no meta text,
         and no invented claims.
      5) Verify all sentences are complete.
    - Output only the final narrative.
""")


class NarrativeGenerator:
    """Module 3 — LLM-powered narrative generation via Ollama.

    Uses a *separate* general-purpose Llama model (not the fine-tuned one)
    so that Module 1 and Module 3 each use the best model for their job.

    Parameters
    ----------
    narrator_model : str, optional
        Ollama model name for narrative generation.
        Defaults to env var ``OLLAMA_NARRATOR_MODEL``, then ``"llama3"``.
    base_url : str, optional
        Ollama server URL.  Defaults to ``OLLAMA_BASE_URL`` env var,
        then ``http://localhost:11434``.
    """

    def __init__(
        self,
        narrator_model: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self._model = (
            narrator_model
            or os.getenv("OLLAMA_NARRATOR_MODEL", "llama3")
        )
        self._base_url = (
            base_url
            or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        ).rstrip("/")

    # ── Public API ───────────────────────────────────────────────────────

    def generate(
        self,
        insight: Dict[str, Any],
        user_query: str = "",
    ) -> str:
        """
        Parameters
        ----------
        insight    : the structured insight dict from Module 2.
        user_query : the user's original natural-language question.

        Returns
        -------
        str — natural, executive-style narrative paragraph(s).
        """
        prompt = self._build_user_prompt(insight, user_query)

        try:
            text = self._call_ollama(prompt)
            mismatches = self._detect_narrative_mismatches(text, insight)
            if not mismatches:
                return self._standardize_review_terminology(text)

            # Re-prompt the narrator with verified values from Module 2.
            logger.warning(
                "Narrative numeric mismatch detected; re-prompting narrator "
                "with corrected values."
            )
            retry_prompt = self._build_correction_prompt(prompt, mismatches)
            text_retry = self._call_ollama(retry_prompt)
            mismatches_retry = self._detect_narrative_mismatches(
                text_retry, insight
            )
            if not mismatches_retry:
                return self._standardize_review_terminology(text_retry)

            # Final retry before deterministic fallback.
            logger.warning(
                "Narrative still mismatched after one correction retry; "
                "running final correction retry."
            )
            final_retry_prompt = self._build_correction_prompt(
                prompt, mismatches_retry
            )
            text_final = self._call_ollama(final_retry_prompt)
            mismatches_final = self._detect_narrative_mismatches(
                text_final, insight
            )
            if not mismatches_final:
                return self._standardize_review_terminology(text_final)

            logger.warning(
                "Narrative remained numerically inconsistent after retries; "
                "using deterministic fallback."
            )
            return self._standardize_review_terminology(
                self._fallback_generate(insight)
            )
        except Exception as exc:
            print(
                f"Ollama narrative generation failed (model={self._model}). "
                f"Using deterministic fallback.\n  Error: {exc}"
            )
            logger.warning(
                "Ollama narrative generation failed (model=%s). "
                "Using deterministic fallback.  Error: %s",
                self._model, exc,
            )
            return self._standardize_review_terminology(
                self._fallback_generate(insight)
            )

    @staticmethod
    def _build_correction_prompt(base_prompt: str, mismatches: List[str]) -> str:
        """Append correction guidance for a regeneration retry."""
        corrections = "\n".join(f"- {m}" for m in mismatches)
        return (
            f"{base_prompt}\n\n"
            "CORRECTION NOTICE:\n"
            "Your previous draft had numeric inconsistencies.\n"
            "These are the correct values from STRUCTURED INSIGHT:\n"
            f"{corrections}\n"
            "Regenerate the narrative now, using these exact values."
        )

    @staticmethod
    def _detect_primary_metric_mismatches(
        text: str, insight: Dict[str, Any]
    ) -> List[str]:
        """Detect key primary-metric mismatches for correction retries."""
        pm = insight.get("primary_metric") or {}
        val = pm.get("value")
        mismatches: List[str] = []
        text_lower = (text or "").lower()

        if isinstance(val, dict) and val:
            numeric_items = [
                (str(k), float(v))
                for k, v in val.items()
                if isinstance(v, (int, float))
            ]
            if numeric_items:
                top_group, top_value = max(numeric_items, key=lambda kv: kv[1])
                if top_group.lower() not in text_lower:
                    mismatches.append(f"Primary top group = {top_group}.")
                if not NarrativeGenerator._text_mentions_number(text, top_value):
                    top_fmt = NarrativeGenerator._format_numeric_for_prompt(top_value)
                    mismatches.append(
                        f"Primary value for {top_group} = {top_fmt}."
                    )
        elif isinstance(val, (int, float)):
            scalar_val = float(val)
            if not NarrativeGenerator._text_mentions_number(text, scalar_val):
                scalar_fmt = NarrativeGenerator._format_numeric_for_prompt(scalar_val)
                mismatches.append(f"Primary value = {scalar_fmt}.")

        return mismatches

    @staticmethod
    def _detect_section_coverage_mismatches(
        text: str, insight: Dict[str, Any]
    ) -> List[str]:
        """Detect when available structural/relational sections are omitted."""
        mismatches: List[str] = []
        t = (text or "").lower()

        structural = insight.get("structural_insight") or {}
        if structural.get("available"):
            strongest = structural.get("strongest_signal") or {}
            desc = strongest.get("description_data") or {}
            split_by = str(desc.get("split_by") or "").strip()
            top_group = str(desc.get("top_group") or "").strip()
            share = desc.get("top_group_share")

            has_split = (
                bool(split_by)
                and NarrativeGenerator._text_mentions_term(text, split_by)
            )
            has_top_group = (
                bool(top_group)
                and NarrativeGenerator._text_mentions_term(text, top_group)
            )
            has_share = (
                isinstance(share, (int, float))
                and NarrativeGenerator._text_mentions_share(text, float(share))
            )

            # Require at least one strong structural anchor in narrative text.
            if not (has_split or has_top_group or has_share):
                stype = structural.get("type", "structural insight")
                mismatches.append(
                    f"Structural insight is available (type={stype}) and must be "
                    "included in a dedicated paragraph."
                )
                if split_by:
                    mismatches.append(f"Structural split_by = {split_by}.")
                if top_group:
                    mismatches.append(f"Structural top_group = {top_group}.")
                if isinstance(share, (int, float)):
                    mismatches.append(
                        "Structural top_group_share = "
                        f"{NarrativeGenerator._format_numeric_for_prompt(float(share) * 100)}%."
                    )

        relational = insight.get("relational_insight") or {}
        if relational.get("available"):
            variable = str(relational.get("variable") or "").strip()
            if variable and not NarrativeGenerator._text_mentions_term(text, variable):
                mismatches.append(
                    f"Relational insight is available and must reference variable = {variable}."
                )

        return mismatches

    @staticmethod
    def _detect_narrative_mismatches(text: str, insight: Dict[str, Any]) -> List[str]:
        """Combined validation for numbers and section coverage."""
        mismatches = NarrativeGenerator._detect_primary_metric_mismatches(text, insight)
        mismatches.extend(
            NarrativeGenerator._detect_section_coverage_mismatches(text, insight)
        )
        return mismatches

    @staticmethod
    def _text_mentions_number(text: str, expected: float) -> bool:
        """Return True when text includes a numeric token equal to expected."""
        import re

        tokens = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text or "")
        if not tokens:
            return False

        nums: List[float] = []
        for tok in tokens:
            try:
                nums.append(float(tok.replace(",", "")))
            except ValueError:
                continue
        if not nums:
            return False

        tol = 0.5 if abs(expected) >= 1 else 1e-6
        return any(abs(n - expected) <= tol for n in nums)

    @staticmethod
    def _format_numeric_for_prompt(value: float) -> str:
        """Human-readable numeric formatting for correction prompts."""
        if abs(value - int(value)) < 1e-9:
            return f"{int(value):,}"
        return f"{value:,.4f}"

    @staticmethod
    def _text_mentions_term(text: str, term: str) -> bool:
        """Case-insensitive token/phrase mention check with underscore normalization."""
        t = (text or "").lower().replace("_", " ")
        needle = (term or "").lower().replace("_", " ").strip()
        if not needle:
            return False
        if needle in t:
            return True
        for token in needle.split():
            if len(token) >= 3 and token in t:
                return True
        return False

    @staticmethod
    def _text_mentions_share(text: str, share: float) -> bool:
        """Check whether text mentions a share as ratio or percentage."""
        if NarrativeGenerator._text_mentions_number(text, share):
            return True
        return NarrativeGenerator._text_mentions_number(text, share * 100.0)

    @staticmethod
    def _standardize_review_terminology(text: str) -> str:
        """Normalize risk wording to 'flagged for review'."""
        import re

        if not text:
            return text
        t = text
        t = re.sub(r"\bfraudulent\b", "flagged for review", t, flags=re.IGNORECASE)
        t = re.sub(r"\bfraud\b", "flagged for review", t, flags=re.IGNORECASE)
        t = re.sub(r"\bfraud_flag\b", "flagged for review flag", t, flags=re.IGNORECASE)
        return t

    # ── Prompt construction ──────────────────────────────────────────────

    @staticmethod
    def _build_user_prompt(
        insight: Dict[str, Any],
        user_query: str,
    ) -> str:
        """Build the user message containing the question + insight data."""
        clean_insight = _slim_insight(insight)
        parts = []
        if user_query:
            parts.append(f"USER QUESTION: {user_query}")
        parts.append(
            f"STRUCTURED INSIGHT:\n"
            f"{json.dumps(clean_insight, indent=2, default=str, ensure_ascii=False)}"
        )
        return "\n\n".join(parts)

    # ── Ollama call ──────────────────────────────────────────────────────

    def _call_ollama(self, prompt: str) -> str:
        """Call the narrator model through Ollama's chat endpoint."""
        endpoint = f"{self._base_url}/api/chat"

        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _NARRATIVE_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.0,
                "num_predict": 512,
                "num_ctx": 4096,
            },
            "keep_alive": "10m",
        }

        logger.info("Calling Ollama narrator model '%s' …", self._model)
        resp = requests.post(endpoint, json=payload, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        text = data["message"]["content"].strip()
        if not text:
            raise ValueError("Ollama returned empty response.")

        # Post-process: strip common LLM preamble/postscript patterns
        text = self._clean_llm_output(text)

        logger.info("Narrative generated (%d chars).", len(text))
        return text

    @staticmethod
    def _clean_llm_output(text: str) -> str:
        """Remove unwanted preamble, trailing notes, and meta-commentary."""
        import re

        # Strip preamble lines like "Here's the executive narrative:" etc.
        preamble_patterns = [
            r"^here['\u2019]?s?\s+(the\s+)?(executive\s+)?(narrative|summary|analysis|briefing)[:\.\!]?\s*\n*",
            r"^(executive\s+)?(narrative|summary|analysis)[:\.\!]?\s*\n*",
        ]
        for pat in preamble_patterns:
            text = re.sub(pat, "", text, count=1, flags=re.IGNORECASE)

        # Strip trailing "Note:" / "Caveat:" / "Overall," addendums
        trailing_patterns = [
            r"\n\s*note\s*:.*$",
            r"\n\s*caveat\s*:.*$",
            r"\n\s*overall[,:].*$",
            r"\n\s*in\s+summary[,:].*$",
        ]
        for pat in trailing_patterns:
            text = re.sub(pat, "", text, flags=re.IGNORECASE | re.DOTALL)

        return text.strip()

    # ══════════════════════════════════════════════════════════════════════
    # Deterministic fallback (used only when the LLM call fails)
    # ══════════════════════════════════════════════════════════════════════

    def _fallback_generate(self, insight: Dict[str, Any]) -> str:
        """Template-based fallback — used only if Ollama is unreachable.

        Produces an executive-style narrative with actual numbers from
        every available insight section, matching what the LLM would output.
        """
        paragraphs: List[str] = []

        pm = insight.get("primary_metric", {})
        bl = insight.get("baseline", {})
        si = insight.get("structural_insight", {})
        ri = insight.get("relational_insight", {})
        meta = insight.get("metadata", {})
        warnings = insight.get("warnings", [])

        col = _col_label(meta.get("target_column"))
        operation = meta.get("operation", pm.get("operation", ""))
        op = _op_label(operation)
        val = pm.get("value")
        sample = pm.get("sample_size", 0)
        is_currency = operation not in ("COUNT", "RATIO", "PERCENTAGE_OF_TOTAL")

        # ── Primary metric ───────────────────────────────────────────
        if isinstance(val, dict):
            top_items = sorted(
                val.items(),
                key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else 0,
                reverse=True,
            )
            best_name, best_val = top_items[0]
            best_fmt = _humanize(best_val, key="value", is_currency=is_currency)
            n_groups = len(val)
            paragraphs.append(
                f"{best_name} has the highest {op} of {col} at {best_fmt}, "
                f"based on {_humanize(sample, key='sample_size')} transactions "
                f"across {n_groups} groups."
            )
            # Show runner-ups (top 3)
            if len(top_items) > 1:
                runners = ", ".join(
                    f"{name} ({_humanize(v, key='value', is_currency=is_currency)})"
                    for name, v in top_items[1:4]
                )
                paragraphs[-1] += (
                    f" The next highest groups are {runners}."
                )
        else:
            val_fmt = _humanize(val, key="value", is_currency=is_currency)
            paragraphs.append(
                f"The {op} of {col} is {val_fmt}, "
                f"based on {_humanize(sample, key='sample_size')} transactions."
            )

        # ── Comparison / baseline ────────────────────────────────────
        if bl.get("available"):
            diff = bl.get("relative_difference")
            bl_val = bl.get("baseline_value")
            bl_desc = bl.get("baseline_description", "the overall average")
            bl_fmt = _humanize(bl_val, key="baseline_value", is_currency=is_currency)
            # Make the description read naturally (strip parenthetical counts)
            import re as _re
            clean_desc = _re.sub(r"\s*\([^)]*\)", "", bl_desc).split(";")[0].strip()
            if diff is not None and abs(diff) >= 1.0:
                direction = "higher" if diff > 0 else "lower"
                paragraphs.append(
                    f"The {clean_desc} is {bl_fmt}, "
                    f"making this result {abs(diff):.1f}% {direction}."
                )
            else:
                paragraphs.append(
                    f"The {clean_desc} stands at {bl_fmt}, "
                    f"very close to this result."
                )

        # ── Structural insight ───────────────────────────────────────
        if si.get("available"):
            signal = si.get("strongest_signal", {})
            stype = signal.get("signal_type", "")
            desc_data = signal.get("description_data", {})
            if stype == "concentration":
                top10 = desc_data.get("top_10_percent_contribution")
                bot50 = desc_data.get("bottom_50_percent_contribution")
                if top10 is not None and bot50 is not None:
                    paragraphs.append(
                        f"The distribution shows significant concentration — "
                        f"the top 10% of transactions contribute "
                        f"{top10 * 100:.1f}% of the total, while the bottom "
                        f"50% account for only {bot50 * 100:.1f}%."
                    )
                else:
                    paragraphs.append(
                        "A small number of high-value transactions "
                        "contribute a disproportionate share of the total."
                    )
            elif stype == "skewness":
                skew_val = desc_data.get("skewness")
                if skew_val is not None:
                    paragraphs.append(
                        f"The distribution is notably skewed "
                        f"(skewness: {skew_val:.2f}), meaning the average "
                        f"is pulled by extreme values and may not represent "
                        f"the typical transaction."
                    )
                else:
                    paragraphs.append(
                        "The distribution is skewed — the average may not "
                        "represent the typical value."
                    )

        # ── Relational insight ───────────────────────────────────────
        if ri.get("available"):
            var = _col_label(ri.get("variable"))
            effect = ri.get("effect_type", "")
            if effect:
                paragraphs.append(
                    f"This metric is associated with {var}, "
                    f"showing a {effect} effect."
                )
            else:
                paragraphs.append(
                    f"This metric varies notably across {var}."
                )

        # ── Warnings ─────────────────────────────────────────────────
        if warnings:
            w_texts = [w.get("detail", "") for w in warnings if w.get("detail")]
            if w_texts:
                paragraphs.append(f"Note: {w_texts[0]}")

        # Replace "INR " with "₹" for user-facing fallback output
        # (_humanize uses "INR " to avoid LLM tokenizer issues, but
        #  the fallback goes directly to the user, not through the LLM)
        return "\n\n".join(paragraphs).replace("INR ", "₹")

_OP_LABELS = {
    "SUM": "total", "AVG": "average", "COUNT": "count",
    "MEDIAN": "median", "MAX": "maximum", "MIN": "minimum", "RATIO": "ratio",
    "PERCENTAGE_OF_TOTAL": "percentage share",
}


def _fmt(val: Any) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if abs(val) >= 1_000_000:
            return f"₹{val / 1_000_000:,.2f}M"
        if abs(val) >= 1_000:
            return f"₹{val:,.0f}"
        return f"{val:,.2f}"
    if isinstance(val, int):
        if abs(val) >= 1_000_000:
            return f"{val / 1_000_000:,.2f}M"
        return f"{val:,}"
    return str(val)


def _col_label(col: Optional[str]) -> str:
    if not col:
        return "the metric"
    return col.replace("_", " ").replace("amount (INR)", "transaction amount")


def _op_label(op: str) -> str:
    return _OP_LABELS.get(op, op.lower())


def _humanize(val: Any, key: str = "", is_currency: bool = True) -> Any:
    """Convert raw numeric values to explicit human-readable strings.

    Parameters
    ----------
    val         : the value to format
    key         : the dict key name (used to detect proportions, percentages)
    is_currency : if True, prefix with ₹. Set to False for COUNT operations
                  where values are counts, not money.
    """
    if isinstance(val, bool):
        return val
    if isinstance(val, dict):
        return {k: _humanize(v, key=k, is_currency=is_currency) for k, v in val.items()}
    if isinstance(val, list):
        return [_humanize(v, key=key, is_currency=is_currency) for v in val]
    if isinstance(val, (int, float)):
        n = float(val)
        abs_n = abs(n)
        kl = key.lower()

        # Skip formatting for non-numeric context keys
        _skip_keys = ("available", "is_grouped", "group_count")
        if kl in _skip_keys:
            return val

        # sample_size / count fields are always plain counts
        if "sample" in kl or "count" in kl:
            return f"{int(n):,}"

        # ── Keys that are NEVER currency (statistical measures) ──────
        _never_currency_hints = (
            "skewness", "coefficient", "p_value", "effect_size",
            "reliability", "rate", "signal_strength", "_cv",
        )
        key_is_stat = any(h in kl for h in _never_currency_hints)

        # Proportion fields (0-1 range) → multiply by 100 and show as %
        # Multiplier → show as "Nx" (e.g. 1.00x, 0.50x)
        if "multiplier" in kl:
            return f"{n:.2f}x"

        _proportion_hints = (
            "contribution", "proportion", "share",
            "percent", "fraction",
        )
        if any(h in kl for h in _proportion_hints) and abs_n <= 1.0:
            return f"{n * 100:.1f}%"

        # Fields that are already in percent (e.g. relative_difference)
        if "difference" in kl:
            return f"{n:.1f}%"

        # Statistical keys → plain number, never ₹
        if key_is_stat:
            if abs_n >= 1_000_000:
                return f"{n / 1_000_000:.2f} million"
            if abs_n >= 1_000:
                return f"{n:,.0f}"
            return f"{n:,.2f}"

        # Currency amounts (only if is_currency=True)
        # Use "INR " prefix instead of ₹ — the ₹ character's UTF-8 bytes
        # (E2 82 B9) cause llama3's tokenizer to bleed a "9" into the number.
        prefix = "INR " if is_currency else ""
        if abs_n >= 1_000_000_000:
            return f"{prefix}{n / 1_000_000_000:.2f} billion"
        if abs_n >= 1_000_000:
            return f"{prefix}{n / 1_000_000:.2f} million"
        if abs_n >= 1_000:
            return f"{prefix}{n:,.0f}"
        if abs_n == 0:
            return "0"
        # Whole-number floats (e.g. 48.0, 71.0) → show without decimals
        if n == int(n):
            return f"{prefix}{int(n):,}"
        return f"{prefix}{n:,.2f}"
    return val


def _slim_insight(insight: Dict[str, Any]) -> Dict[str, Any]:
    """Strip heavy / redundant fields and pre-format numbers.

    Aggressively trims to keep total JSON under ~800 tokens for fast
    CPU inference.  All numeric values are converted to human-readable
    strings with explicit units (million, billion, etc.) so the LLM
    cannot misinterpret magnitudes.

    COUNT operations get plain numbers (no ₹ prefix).
    """
    # Determine if this is a currency operation or a count
    operation = (insight.get("metadata", {}).get("operation", "")
                 or insight.get("primary_metric", {}).get("operation", ""))
    is_currency = operation not in ("COUNT", "RATIO", "PERCENTAGE_OF_TOTAL")

    slim: Dict[str, Any] = {}
    for key, val in insight.items():
        if key == "primary_metric":
            pm = dict(val)
            # If grouped, sort descending so the top group is explicit and stable.
            # Keep only top 5 entries for prompt compactness.
            v = pm.get("value")
            if isinstance(v, dict):
                sorted_items = sorted(
                    v.items(),
                    key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else 0,
                    reverse=True,
                )
                pm["value"] = dict(sorted_items[:5])
                if sorted_items:
                    pm["top_group"] = sorted_items[0][0]
                    pm["top_value"] = sorted_items[0][1]
                if len(v) > 5:
                    pm["_note"] = f"Top 5 of {len(v)} groups."
            slim[key] = _humanize(pm, is_currency=is_currency)
        elif key == "baseline":
            slim[key] = _humanize(val, is_currency=is_currency)
        elif key == "structural_insight":
            si = dict(val)
            si.pop("details", None)   # always drop heavy details
            si.pop("flags", None)     # boolean flags confuse the LLM
            slim[key] = _humanize(si, is_currency=is_currency)
        elif key == "relational_insight":
            ri = dict(val)
            ri.pop("details", None)
            ri.pop("flags", None)      # boolean flags confuse the LLM
            slim[key] = _humanize(ri, is_currency=is_currency)
        elif key == "warnings":
            # Keep only first warning's detail string
            if val:
                slim["warnings"] = [val[0].get("detail", "")]
        elif key == "metadata":
            # Keep only essential metadata fields
            m = val if isinstance(val, dict) else {}
            slim["metadata"] = {
                k: m[k] for k in ("operation", "target_column", "filters")
                if k in m
            }
        else:
            slim[key] = val
    return slim
