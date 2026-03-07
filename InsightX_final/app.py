"""
app.py — InsightX Streamlit Chat Interface (standalone)
=========================================================
Runs entirely inside Streamlit — no separate API server.
    streamlit run app.py

Features
--------
  1. Insight text with woven numbers — displayed exactly as returned by backend
  2. Dropdown for relevant statistics — dynamically populated from backend response
  3. Reply buttons instead of typing commands
  4. Narration uses the default Ollama model
  5. Auto-generated charts from backend-provided data
  6. Light-mode UI throughout
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import streamlit as st

# ── Ensure project root is on sys.path ───────────────────────────────────

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from manager import InsightXManager
from engine import InsightEngine
from narrative import NarrativeGenerator

# ── Page Config ──────────────────────────────────────────────────────────

st.set_page_config(
    page_title="InsightX",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Light-Mode CSS (Plain & Simple) ──────────────────────────────────────

st.markdown("""
<style>
/* ---- Global light background ---- */
.stApp { background-color: #fafafa; }
section[data-testid="stSidebar"] {
    background-color: #fafafa;
    border: none;
}

/* ---- Chat bubbles (Plain, no fancy borders/shadows, white text) ---- */
.user-msg {
    background: #a0a0a0; 
    color: #ffffff; 
    padding: 12px; 
    margin: 10px 0;
    font-size: 15px;
}
.bot-msg {
    background: #b0b0b0; 
    color: #ffffff; 
    padding: 12px; 
    margin: 10px 0;
    font-size: 15px; 
    line-height: 1.7;
}
.clarification-msg {
    background: #c0c0c0; 
    color: #ffffff; 
    padding: 12px; 
    margin: 10px 0;
}
.error-msg {
    background: #d9534f; 
    color: #ffffff; 
    padding: 12px; 
    margin: 10px 0;
}

/* ---- Badges ---- */
.warning-badge, .narrator-badge {
    background: transparent; 
    color: #ffffff;
    padding: 0; 
    font-size: 12px;
    display: block; 
    margin-top: 8px;
}

/* ---- Header ---- */
.main-header { text-align: left; padding: 10px 0; }
.main-header h1 { color: #666666; font-size: 2.2em; margin-bottom: 2px; }
.main-header p  { color: #888888; font-size: 1em; }

/* ---- Buttons ---- */
div.stButton > button {
    border-radius: 0px; 
    border: 1px solid #cccccc;
    background: #ffffff;
    color: #333333;
}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
#  Cached Backend Singletons — NO backend code is modified
# ══════════════════════════════════════════════════════════════════════════

@st.cache_resource
def _get_manager() -> InsightXManager:
    try:
        return InsightXManager()
    except Exception as e:
        st.error(
            f"Failed to initialize InsightXManager: {e}\n\n"
            "Make sure Ollama is running: `ollama serve`"
        )
        st.stop()

@st.cache_resource
def _get_engine() -> InsightEngine:
    try:
        return InsightEngine()
    except Exception as e:
        st.error(f"Failed to initialize InsightEngine: {e}")
        st.stop()

@st.cache_resource
def _get_ollama_narrator() -> NarrativeGenerator:
    try:
        return NarrativeGenerator()
    except Exception as e:
        st.error(f"Failed to initialize NarrativeGenerator: {e}")
        st.stop()

# ══════════════════════════════════════════════════════════════════════════
#  Session State
# ══════════════════════════════════════════════════════════════════════════

def _init_state():
    defaults = {
        "messages": [],
        "awaiting_reply": False,
        "reply_options": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ══════════════════════════════════════════════════════════════════════════
#  Suggested Starter Queries
# ══════════════════════════════════════════════════════════════════════════

SUGGESTED_QUERIES = [
    "What is the total transaction amount for Delhi?",
    "Compare average transaction amounts across banks",
    "Which merchant category has the highest total amount?",
    "How many failed transactions per state?",
    "Average transaction amount by age group",
    "Show me the total amount for grocery transactions",
    "What is the count of transactions by device type?",
    "Total amount by merchant category for Mumbai",
]

# ══════════════════════════════════════════════════════════════════════════
#  Pipeline Runner — calls backend directly, does narration toggle here
# ══════════════════════════════════════════════════════════════════════════

def _run_pipeline(query: str, is_reply: bool) -> Dict[str, Any]:
    """Run M1 → M2 → M3 and return a structured dict for the UI."""
    try:
        mgr = _get_manager()
        engine = _get_engine()
    except Exception as e:
        return {"status": "error", "errors": [str(e)]}

    # ── Module 1 — Semantic Interpreter (always backend) ─────────────
    try:
        result = mgr.process_query(query, is_reply=is_reply)
    except Exception as e:
        return {"status": "error", "errors": [f"Module 1 (Interpreter) error: {e}"]}

    if result.status == "ERROR":
        return {"status": "error", "errors": result.errors or ["Unknown error"]}

    if result.status == "CLARIFICATION_REQUIRED":
        return {
            "status": "clarification",
            "clarification_question": result.clarification_question,
            "reply_options": _extract_reply_options(result.clarification_question),
        }

    # ── Module 2 — Insight Engine (always backend) ───────────────────
    try:
        insight = engine.run(result.logic)
    except Exception as exc:
        return {"status": "error", "errors": [f"Module 2 (Insight Engine) error: {exc}"]}

    # ── Module 3 — Narration (Ollama) ────────
    narrator_used = "ollama"
    narrator_warning = None

    try:
        ollama = _get_ollama_narrator()
        narrative = ollama.generate(insight, user_query=query)
    except Exception as exc:
        # Provide fallback narrative if Ollama fails
        narrative = (
            f"[Narrative generation unavailable: {exc}]\n\n"
            "InsightX has completed the data analysis but could not generate "
            "the narrative explanation. The structured analysis results are "
            "available in the statistics panel below."
        )
        narrator_warning = "Narrative generation failed"

    return {
        "status": "success",
        "logic": result.logic,
        "insight": insight,
        "narrative": narrative,
        "narrator_used": narrator_used,
        "narrator_warning": narrator_warning,
    }

# ══════════════════════════════════════════════════════════════════════════
#  Reply-Option Extraction (parse clarification into buttons)
# ══════════════════════════════════════════════════════════════════════════

def _extract_reply_options(question: Optional[str]) -> List[str]:
    if not question:
        return []
    q = question.lower()

    # Operation ambiguity
    op_hints = ("total", "average", "median", "count", "maximum", "minimum",
                "sum", "mean", "frequency", "most", "highest", "lowest")
    if any(h in q for h in op_hints):
        return ["Total", "Average", "Median", "Count", "Maximum", "Minimum"]

    # Column ambiguity
    col_map = {
        "sender_bank": "Sender Bank", "receiver_bank": "Receiver Bank",
        "sender_state": "Sender State", "receiver_state": "Receiver State",
        "sender_age_group": "Sender Age Group",
        "receiver_age_group": "Receiver Age Group",
        "merchant_category": "Merchant Category",
        "transaction_type": "Transaction Type",
        "device_type": "Device Type",
        "day_of_week": "Day of Week", "hour_of_day": "Hour of Day",
    }
    options = [label for key, label in col_map.items()
               if key in q or label.lower() in q]
    if options:
        return options

    # Yes / No
    if any(kw in q for kw in ("would you like", "do you mean", "confirm")):
        return ["Yes", "No"]

    return []

# ══════════════════════════════════════════════════════════════════════════
#  Rendering — narrative text (preserved exactly), stats dropdown, chart
# ══════════════════════════════════════════════════════════════════════════

def _render_user_message(text: str):
    st.markdown(f'<div class="user-msg">🧑 &nbsp; {text}</div>',
                unsafe_allow_html=True)


def _render_bot_narrative(narrative: str, narrator_used: str = "",
                          narrator_warning: str = ""):
    """Display the narrative text EXACTLY as returned by backend."""
    warning_html = ""
    if narrator_warning:
        warning_html = f'<div class="warning-badge">⚠️ {narrator_warning}</div>'

    badge_html = ""
    if narrator_used:
        label = "Ollama (llama3)"
        badge_html = f'<div class="narrator-badge">Narrated by: {label}</div>'

    # Preserve the exact paragraph structure from backend
    narrative_html = narrative.replace("\n\n", "</p><p>").replace("\n", "<br>")
    narrative_html = f"<p>{narrative_html}</p>"

    st.markdown(
        f'<div class="bot-msg">📊 &nbsp; {narrative_html}'
        f'{warning_html}{badge_html}</div>',
        unsafe_allow_html=True,
    )


def _render_clarification(question: str):
    st.markdown(
        f'<div class="clarification-msg">🤔 &nbsp; {question}</div>',
        unsafe_allow_html=True,
    )


def _render_error(errors: List[str]):
    st.markdown(
        f'<div class="error-msg">❌ &nbsp; {"<br>".join(errors)}</div>',
        unsafe_allow_html=True,
    )


def _render_stats_dropdown(insight: Dict[str, Any], key_suffix: str):
    """Dropdown populated from all relevant backend-returned statistics."""
    if not insight:
        return

    # Determine if the operation is currency-based
    meta = insight.get("metadata", {})
    pm = insight.get("primary_metric", {})
    op = pm.get("operation", meta.get("operation", "?"))
    is_currency = op not in ("COUNT", "RATIO", "PERCENTAGE_OF_TOTAL", "?")

    # Collect every piece of data the backend returned
    stats: Dict[str, Any] = {}

    # Primary metric
    val = pm.get("value")
    if isinstance(val, dict):
        for k, v in val.items():
            stats[f"{op} — {k}"] = _fmt(v, is_currency=is_currency)
    elif val is not None:
        stats[f"{op} result"] = _fmt(val, is_currency=is_currency)
    if pm.get("sample_size") is not None:
        stats["Sample size"] = f"{pm['sample_size']:,}"

    # Baseline
    bl = insight.get("baseline", {})
    if bl.get("available"):
        bl_desc = bl.get("baseline_description", "")
        # Build a human-friendly label from the description instead of
        # the generic word "Baseline".  e.g. "Avg count per sender state"
        bl_label = _baseline_label(bl_desc)
        if bl.get("baseline_value") is not None:
            stats[bl_label] = _fmt(bl["baseline_value"], is_currency=is_currency)
        if bl.get("relative_difference") is not None:
            stats["Relative difference"] = f"{bl['relative_difference']:+.2f}%"
        if bl.get("multiplier") is not None:
            stats["Multiplier"] = f"{bl['multiplier']:.4f}×"

    # Structural insight
    si = insight.get("structural_insight", {})
    if si.get("available"):
        signal = si.get("strongest_signal", {})
        stype = signal.get("signal_type", si.get("type", ""))
        if stype:
            stats["Structural type"] = stype
        for k, v in signal.get("description_data", {}).items():
            label = k.replace("_", " ").title()
            stats[f"Structural — {label}"] = (
                _fmt(v, is_currency=False, key=k) if isinstance(v, (int, float)) else str(v)
            )

    # Relational insight
    ri = insight.get("relational_insight", {})
    if ri.get("available"):
        if ri.get("variable"):
            stats["Relational variable"] = ri["variable"]
        if ri.get("effect_size") is not None:
            stats["Effect size"] = str(ri["effect_size"])
        if ri.get("effect_type"):
            stats["Effect type"] = ri["effect_type"]
        for k, v in ri.get("description_data", {}).items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    stats[f"Relational — {k} — {k2}"] = (
                        _fmt(v2, is_currency=False, key=k2) if isinstance(v2, (int, float)) else str(v2)
                    )
            else:
                stats[f"Relational — {k}"] = (
                    _fmt(v, is_currency=False, key=k) if isinstance(v, (int, float)) else str(v)
                )

    # Warnings
    for i, w in enumerate(insight.get("warnings", [])):
        if isinstance(w, dict) and w.get("detail"):
            stats[f"Warning {i+1}"] = w["detail"]

    if not stats:
        return

    with st.expander("📊 View Relevant Statistics", expanded=False):
        for label, value in stats.items():
            st.markdown(f"**{label}:** {value}")


def _render_chart(insight: Dict[str, Any], key_suffix: str):
    """Auto-generate a chart from backend-provided grouped data."""
    pm = insight.get("primary_metric", {})
    val = pm.get("value")
    op = pm.get("operation", "")
    meta = insight.get("metadata", {})
    target = meta.get("target_column", "")

    if not isinstance(val, dict) or len(val) < 2:
        return  # No graphable grouped data

    import pandas as pd

    # Sort by value descending
    sorted_items = sorted(val.items(),
                          key=lambda kv: kv[1] if isinstance(kv[1], (int, float)) else 0,
                          reverse=True)
    labels = [str(k) for k, _ in sorted_items]
    values = [v if isinstance(v, (int, float)) else 0 for _, v in sorted_items]

    df = pd.DataFrame({"Category": labels, "Value": values})

    # Determine chart type
    time_cols = {"day_of_week", "hour_of_day", "month", "timestamp"}
    group_by = meta.get("group_by", []) or []
    is_time = any(g in time_cols for g in group_by) if group_by else False

    col_label = (target or "").replace("_", " ").title()
    chart_title = f"{op} of {col_label}" if col_label else op

    with st.expander("📈 Chart", expanded=True):
        if is_time:
            st.line_chart(df.set_index("Category")["Value"])
        else:
            st.bar_chart(df.set_index("Category")["Value"])
        st.caption(chart_title)


def _baseline_label(desc: str) -> str:
    """Turn a baseline_description into a short, readable stats label.

    Examples of desc → label:
      "average sum per sender state (10 categories)"  → "Avg sum per sender state"
      "average count per sender state (10 categories)" → "Avg count per sender state"
      "global avg"                                      → "Global avg"
      "global max"                                      → "Global max"
      "total transactions (250,000); filtered count …"  → "Total transactions"
      "average across 10 sender state groups"           → "Avg across sender state groups"
    """
    if not desc:
        return "Comparison value"
    import re
    # Strip parenthetical counts like "(10 categories)" or "(250,000)"
    s = re.sub(r"\s*\([^)]*\)", "", desc).strip()
    # Strip everything after ";" (rate explanation)
    s = s.split(";")[0].strip()
    # Capitalize first letter, replace "average" with "Avg" for brevity
    s = s[0].upper() + s[1:] if s else "Comparison value"
    s = re.sub(r"(?i)^average\b", "Avg", s)
    return s or "Comparison value"


def _fmt(val, is_currency: bool = True, key: str = "") -> str:
    """Format a value for the stats dropdown.

    Parameters
    ----------
    val         : the value to format
    is_currency : True for SUM/AVG/MAX/MIN on monetary columns, False for COUNT/RATIO
    key         : the dict key name — used to auto-detect proportions, multipliers, etc.
    """
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, float):
        kl = key.lower()
        # Proportions (0-1 range with proportion-like key names)
        if any(h in kl for h in ("contribution", "proportion", "share",
                                  "percent", "fraction")) and abs(val) <= 1.0:
            return f"{val * 100:.1f}%"
        # Currency amounts
        if is_currency:
            if abs(val) >= 1_000_000:
                return f"₹{val / 1_000_000:,.2f}M"
            if abs(val) >= 1_000:
                return f"₹{val:,.0f}"
            return f"₹{val:,.2f}"
        # Non-currency numbers (COUNT, RATIO, etc.)
        if abs(val) >= 1_000_000:
            return f"{val / 1_000_000:,.2f}M"
        if abs(val) >= 1_000:
            return f"{val:,.0f}"
        return f"{val:,.2f}"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


# ══════════════════════════════════════════════════════════════════════════
#  Handle response → session state
# ══════════════════════════════════════════════════════════════════════════

def _handle_response(data: Dict[str, Any]):
    status = data.get("status", "error")

    if status == "success":
        st.session_state.awaiting_reply = False
        st.session_state.reply_options = []
        st.session_state.messages.append({
            "role": "assistant", "type": "success",
            "narrative": data.get("narrative", ""),
            "insight": data.get("insight"),
            "narrator_used": data.get("narrator_used", ""),
            "narrator_warning": data.get("narrator_warning", ""),
        })
    elif status == "clarification":
        q = data.get("clarification_question", "Could you provide more details?")
        opts = data.get("reply_options", [])
        st.session_state.awaiting_reply = True
        st.session_state.reply_options = opts
        st.session_state.messages.append({
            "role": "assistant", "type": "clarification",
            "question": q, "reply_options": opts,
        })
    else:
        st.session_state.awaiting_reply = False
        st.session_state.reply_options = []
        st.session_state.messages.append({
            "role": "assistant", "type": "error",
            "errors": data.get("errors", ["An unexpected error occurred."]),
        })


# ══════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Settings")

    # ── Narrator toggle ──────────────────────────────────────────────
    st.markdown("### Narration Model")
    st.caption(
        "Narration (Module 3) uses the default Ollama model."
    )
    st.info("Using Our Model (Ollama) for narration.")

    st.markdown("---")

    # ── New conversation button ──────────────────────────────────────
    if st.button("🔄 New Conversation", use_container_width=True):
        _get_manager().reset_history()
        st.session_state.messages = []
        st.session_state.awaiting_reply = False
        st.session_state.reply_options = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 About InsightX")
    st.caption(
        "InsightX converts natural-language questions about UPI transaction "
        "data into structured analytical insights with executive narratives.\n\n"
        "**Pipeline:** NL Question → Semantic Interpreter (M1) → "
        "Insight Engine (M2) → Narrative Generator (M3)"
    )


# ══════════════════════════════════════════════════════════════════════════
#  MAIN AREA
# ══════════════════════════════════════════════════════════════════════════

st.markdown(
    '<div class="main-header">'
    '<h1>📊 InsightX</h1>'
    '<p>Ask anything about Indian UPI transaction data (250K records, 2024)</p>'
    '</div>',
    unsafe_allow_html=True,
)

# ── Render chat history ──────────────────────────────────────────────────

for idx, msg in enumerate(st.session_state.messages):
    if msg["role"] == "user":
        _render_user_message(msg["text"])
    elif msg["role"] == "assistant":
        if msg["type"] == "success":
            _render_bot_narrative(
                msg["narrative"],
                narrator_used=msg.get("narrator_used", ""),
                narrator_warning=msg.get("narrator_warning", ""),
            )
            _render_stats_dropdown(msg.get("insight"), key_suffix=str(idx))
            if msg.get("insight"):
                _render_chart(msg["insight"], key_suffix=str(idx))
        elif msg["type"] == "clarification":
            _render_clarification(msg["question"])
        elif msg["type"] == "error":
            _render_error(msg.get("errors", []))


# ── Reply buttons (when awaiting clarification) ─────────────────────────

if st.session_state.awaiting_reply and st.session_state.reply_options:
    st.markdown("**Quick replies:**")
    cols = st.columns(min(len(st.session_state.reply_options), 5))
    for i, opt in enumerate(st.session_state.reply_options):
        with cols[i % len(cols)]:
            if st.button(opt, key=f"reply_{opt}_{len(st.session_state.messages)}",
                         use_container_width=True):
                st.session_state.messages.append({"role": "user", "text": opt})
                st.session_state.awaiting_reply = False
                with st.spinner(f"Processing reply: {opt} …"):
                    data = _run_pipeline(opt, is_reply=True)
                    _handle_response(data)
                st.rerun()
    st.caption("Or type a custom reply below:")


# ── Starter suggestions (empty chat only) ────────────────────────────────

if not st.session_state.messages:
    st.markdown("### 💡 Try asking:")
    cols = st.columns(2)
    for i, suggestion in enumerate(SUGGESTED_QUERIES):
        with cols[i % 2]:
            if st.button(suggestion, key=f"suggest_{i}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "text": suggestion})
                with st.spinner("Analyzing …"):
                    data = _run_pipeline(suggestion, is_reply=False)
                    _handle_response(data)
                st.rerun()


# ── Chat input ───────────────────────────────────────────────────────────

prompt = st.chat_input(
    "Ask a question about UPI transactions …"
    if not st.session_state.awaiting_reply
    else "Type your reply …"
)

if prompt:
    st.session_state.messages.append({"role": "user", "text": prompt})
    is_reply = st.session_state.awaiting_reply

    with st.spinner("Analyzing …" if not is_reply else "Processing reply …"):
        data = _run_pipeline(prompt, is_reply=is_reply)
        _handle_response(data)
    st.rerun()
