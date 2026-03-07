"""
main.py — Entry Point / Interactive Demo Runner
=================================================
Instantiates InsightXManager, accepts user input with a --new / --reply flag,
calls process_query(), and pretty-prints the result.

Usage
-----
    python main.py                          # interactive REPL
    python main.py --demo                   # run built-in demo queries
"""

from __future__ import annotations

import json
import sys
from typing import Any, Dict, Optional

from manager import InsightXManager
from engine import InsightEngine
from narrative import NarrativeGenerator


# ────────────────────────────────────────────────────────────────────────────
# Pretty-print helper
# ────────────────────────────────────────────────────────────────────────────

_CYAN    = "\033[96m"
_GREEN   = "\033[92m"
_YELLOW  = "\033[93m"
_RED     = "\033[91m"
_BOLD    = "\033[1m"
_RESET   = "\033[0m"


def _print_result(result) -> None:
    """Colourised output for the terminal."""
    status = result.status

    if status == "SUCCESS":
        print(f"\n{_GREEN}{_BOLD}[  SUCCESS  ]{_RESET}")
        print(json.dumps(result.logic, indent=2))
    elif status == "CLARIFICATION_REQUIRED":
        print(f"\n{_YELLOW}{_BOLD}[ CLARIFICATION REQUIRED ]{_RESET}")
        print(f"  {result.clarification_question}")
        print(f"  {_CYAN}(type your follow-up as a reply){_RESET}")
    else:  # ERROR
        print(f"\n{_RED}{_BOLD}[  ERROR  ]{_RESET}")
        for err in result.errors:
            print(f"  • {err}")


def _print_insight(insight: Dict[str, Any]) -> None:
    """Pretty-print the Module 2 structured insight."""
    print(f"\n{_BOLD}{'─' * 50}{_RESET}")
    print(f"{_GREEN}{_BOLD}[  MODULE 2 — INSIGHT  ]{_RESET}")
    print(f"{'─' * 50}")

    # ── Primary Metric ──────────────────────────────────────────────────
    pm = insight.get("primary_metric", {})
    val = pm.get("value")
    if isinstance(val, dict):
        print(f"\n  {_BOLD}Primary Metric{_RESET} ({pm.get('operation', '?')}, grouped)")
        for k, v in val.items():
            print(f"    {k}: {_format_number(v)}")
    else:
        print(f"\n  {_BOLD}Primary Metric{_RESET} ({pm.get('operation', '?')}): {_format_number(val)}")
    print(f"  Sample size: {pm.get('sample_size', '?')}")

    # ── Baseline ────────────────────────────────────────────────────────
    bl = insight.get("baseline", {})
    if bl.get("available"):
        diff = bl.get("relative_difference")
        arrow = "▲" if diff and diff > 0 else "▼" if diff and diff < 0 else "═"
        print(f"\n  {_BOLD}Baseline{_RESET}")
        print(f"    {bl.get('baseline_description', 'Global baseline')}: {_format_number(bl.get('baseline_value'))}")
        print(f"    Relative diff:   {arrow} {diff:+.2f}%" if diff is not None else "    Relative diff:   N/A")
        mult = bl.get("multiplier")
        if mult is not None:
            print(f"    Multiplier:      {mult:.4f}×")

    # ── Structural Insight ──────────────────────────────────────────────
    si = insight.get("structural_insight", {})
    if si.get("available"):
        signal = si.get("strongest_signal", {})
        stype = signal.get("signal_type", si.get("type", "?"))
        print(f"\n  {_BOLD}Structural Insight{_RESET}: {stype}")
        desc = signal.get("description_data", {})
        for k, v in desc.items():
            print(f"    {k}: {v}")

    # ── Relational Insight ──────────────────────────────────────────────
    ri = insight.get("relational_insight", {})
    if ri.get("available"):
        print(f"\n  {_BOLD}Relational Insight{_RESET}: {ri.get('variable', '?')}")
        print(f"    Effect size ({ri.get('effect_type', '?')}): {ri.get('effect_size', '?')}")
        print(f"    p-value: {ri.get('p_value', '?')}")
        desc = ri.get("description_data", {})
        for k, v in desc.items():
            if isinstance(v, dict):
                print(f"    {k}:")
                for k2, v2 in v.items():
                    print(f"      {k2}: {v2}")
            else:
                print(f"    {k}: {v}")
    elif ri.get("reason"):
        print(f"\n  {_BOLD}Relational Insight{_RESET}: none ({ri['reason']})")

    # ── Warnings ────────────────────────────────────────────────────────
    warns = insight.get("warnings", [])
    if warns:
        print(f"\n  {_YELLOW}{_BOLD}Warnings{_RESET}")
        for w in warns:
            print(f"    ⚠ [{w.get('code', '?')}] {w.get('detail', '')}")

    print(f"{'─' * 50}")


def _print_narrative(text: str) -> None:
    """Print the Module 3 narrative with a header."""
    print(f"\n{_BOLD}{'─' * 50}{_RESET}")
    print(f"{_GREEN}{_BOLD}[  MODULE 3 — NARRATIVE  ]{_RESET}")
    print(f"{'─' * 50}")
    print()
    print(text)
    print(f"{'─' * 50}")


def _format_number(val: Any) -> str:
    """Format a number for display (with comma separators)."""
    if val is None:
        return "N/A"
    if isinstance(val, float):
        if abs(val) >= 1000:
            return f"{val:,.2f}"
        return f"{val:.4f}"
    if isinstance(val, int):
        return f"{val:,}"
    return str(val)


# ────────────────────────────────────────────────────────────────────────────
# Interactive REPL
# ────────────────────────────────────────────────────────────────────────────

def run_repl() -> None:
    """Simple Read-Eval-Print loop."""
    mgr = InsightXManager()
    engine = InsightEngine()
    narrator = NarrativeGenerator()
    print(f"{_BOLD}╔══════════════════════════════════════════╗{_RESET}")
    print(f"{_BOLD}║  InsightX — Full Pipeline (M1+M2+M3)    ║{_RESET}")
    print(f"{_BOLD}╚══════════════════════════════════════════╝{_RESET}")
    print()
    print("Commands:")
    print("  Type your question to start a NEW query.")
    print("  Prefix with /reply to send a follow-up reply.")
    print("  /history  — show conversation history")
    print("  /reset    — clear conversation history")
    print("  /quit     — exit")
    print()

    while True:
        try:
            raw = input(f"{_CYAN}InsightX > {_RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not raw:
            continue

        lower = raw.lower()

        if lower in ("/quit", "/exit", "/q"):
            print("Goodbye!")
            break

        if lower == "/history":
            if mgr.chat_history:
                for turn in mgr.chat_history:
                    role = turn["role"].upper()
                    print(f"  [{role}] {turn['content'][:120]}")
            else:
                print("  (empty)")
            continue

        if lower == "/reset":
            mgr.reset_history()
            print("  History cleared.")
            continue

        is_reply = False
        query = raw
        if lower.startswith("/reply "):
            is_reply = True
            query = raw[7:].strip()

        result = mgr.process_query(query, is_reply=is_reply)
        _print_result(result)

        # If Module 1 succeeded, run Module 2 insight engine
        if result.status == "SUCCESS" and result.logic:
            try:
                insight = engine.run(result.logic)
                _print_insight(insight)
                narrative = narrator.generate(insight, user_query=query)
                _print_narrative(narrative)
            except Exception as exc:
                print(f"{_RED}  Module 2/3 error: {exc}{_RESET}")


# ────────────────────────────────────────────────────────────────────────────
# CLI entry
# ────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Runs the interactive Read-Eval-Print Loop (REPL)."""
    run_repl()


if __name__ == "__main__":
    main()
