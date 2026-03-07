"""
narrative — Module 3: Narrative Generator
===========================================
Converts Module 2's structured insight JSON into a clear,
executive-style textual explanation.

Rules
-----
• Never recomputes statistics — relies *only* on the structured input.
• Never accesses the dataset.
• Never uses causal language ("caused by", "leads to", etc.).
• Professional, concise, executive tone.
"""

from .narrative_generator import NarrativeGenerator          # noqa: F401

__all__ = ["NarrativeGenerator"]
