"""Math-specific ambiguity before invoking the agent (pattern: interrupt & clarify)."""

from __future__ import annotations

import re

_VAGUE_MATH = (
    re.compile(r"^\s*(what'?s\s+the\s+answer|solve\s+it|do\s+this)\s*\??\s*$", re.I),
    re.compile(r"\bthis\s+problem\b", re.I),
)


def is_vague_math_request(message: str) -> bool:
    """True when the student points at an unspecified problem."""
    stripped = message.strip()
    if len(stripped) < 80 and any(p.search(stripped) for p in _VAGUE_MATH):
        if not any(c.isdigit() for c in stripped) and "=" not in stripped:
            return True
    return False


def math_clarification_question() -> str:
    return (
        "Sure - paste the full problem (or a photo description), "
        "or tell me the topic (e.g. quadratic formula vs completing the square)."
    )
