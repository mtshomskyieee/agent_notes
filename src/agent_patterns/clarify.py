"""Pattern 6: Interrupt & clarify - cheap ambiguity check before heavy agent work."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

_AMBIGUOUS_PATTERNS = (
    re.compile(r"\bthe report\b", re.I),
    re.compile(r"\bthat (one|thing)\b", re.I),
    re.compile(r"\bdo it\b", re.I),
)


def detect_ambiguity_heuristic(message: str) -> bool:
    """Rule-based signals for underspecified requests (demo)."""
    return any(p.search(message) for p in _AMBIGUOUS_PATTERNS)


async def detect_ambiguity(
    message: str,
    *,
    llm_judge: Callable[[str], Awaitable[bool]] | None = None,
) -> bool:
    """If an async judge is provided, use it; else use heuristics."""
    if llm_judge is not None:
        return await llm_judge(message)
    return detect_ambiguity_heuristic(message)


def build_clarification_question(options: tuple[str, ...]) -> str:
    opts = " or ".join(options)
    return f"Sure! Which one - the {opts}?"
