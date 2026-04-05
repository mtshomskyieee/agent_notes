from __future__ import annotations

import pytest

from agent_patterns.clarify import (
    build_clarification_question,
    detect_ambiguity,
    detect_ambiguity_heuristic,
)


def test_heuristic_detects_report_phrase() -> None:
    assert detect_ambiguity_heuristic("Can you pull the report?") is True


def test_heuristic_clear_request() -> None:
    assert detect_ambiguity_heuristic("What is 2+2?") is False


@pytest.mark.asyncio
async def test_detect_ambiguity_with_async_judge() -> None:
    async def judge(_: str) -> bool:
        return True

    assert await detect_ambiguity("anything", llm_judge=judge) is True


@pytest.mark.asyncio
async def test_detect_ambiguity_defaults_to_heuristic() -> None:
    assert await detect_ambiguity("do that thing") is True


def test_build_clarification_question() -> None:
    q = build_clarification_question(("weekly pipeline summary", "monthly close forecast"))
    assert "weekly pipeline summary" in q
    assert "monthly close forecast" in q
