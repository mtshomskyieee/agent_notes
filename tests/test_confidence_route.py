from __future__ import annotations

import pytest

from agent_patterns.confidence_route import (
    TIER_DIRECT_HIGH,
    RoutedIntent,
    route_message,
)


@pytest.mark.asyncio
async def test_high_confidence_faq_uses_direct() -> None:
    calls: list[str] = []

    async def direct(s: str) -> str:
        calls.append("direct")
        return s

    async def rag(_: str) -> str:
        calls.append("rag")
        return "ctx"

    async def agent(_: str) -> str:
        calls.append("agent")
        return "no"

    out = await route_message(
        "What are your hours?",
        RoutedIntent(type="faq", confidence=TIER_DIRECT_HIGH + 0.01),
        direct_llm=direct,
        rag_lookup=rag,
        agent_workflow=agent,
    )
    assert out == "What are your hours?"
    assert calls == ["direct"]


@pytest.mark.asyncio
async def test_knowledge_query_uses_rag() -> None:
    calls: list[str] = []

    async def direct(s: str) -> str:
        calls.append("direct")
        return f"LLM:{s}"

    async def rag(_: str) -> str:
        calls.append("rag")
        return "KB:policy section 3"

    async def agent(_: str) -> str:
        calls.append("agent")
        return "no"

    out = await route_message(
        "What is the refund policy?",
        RoutedIntent(type="knowledge_query", confidence=0.2),
        direct_llm=direct,
        rag_lookup=rag,
        agent_workflow=agent,
    )
    assert "KB:policy section 3" in out
    assert "refund policy" in out
    assert calls == ["rag", "direct"]


@pytest.mark.asyncio
async def test_low_confidence_non_faq_uses_agent() -> None:
    calls: list[str] = []

    async def direct(_: str) -> str:
        calls.append("direct")
        return "d"

    async def rag(_: str) -> str:
        calls.append("rag")
        return "r"

    async def agent(s: str) -> str:
        calls.append("agent")
        return f"AGENT:{s}"

    out = await route_message(
        "Reconcile Q3 books across three systems",
        RoutedIntent(type="complex_task", confidence=0.9),
        direct_llm=direct,
        rag_lookup=rag,
        agent_workflow=agent,
    )
    assert "AGENT:" in out
    assert calls == ["agent"]


@pytest.mark.asyncio
async def test_faq_below_threshold_not_direct() -> None:
    calls: list[str] = []

    async def direct(_: str) -> str:
        calls.append("direct")
        return "d"

    async def rag(_: str) -> str:
        calls.append("rag")
        return "ctx"

    async def agent(s: str) -> str:
        calls.append("agent")
        return s

    await route_message(
        "FAQ but uncertain",
        RoutedIntent(type="faq", confidence=TIER_DIRECT_HIGH - 0.01),
        direct_llm=direct,
        rag_lookup=rag,
        agent_workflow=agent,
    )
    assert calls == ["agent"]
