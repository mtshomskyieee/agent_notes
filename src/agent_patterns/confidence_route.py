"""Pattern 2: Confidence routing - three tiers by intent confidence and type."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

IntentType = Literal["faq", "knowledge_query", "complex_task"]


@dataclass(frozen=True)
class RoutedIntent:
    type: IntentType
    confidence: float


TIER_DIRECT_HIGH = 0.85


async def route_message(
    user_input: str,
    intent: RoutedIntent,
    *,
    direct_llm: Callable[[str], Awaitable[str]],
    rag_lookup: Callable[[str], Awaitable[str]],
    agent_workflow: Callable[[str], Awaitable[str]],
) -> str:
    """Pick direct LLM, RAG+LLM, or full agent (matches pipeline.md sketch)."""
    if intent.confidence > TIER_DIRECT_HIGH and intent.type == "faq":
        return await direct_llm(user_input)
    if intent.type == "knowledge_query":
        context = await rag_lookup(user_input)
        return await _llm_with_context(user_input, context, direct_llm)
    return await agent_workflow(user_input)


async def _llm_with_context(
    user_input: str,
    context: str,
    direct_llm: Callable[[str], Awaitable[str]],
) -> str:
    combined = f"Context:\n{context}\n\nUser:\n{user_input}"
    return await direct_llm(combined)
