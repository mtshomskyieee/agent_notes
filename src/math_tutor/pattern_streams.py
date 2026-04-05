"""Stream and non-stream helpers for UI/API pattern demos (agent_patterns + math_tutor)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any, Literal

from openai import AsyncOpenAI

from agent_patterns.config import AGENT_MODEL, SHELL_MODEL, get_settings
from agent_patterns.streaming_agent import stream_agent_events
from agent_patterns.thin_shell import INSTANT_ACK, classify_intent
from math_tutor.service import MathTutor

PatternId = Literal["math_tutor", "thin_shell", "streaming_agent"]


async def stream_thin_shell_demo(user_input: str) -> AsyncIterator[dict[str, Any]]:
    """Thin shell: classify, emit intent meta, then stream either a quick reply or ack + substantive answer."""
    intent = await classify_intent(user_input)
    yield {
        "meta": {
            "pattern": "thin_shell",
            "intent": {
                "kind": intent.kind,
                "label": intent.label,
                "confidence": intent.confidence,
            },
        }
    }
    settings = get_settings()
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set (check open_ai.env)")
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    try:
        if intent.kind == "simple_reply":
            system = (
                "You are a friendly assistant. Keep replies short (1–3 sentences) "
                "for small talk, thanks, or quick questions."
            )
            model = SHELL_MODEL
        else:
            yield {"text": INSTANT_ACK + "\n\n"}
            system = (
                "You are the 'agent workflow' behind a thin-shell chat UX. The user already saw a quick "
                "'on it' acknowledgment. Now give a substantive, helpful answer."
            )
            model = AGENT_MODEL
        stream = await client.chat.completions.create(
            model=model,
            temperature=0.3,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_input},
            ],
            stream=True,
        )
        async for chunk in stream:
            choice = chunk.choices[0] if chunk.choices else None
            delta = choice.delta.content if choice and choice.delta else None
            if delta:
                yield {"text": delta}
    finally:
        await client.close()


async def stream_streaming_agent_demo(query: str) -> AsyncIterator[dict[str, Any]]:
    yield {"meta": {"pattern": "streaming_agent", "note": "LangGraph + tools (fetch_deals); tool/status lines + tokens"}}
    async for part in stream_agent_events(query):
        yield {"text": part}


async def stream_by_pattern(
    pattern: PatternId,
    *,
    message: str,
    tutor: MathTutor,
) -> AsyncIterator[dict[str, Any]]:
    if pattern == "math_tutor":
        async for chunk in tutor.stream_answer(message):
            yield {"text": chunk}
        return
    if pattern == "thin_shell":
        async for ev in stream_thin_shell_demo(message):
            yield ev
        return
    if pattern == "streaming_agent":
        async for ev in stream_streaming_agent_demo(message):
            yield ev
        return
    raise ValueError(f"unknown pattern: {pattern}")


async def collect_stream_text(events: AsyncIterator[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
    parts: list[str] = []
    meta: dict[str, Any] | None = None
    async for ev in events:
        if "meta" in ev:
            meta = ev["meta"]
        if "text" in ev:
            parts.append(ev["text"])
    return "".join(parts), meta
