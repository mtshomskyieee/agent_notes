"""Pattern 1: Thin shell / fat agent - fast ack, intent, simple vs agent path."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Literal

from openai import AsyncOpenAI

from agent_patterns.config import SHELL_MODEL, get_settings

IntentKind = Literal["simple_reply", "agent_workflow"]


@dataclass(frozen=True)
class Intent:
    """Result of lightweight intent classification."""

    kind: IntentKind
    label: str
    confidence: float


INSTANT_ACK = "On it - pulling that together..."

_CLASSIFIER_SYSTEM = """You classify user messages for a chat assistant.
Return JSON only: {"kind": "simple_reply" | "agent_workflow", "label": string, "confidence": number 0-1}
- simple_reply: greetings, thanks, tiny talk, or FAQ that needs no tools/data
- agent_workflow: needs retrieval, multi-step work, external data, or substantive analysis
"""


async def classify_intent(
    user_input: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str = SHELL_MODEL,
) -> Intent:
    """Single fast LLM call (JSON) to choose simple vs agent path."""
    settings = get_settings()
    api_key = settings.openai_api_key
    own_client = client is None
    if client is None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set (check open_ai.env)")
        client = AsyncOpenAI(api_key=api_key)
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _CLASSIFIER_SYSTEM},
                {"role": "user", "content": user_input},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        data: dict[str, Any] = json.loads(raw)
        kind = data.get("kind", "agent_workflow")
        if kind not in ("simple_reply", "agent_workflow"):
            kind = "agent_workflow"
        return Intent(
            kind=kind,  # type: ignore[arg-type]
            label=str(data.get("label", "")),
            confidence=float(data.get("confidence", 0.5)),
        )
    finally:
        if own_client:
            await client.close()


async def handle_user_message(
    user_input: str,
    *,
    simple_reply_fn: Callable[[str], Awaitable[str]],
    agent_task_fn: Callable[[str], Awaitable[None]],
    classify: Callable[[str], Awaitable[Intent]] | None = None,
) -> tuple[str, Intent]:
    """Instant ack + branch: await simple reply or fire-and-forget agent task."""
    intent = await (classify or classify_intent)(user_input)
    if intent.kind == "simple_reply":
        text = await simple_reply_fn(user_input)
        return text, intent
    await agent_task_fn(user_input)
    return INSTANT_ACK, intent
