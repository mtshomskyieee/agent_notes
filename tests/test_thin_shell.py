from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_patterns.thin_shell import (
    INSTANT_ACK,
    Intent,
    classify_intent,
    handle_user_message,
)


@pytest.mark.asyncio
async def test_handle_simple_reply_path() -> None:
    async def classify(_: str) -> Intent:
        return Intent(kind="simple_reply", label="hi", confidence=0.99)

    async def simple(s: str) -> str:
        return f"echo:{s}"

    agent_ran = False

    async def agent(_: str) -> None:
        nonlocal agent_ran
        agent_ran = True

    text, intent = await handle_user_message(
        "hello",
        simple_reply_fn=simple,
        agent_task_fn=agent,
        classify=classify,
    )
    assert text == "echo:hello"
    assert intent.kind == "simple_reply"
    assert agent_ran is False


@pytest.mark.asyncio
async def test_handle_agent_path_ack_only() -> None:
    async def classify(_: str) -> Intent:
        return Intent(kind="agent_workflow", label="task", confidence=0.9)

    async def simple(_: str) -> str:
        raise AssertionError("simple should not run")

    seen: list[str] = []

    async def agent(q: str) -> None:
        seen.append(q)

    text, intent = await handle_user_message(
        "heavy task",
        simple_reply_fn=simple,
        agent_task_fn=agent,
        classify=classify,
    )
    assert text == INSTANT_ACK
    assert intent.kind == "agent_workflow"
    assert seen == ["heavy task"]


@pytest.mark.asyncio
async def test_classify_intent_mocked_openai() -> None:
    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "kind": "simple_reply",
                        "label": "greeting",
                        "confidence": 0.9,
                    }
                )
            )
        )
    ]
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=fake_resp)

    intent = await classify_intent("hi there", client=client)
    assert intent.kind == "simple_reply"
    assert intent.confidence == 0.9


@pytest.mark.integration
@pytest.mark.asyncio
async def test_classify_intent_live() -> None:
    from agent_patterns.config import get_settings

    if not get_settings().openai_api_key:
        pytest.skip("OPENAI_API_KEY not set")
    intent = await classify_intent("Just say hello in one word")
    assert intent.confidence >= 0.0
    assert intent.kind in ("simple_reply", "agent_workflow")
