from __future__ import annotations

import pytest
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage

from agent_patterns.streaming_agent import (
    build_agent_graph,
    get_friendly_tool_name,
    stream_agent_events,
)


def _fake_two_step_model() -> FakeMessagesListChatModel:
    r1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "fetch_deals", "args": {}, "id": "tc1", "type": "tool_call"},
        ],
    )
    r2 = AIMessage(content="Summary complete.")
    return FakeMessagesListChatModel(responses=[r1, r2])


@pytest.mark.asyncio
async def test_stream_yields_tool_lifecycle_strings() -> None:
    fake = _fake_two_step_model()

    def model_invoker(messages: list) -> AIMessage:
        return fake.invoke(messages)

    graph = build_agent_graph(model_invoker=model_invoker)
    chunks: list[str] = []
    async for line in stream_agent_events("Summarize Q3 deals", graph=graph):
        chunks.append(line)
    joined = "".join(chunks)
    assert "[search]" in joined
    assert "fetch_deals" in joined
    assert "[ok]" in joined


@pytest.mark.asyncio
async def test_graph_produces_final_ai_text() -> None:
    fake = _fake_two_step_model()

    def model_invoker(messages: list) -> AIMessage:
        return fake.invoke(messages)

    graph = build_agent_graph(model_invoker=model_invoker)
    out = await graph.ainvoke({"messages": [HumanMessage("go")]})
    assert out["messages"][-1].content == "Summary complete."


def test_friendly_tool_name_strips_dots() -> None:
    assert get_friendly_tool_name({"name": "pkg.mod.fetch_deals"}) == "fetch_deals"
