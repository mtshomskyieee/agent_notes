"""Pattern 3: Streaming agent - LangGraph + astream_events mapped to user-facing lines."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.tools import tool

from agent_patterns.config import AGENT_MODEL, get_settings


@tool
def fetch_deals() -> str:
    """Fetch placeholder quarterly deal rows for demos."""
    return "Q3: Deal A ($12k, at risk), Deal B ($8k, closed)"


def get_friendly_tool_name(event: dict[str, Any]) -> str:
    raw = event.get("name") or "tool"
    if isinstance(raw, str) and "." in raw:
        return raw.split(".")[-1]
    return str(raw)


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def _default_bound_model() -> Any:
    settings = get_settings()
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set (check open_ai.env)")
    model = ChatOpenAI(model=AGENT_MODEL, api_key=settings.openai_api_key)
    return model.bind_tools([fetch_deals])


def build_agent_graph(
    model_invoker: Callable[[list[BaseMessage]], BaseMessage] | None = None,
) -> CompiledStateGraph:
    """Minimal ReAct loop: agent node + ToolNode (`fetch_deals`)."""
    tool_node = ToolNode([fetch_deals])
    cached_llm: Any | None = None

    def call_model(state: AgentState) -> dict[str, Any]:
        nonlocal cached_llm
        messages = list(state["messages"])
        if model_invoker is not None:
            msg = model_invoker(messages)
        else:
            if cached_llm is None:
                cached_llm = _default_bound_model()
            msg = cached_llm.invoke(messages)
        return {"messages": [msg]}

    g = StateGraph(AgentState)
    g.add_node("agent", call_model)
    g.add_node("tools", tool_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges(
        "agent",
        tools_condition,
        {"tools": "tools", "__end__": END},
    )
    g.add_edge("tools", "agent")
    return g.compile()


async def stream_agent_events(
    query: str,
    *,
    graph: CompiledStateGraph | None = None,
    model_invoker: Callable[[list[BaseMessage]], BaseMessage] | None = None,
) -> AsyncIterator[str]:
    """Yield friendly strings for tool lifecycle and streamed model tokens."""
    app = graph or build_agent_graph(model_invoker=model_invoker)
    input_state: AgentState = {"messages": [HumanMessage(content=query)]}
    async for event in app.astream_events(input_state, version="v1"):
        kind = event.get("event")
        if kind == "on_tool_start":
            yield f"[search] {get_friendly_tool_name(event)}..."
        elif kind == "on_tool_end":
            yield "[ok] Got it..."
        elif kind == "on_chat_model_stream":
            chunk = event.get("data", {}).get("chunk")
            content = getattr(chunk, "content", None) if chunk is not None else None
            if content:
                yield content
