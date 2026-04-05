"""LangGraph math tutor with SymPy tools (pattern: streaming agent)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from math_tutor.config import AGENT_MODEL, get_settings
from math_tutor.persona import MATH_TUTOR_SYSTEM
from math_tutor.tools import MATH_TOOLS


def _friendly_tool_name(event: dict[str, Any]) -> str:
    raw = event.get("name") or "tool"
    if isinstance(raw, str) and "." in raw:
        return raw.split(".")[-1]
    return str(raw)


class MathAgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]


def _default_bound_model() -> Any:
    settings = get_settings()
    if not settings.openai_api_key:
        raise ValueError("OPENAI_API_KEY is not set (check open_ai.env)")
    model = ChatOpenAI(model=AGENT_MODEL, temperature=0.2, api_key=settings.openai_api_key)
    return model.bind_tools(MATH_TOOLS)


def build_math_tutor_graph(
    model_invoker: Callable[[list[BaseMessage]], BaseMessage] | None = None,
) -> CompiledStateGraph:
    tool_node = ToolNode(MATH_TOOLS)
    cached_llm: Any | None = None

    def call_model(state: MathAgentState) -> dict[str, Any]:
        nonlocal cached_llm
        messages = list(state["messages"])
        if model_invoker is not None:
            msg = model_invoker(messages)
        else:
            if cached_llm is None:
                cached_llm = _default_bound_model()
            msg = cached_llm.invoke(messages)
        return {"messages": [msg]}

    g = StateGraph(MathAgentState)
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


def base_messages_for_session(
    *,
    context_block: str,
    working_turns: list[dict[str, str]],
) -> list[BaseMessage]:
    """System prompt + memory context + recent dialogue."""
    from langchain_core.messages import AIMessage, HumanMessage

    header = MATH_TUTOR_SYSTEM
    if context_block.strip():
        header = f"{MATH_TUTOR_SYSTEM}\n\nStudent/context:\n{context_block}"
    out: list[BaseMessage] = [SystemMessage(content=header)]
    for t in working_turns:
        role, content = t.get("role", ""), t.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=content))
        elif role == "assistant":
            out.append(AIMessage(content=content))
    return out


async def stream_math_tutor_events(
    messages: list[BaseMessage],
    *,
    graph: CompiledStateGraph | None = None,
    model_invoker: Callable[[list[BaseMessage]], BaseMessage] | None = None,
) -> AsyncIterator[str]:
    """Map LangGraph astream_events to short status lines + token chunks."""
    app = graph or build_math_tutor_graph(model_invoker=model_invoker)
    input_state: MathAgentState = {"messages": messages}
    async for event in app.astream_events(input_state, version="v1"):
        kind = event.get("event")
        if kind == "on_tool_start":
            yield f"[search] {_friendly_tool_name(event)}..."
        elif kind == "on_tool_end":
            yield "[ok] Got it..."
        elif kind == "on_chat_model_stream":
            chunk = event.get("data", {}).get("chunk")
            content = getattr(chunk, "content", None) if chunk is not None else None
            if content:
                yield content
