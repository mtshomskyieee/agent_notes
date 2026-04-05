"""Orchestrates patterns: clarify → classify → tool fast-path or resilient agent + memory."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from math_tutor.ambiguous import is_vague_math_request, math_clarification_question
from math_tutor.classifier import classify_math_route
from math_tutor.graph import base_messages_for_session, build_math_tutor_graph, stream_math_tutor_events
from math_tutor.persona import format_tutor_reply
from math_tutor.degradation import resilient_agent_call
from math_tutor.memory import ChatMemoryManager
from math_tutor.tools import evaluate_expression_core

logger = logging.getLogger(__name__)

QUICK_CONFIDENCE_THRESHOLD = 0.82
_AGENT_TIMEOUT = 45.0


@dataclass(frozen=True)
class TutorReply:
    text: str
    used_agent: bool
    used_tool_direct: bool
    clarified: bool = False


class MathTutor:
    """Per-user session: memory + optional custom classifier for tests."""

    def __init__(
        self,
        user_id: str,
        *,
        memories: dict[str, ChatMemoryManager] | None = None,
        classify: Callable[[str], Awaitable[tuple[str, str | None, float]]] | None = None,
        graph: Any | None = None,
    ) -> None:
        self.user_id = user_id
        self._store = memories if memories is not None else {}
        if user_id not in self._store:
            self._store[user_id] = ChatMemoryManager(user_id, working_k=12)
        self.memory = self._store[user_id]
        self._classify = classify
        self._graph = graph if graph is not None else build_math_tutor_graph()

    async def answer(self, message: str) -> TutorReply:
        if is_vague_math_request(message):
            text = math_clarification_question()
            self.memory.append_turn("user", message)
            self.memory.append_turn("assistant", text)
            return TutorReply(
                text=text,
                used_agent=False,
                used_tool_direct=False,
                clarified=True,
            )

        self.memory.append_turn("user", message)

        if self._classify is not None:
            route, expr, conf = await self._classify(message)
        else:
            route, expr, conf = await classify_math_route(message)

        if route == "quick_compute" and conf >= QUICK_CONFIDENCE_THRESHOLD and expr:
            try:
                result = evaluate_expression_core(expr)
                body = f"Computed: {result}"
                text = format_tutor_reply(body)
                self.memory.append_turn("assistant", text)
                return TutorReply(
                    text=text,
                    used_agent=False,
                    used_tool_direct=True,
                )
            except Exception:
                logger.debug("quick_compute failed, falling back to agent", exc_info=True)

        ctx = await self.memory.get_context()
        turns = self.memory.list_working_turns()
        messages = base_messages_for_session(context_block=ctx, working_turns=turns)

        async def run_agent(_: str) -> str:
            out = await self._graph.ainvoke({"messages": messages})
            final = out["messages"][-1]
            return str(getattr(final, "content", "") or "")

        text = await resilient_agent_call(
            message,
            run_agent,
            timeout=_AGENT_TIMEOUT,
            log=logger,
        )
        self.memory.append_turn("assistant", text)
        return TutorReply(text=text, used_agent=True, used_tool_direct=False)

    async def stream_answer(self, message: str) -> AsyncIterator[str]:
        """Same routing as answer() but yields streaming chunks for the agent path."""
        if is_vague_math_request(message):
            self.memory.append_turn("user", message)
            text = math_clarification_question()
            self.memory.append_turn("assistant", text)
            yield text
            return

        self.memory.append_turn("user", message)

        if self._classify is not None:
            route, expr, conf = await self._classify(message)
        else:
            route, expr, conf = await classify_math_route(message)

        if route == "quick_compute" and conf >= QUICK_CONFIDENCE_THRESHOLD and expr:
            try:
                result = evaluate_expression_core(expr)
                yield format_tutor_reply(f"Computed: {result}")
                self.memory.append_turn("assistant", format_tutor_reply(f"Computed: {result}"))
                return
            except Exception:
                logger.debug("quick_compute stream path failed, using agent", exc_info=True)

        ctx = await self.memory.get_context()
        turns = self.memory.list_working_turns()
        messages = base_messages_for_session(context_block=ctx, working_turns=turns)
        chunks: list[str] = []
        async for part in stream_math_tutor_events(messages, graph=self._graph):
            chunks.append(part)
            yield part
        self.memory.append_turn("assistant", "".join(chunks))
