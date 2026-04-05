from __future__ import annotations

import pytest

from math_tutor.ambiguous import is_vague_math_request, math_clarification_question
from math_tutor.graph import base_messages_for_session
from math_tutor.persona import format_tutor_reply
from math_tutor.service import MathTutor, QUICK_CONFIDENCE_THRESHOLD
from math_tutor.tools import evaluate_expression_core, solve_equation


def test_evaluate_expression_core() -> None:
    assert evaluate_expression_core("2**10") == "1024"


def test_solve_equation_tool() -> None:
    out = solve_equation.invoke({"equation": "3*x - 5 = 10", "variable": "x"})
    assert "5" in out


def test_vague_math_triggers_clarify() -> None:
    assert is_vague_math_request("What's the answer?") is True
    assert is_vague_math_request("Solve 2*x+1=5 for x") is False


@pytest.mark.asyncio
async def test_clarify_path_appends_turns() -> None:
    mems: dict = {}
    tutor = MathTutor("u1", memories=mems)
    text = (await tutor.answer("What's the answer?")).text
    assert "paste" in text.lower() or "problem" in text.lower()
    assert tutor.memory.list_working_turns()[-1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_quick_compute_injected_classifier() -> None:
    async def fake_classify(_: str) -> tuple[str, str | None, float]:
        return ("quick_compute", "3+4", 0.99)

    tutor = MathTutor("u2", classify=fake_classify)
    reply = await tutor.answer("ignored")
    assert reply.used_tool_direct is True
    assert reply.used_agent is False
    assert "7" in reply.text


@pytest.mark.asyncio
async def test_quick_compute_falls_back_when_expression_invalid() -> None:
    async def fake_classify(_: str) -> tuple[str, str | None, float]:
        return ("quick_compute", "@@@notsympy@@@", 0.99)

    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.messages import AIMessage
    from math_tutor.graph import build_math_tutor_graph

    r1 = AIMessage(content="Used a tool to verify; the idea is sound.")
    fake = FakeMessagesListChatModel(responses=[r1])
    graph = build_math_tutor_graph(model_invoker=lambda msgs: fake.invoke(msgs))

    tutor = MathTutor("u3", classify=fake_classify, graph=graph)
    reply = await tutor.answer("bad expr")
    assert reply.used_agent is True


def test_base_messages_include_system_and_turns() -> None:
    msgs = base_messages_for_session(
        context_block="level: algebra 1",
        working_turns=[{"role": "user", "content": "hi"}],
    )
    assert msgs[0].type == "system"
    assert "Sigma" in msgs[0].content
    assert "algebra" in msgs[0].content
    assert msgs[1].type == "human"


def test_format_tutor_reply() -> None:
    assert format_tutor_reply("ok").startswith("[Sigma]")
