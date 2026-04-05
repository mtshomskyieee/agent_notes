from __future__ import annotations

import time

import pytest

from agent_patterns.memory import ChatMemoryManager


def test_list_working_turns_returns_copy() -> None:
    m = ChatMemoryManager("u0")
    m.append_turn("user", "a")
    m.append_turn("assistant", "b")
    turns = m.list_working_turns()
    assert turns == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    turns.pop()
    assert len(m.list_working_turns()) == 2


@pytest.mark.asyncio
async def test_working_memory_window() -> None:
    m = ChatMemoryManager("u1", working_k=3)
    for i in range(5):
        m.append_turn("user", f"m{i}")
    assert len(m._working) == 3  # noqa: SLF001
    contents = [x["content"] for x in m._working]  # noqa: SLF001
    assert contents == ["m2", "m3", "m4"]


@pytest.mark.asyncio
async def test_get_context_includes_longterm_and_session() -> None:
    m = ChatMemoryManager("u2")
    m.add_longterm("role: analyst")
    m.set_session("last_task", "export CSV")
    ctx = await m.get_context()
    assert "analyst" in ctx
    assert "export CSV" in ctx


@pytest.mark.asyncio
async def test_session_ttl_expires(monkeypatch: pytest.MonkeyPatch) -> None:
    base = 1_000_000.0
    monkeypatch.setattr(time, "time", lambda: base)
    m = ChatMemoryManager("u3", session_ttl_seconds=1)
    m.set_session("k", "v")
    assert m.session_expired() is False

    monkeypatch.setattr(time, "time", lambda: base + 5)
    assert m.session_expired() is True
    ctx = await m.get_context()
    assert "expired" in ctx.lower()
