from __future__ import annotations

import asyncio
import logging

import pytest

from agent_patterns import degradation as deg


@pytest.mark.asyncio
async def test_resilient_success() -> None:
    async def agent(q: str) -> str:
        return f"ok:{q}"

    out = await deg.resilient_agent_call("q", agent, timeout=2.0)
    assert out == "ok:q"


@pytest.mark.asyncio
async def test_resilient_timeout_uses_fallback(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)

    async def slow(_: str) -> str:
        await asyncio.sleep(10)
        return "never"

    out = await deg.resilient_agent_call("hello world", slow, timeout=0.05)
    assert deg.FOLLOWUP_SUFFIX.strip() in out
    assert "hello" in out


@pytest.mark.asyncio
async def test_resilient_exception_handoff(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR)
    log = logging.getLogger("test.deg")

    async def boom(_: str) -> str:
        raise RuntimeError("planned")

    out = await deg.resilient_agent_call("x", boom, timeout=2.0, log=log)
    assert out == deg.HANDOFF_MESSAGE
    assert any("planned" in r.message for r in caplog.records)
