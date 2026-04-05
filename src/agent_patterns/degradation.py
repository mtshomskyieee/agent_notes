"""Pattern 7: Graceful degradation - timeouts and errors become safe user text."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

logger = logging.getLogger(__name__)

HANDOFF_MESSAGE = (
    "I hit a snag on that one. Want me to try a different approach, or flag this for a human?"
)
FOLLOWUP_SUFFIX = "\n\n_Still working on the full answer - check back in a moment._"


async def fast_rag_fallback(query: str) -> str:
    """Stub RAG fallback when the agent times out."""
    return f"(Quick fallback for: {query[:80]}{'…' if len(query) > 80 else ''})"


async def resilient_agent_call(
    query: str,
    agent_workflow: Callable[[str], Awaitable[str]],
    *,
    timeout: float = 8.0,
    rag_fallback: Callable[[str], Awaitable[str]] | None = None,
    log: logging.Logger | None = None,
) -> str:
    log = log or logger
    rag = rag_fallback or fast_rag_fallback
    try:
        return await asyncio.wait_for(agent_workflow(query), timeout=timeout)
    except TimeoutError:
        partial = await rag(query)
        return f"{partial}{FOLLOWUP_SUFFIX}"
    except Exception as exc:  # noqa: BLE001, intentional broad catch for user-facing fallback
        log.exception("agent_workflow failed: %s", exc)
        return HANDOFF_MESSAGE
