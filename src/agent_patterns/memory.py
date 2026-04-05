"""Pattern 5: Memory modes - working, session, long-term (in-memory demo stores)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ChatMemoryManager:
    """Working window + session facts + long-term notes (no Redis/Postgres)."""

    user_id: str
    working_k: int = 10
    session_ttl_seconds: int = 3600
    _working: deque[dict[str, str]] = field(default_factory=deque)
    _session: dict[str, Any] = field(default_factory=dict)
    _session_updated: float = field(default_factory=time.time)
    _longterm: dict[str, list[str]] = field(default_factory=dict)

    def append_turn(self, role: str, content: str) -> None:
        self._working.append({"role": role, "content": content})
        while len(self._working) > self.working_k:
            self._working.popleft()

    def list_working_turns(self) -> list[dict[str, str]]:
        """Copy of recent conversation turns (role + content)."""
        return list(self._working)

    def set_session(self, key: str, value: Any) -> None:
        self._touch_session()
        self._session[key] = value

    def add_longterm(self, fact: str) -> None:
        self._longterm.setdefault(self.user_id, []).append(fact)

    def _touch_session(self) -> None:
        self._session_updated = time.time()

    def session_expired(self) -> bool:
        return (time.time() - self._session_updated) > self.session_ttl_seconds

    async def get_context(self) -> str:
        long_term = await self._get_longterm_block()
        session = await self._get_session_block()
        return f"""
What I know about you: {long_term}
This session so far: {session}
""".strip()

    async def _get_longterm_block(self) -> str:
        facts = self._longterm.get(self.user_id, [])
        return "; ".join(facts) if facts else "(nothing stored)"

    async def _get_session_block(self) -> str:
        if self.session_expired():
            return "(session expired or empty)"
        if not self._session:
            return "(no session summary yet)"
        parts = [f"{k}: {v}" for k, v in self._session.items()]
        return "; ".join(parts)
