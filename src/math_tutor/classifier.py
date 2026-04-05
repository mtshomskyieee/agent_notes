"""Fast math route classifier (pattern: thin shell routing)."""

from __future__ import annotations

import json
from typing import Any, Literal

from openai import AsyncOpenAI

from math_tutor.config import SHELL_MODEL, get_settings

MathRoute = Literal["quick_compute", "tutor_agent"]

_SYSTEM = """You route messages for a math tutor. Reply JSON only:
{"route": "quick_compute" | "tutor_agent", "expression": string or null, "confidence": number 0-1}

Rules:
- quick_compute: the user message is essentially a single computable expression (arithmetic, algebra, trig, short integral like integrate(x**2,(x,0,1)) as SymPy would parse). Put a SymPy-friendly expression in "expression" (use ** for powers).
- tutor_agent: word problems, proofs, "explain why", multiple parts, strategy questions, or anything needing teaching steps.

If unsure, use tutor_agent with expression null."""


async def classify_math_route(
    user_input: str,
    *,
    client: AsyncOpenAI | None = None,
    model: str = SHELL_MODEL,
) -> tuple[MathRoute, str | None, float]:
    """Returns (route, sympy_expression_or_none, confidence)."""
    settings = get_settings()
    own = client is None
    if client is None:
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set (check open_ai.env)")
        client = AsyncOpenAI(api_key=settings.openai_api_key)
    try:
        resp = await client.chat.completions.create(
            model=model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": user_input},
            ],
        )
        raw = resp.choices[0].message.content or "{}"
        data: dict[str, Any] = json.loads(raw)
        route = data.get("route", "tutor_agent")
        if route not in ("quick_compute", "tutor_agent"):
            route = "tutor_agent"
        expr = data.get("expression")
        conf = float(data.get("confidence", 0.0))
        if route != "quick_compute":
            expr = None
        return route, expr if isinstance(expr, str) else None, conf  # type: ignore[return-value]
    finally:
        if own:
            await client.close()
