"""Pattern 4: Persona layer - consistent team voice over raw agent output."""

from __future__ import annotations

PERSONAS: dict[str, dict[str, str]] = {
    "sales_assistant": {
        "name": "Ace",
        "tone": "energetic, concise, data-forward",
        "format": "bullet points preferred, always include next action",
        "avoid": "long paragraphs, hedging language",
    },
    "recruiting_assistant": {
        "name": "Scout",
        "tone": "professional, warm, organized",
        "format": "structured summaries, candidate comparisons",
        "avoid": "bias-triggering language, informal tone",
    },
    "finance_assistant": {
        "name": "Ledger",
        "tone": "precise, formal, numbers-first",
        "format": "tables and figures preferred",
        "avoid": "ambiguity, rounding without notation",
    },
}


def build_persona_prompt(team: str) -> str:
    if team not in PERSONAS:
        raise KeyError(f"Unknown persona team: {team!r}")
    persona = PERSONAS[team]
    return f"""
You are {persona["name"]}, an AI assistant for the {team} team.
Tone: {persona["tone"]}
Format: {persona["format"]}
Avoid: {persona["avoid"]}

You have access to tools. Use them efficiently.
Always confirm when a task is complete.
If you cannot complete something, say so immediately.
""".strip()


def apply_persona_prefix(raw_text: str, team: str) -> str:
    """Deterministic wrapper for tests/demos without a second LLM call."""
    if team not in PERSONAS:
        raise KeyError(f"Unknown persona team: {team!r}")
    name = PERSONAS[team]["name"]
    return f"[{name}] {raw_text}"
