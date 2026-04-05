from __future__ import annotations

import pytest

from agent_patterns.persona import PERSONAS, apply_persona_prefix, build_persona_prompt


def test_all_documented_personas_exist() -> None:
    assert set(PERSONAS) == {"sales_assistant", "recruiting_assistant", "finance_assistant"}


@pytest.mark.parametrize("team", list(PERSONAS))
def test_build_persona_prompt_contains_name_and_tone(team: str) -> None:
    p = PERSONAS[team]
    text = build_persona_prompt(team)
    assert p["name"] in text
    assert p["tone"] in text
    assert p["format"] in text
    assert p["avoid"] in text


def test_unknown_persona_raises() -> None:
    with pytest.raises(KeyError):
        build_persona_prompt("unknown_team")


def test_apply_persona_prefix() -> None:
    out = apply_persona_prefix("Done.", "sales_assistant")
    assert out == "[Ace] Done."
