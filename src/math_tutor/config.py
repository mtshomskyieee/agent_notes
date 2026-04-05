"""Load `open_ai.env` from project root and shared model names."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATH = _PROJECT_ROOT / "open_ai.env"

SHELL_MODEL = "gpt-4o-mini"
AGENT_MODEL = "gpt-4o"


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    project_root: Path


def load_env() -> None:
    """Load environment from `open_ai.env` when present."""
    if _ENV_PATH.is_file():
        load_dotenv(_ENV_PATH)


def get_settings() -> Settings:
    load_env()
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        project_root=_PROJECT_ROOT,
    )
