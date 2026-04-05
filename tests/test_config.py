from __future__ import annotations

from pathlib import Path

import pytest

from agent_patterns import config


def test_project_root_points_at_repo() -> None:
    root = config._PROJECT_ROOT  # noqa: SLF001, intentional for layout check
    assert (root / "pyproject.toml").is_file()


def test_get_settings_loads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import os

    import agent_patterns.config as cfg

    fake_env = tmp_path / "open_ai.env"
    fake_env.write_text("OPENAI_API_KEY=test-key-123\n")
    monkeypatch.setattr(cfg, "_ENV_PATH", fake_env)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    try:
        s = cfg.get_settings()
        assert s.openai_api_key == "test-key-123"
    finally:
        os.environ.pop("OPENAI_API_KEY", None)
