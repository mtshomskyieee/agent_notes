"""Shared pytest configuration."""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY"))
