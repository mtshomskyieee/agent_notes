from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

import math_tutor.app as api


@pytest.fixture(autouse=True)
def clear_memory_store() -> None:
    api._memory_store.clear()
    yield
    api._memory_store.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


def test_chat_invalid_pattern(client: TestClient) -> None:
    r = client.post(
        "/v1/chat",
        json={"user_id": "x", "message": "hi", "pattern": "not_a_pattern"},
    )
    assert r.status_code == 422


def test_health(client: TestClient) -> None:
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_ui_demo_page(client: TestClient) -> None:
    r = client.get("/ui")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    body = r.text
    assert "/v1/chat/stream" in body
    assert 'id="pattern"' in body
    assert "thin_shell" in body
    assert "Agent patterns" in body
    assert "String.fromCharCode(10)" in body


def test_chat_clarify_path_no_llm(client: TestClient) -> None:
    r = client.post(
        "/v1/chat",
        json={"user_id": "u-api-1", "message": "What's the answer?"},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["clarified"] is True
    assert data["used_agent"] is False
    assert "problem" in data["text"].lower() or "paste" in data["text"].lower()


def test_session_turns_after_chat(client: TestClient) -> None:
    client.post(
        "/v1/chat",
        json={"user_id": "u-api-2", "message": "What's the answer?"},
    )
    r = client.get("/v1/session/u-api-2/turns")
    assert r.status_code == 200
    turns = r.json()
    assert len(turns) >= 2
    assert turns[-1]["role"] == "assistant"


def test_clear_session(client: TestClient) -> None:
    client.post(
        "/v1/chat",
        json={"user_id": "u-api-3", "message": "What's the answer?"},
    )
    assert client.delete("/v1/session/u-api-3").status_code == 200
    assert client.get("/v1/session/u-api-3/turns").json() == []


def test_stream_clarify_path(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/v1/chat/stream",
        json={"user_id": "u-api-4", "message": "What's the answer?"},
    ) as r:
        assert r.status_code == 200
        raw = b"".join(r.iter_bytes())
    assert b"data:" in raw
    lines = [ln for ln in raw.split(b"\n") if ln.startswith(b"data: ")]
    assert lines
    payload = json.loads(lines[0].removeprefix(b"data: ").decode())
    assert "text" in payload
    assert json.loads(lines[-1].removeprefix(b"data: ").decode()) == {"done": True}
