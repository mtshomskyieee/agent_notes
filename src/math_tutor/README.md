# math_tutor

A small demo that tutors math using the ideas in [`pipeline.md`](../../pipeline.md): fast routing, optional clarification, a **persona** (“Sigma”), **working/session/long-term memory**, a **LangGraph** agent with **SymPy tools**, **streaming** status lines, and **graceful degradation** on timeouts or errors. This package is self-contained (no dependency on [`agent_patterns`](../agent_patterns/)).

It is a library, a CLI, and an optional **FastAPI** app for front-ends (see [HTTP API](#http-api-fastapi) below and the [repository root README](../../README.md)).

## What it does

1. **Clarify** - Very vague messages (e.g. “What’s the answer?” with no problem) get a short prompt to paste the real question.
2. **Classify** - A quick JSON call (`gpt-4o-mini` by default) labels the message as either:
   - **`quick_compute`** - a single SymPy-friendly expression, or  
   - **`tutor_agent`** - explanations, word problems, multi-step help, etc.
3. **Fast path** - If the route is `quick_compute` with confidence ≥ **0.82**, the expression is evaluated with SymPy **without** invoking the full agent.
4. **Agent path** - Otherwise a ReAct-style **LangGraph** graph runs with tools `compute_expression` and `solve_equation`, wrapped in `asyncio.wait_for` (**45s**) with a friendly fallback on failure.

Conversation state is kept in `ChatMemoryManager` (recent turns + session/long-term context blocks injected into the system prompt).

## Requirements

- **Python** ≥ 3.11 (same as the parent project).
- **uv** (recommended) to sync the repo venv: from the repository root, `uv sync --group dev`.
- **OpenAI API key** in a root-level `open_ai.env` file:

  ```bash
  OPENAI_API_KEY=sk-...
  ```

  Loaded by `math_tutor.config` (see project root `.gitignore`; do not commit secrets).

- **sympy** - pulled in by the parent `pyproject.toml` for exact symbolic/numeric work inside tools.

## How to run (CLI)

From the **repository root** (so imports and `open_ai.env` resolve correctly):

```bash
uv sync --group dev

# Default question if you omit the argument
uv run python -m math_tutor

# Your own question
uv run python -m math_tutor "What is sqrt(144) + 2?"

# Stream tool/status lines and model tokens (same routing as non-streaming)
uv run python -m math_tutor --stream "Solve 3*x - 5 = 10 for x"

# Stable user id for in-memory session (default: cli)
uv run python -m math_tutor --user alice "Remember I prefer radians"

# Show whether the agent vs direct tool path was used
uv run python -m math_tutor -v "Factor x**2 - 1"
```

### CLI flags

| Flag | Meaning |
|------|--------|
| `question` | Positional; optional (default baked into `__main__.py`). |
| `--user` | Key for `ChatMemoryManager` (per-user memory). |
| `--stream` | Use `stream_answer()` instead of `answer()`. |
| `-v` / `--verbose` | Print `used_agent`, `used_tool_direct`, `clarified` to stderr. |

## HTTP API (FastAPI)

The tutor is exposed over HTTP in `app.py` for UI work. From the **repository root**:

```bash
uv run python -m math_tutor.serve
```

- **Base URL:** `http://127.0.0.1:8000` (default; binds `0.0.0.0`).  
- **OpenAPI / Swagger:** `http://127.0.0.1:8000/docs`  
- **Health:** `GET /health`  
- **Browser demo:** `GET /ui` — single-page chat that calls `POST /v1/chat/stream` and shows tokens as they arrive (session id in `localStorage`; **New chat** clears server memory and starts fresh).

**Chat (JSON):** `POST /v1/chat` with body `user_id`, `message`, and optional **`pattern`**: `math_tutor` (default), **`thin_shell`** (classify intent, then one streamed completion — agent path sends the thin-shell ack then a substantive stream), or **`streaming_agent`** (LangGraph demo with `fetch_deals`). Response includes `text`, routing flags (for math tutor), **`pattern`**, and optional **`meta`** (e.g. intent for thin shell).

**Chat (stream):** `POST /v1/chat/stream` with the same fields. SSE events are JSON: `{"text":"..."}` and sometimes **`{"meta":{...}}`** before tokens (intent / pattern notes), then `{"done":true}`.

**Session helpers:** `GET /v1/session/{user_id}/turns` returns recent `{role, content}` pairs; `DELETE /v1/session/{user_id}` clears that user’s in-memory history.

CORS allows any origin for local front-end development. Full curl examples and layout notes: [root `README.md`](../../README.md).

## How to use in code

```python
import asyncio
from math_tutor import MathTutor

async def main():
    tutor = MathTutor("student-42")
    reply = await tutor.answer("Integrate x**2 from 0 to 1")
    print(reply.text)
    print(reply.used_agent, reply.used_tool_direct, reply.clarified)

asyncio.run(main())
```

For streaming:

```python
async for chunk in tutor.stream_answer("Explain u-substitution briefly"):
    print(chunk, end="", flush=True)
```

Tests may inject a fake `classify` coroutine or a fake LangGraph `graph`; see `tests/test_math_tutor.py`.

## Package layout

| Module | Purpose |
|--------|---------|
| `service.py` | `MathTutor`, `TutorReply`, orchestration. |
| `classifier.py` | `classify_math_route()` - fast OpenAI JSON routing. |
| `graph.py` | `build_math_tutor_graph()`, `base_messages_for_session()`, `stream_math_tutor_events()`. |
| `tools.py` | SymPy-backed LangChain tools + `evaluate_expression_core()`. |
| `persona.py` | Tutor system prompt and `format_tutor_reply()`. |
| `ambiguous.py` | Vague-request heuristics + clarification text. |
| `config.py` | `open_ai.env`, `SHELL_MODEL` / `AGENT_MODEL`, `get_settings()`. |
| `memory.py` | `ChatMemoryManager` (working / session / long-term). |
| `degradation.py` | `resilient_agent_call()` for timeouts and errors. |
| `__main__.py` | CLI entrypoint. |
| `app.py` | FastAPI application (`math_tutor.app:app`). |
| `serve.py` | `uv run python -m math_tutor.serve` (uvicorn with reload). |
| `pattern_streams.py` | `stream_by_pattern()` — wires **math_tutor**, **thin_shell**, **streaming_agent** for `/v1/chat` and `/v1/chat/stream`. |

## Tests

```bash
uv run python -m pytest tests/test_math_tutor.py tests/test_math_tutor_api.py -v
```

## Limitations and safety

- **SymPy** parsing is restricted to a fixed local namespace; it is suitable for demos, not arbitrary user code execution. Do not treat it as a full sandbox without further hardening.
- **Memory** is in-process only (no Redis/Postgres); restarting the process clears state unless you add persistence.
- **Models** default to `math_tutor.config` (`SHELL_MODEL`, `AGENT_MODEL`); agent timeout is `math_tutor.service._AGENT_TIMEOUT`.

## Relation to `agent_patterns`

[`agent_patterns`](../agent_patterns/) is a separate package that illustrates the same pipeline patterns in smaller, testable pieces. `math_tutor` mirrors some of that behavior locally so it can be used or copied without importing `agent_patterns`.
