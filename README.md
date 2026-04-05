# agent-patterns

Demonstrates AI chatbot and agent patterns (see [`pipeline.md`](pipeline.md)). The repo ships two Python packages under `src/`: **`agent_patterns`** (small pattern demos) and **`math_tutor`** (end-to-end math tutor with routing, memory, LangGraph, and SymPy tools).

## Prerequisites

- **Python** ≥ 3.11  
- **[uv](https://docs.astral.sh/uv/)** (recommended)  
- **OpenAI API key** in a file named `open_ai.env` at the **repository root**:

  ```bash
  OPENAI_API_KEY=sk-...
  ```

  This file is gitignored; do not commit secrets.

## Setup

From the repository root (so `open_ai.env` and imports resolve correctly):

```bash
uv sync --group dev
```

The `dev` group pulls in **pytest**, **pytest-asyncio**, and **httpx** (for API tests). Runtime dependencies include **FastAPI** and **uvicorn** for the math tutor HTTP API.

If you move or rename the project directory, recreate the virtual environment so launcher scripts point at the correct interpreter:

```bash
rm -rf .venv && uv sync --group dev
```

## Command-line usage

### `agent_patterns`

Lists bundled pattern names and personas (no network calls):

```bash
uv run python -m agent_patterns
```

### `math_tutor`

Interactive math tutor CLI (uses OpenAI for routing and the agent path when needed):

```bash
# Default question if you omit the argument
uv run python -m math_tutor

uv run python -m math_tutor "What is sqrt(144) + 2?"

# Stream tool/status lines and model tokens
uv run python -m math_tutor --stream "Solve 3*x - 5 = 10 for x"

# Per-user session key for in-memory memory (default: cli)
uv run python -m math_tutor --user alice "Remember I prefer radians"

# Print routing flags to stderr
uv run python -m math_tutor -v "Factor x**2 - 1"
```

| Flag | Meaning |
|------|--------|
| `question` | Optional positional argument (a default is built into the CLI). |
| `--user` | Stable id for `ChatMemoryManager`. |
| `--stream` | Use streaming output instead of a single reply. |
| `-v` / `--verbose` | Show `used_agent`, `used_tool_direct`, `clarified` on stderr. |

More detail on behavior and package layout: [`src/math_tutor/README.md`](src/math_tutor/README.md).

## Math Tutor HTTP API (FastAPI)

The same `MathTutor` logic is exposed over HTTP for building a front-end. Start the server from the **repository root**:

```bash
uv run python -m math_tutor.serve
```

Defaults: **http://127.0.0.1:8000**, auto-reload on code changes. Open **http://127.0.0.1:8000/docs** for interactive OpenAPI (Swagger UI). **http://127.0.0.1:8000/ui** streams via `POST /v1/chat/stream`, lets you switch **`agent_patterns`** demos (including **thin shell**), and keeps the math-tutor session id in `localStorage`.

Alternative (no reload, useful in production):

```bash
uv run uvicorn math_tutor.app:app --host 0.0.0.0 --port 8000
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Liveness (`{"status":"ok"}`). |
| `GET` | `/ui` | HTML chat UI with a **Pattern** control: `math_tutor`, **`thin_shell`** (intent meta + quick reply or ack + streamed answer), or **`streaming_agent`** (LangGraph + `fetch_deals`). |
| `POST` | `/v1/chat` | JSON body: `user_id`, `message`, optional **`pattern`** (`math_tutor` default, `thin_shell`, `streaming_agent`). Response adds **`pattern`** and optional **`meta`** (e.g. thin-shell intent). |
| `POST` | `/v1/chat/stream` | Same body fields. **SSE** (`text/event-stream`): events are JSON — usually `{"text":"..."}`; **thin_shell** / **streaming_agent** may emit **`{"meta":{...}}`** first (intent, notes); then `data: {"done":true}`. |
| `GET` | `/v1/session/{user_id}/turns` | Recent chat turns `{role, content}` for that `user_id`. |
| `DELETE` | `/v1/session/{user_id}` | Clear in-memory session for that user (new conversation). |

CORS is open (`Access-Control-Allow-Origin: *`) for local front-end development.

### Example: non-streaming chat

```bash
curl -s -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","message":"What is sqrt(144) + 2?"}' | jq .
```

### Example: streaming (raw SSE)

```bash
curl -N -X POST http://127.0.0.1:8000/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"demo","message":"Explain completing the square briefly."}'
```

Browsers cannot use `EventSource` for `POST`; use `fetch` with a readable stream and split on blank lines, or a small client library.

## Docker (UI + API on port 8000)

From the repository root, with **`OPENAI_API_KEY`** set in the environment or in an **`open_ai.env`** file (same format as local dev):

```bash
docker compose build
docker compose up
```

Open **http://localhost:8000/ui**. The optional `open_ai.env` next to `docker-compose.yml` is loaded when present (`required: false`).

## Tests

```bash
uv run python -m pytest tests/ -q
```

Integration-style tests that call the live OpenAI API are marked `integration` and are skipped unless you opt in.

## Project layout (high level)

| Path | Role |
|------|------|
| `src/agent_patterns/` | Pattern demos (thin shell, routing, streaming, memory, etc.). |
| `src/math_tutor/` | Tutor service, CLI (`__main__.py`), FastAPI app (`app.py`), server entry (`serve.py`). |
| `tests/` | Pytest suite (includes `test_math_tutor_api.py` for the HTTP API). |
