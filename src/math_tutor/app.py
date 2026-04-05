"""HTTP API for MathTutor: JSON chat, SSE stream, and session helpers for a front-end."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from math_tutor.config import load_env
from math_tutor.memory import ChatMemoryManager
from math_tutor.pattern_streams import collect_stream_text, stream_by_pattern
from math_tutor.service import MathTutor


_memory_store: dict[str, ChatMemoryManager] = {}


def _tutor(user_id: str) -> MathTutor:
    return MathTutor(user_id, memories=_memory_store)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_env()
    yield


app = FastAPI(
    title="Math Tutor API",
    description="Chat and streaming endpoints backed by the math_tutor agent.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    user_id: str = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Stable client id for session memory (math_tutor pattern only)",
    )
    message: str = Field(..., min_length=1, max_length=32000)
    pattern: Literal["math_tutor", "thin_shell", "streaming_agent"] = Field(
        "math_tutor",
        description="math_tutor: full tutor pipeline; thin_shell: fast intent + reply or ack + streamed work; streaming_agent: LangGraph + tools demo",
    )


class ChatResponse(BaseModel):
    text: str
    used_agent: bool = False
    used_tool_direct: bool = False
    clarified: bool = False
    pattern: str = "math_tutor"
    meta: dict[str, Any] | None = None


class TurnModel(BaseModel):
    role: str
    content: str


_DEMO_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent patterns — streaming demo</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <style>
    :root {
      --bg: #0f1419;
      --surface: #1a2332;
      --border: #2d3a4d;
      --text: #e7ecf3;
      --muted: #8b9cb3;
      --accent: #5b9fd4;
      --user: #3d5a80;
    }
    * { box-sizing: border-box; }
    body {
      font-family: ui-sans-serif, system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      margin: 0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
    }
    header {
      padding: 0.75rem 1.25rem;
      border-bottom: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 1rem;
      flex-wrap: wrap;
    }
    header h1 { font-size: 1.1rem; font-weight: 600; margin: 0; }
    header p { margin: 0; font-size: 0.8rem; color: var(--muted); }
    #log {
      flex: 1;
      overflow-y: auto;
      padding: 1rem 1.25rem;
      display: flex;
      flex-direction: column;
      gap: 0.75rem;
      max-width: 52rem;
      width: 100%;
      margin: 0 auto;
    }
    .msg {
      max-width: 95%;
      padding: 0.65rem 0.9rem;
      border-radius: 10px;
      line-height: 1.45;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .msg.user {
      align-self: flex-end;
      background: var(--user);
      border: 1px solid var(--border);
    }
    .msg.assistant {
      align-self: flex-start;
      background: var(--surface);
      border: 1px solid var(--border);
    }
    .msg.assistant.rendered-math { white-space: normal; }
    .msg.assistant .katex { color: var(--text); font-size: 1.06em; }
    .msg.assistant .katex-display { margin: 0.6rem 0; overflow-x: auto; overflow-y: hidden; }
    .msg.assistant.streaming { border-color: var(--accent); }
    .row {
      display: flex;
      gap: 0.5rem;
      padding: 0.75rem 1.25rem 1rem;
      border-top: 1px solid var(--border);
      max-width: 52rem;
      width: 100%;
      margin: 0 auto;
    }
    #input {
      flex: 1;
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.6rem 0.85rem;
      font-size: 1rem;
    }
    #input:focus { outline: 2px solid var(--accent); outline-offset: 1px; }
    button {
      background: var(--accent);
      color: var(--bg);
      border: none;
      border-radius: 8px;
      padding: 0.6rem 1rem;
      font-weight: 600;
      cursor: pointer;
      font-size: 0.95rem;
    }
    button:disabled { opacity: 0.45; cursor: not-allowed; }
    button.secondary {
      background: transparent;
      color: var(--muted);
      border: 1px solid var(--border);
    }
    .status { font-size: 0.75rem; color: var(--muted); padding: 0 1.25rem 0.5rem; max-width: 52rem; width: 100%; margin: 0 auto; }
    #pattern {
      background: var(--surface);
      border: 1px solid var(--border);
      color: var(--text);
      border-radius: 8px;
      padding: 0.45rem 0.65rem;
      font-size: 0.85rem;
      min-width: 14rem;
      max-width: min(22rem, 100%);
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Agent patterns demo</h1>
      <p>Choose a pipeline, then <code>POST /v1/chat/stream</code> with <code>pattern</code>. Math tutor uses session memory per browser id.</p>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:0.75rem;align-items:flex-end;">
      <label style="display:flex;flex-direction:column;gap:0.2rem;font-size:0.7rem;color:var(--muted);">
        Pattern
        <select id="pattern" aria-label="Demo pattern">
          <option value="math_tutor">Math tutor (routing, tools, memory)</option>
          <option value="thin_shell">Thin shell (intent → reply or ack + answer)</option>
          <option value="streaming_agent">Streaming agent (LangGraph + fetch_deals)</option>
        </select>
      </label>
      <span id="uid-label" style="font-size:0.75rem;color:var(--muted);max-width:12rem;overflow:hidden;text-overflow:ellipsis;"></span>
      <button type="button" class="secondary" id="newChat">New chat</button>
    </div>
  </header>
  <div id="log" aria-live="polite"></div>
  <div class="status" id="status"></div>
  <form class="row" id="form">
    <input id="input" type="text" placeholder="e.g. “thanks!” (thin shell), “Q3 deals?” (streaming agent), or a math problem…" autocomplete="off" />
    <button type="submit" id="send">Send</button>
  </form>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
  <script>
(function () {
  const STORAGE_KEY = "math_tutor_demo_user_id";
  const PATTERN_KEY = "math_tutor_demo_pattern";
  function userId() {
    let id = localStorage.getItem(STORAGE_KEY);
    if (!id) {
      id = "ui-" + Math.random().toString(36).slice(2, 12);
      localStorage.setItem(STORAGE_KEY, id);
    }
    return id;
  }
  function resetUser() {
    const old = userId();
    fetch("/v1/session/" + encodeURIComponent(old), { method: "DELETE" }).catch(() => {});
    localStorage.removeItem(STORAGE_KEY);
    log.innerHTML = "";
    document.getElementById("uid-label").textContent = "Session: " + userId();
  }
  const log = document.getElementById("log");
  const input = document.getElementById("input");
  const form = document.getElementById("form");
  const sendBtn = document.getElementById("send");
  const statusEl = document.getElementById("status");
  const patternSel = document.getElementById("pattern");
  const savedPat = localStorage.getItem(PATTERN_KEY);
  if (savedPat && Array.from(patternSel.options).some(function (o) { return o.value === savedPat; })) {
    patternSel.value = savedPat;
  }
  patternSel.addEventListener("change", function () {
    localStorage.setItem(PATTERN_KEY, patternSel.value);
  });
  document.getElementById("uid-label").textContent = "Session: " + userId();
  document.getElementById("newChat").addEventListener("click", resetUser);

  /** While tokens stream in, strip noisy LaTeX delimiters (split/join only — avoids invalid regex like /\\\\)/g). */
  function softenLatexDisplay(s) {
    if (!s) return "";
    var nl = String.fromCharCode(10);
    var bs = "\\\\";
    s = s.split(bs + "(").join("").split(bs + ")").join("");
    s = s.split(bs + "[").join(nl).split(bs + "]").join(nl);
    s = s.split(bs + ",").join(" ");
    s = s.split(bs + "times").join("×");
    s = s.split(bs + "cdot").join("·");
    while (true) {
      var i = s.indexOf(bs + "frac{");
      if (i < 0) break;
      var j = s.indexOf("}", i + 6);
      if (j < 0) break;
      var a = s.slice(i + 6, j);
      if (s.charAt(j + 1) !== "{") break;
      var m = s.indexOf("}", j + 2);
      if (m < 0) break;
      var b = s.slice(j + 2, m);
      s = s.slice(0, i) + "(" + a + ")/(" + b + ")" + s.slice(m + 1);
    }
    return s;
  }

  function renderAssistantMath(el, rawText) {
    el.textContent = rawText;
    el.classList.remove("rendered-math");
    if (typeof renderMathInElement !== "function") {
      el.textContent = softenLatexDisplay(rawText);
      return;
    }
    try {
      renderMathInElement(el, {
        delimiters: [
          { left: "\\(", right: "\\)", display: false },
          { left: "\\[", right: "\\]", display: true },
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false,
        errorColor: "#c77dff"
      });
      el.classList.add("rendered-math");
    } catch (e) {
      el.textContent = softenLatexDisplay(rawText);
    }
  }

  function addBubble(role, text, extraClass) {
    const el = document.createElement("div");
    el.className = "msg " + role + (extraClass ? " " + extraClass : "");
    el.textContent = text;
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }

  async function streamChat(message) {
    const uid = userId();
    addBubble("user", message);
    const assistantEl = addBubble("assistant", "", "streaming");
    let assembled = "";
    statusEl.textContent = "Streaming…";

    const res = await fetch("/v1/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ user_id: uid, message: message, pattern: patternSel.value }),
    });
    if (!res.ok) {
      assistantEl.classList.remove("streaming");
      assistantEl.textContent = "Error " + res.status + ": " + (await res.text()).slice(0, 200);
      statusEl.textContent = "";
      return;
    }
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    const sseSep = String.fromCharCode(10) + String.fromCharCode(10);
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf(sseSep)) >= 0) {
        const raw = buf.slice(0, idx).trim();
        buf = buf.slice(idx + 2);
        if (!raw.startsWith("data:")) continue;
        const jsonStr = raw.slice(5).trim();
        let data;
        try { data = JSON.parse(jsonStr); } catch (e) { continue; }
        if (data.done) continue;
        if (data.meta) {
          const m = data.meta;
          if (m.pattern === "thin_shell" && m.intent) {
            const i = m.intent;
            statusEl.textContent = "Thin shell · intent: " + i.kind + (i.label ? " · " + i.label : "") +
              (typeof i.confidence === "number" ? " · conf " + i.confidence.toFixed(2) : "");
          } else if (m.pattern === "streaming_agent") {
            statusEl.textContent = m.note || "Streaming agent";
          } else {
            statusEl.textContent = JSON.stringify(m).slice(0, 120);
          }
          continue;
        }
        if (typeof data.text === "string") {
          assembled += data.text;
          assistantEl.textContent = softenLatexDisplay(assembled);
          log.scrollTop = log.scrollHeight;
        }
      }
    }
    assistantEl.classList.remove("streaming");
    statusEl.textContent = "";
    if (!assembled.trim()) {
      assistantEl.textContent = "(empty reply)";
    } else {
      renderAssistantMath(assistantEl, assembled);
    }
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    sendBtn.disabled = true;
    try {
      await streamChat(text);
    } catch (err) {
      addBubble("assistant", "Request failed: " + err);
    } finally {
      sendBtn.disabled = false;
      input.focus();
    }
  });
  input.focus();
})();
  </script>
</body>
</html>
"""


@app.get("/ui", response_class=HTMLResponse)
def demo_ui() -> str:
    """Single-page chat: pattern selector + streaming `/v1/chat/stream` (math_tutor, thin_shell, streaming_agent)."""
    return _DEMO_UI_HTML


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    if req.pattern == "math_tutor":
        tutor = _tutor(req.user_id)
        reply = await tutor.answer(req.message)
        return ChatResponse(
            text=reply.text,
            used_agent=reply.used_agent,
            used_tool_direct=reply.used_tool_direct,
            clarified=reply.clarified,
            pattern="math_tutor",
        )
    tutor = _tutor(req.user_id)
    text, meta = await collect_stream_text(
        stream_by_pattern(req.pattern, message=req.message, tutor=tutor)
    )
    if req.pattern == "thin_shell":
        intent = (meta or {}).get("intent") if meta else None
        used_agent = bool(intent and intent.get("kind") == "agent_workflow")
        return ChatResponse(
            text=text,
            used_agent=used_agent,
            used_tool_direct=False,
            clarified=False,
            pattern=req.pattern,
            meta=meta,
        )
    return ChatResponse(
        text=text,
        used_agent=True,
        used_tool_direct=False,
        clarified=False,
        pattern=req.pattern,
        meta=meta,
    )


@app.post("/v1/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    tutor = _tutor(req.user_id)

    async def body() -> AsyncIterator[bytes]:
        async for ev in stream_by_pattern(req.pattern, message=req.message, tutor=tutor):
            payload = json.dumps(ev, ensure_ascii=False)
            yield f"data: {payload}\n\n".encode("utf-8")
        yield b'data: {"done":true}\n\n'

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/v1/session/{user_id}/turns", response_model=list[TurnModel])
def session_turns(user_id: str) -> list[TurnModel]:
    if user_id not in _memory_store:
        return []
    turns = _memory_store[user_id].list_working_turns()
    return [TurnModel(role=t["role"], content=t["content"]) for t in turns]


@app.delete("/v1/session/{user_id}")
def clear_session(user_id: str) -> dict[str, Any]:
    _memory_store.pop(user_id, None)
    return {"ok": True, "user_id": user_id}


def main() -> None:
    import uvicorn

    uvicorn.run(
        "math_tutor.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )


if __name__ == "__main__":
    main()
