"""FastAPI 版的简单大模型聊天，底层复用 agent.py 里的 Agent。

运行方式（在 2026-12-07 目录下）：
    uv run uvicorn web:app --reload --port 8000
然后浏览器打开 http://127.0.0.1:8000
"""

import json
import threading
import uuid
from dataclasses import dataclass, field

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from agent import Agent
from errors import AgentError, ConfigError

app = FastAPI(title="美食推荐官", version="0.1.0")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000, description="用户输入")
    session_id: str | None = Field(default=None, description="会话 ID，不传会自动创建")


class ResetRequest(BaseModel):
    session_id: str | None = None


class ChatResponse(BaseModel):
    session_id: str
    reply: str
    reply_type: str
    thought: str
    trace_id: str
    latency_ms: int
    first_token_ms: int | None
    usage: dict


@dataclass
class Session:
    """一个会话 = 一个 Agent + 一把锁，防止同一会话的请求互相踩历史。"""

    agent: Agent
    lock: threading.Lock = field(default_factory=threading.Lock)


_sessions: dict[str, Session] = {}
_sessions_lock = threading.Lock()


def get_session(session_id: str | None) -> tuple[str, Session]:
    sid = (session_id or "").strip() or uuid.uuid4().hex[:8]
    with _sessions_lock:
        slot = _sessions.get(sid)
        if slot is None:
            try:
                slot = Session(agent=Agent(session_id=sid))
            except ConfigError as exc:
                raise HTTPException(status_code=500, detail=f"配置错误：{exc}") from exc
            _sessions[sid] = slot
    return sid, slot


class ReplyExtractor:
    """从大模型输出的 JSON 文本里，增量提取 reply 字段的纯文本。

    模型按约定返回 {"thought": ..., "reply_type": ..., "reply": ...} 的 JSON，
    但它是逐 token 吐出来的，所以这里做一个小的状态机：
    找到 "reply" 键后，边收边把字符串值解码出来，转义序列被 chunk 切断也不会出错。
    """

    _ESCAPES = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f",
                "n": "\n", "r": "\r", "t": "\t"}

    def __init__(self) -> None:
        self._buf = ""
        self._state = "search"          # search -> string -> done
        self._pending_escape = False
        self._pending_unicode: str | None = None
        self.found = False

    def feed(self, chunk: str) -> str:
        """喂一段原文，返回这次新解析出来的 reply 文本。"""
        self._buf += chunk
        out: list[str] = []
        i = 0
        buf = self._buf

        while i < len(buf):
            if self._state == "search":
                key = buf.find('"reply"', i)
                if key == -1:
                    # 保留结尾几个字符，避免 "reply" 正好被 chunk 切断
                    i = max(i, len(buf) - 6)
                    break
                j = key + len('"reply"')
                while j < len(buf) and buf[j] in " \t\r\n:":
                    j += 1
                if j >= len(buf):
                    i = key                    # 等待更多内容
                    break
                if buf[j] != '"':
                    i = j                      # 是别的结构，继续找
                    continue
                self.found = True
                self._state = "string"
                i = j + 1
                continue

            if self._state == "string":
                ch = buf[i]
                if self._pending_escape:
                    if self._pending_unicode is not None:
                        self._pending_unicode += ch
                        if len(self._pending_unicode) < 4:
                            i += 1
                            continue
                        try:
                            out.append(chr(int(self._pending_unicode, 16)))
                        except ValueError:
                            pass
                        self._pending_unicode = None
                        self._pending_escape = False
                        i += 1
                        continue
                    if ch == "u":
                        self._pending_unicode = ""
                        i += 1
                        continue
                    out.append(self._ESCAPES.get(ch, ch))
                    self._pending_escape = False
                    i += 1
                    continue

                if ch == "\\":
                    self._pending_escape = True
                elif ch == '"':
                    self._state = "done"
                    i += 1
                    break
                else:
                    out.append(ch)
                i += 1
                continue

            break

        self._buf = "" if self._state == "done" else buf[i:]
        return "".join(out)


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return INDEX_HTML


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "sessions": len(_sessions)}


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    sid, slot = get_session(req.session_id)
    with slot.lock:
        try:
            slot.agent.chat(req.message)
        except AgentError as exc:
            raise HTTPException(status_code=502, detail=f"模型调用失败：{exc}") from exc
        result = dict(slot.agent.last_result)

    parsed = result.get("parsed") or {}
    return ChatResponse(
        session_id=sid,
        reply=str(parsed.get("reply", "")),
        reply_type=str(parsed.get("reply-type", "reply")),
        thought=str(parsed.get("thought", "")),
        trace_id=str(result.get("trace_id", "")),
        latency_ms=int(result.get("latency_ms") or 0),
        first_token_ms=result.get("first_token_ms"),
        usage=result.get("usage") or {},
    )


@app.post("/api/chat/stream")
def chat_stream(req: ChatRequest) -> StreamingResponse:
    """SSE 流式聊天：delta 事件只推 reply 的纯文本，done 事件带完整元信息。"""
    sid, slot = get_session(req.session_id)

    def event(name: str, payload: dict) -> str:
        return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"

    def generate():
        with slot.lock:
            extractor = ReplyExtractor()
            try:
                yield event("start", {"session_id": sid})
                for piece in slot.agent.stream_chat(req.message):
                    delta = extractor.feed(piece)
                    if delta:
                        yield event("delta", {"text": delta})

                result = dict(slot.agent.last_result)
                parsed = result.get("parsed") or {}
                reply = str(parsed.get("reply", ""))

                # 模型没按 JSON 输出时，提取器找不到 reply，这里兜底补一次全文
                if not extractor.found and reply:
                    yield event("delta", {"text": reply})

                yield event("done", {
                    "session_id": sid,
                    "reply": reply,
                    "reply_type": str(parsed.get("reply-type", "reply")),
                    "thought": str(parsed.get("thought", "")),
                    "trace_id": str(result.get("trace_id", "")),
                    "latency_ms": int(result.get("latency_ms") or 0),
                    "first_token_ms": result.get("first_token_ms"),
                    "usage": result.get("usage") or {},
                })
            except AgentError as exc:
                yield event("error", {"message": f"模型调用失败：{exc}"})
            except Exception as exc:  # noqa: BLE001 - 流中异常统一转成 SSE 事件
                yield event("error", {"message": f"服务异常：{exc}"})

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/reset")
def reset(req: ResetRequest) -> dict:
    sid = (req.session_id or "").strip()
    if sid:
        with _sessions_lock:
            slot = _sessions.get(sid)
        if slot is not None:
            with slot.lock:
                slot.agent.new_session()
    return {"ok": True}


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Agent Career · 大模型聊天</title>
  <style>
    * { box-sizing: border-box; }
    html, body { height: 100%; margin: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
      background: radial-gradient(1200px 800px at 15% 0%, #e8f0ff 0%, #f7f9fc 45%, #f2f5f9 100%);
      color: #1f2937;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }
    .app {
      width: min(860px, 100%);
      height: min(780px, calc(100vh - 48px));
      display: flex;
      flex-direction: column;
      background: rgba(255, 255, 255, 0.9);
      border: 1px solid rgba(15, 23, 42, 0.08);
      border-radius: 20px;
      box-shadow: 0 24px 60px rgba(15, 23, 42, 0.12);
      overflow: hidden;
      backdrop-filter: blur(10px);
    }
    header {
      display: flex;
      align-items: center;
      gap: 12px;
      padding: 16px 20px;
      border-bottom: 1px solid rgba(15, 23, 42, 0.07);
      background: rgba(255, 255, 255, 0.75);
    }
    .logo {
      width: 38px;
      height: 38px;
      border-radius: 12px;
      background: linear-gradient(135deg, #4f7cff, #7c5cff);
      color: #fff;
      display: grid;
      place-items: center;
      font-weight: 700;
      font-size: 15px;
      letter-spacing: 0.5px;
    }
    .title { flex: 1; min-width: 0; }
    .title h1 { margin: 0; font-size: 16px; font-weight: 650; }
    .title p { margin: 2px 0 0; font-size: 12px; color: #6b7280; }
    button {
      font: inherit;
      border: none;
      cursor: pointer;
      border-radius: 10px;
      transition: all 0.15s ease;
    }
    #new-chat {
      padding: 8px 14px;
      background: #eef2ff;
      color: #4f46e5;
      font-size: 13px;
      font-weight: 600;
    }
    #new-chat:hover { background: #e0e7ff; }
    #messages {
      flex: 1;
      overflow-y: auto;
      padding: 22px 20px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .row { display: flex; gap: 10px; align-items: flex-start; max-width: 88%; }
    .row.user { align-self: flex-end; flex-direction: row-reverse; }
    .avatar {
      flex: 0 0 32px;
      width: 32px;
      height: 32px;
      border-radius: 10px;
      display: grid;
      place-items: center;
      font-size: 12px;
      font-weight: 700;
      color: #fff;
      background: linear-gradient(135deg, #4f7cff, #7c5cff);
    }
    .row.user .avatar { background: #111827; }
    .bubble-wrap { min-width: 0; display: flex; flex-direction: column; gap: 4px; }
    .row.user .bubble-wrap { align-items: flex-end; }
    .bubble {
      padding: 11px 14px;
      border-radius: 14px;
      border-top-left-radius: 4px;
      background: #f1f4f9;
      font-size: 14px;
      line-height: 1.65;
      white-space: pre-wrap;
      word-break: break-word;
    }
    .row.user .bubble {
      background: linear-gradient(135deg, #4f7cff, #6a5cff);
      color: #fff;
      border-radius: 14px;
      border-top-right-radius: 4px;
    }
    .bubble.error { background: #fef2f2; color: #b91c1c; }
    .meta { font-size: 11px; color: #9ca3af; padding: 0 2px; min-height: 13px; }
    .dots { display: inline-flex; gap: 4px; padding: 2px 0; }
    .dots i {
      width: 6px; height: 6px; border-radius: 50%;
      background: #94a3b8; animation: blink 1.2s infinite ease-in-out;
    }
    .dots i:nth-child(2) { animation-delay: 0.15s; }
    .dots i:nth-child(3) { animation-delay: 0.3s; }
    @keyframes blink { 0%, 80%, 100% { opacity: 0.25; } 40% { opacity: 1; } }
    .composer {
      display: flex;
      flex-direction: column;
      gap: 10px;
      padding: 14px 16px;
      border-top: 1px solid rgba(15, 23, 42, 0.07);
      background: rgba(255, 255, 255, 0.85);
    }
    .composer-row { display: flex; gap: 10px; }
    .mode-switch {
      display: inline-flex;
      gap: 2px;
      padding: 3px;
      background: #eef1f6;
      border-radius: 10px;
      align-self: flex-start;
    }
    .mode-btn {
      padding: 5px 12px;
      font-size: 12px;
      font-weight: 600;
      color: #6b7280;
      background: transparent;
      border-radius: 8px;
    }
    .mode-btn:hover { color: #374151; }
    .mode-btn.active {
      color: #4f46e5;
      background: #fff;
      box-shadow: 0 1px 4px rgba(15, 23, 42, 0.14);
    }
    #input {
      flex: 1;
      resize: none;
      min-height: 44px;
      max-height: 140px;
      padding: 12px 14px;
      border: 1px solid #dbe1ea;
      border-radius: 12px;
      font: inherit;
      font-size: 14px;
      line-height: 1.5;
      outline: none;
      background: #fff;
    }
    #input:focus { border-color: #7c8cff; box-shadow: 0 0 0 3px rgba(79, 124, 255, 0.14); }
    #send {
      align-self: flex-end;
      height: 44px;
      padding: 0 22px;
      background: linear-gradient(135deg, #4f7cff, #7c5cff);
      color: #fff;
      font-weight: 600;
      font-size: 14px;
    }
    #send:hover:not(:disabled) { filter: brightness(1.05); transform: translateY(-1px); }
    #send:disabled { opacity: 0.5; cursor: not-allowed; }
    footer {
      padding: 0 16px 10px;
      font-size: 11px;
      color: #a1a8b3;
      text-align: center;
    }
    @media (max-width: 640px) {
      body { padding: 0; }
      .app { height: 100vh; border-radius: 0; border: none; }
      .row { max-width: 94%; }
    }
  </style>
</head>
<body>
  <main class="app">
    <header>
      <div class="logo">AI</div>
      <div class="title">
        <h1>Agent Career · 大模型聊天</h1>
        <p>FastAPI + Agent（美食推荐官）</p>
      </div>
      <button id="new-chat" type="button">新对话</button>
    </header>
    <section id="messages" aria-live="polite"></section>
    <div class="composer">
      <div class="mode-switch" role="group" aria-label="回答模式">
        <button class="mode-btn" type="button" data-mode="stream">⚡ 流式</button>
        <button class="mode-btn" type="button" data-mode="plain">🕐 非流式</button>
      </div>
      <div class="composer-row">
        <textarea id="input" rows="1" placeholder="问问今天吃什么，Enter 发送，Shift + Enter 换行"></textarea>
        <button id="send" type="button">发送</button>
      </div>
    </div>
    <footer>流式走 SSE 增量输出 · 非流式一次性返回 · 会话保存在浏览器 sessionStorage</footer>
  </main>

  <script>
    const messagesEl = document.getElementById('messages');
    const inputEl = document.getElementById('input');
    const sendBtn = document.getElementById('send');
    function storageGet(name, key) {
      try { return window[name].getItem(key); } catch (_) { return null; }
    }
    function storageSet(name, key, value) {
      try { window[name].setItem(key, value); } catch (_) { /* 隐私模式忽略 */ }
    }
    function storageRemove(name, key) {
      try { window[name].removeItem(key); } catch (_) { /* 隐私模式忽略 */ }
    }

    let sessionId = storageGet('sessionStorage', 'agent_chat_session') || null;
    let busy = false;
    let mode = storageGet('localStorage', 'agent_chat_mode') || 'stream';
    const modeBtns = Array.from(document.querySelectorAll('.mode-btn'));

    function addMessage(role, text, opts = {}) {
      const row = document.createElement('div');
      row.className = 'row ' + role;

      const avatar = document.createElement('div');
      avatar.className = 'avatar';
      avatar.textContent = role === 'user' ? '我' : 'AI';

      const bubble = document.createElement('div');
      bubble.className = 'bubble';
      if (opts.typing) {
        bubble.classList.add('typing');
        bubble.innerHTML = '<span class="dots"><i></i><i></i><i></i></span>';
      } else {
        bubble.textContent = text;
      }

      const meta = document.createElement('div');
      meta.className = 'meta';

      const wrap = document.createElement('div');
      wrap.className = 'bubble-wrap';
      wrap.append(bubble, meta);

      row.append(avatar, wrap);
      messagesEl.append(row);
      messagesEl.scrollTop = messagesEl.scrollHeight;
      return { bubble, meta };
    }

    function autoGrow() {
      inputEl.style.height = 'auto';
      inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + 'px';
    }

    function metaText(data) {
      const parts = [];
      if (data.latency_ms != null) parts.push(data.latency_ms + ' ms');
      if (data.first_token_ms != null) parts.push('首字 ' + data.first_token_ms + ' ms');
      if (data.usage && data.usage.total_tokens) parts.push(data.usage.total_tokens + ' tokens');
      return parts.join(' · ');
    }

    function dispatchSSE(block, handlers) {
      let event = 'message';
      const dataLines = [];
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
      }
      if (!dataLines.length) return;
      let data;
      try { data = JSON.parse(dataLines.join('\n')); } catch (_) { return; }
      if (handlers[event]) handlers[event](data);
    }

    async function sendStream(text, pending) {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.detail || ('HTTP ' + resp.status));
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answer = '';
      let started = false;
      let streamError = null;

      const handlers = {
        start(data) {
          sessionId = data.session_id;
          storageSet('sessionStorage', 'agent_chat_session', sessionId);
          pending.bubble.classList.remove('typing');
          pending.bubble.textContent = '';
          started = true;
        },
        delta(data) {
          if (!started) {
            pending.bubble.classList.remove('typing');
            started = true;
          }
          answer += data.text || '';
          pending.bubble.textContent = answer;
          messagesEl.scrollTop = messagesEl.scrollHeight;
        },
        done(data) {
          sessionId = data.session_id;
          storageSet('sessionStorage', 'agent_chat_session', sessionId);
          if (data.reply) answer = data.reply;
          pending.bubble.classList.remove('typing');
          pending.bubble.textContent = answer || '（模型没有返回内容）';
          pending.meta.textContent = metaText(data);
        },
        error(data) {
          streamError = new Error(data.message || '流式响应出错');
        },
      };

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        let idx;
        while ((idx = buffer.indexOf('\n\n')) !== -1) {
          const block = buffer.slice(0, idx);
          buffer = buffer.slice(idx + 2);
          dispatchSSE(block, handlers);
        }
      }
      if (streamError) throw streamError;
    }

    async function sendPlain(text, pending) {
      const resp = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: text, session_id: sessionId }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) throw new Error(data.detail || ('HTTP ' + resp.status));

      sessionId = data.session_id;
      storageSet('sessionStorage', 'agent_chat_session', sessionId);

      pending.bubble.classList.remove('typing');
      pending.bubble.textContent = data.reply || '（模型没有返回内容）';
      pending.meta.textContent = metaText(data);
    }

    async function send() {
      const text = inputEl.value.trim();
      if (!text || busy) return;

      busy = true;
      sendBtn.disabled = true;
      modeBtns.forEach((btn) => { btn.disabled = true; });
      inputEl.value = '';
      autoGrow();

      addMessage('user', text);
      const pending = addMessage('assistant', '', { typing: true });

      try {
        if (mode === 'stream') await sendStream(text, pending);
        else await sendPlain(text, pending);
      } catch (err) {
        pending.bubble.classList.remove('typing');
        pending.bubble.classList.add('error');
        pending.bubble.textContent = '出错了：' + err.message;
      } finally {
        busy = false;
        sendBtn.disabled = false;
        modeBtns.forEach((btn) => { btn.disabled = false; });
        inputEl.focus();
        messagesEl.scrollTop = messagesEl.scrollHeight;
      }
    }

    async function newChat() {
      if (busy) return;
      try {
        await fetch('/api/reset', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId }),
        });
      } catch (_) { /* 重置失败也不阻塞前端 */ }
      sessionId = null;
      storageRemove('sessionStorage', 'agent_chat_session');
      messagesEl.innerHTML = '';
      addMessage('assistant', '你好，我是美食推荐官。想聊哪道菜，或者今天吃什么？');
    }

    inputEl.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        send();
      }
    });
    inputEl.addEventListener('input', autoGrow);
    sendBtn.addEventListener('click', send);
    document.getElementById('new-chat').addEventListener('click', newChat);

    function applyMode() {
      modeBtns.forEach((btn) => btn.classList.toggle('active', btn.dataset.mode === mode));
    }
    modeBtns.forEach((btn) => {
      btn.addEventListener('click', () => {
        if (busy) return;
        mode = btn.dataset.mode;
        storageSet('localStorage', 'agent_chat_mode', mode);
        applyMode();
        inputEl.focus();
      });
    });
    applyMode();

    addMessage('assistant', '你好，我是美食推荐官。想聊哪道菜，或者今天吃什么？');
    inputEl.focus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("web:app", host="127.0.0.1", port=8000)
