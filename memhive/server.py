"""MemHive local chat server: interactive first version.

Serves a single-page chat UI and streams generated tokens over SSE.

Run:
  python -m memhive.server --ckpt results/run2/ckpt_best.pt \
      --tok results/run2/tokenizer.json --port 7860

Design notes:
  - One model instance on the 8GB GPU (bf16, KV-cached decode).
  - A single lock serializes generation (the GPU is shared with nothing else
    during inference; training runs in its own process and must be stopped).
  - No external CDN: the page is fully self-contained so it works offline.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse

from .infer import Generator

PAGE = """<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MemHive · 小模型交互台</title>
<style>
  :root { --bg:#0e1116; --panel:#161b22; --line:#2a313c; --text:#e6edf3; --dim:#8b949e; --acc:#58a6ff; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.6 "Segoe UI", "Microsoft YaHei", sans-serif; }
  header { padding:14px 22px; border-bottom:1px solid var(--line); display:flex; align-items:baseline; gap:12px; }
  header h1 { margin:0; font-size:17px; font-weight:600; }
  header .meta { color:var(--dim); font-size:12.5px; }
  main { max-width:860px; margin:0 auto; padding:18px 16px 120px; }
  .msg { margin:14px 0; display:flex; gap:10px; }
  .msg .who { flex:0 0 44px; font-size:12px; color:var(--dim); padding-top:4px; text-align:right; }
  .msg .bub { flex:1; background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 13px; white-space:pre-wrap; word-break:break-word; }
  .msg.user .bub { background:#15202b; border-color:#1f3a5c; }
  .msg .bub .caret { display:inline-block; width:7px; height:15px; background:var(--acc); margin-left:2px; vertical-align:-2px; animation:blink 1s steps(2) infinite; }
  @keyframes blink { 50% { opacity:0; } }
  .bar { position:fixed; left:0; right:0; bottom:0; background:rgba(14,17,22,.94); border-top:1px solid var(--line); padding:12px 16px; }
  .bar .inner { max-width:860px; margin:0 auto; display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; resize:none; min-height:46px; max-height:140px; background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:9px; padding:10px 12px; font:inherit; outline:none; }
  textarea:focus { border-color:var(--acc); }
  button { background:var(--acc); color:#07111d; border:0; border-radius:9px; padding:11px 18px; font-weight:600; cursor:pointer; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  .controls { max-width:860px; margin:0 auto 8px; display:flex; gap:16px; flex-wrap:wrap; color:var(--dim); font-size:12.5px; align-items:center; }
  .controls label { display:flex; gap:6px; align-items:center; }
  .controls input[type=number] { width:64px; background:var(--panel); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:3px 6px; }
  .status { max-width:860px; margin:0 auto 6px; color:var(--dim); font-size:12px; min-height:16px; }
  .err { color:#f85149; }
</style>
</head>
<body>
<header>
  <h1>MemHive · 小模型交互台</h1>
  <span class="meta" id="model-meta">加载中…</span>
</header>
<main id="chat"></main>
<div class="bar">
  <div class="controls">
    <label>温度 <input id="temperature" type="number" step="0.05" min="0" max="2" value="0.8"></label>
    <label>top-k <input id="top_k" type="number" step="1" min="0" max="4096" value="50"></label>
    <label>top-p <input id="top_p" type="number" step="0.01" min="0" max="1" value="0.95"></label>
    <label>最多 token <input id="max_new" type="number" step="16" min="8" max="400" value="160"></label>
    <label>种子 <input id="seed" type="number" step="1" value="0"></label>
  </div>
  <div class="status" id="status"></div>
  <div class="inner">
    <textarea id="prompt" placeholder="写一个故事开头，例如：Once upon a time, a little girl named Mia …"></textarea>
    <button id="send">生成</button>
  </div>
</div>
<script>
const chat = document.getElementById('chat');
const promptEl = document.getElementById('prompt');
const sendBtn = document.getElementById('send');
const statusEl = document.getElementById('status');
let busy = false;

function addMsg(role, text) {
  const row = document.createElement('div');
  row.className = 'msg ' + role;
  const who = document.createElement('div');
  who.className = 'who';
  who.textContent = role === 'user' ? '你' : '模型';
  const bub = document.createElement('div');
  bub.className = 'bub';
  bub.textContent = text || '';
  row.append(who, bub);
  chat.append(row);
  row.scrollIntoView({block: 'end'});
  return bub;
}

async function init() {
  try {
    const r = await fetch('/api/info');
    const d = await r.json();
    document.getElementById('model-meta').textContent =
      `${(d.params / 1e6).toFixed(2)}M 参数 · 第 ${d.step} 步 · val_ema ${d.val_ema != null ? d.val_ema.toFixed(4) : 'n/a'} · ${d.device}`;
  } catch (e) {
    document.getElementById('model-meta').textContent = '模型信息不可用';
  }
}

async function send() {
  if (busy) return;
  const prompt = promptEl.value.trim();
  if (!prompt) return;
  busy = true;
  sendBtn.disabled = true;
  statusEl.textContent = '生成中…';
  statusEl.className = 'status';
  addMsg('user', prompt);
  const bub = addMsg('assistant', '');
  const caret = document.createElement('span');
  caret.className = 'caret';
  bub.append(caret);
  promptEl.value = '';
  const body = {
    prompt,
    max_new: parseInt(document.getElementById('max_new').value) || 160,
    temperature: parseFloat(document.getElementById('temperature').value),
    top_k: parseInt(document.getElementById('top_k').value) || 0,
    top_p: parseFloat(document.getElementById('top_p').value),
    seed: parseInt(document.getElementById('seed').value) || 0,
  };
  let n = 0, t0 = performance.now();
  try {
    const resp = await fetch('/api/generate', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status + ' ' + await resp.text());
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const {done, value} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let i;
      while ((i = buf.indexOf('\\n\\n')) >= 0) {
        const chunk = buf.slice(0, i);
        buf = buf.slice(i + 2);
        const line = chunk.split('\\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.token) {
          bub.insertBefore(document.createTextNode(ev.token), caret);
          n++;
          const sec = (performance.now() - t0) / 1000;
          statusEl.textContent = `生成中… ${n} tokens · ${(n / Math.max(sec, 0.001)).toFixed(1)} tok/s`;
          bub.scrollIntoView({block: 'end'});
        } else if (ev.error) {
          throw new Error(ev.error);
        } else if (ev.done) {
          statusEl.textContent = `${ev.n_new} tokens · ${ev.elapsed_s.toFixed(2)}s · ${ev.tok_s.toFixed(1)} tok/s`;
        }
      }
    }
  } catch (e) {
    statusEl.textContent = '出错：' + e.message;
    statusEl.className = 'status err';
  } finally {
    caret.remove();
    busy = false;
    sendBtn.disabled = false;
    promptEl.focus();
  }
}

sendBtn.onclick = send;
promptEl.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
});
init();
</script>
</body>
</html>
"""


def create_app(ckpt: str, tok: str, device: str = "cuda", use_ema: bool = True) -> FastAPI:
    app = FastAPI(title="MemHive")
    gen = Generator(ckpt, tok, device=device, use_ema=use_ema)
    lock = threading.Lock()

    @app.get("/", response_class=HTMLResponse)
    def index():
        return PAGE

    @app.get("/api/info")
    def info():
        return {"params": gen.n_params, "step": gen.ckpt_meta.get("step"),
                "val_ema": gen.ckpt_meta.get("val_ema"), "val_live": gen.ckpt_meta.get("val_live"),
                "device": str(gen.device), "dtype": str(gen.dtype), "vram_alloc_mb": gen.vram_mb,
                "max_ctx": gen.max_ctx, "ema": gen.use_ema}

    @app.post("/api/generate")
    async def generate(body: dict):
        prompt = str(body.get("prompt", "")).strip()
        if not prompt:
            raise HTTPException(status_code=400, detail="prompt is empty")
        if len(prompt) > 20000:
            raise HTTPException(status_code=400, detail="prompt too long")
        max_new = max(1, min(int(body.get("max_new", 160)), 512))
        temperature = float(body.get("temperature", 0.8))
        top_k = int(body.get("top_k", 50))
        top_p = float(body.get("top_p", 0.95))
        seed = int(body.get("seed", 0))
        q: "queue.Queue[Optional[str]]" = queue.Queue()
        stats: dict = {}

        def worker():
            if not lock.acquire(blocking=False):
                q.put("__BUSY__")
                q.put(None)
                return
            try:
                t0 = time.perf_counter()
                n = 0
                for piece in gen.stream(prompt, max_new=max_new, temperature=temperature,
                                        top_k=top_k, top_p=top_p, seed=seed):
                    n += 1
                    q.put(piece)
                dt = time.perf_counter() - t0
                stats.update({"done": True, "n_new": n, "elapsed_s": dt,
                              "tok_s": n / max(dt, 1e-6)})
                q.put(None)
            except Exception as e:  # surface to the client instead of hanging
                stats.update({"error": f"{type(e).__name__}: {e}"})
                q.put(None)
            finally:
                lock.release()

        threading.Thread(target=worker, daemon=True).start()

        async def events():
            loop = asyncio.get_running_loop()
            while True:
                piece = await loop.run_in_executor(None, q.get)
                if piece is None:
                    break
                if piece == "__BUSY__":
                    yield "data: " + json.dumps({"error": "model is busy, retry shortly"}) + "\n\n"
                    continue
                yield "data: " + json.dumps({"token": piece}, ensure_ascii=False) + "\n\n"
            if stats.get("error"):
                yield "data: " + json.dumps({"error": stats["error"]}, ensure_ascii=False) + "\n\n"
            elif stats.get("done"):
                yield "data: " + json.dumps(stats) + "\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-ema", action="store_true")
    args = ap.parse_args()
    app = create_app(args.ckpt, args.tok, device=args.device, use_ema=not args.no_ema)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
