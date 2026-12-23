"""Fast interactive inference for MemHive checkpoints.

Training streams layers through the GPU one at a time because optimizer state
and gradients must stay on the host.  At inference time only bf16 weights are
needed: a 17M-parameter model is ~35 MB, so the whole model can live on the
8 GB GPU.  This module loads a host-state checkpoint (``ckpt_*.pt`` saved by
``bench/train_tinystories.py``), puts bf16 copies of every layer on the GPU
once, and generates tokens with a sliding context window.

Usage:
  python -m memhive.infer --ckpt results/first_model/ckpt_best.pt \
      --tok results/first_model/tokenizer.json --prompt "Once upon a time" --max-new 120
"""
from __future__ import annotations

import argparse
import os
import time
from typing import Callable, Iterator, Optional

import torch
import torch.nn.functional as F

from .engine import unflatten_layer
from .model import ModelConfig, apply_rope, build_rope

EOS_TOKEN = "<|endoftext|>"


class Generator:
    """GPU-resident bf16 generator with optional sliding window."""

    def __init__(self, ckpt_path: str, tok_path: Optional[str] = None,
                 device: str = "cuda", use_ema: bool = True,
                 dtype: torch.dtype = torch.bfloat16, max_ctx: int = 256):
        from tokenizers import Tokenizer

        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.ckpt_meta = {"step": ck.get("step"), "val_live": ck.get("val_live"),
                          "val_ema": ck.get("val_ema"), "opt_step": ck.get("opt_step")}
        self.cfg = ModelConfig(**ck["cfg"])
        state = ck["state"]
        ema = state.get("ema")
        src = ema if (use_ema and ema is not None) else state
        self.use_ema = bool(use_ema and ema is not None)
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_ctx = min(max_ctx, self.cfg.seq_len)
        cfg = self.cfg
        d = torch.device(device)
        self.emb = src["emb"].to(device=d, dtype=dtype).contiguous()
        self.head = src["head"].to(device=d, dtype=dtype).contiguous()
        self.normf = src["normf"].to(device=d, dtype=dtype).contiguous()
        self.layers = []
        for flat in src["flat_params"] if "flat_params" in src else src["flat"]:
            w = unflatten_layer(flat.to(device=d, dtype=dtype).contiguous(), cfg)
            self.layers.append(w)
        cos, sin = build_rope(self.max_ctx, cfg.head_dim, d)
        self.cos, self.sin = cos, sin
        self.mask = torch.full((self.max_ctx, self.max_ctx), float("-inf"), device=d, dtype=dtype).triu(1)
        self.tok = Tokenizer.from_file(tok_path) if tok_path else None
        self.eos_id = self.tok.token_to_id(EOS_TOKEN) if self.tok is not None else None
        self.n_params = sum(t.numel() for t in [self.emb, self.head, self.normf] + [x for w in self.layers for x in w.values()])
        self.vram_mb = torch.cuda.max_memory_allocated() / 1e6 if self.device.type == "cuda" else 0.0

    # ------------------------------------------------------------ KV cache
    def new_cache(self):
        """Per-layer KV cache: list of dicts with k/v [1, H, T, hd]."""
        return [{"k": None, "v": None} for _ in self.layers]

    def _reset_cache(self, cache):
        for c in cache:
            c["k"] = None
            c["v"] = None

    # ------------------------------------------------------------ forward
    @torch.no_grad()
    def _forward_kv(self, ids: torch.Tensor, cache, start_pos: int) -> torch.Tensor:
        """ids: [1, T] long -> logits of last position [vocab] float32.

        Incremental forward with per-layer KV cache.  For T == 1 (decode) this
        computes attention against cached K/V only, so per-token cost is O(T)
        instead of O(T^2) and no prefix is recomputed.
        """
        cfg = self.cfg
        T = ids.shape[1]
        H, hd = cfg.n_heads, cfg.head_dim
        x = F.embedding(ids, self.emb)
        pos = torch.arange(start_pos, start_pos + T, device=ids.device)
        cos = self.cos[pos]
        sin = self.sin[pos]
        for li, w in enumerate(self.layers):
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
            B, Tt, D = h.shape
            q = F.linear(h, w["wq.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            k = F.linear(h, w["wk.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            v = F.linear(h, w["wv.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)
            c = cache[li]
            if c["k"] is None:
                c["k"], c["v"] = k, v
            else:
                c["k"] = torch.cat([c["k"], k], dim=2)
                c["v"] = torch.cat([c["v"], v], dim=2)
            kk, vv = c["k"], c["v"]
            total = kk.shape[2]
            att = (q @ kk.transpose(-2, -1)) * (1.0 / (hd ** 0.5))
            if Tt > 1:
                att = att + self.mask[start_pos:start_pos + Tt, :total]
            att = F.softmax(att, dim=-1)
            a = (att @ vv).transpose(1, 2).contiguous().view(B, Tt, D)
            x = x + F.linear(a, w["wo.weight"])
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
            x = x + F.linear(F.silu(F.linear(h, w["w_gate.weight"])) * F.linear(h, w["w_up.weight"]), w["w_down.weight"])
        xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.normf
        logits = F.linear(xf[:, -1:], self.head)[0, 0].float()
        return logits

    @torch.no_grad()
    def _forward(self, ids: torch.Tensor) -> torch.Tensor:
        """ids: [1, T] long -> logits of last position [vocab] float32."""
        cfg = self.cfg
        T = ids.shape[1]
        x = F.embedding(ids, self.emb)
        for w in self.layers:
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
            B, Tt, D = h.shape
            H, hd = cfg.n_heads, cfg.head_dim
            q = F.linear(h, w["wq.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            k = F.linear(h, w["wk.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            v = F.linear(h, w["wv.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            q = apply_rope(q, self.cos[:Tt], self.sin[:Tt])
            k = apply_rope(k, self.cos[:Tt], self.sin[:Tt])
            att = (q @ k.transpose(-2, -1)) * (1.0 / (hd ** 0.5)) + self.mask[:Tt, :Tt]
            att = F.softmax(att, dim=-1)
            a = (att @ v).transpose(1, 2).contiguous().view(B, Tt, D)
            x = x + F.linear(a, w["wo.weight"])
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
            x = x + F.linear(F.silu(F.linear(h, w["w_gate.weight"])) * F.linear(h, w["w_up.weight"]), w["w_down.weight"])
        xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.normf
        logits = F.linear(xf[:, -1:], self.head)[0, 0].float()
        return logits

    # ------------------------------------------------------------ sampling
    def _sample(self, logits: torch.Tensor, temperature: float, top_k: int, top_p: float,
                g: torch.Generator) -> int:
        if temperature <= 0:
            return int(torch.argmax(logits).item())
        logits = logits / temperature
        if top_k and top_k > 0:
            k = min(top_k, logits.numel())
            kth = torch.topk(logits, k).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        if top_p and 0 < top_p < 1.0:
            sp, si = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sp, dim=-1)
            keep = cdf - sp < top_p
            probs = torch.zeros_like(probs).scatter_(0, si, torch.where(keep, sp, torch.zeros_like(sp)))
            probs = probs / probs.sum()
        return int(torch.multinomial(probs.cpu(), 1, generator=g).item())

    def generate(self, prompt: str, max_new: int = 160, temperature: float = 0.8,
                 top_k: int = 50, top_p: float = 0.95, seed: int = 0,
                 stop_on_eos: bool = True,
                 on_token: Optional[Callable[[int, str], None]] = None,
                 use_cache: bool = True) -> dict:
        """Generate text.  Returns dict(text, prompt, n_new, elapsed_s, tok_s, finish)."""
        if self.tok is None:
            raise RuntimeError("tokenizer not loaded")
        g = torch.Generator().manual_seed(int(seed))
        ids = self.tok.encode(prompt).ids or [self.eos_id or 0]
        if len(ids) > self.max_ctx - 1:
            ids = ids[-(self.max_ctx - 1):]
        t0 = time.perf_counter()
        new_ids = []
        finish = "length"
        cache = self.new_cache()
        seq = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits = self._forward_kv(seq, cache, 0) if use_cache else self._forward(seq[:, -self.max_ctx:])
        cur_len = len(ids)
        for _ in range(max_new):
            nxt = self._sample(logits, temperature, top_k, top_p, g)
            new_ids.append(nxt)
            if on_token is not None:
                on_token(nxt, self.tok.decode([nxt]))
            if stop_on_eos and self.eos_id is not None and nxt == self.eos_id:
                finish = "eos"
                break
            cur_len += 1
            if cur_len > self.max_ctx:
                # context is full: rebuild the cache from the sliding window
                cache = self.new_cache()
                window = (ids + new_ids)[-self.max_ctx:]
                seq = torch.tensor([window], dtype=torch.long, device=self.device)
                logits = self._forward_kv(seq, cache, 0)
                cur_len = len(window)
            else:
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                logits = (self._forward_kv(nxt_t, cache, cur_len - 1) if use_cache
                          else self._forward(torch.cat([seq, nxt_t], dim=1)[:, -self.max_ctx:]))
                seq = torch.cat([seq, nxt_t], dim=1)
        dt = time.perf_counter() - t0
        # decode: prompt tokens + generated tokens, stripping special tokens
        text = self.tok.decode(ids + new_ids, skip_special_tokens=True)
        return {"text": text, "n_new": len(new_ids), "elapsed_s": dt,
                "tok_s": len(new_ids) / max(dt, 1e-6), "finish": finish}

    def stream(self, prompt: str, **kw) -> Iterator[str]:
        """Yield incremental text pieces as tokens are sampled."""
        if self.tok is None:
            raise RuntimeError("tokenizer not loaded")
        g = torch.Generator().manual_seed(int(kw.get("seed", 0)))
        temperature = kw.get("temperature", 0.8)
        top_k = kw.get("top_k", 50)
        top_p = kw.get("top_p", 0.95)
        max_new = kw.get("max_new", 160)
        stop_on_eos = kw.get("stop_on_eos", True)
        ids = self.tok.encode(prompt).ids or [self.eos_id or 0]
        if len(ids) > self.max_ctx - 1:
            ids = ids[-(self.max_ctx - 1):]
        cache = self.new_cache()
        seq = torch.tensor([ids], dtype=torch.long, device=self.device)
        logits = self._forward_kv(seq, cache, 0)
        cur_len = len(ids)
        new_ids: list[int] = []
        for _ in range(max_new):
            nxt = self._sample(logits, temperature, top_k, top_p, g)
            new_ids.append(nxt)
            piece = self.tok.decode([nxt], skip_special_tokens=True)
            if piece:
                yield piece
            if stop_on_eos and self.eos_id is not None and nxt == self.eos_id:
                break
            cur_len += 1
            if cur_len > self.max_ctx:
                cache = self.new_cache()
                window = (ids + new_ids)[-self.max_ctx:]
                seq = torch.tensor([window], dtype=torch.long, device=self.device)
                logits = self._forward_kv(seq, cache, 0)
                cur_len = len(window)
            else:
                nxt_t = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
                logits = self._forward_kv(nxt_t, cache, cur_len - 1)
                seq = torch.cat([seq, nxt_t], dim=1)


def _main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    gen = Generator(args.ckpt, args.tok, device=args.device, use_ema=not args.no_ema)
    print(f"params {gen.n_params/1e6:.3f}M step {gen.ckpt_meta['step']} val_ema {gen.ckpt_meta['val_ema']} "
          f"gpu {gen.device}")
    res = gen.generate(args.prompt, args.max_new, args.temperature, args.top_k, args.top_p, args.seed)
    print(res["text"])
    print(f"\n[{res['n_new']} tokens in {res['elapsed_s']:.2f}s = {res['tok_s']:.1f} tok/s, finish={res['finish']}]")


if __name__ == "__main__":
    _main()
