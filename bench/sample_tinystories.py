"""Sample from a trained first_model checkpoint (host state -> layer-streamed generation).

Usage:
  python bench/sample_tinystories.py --ckpt results/first_model/ckpt_best.pt \
      --tok results/first_model/tokenizer.json --prompt "Once upon a time" \
      --max-new 120 --temperature 0.8 --seed 0
"""
from __future__ import annotations

import argparse
import os

import torch
import torch.nn.functional as F

from memhive.model import ModelConfig, build_rope, apply_rope
from memhive.engine import MemHiveTrainer, unflatten_layer


def load_trainer(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["cfg"])
    tr = MemHiveTrainer(cfg, prefetch=False, ema_decay=0.0)
    tr.load_host_state(ck["state"])
    tr.opt_step = ck.get("opt_step", 0)
    return cfg, tr, ck


@torch.no_grad()
def generate(cfg, tr, tok, prompt, max_new=120, temperature=0.8, top_k=50, seed=0, use_ema=True):
    g = torch.Generator().manual_seed(seed)
    src = tr.ema if (use_ema and tr.ema is not None) else {
        "flat": tr.flat_params, "emb": tr.emb, "head": tr.head, "normf": tr.normf}
    device, dtype = tr.device, tr.dtype
    emb = src["emb"].to(device=device, dtype=dtype)
    head = src["head"].to(device=device, dtype=dtype)
    normf = src["normf"].to(device=device, dtype=dtype)
    cos, sin = tr._cos, tr._sin
    ids = torch.tensor([tok.encode(prompt).ids], dtype=torch.long, device=device)
    out = ids
    for _ in range(max_new):
        T = out.shape[1]
        x = F.embedding(out, emb)
        for l in range(cfg.n_layers):
            w = unflatten_layer(src["flat"][l].to(device=device, dtype=dtype), cfg)
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
            B, Tt, D = h.shape
            H, hd = cfg.n_heads, cfg.head_dim
            q = F.linear(h, w["wq.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            k = F.linear(h, w["wk.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            v = F.linear(h, w["wv.weight"]).view(B, Tt, H, hd).transpose(1, 2)
            q = apply_rope(q, cos[:Tt], sin[:Tt])
            k = apply_rope(k, cos[:Tt], sin[:Tt])
            att = (q @ k.transpose(-2, -1)) * (1.0 / (hd ** 0.5)) + tr._mask[:Tt, :Tt]
            att = F.softmax(att, dim=-1)
            a = (att @ v).transpose(1, 2).contiguous().view(B, Tt, D)
            x = x + F.linear(a, w["wo.weight"])
            h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
            x = x + F.linear(F.silu(F.linear(h, w["w_gate.weight"])) * F.linear(h, w["w_up.weight"]), w["w_down.weight"])
        xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * normf
        logits = F.linear(xf[:, -1:], head)[0, 0].float()
        logits = logits / max(temperature, 1e-6)
        if top_k > 0:
            kth = torch.topk(logits, top_k).values[-1]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs.cpu(), 1, generator=g).to(device)
        out = torch.cat([out, nxt.view(1, 1)], dim=1)
        if nxt.item() == tok.token_to_id("<|endoftext|>"):
            break
    return tok.decode(out[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tok", required=True)
    ap.add_argument("--prompt", default="Once upon a time")
    ap.add_argument("--max-new", type=int, default=120)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--n", type=int, default=1)
    args = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(args.tok)
    cfg, tr, ck = load_trainer(args.ckpt)
    print(f"ckpt step {ck.get('step')} val_ema {ck.get('val_ema')} params {ck['state']['emb'].numel() + ck['state']['head'].numel() + ck['state']['normf'].numel() + sum(p.numel() for p in ck['state']['flat_params'])}")
    for i in range(args.n):
        text = generate(cfg, tr, tok, args.prompt, args.max_new, args.temperature, args.top_k,
                        args.seed + i, use_ema=not args.no_ema)
        print(f"\n=== sample {i} (seed {args.seed+i}) ===\n{text}")


if __name__ == "__main__":
    main()
