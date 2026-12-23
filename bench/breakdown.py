"""Fine-grained breakdown of MemHiveTrainer.train_step (single micro-batch).

Attributes the per-step wall time to: host->device weight cast/copy, layer
forward, activation D2H, head backward, per-layer recompute+autograd.grad,
gradient D2H, and optimizer.  Also runs a few variants to locate the real
overhead (autograd graph vs transfers/synchronisation).

Usage:
  python bench/breakdown.py --steps 20 --batch 16 --seq 64 --d 256 --layers 4
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, build_rope
from memhive.engine import MemHiveTrainer, unflatten_layer, layer_forward
from bench.train_shakespeare import load_data, make_batches


def timed_step(tr: MemHiveTrainer, idx: torch.Tensor, T: dict):
    cfg, device, dtype = tr.cfg, tr.device, tr.dtype
    x_ids = idx[0].long().to(device, non_blocking=True)

    def tick(name, t0):
        T[name] = T.get(name, 0.0) + (time.perf_counter() - t0)

    # ---------------- forward ----------------
    t = time.perf_counter()
    with torch.no_grad():
        x = F.embedding(x_ids, tr.emb.to(device=device, dtype=dtype))
        tick("fwd_emb", t)
        hs = [x.cpu()]
        for l in range(tr.n_layers):
            t = time.perf_counter()
            buf = tr.flat_params[l].to(device=device, dtype=dtype)
            tick("fwd_w_h2d", t)
            t = time.perf_counter()
            w = unflatten_layer(buf, cfg)
            x = layer_forward(x, w, cfg, tr._cos, tr._sin, tr._mask)
            tick("fwd_layer", t)
            t = time.perf_counter()
            hs.append(x.cpu())
            tick("fwd_act_d2h", t)
        t = time.perf_counter()
        xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * tr.normf.to(device=device, dtype=dtype)
        logits = F.linear(xf, tr.head.to(device=device, dtype=dtype))
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
        tick("fwd_head", t)
    loss_val = float(loss)

    # ---------------- backward ----------------
    t = time.perf_counter()
    xl = hs[-1].to(device).detach().requires_grad_(True)
    tick("bwd_act_h2d_head", t)
    t = time.perf_counter()
    head_w = tr.head.to(device=device, dtype=dtype).detach().requires_grad_(True)
    normf_w = tr.normf.to(device=device, dtype=dtype).detach().requires_grad_(True)
    xf2 = xl * torch.rsqrt(xl.pow(2).mean(-1, keepdim=True) + 1e-6) * normf_w
    logits2 = F.linear(xf2, head_w)
    loss2 = F.cross_entropy(logits2[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
    dh, g_head, g_normf = torch.autograd.grad(loss2, [xl, head_w, normf_w])
    tick("bwd_head", t)

    for l in range(tr.n_layers - 1, -1, -1):
        t = time.perf_counter()
        h_in = hs[l].to(device).detach().requires_grad_(True)
        tick("bwd_act_h2d", t)
        t = time.perf_counter()
        buf = tr.flat_params[l].to(device=device, dtype=dtype)
        tick("bwd_w_h2d", t)
        t = time.perf_counter()
        w = {k: v.detach().requires_grad_(True) for k, v in unflatten_layer(buf, cfg).items()}
        out = layer_forward(h_in, w, cfg, tr._cos, tr._sin, tr._mask)
        grads = torch.autograd.grad(out, [h_in] + list(w.values()), grad_outputs=dh.to(out.dtype))
        tick("bwd_layer_autograd", t)
        t = time.perf_counter()
        gflat = tr.flat_grads[l]
        gcat = torch.cat([gi.detach().reshape(-1) for gi in grads[1:]]).cpu()
        gflat.add_(gcat.float())
        tick("bwd_grad_d2h", t)
        dh = grads[0].detach()

    # gradient of embedding (last piece of backward)
    t = time.perf_counter()
    emb_w = tr.emb.to(device=device, dtype=dtype).detach().requires_grad_(True)
    emb = F.embedding(x_ids, emb_w)
    g_emb = torch.autograd.grad(emb, [emb_w], grad_outputs=dh.to(emb.dtype))[0]
    tr.emb_grad.add_(g_emb.detach().float().cpu())
    tick("bwd_emb", t)

    # host-side optimizer (measured by caller)
    return loss_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    torch.manual_seed(args.seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=args.seed, ema_decay=0.0)
    data, _ = load_data()
    gen = torch.Generator().manual_seed(args.seed)
    batches = make_batches(data, args.steps + args.warmup, args.batch, cfg.seq_len, gen)

    T: dict = {}
    for s in range(args.warmup):
        timed_step(tr, batches[s:s + 1], {})
        torch.cuda.synchronize()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    wall0 = time.perf_counter()
    losses = []
    for s in range(args.warmup, args.warmup + args.steps):
        t = time.perf_counter()
        loss = timed_step(tr, batches[s:s + 1], T)
        losses.append(loss)
        torch.cuda.synchronize()
        T["wall_total"] = T.get("wall_total", 0.0) + (time.perf_counter() - t)
    wall = time.perf_counter() - wall0
    peak = torch.cuda.max_memory_allocated() / 1e6
    n = args.steps
    print(f"model params={sum(p.numel() for p in tr.model.parameters())/1e6:.3f}M d={cfg.d_model} layers={cfg.n_layers} "
          f"seq={cfg.seq_len} batch={args.batch} steps={n}")
    print(f"wall/step {wall/n*1000:.2f} ms  peak_vram {peak:.1f} MB  loss {losses[0]:.4f} -> {losses[-1]:.4f}")
    total = 0.0
    for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
        ms = v / n * 1000
        total += v
        print(f"  {k:22s} {ms:8.2f} ms/step")
    print(f"  {'sum':22s} {total/n*1000:8.2f} ms/step")


if __name__ == "__main__":
    main()
