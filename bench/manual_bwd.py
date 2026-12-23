"""Manual backward for one decoder layer: parity + speed vs autograd.grad.

This is the "stateless layer template" experiment: instead of rebuilding an
autograd graph and calling torch.autograd.grad for every layer, write the
layer's backward by hand with plain tensor ops.  The graph-free template can
be replayed for any layer by binding new weights/activations, and it removes
autograd-engine dispatch from the per-layer critical path.

The actual implementation lives in ``memhive/layer_template.py``; this script
only measures parity and speed.

Usage:
  python bench/manual_bwd.py --d 256 --layers 4 --heads 4 --seq 64 --batch 16
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig
from memhive.engine import MemHiveTrainer, unflatten_layer, layer_forward
from memhive.layer_template import layer_forward_ctx, layer_backward
from bench.train_shakespeare import load_data, make_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    torch.manual_seed(args.seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=args.seed, ema_decay=0.0)
    data, _ = load_data()
    gen = torch.Generator().manual_seed(args.seed)
    batches = make_batches(data, 1, args.batch, cfg.seq_len, gen)
    tr.train_step(batches[0:1])
    torch.cuda.synchronize()

    device, dtype = tr.device, tr.dtype
    buf = tr.flat_params[0].to(device=device, dtype=dtype)
    w0 = {k: v.detach() for k, v in unflatten_layer(buf, cfg).items()}
    x0 = torch.randn(args.batch, cfg.seq_len, cfg.d_model, device=device, dtype=dtype)
    g_out = torch.randn_like(x0)

    # ---------------- parity ----------------
    w_ref = {k: v.detach().clone().requires_grad_(True) for k, v in w0.items()}
    x_ref = x0.detach().clone().requires_grad_(True)
    out = layer_forward(x_ref, w_ref, cfg, tr._cos, tr._sin, tr._mask)
    ref_grads = torch.autograd.grad(out, [x_ref] + list(w_ref.values()), grad_outputs=g_out)

    x2, ctx = layer_forward_ctx(x0, w0, cfg, tr._cos, tr._sin, tr._mask)
    dx, grads = layer_backward(g_out, x0, w0, ctx, cfg)

    def rel(a, b):
        return (a.float() - b.float()).norm().item() / (b.float().norm().item() + 1e-12)

    parity = {"dx": rel(dx, ref_grads[0])}
    for (k, _), g in zip(w0.items(), ref_grads[1:]):
        parity[k] = rel(grads[k], g)
    print("parity (relative L2 error, bf16):")
    for k, v in parity.items():
        print(f"  {k:16s} {v:.3e}")

    # ---------------- speed ----------------
    def bench(fn, n=args.iters):
        fn(); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1000

    def auto_fb():
        w = {k: v.detach().requires_grad_(True) for k, v in w0.items()}
        x = x0.detach().requires_grad_(True)
        out = layer_forward(x, w, cfg, tr._cos, tr._sin, tr._mask)
        torch.autograd.grad(out, [x] + list(w.values()), grad_outputs=g_out)

    def manual_fb():
        x2, ctx = layer_forward_ctx(x0, w0, cfg, tr._cos, tr._sin, tr._mask)
        layer_backward(g_out, x0, w0, ctx, cfg)

    # interleave to cancel thermal/clock drift
    t_auto = t_man = 0.0
    for _ in range(3):
        t_auto += bench(auto_fb, args.iters // 3)
        t_man += bench(manual_fb, args.iters // 3)
    t_auto /= 3; t_man /= 3
    print(f"autograd fwd+bwd per layer: {t_auto:.3f} ms")
    print(f"manual   fwd+bwd per layer: {t_man:.3f} ms  ({t_auto/t_man:.2f}x)")
    print(f"projected {args.layers} layers: {t_auto*args.layers:.2f} -> {t_man*args.layers:.2f} ms/step")

    if args.out:
        json.dump({"parity": parity, "t_auto_ms": t_auto, "t_manual_ms": t_man,
                   "layers": args.layers}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
