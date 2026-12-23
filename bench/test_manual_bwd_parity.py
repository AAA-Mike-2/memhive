"""Regression test: manual layer backward must match autograd in fp32.

Asserts relative L2 error < 1e-5 for dx and every parameter gradient of one
decoder layer (norm1, wq, wk, wv, wo, norm2, w_gate, w_up, w_down).

Usage: python bench/test_manual_bwd_parity.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig
from memhive.engine import MemHiveTrainer, layer_forward, unflatten_layer
from memhive.layer_template import layer_forward_ctx, layer_backward
from bench.train_shakespeare import load_data, make_batches


def main():
    torch.manual_seed(0)
    cfg = ModelConfig(vocab=256, d_model=256, n_layers=4, n_heads=4, d_ff=682, seq_len=64)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=0, ema_decay=0.0, dtype=torch.float32)
    data, _ = load_data()
    gen = torch.Generator().manual_seed(0)
    batches = make_batches(data, 2, 16, 64, gen)
    tr.train_step(batches[0:1])
    torch.cuda.synchronize()

    dev, dt = tr.device, tr.dtype
    w0 = {k: v.detach() for k, v in unflatten_layer(tr.flat_params[0].to(dev, dtype=dt), cfg).items()}
    x0 = torch.randn(16, 64, 256, device=dev, dtype=dt)
    g_out = torch.randn_like(x0)

    w_ref = {k: v.detach().clone().requires_grad_(True) for k, v in w0.items()}
    x_ref = x0.detach().clone().requires_grad_(True)
    out = layer_forward(x_ref, w_ref, cfg, tr._cos, tr._sin, tr._mask)
    ref = torch.autograd.grad(out, [x_ref] + list(w_ref.values()), grad_outputs=g_out)

    _, ctx = layer_forward_ctx(x0, w0, cfg, tr._cos, tr._sin, tr._mask)
    dx, grads = layer_backward(g_out, x0, w0, ctx, cfg)

    def rel(a, b):
        return (a - b).norm().item() / (b.norm().item() + 1e-12)

    worst = rel(dx, ref[0])
    print(f"dx rel={worst:.2e}")
    for i, (k, _) in enumerate(w0.items()):
        r = rel(grads[k], ref[1 + i])
        print(f"{k:14s} rel={r:.2e}")
        worst = max(worst, r)
    assert worst < 1e-5, f"manual backward parity failed: worst rel={worst:.2e}"
    print(f"OK: worst rel={worst:.2e} < 1e-5")


if __name__ == "__main__":
    main()
