"""CUDA Graph capture of the full manual layer pass (forward-with-context + backward).

The engine's per-layer backward re-runs the layer forward with context
(``layer_forward_ctx``) and then ``layer_backward``; both are pure tensor ops
with no autograd graph and no host sync, so the pair can be captured as one
CUDA Graph.  This script measures the eager vs graph time for the pair and
checks parity of dx and all parameter gradients.

Usage:
  python bench/graph_layer.py --iters 200 --d 256 --batch 16 --seq 64
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, MemHiveLM, build_rope
from memhive.engine import layer_forward_ctx, layer_backward
from bench.layer_bwd_ops import make_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()
    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=4,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    x, w, ctx, dx2, cos, sin, mask = make_inputs(cfg)

    # eager baseline of forward_ctx alone and forward_ctx+backward
    def eager_fb():
        _, c = layer_forward_ctx(x, w, cfg, cos, sin, mask)
        return layer_backward(dx2, x, w, c, cfg)

    def timeit(fn, n=args.iters):
        ts = []
        for _ in range(n):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return statistics.median(ts[10:])

    def fwd_only():
        layer_forward_ctx(x, w, cfg, cos, sin, mask)

    for _ in range(10):
        eager_fb()
    torch.cuda.synchronize()
    fwd_ms = timeit(fwd_only)
    fb_ms = timeit(eager_fb)
    print(f"eager forward_ctx {fwd_ms:.3f} ms | eager fwd_ctx+bwd {fb_ms:.3f} ms | bwd {fb_ms - fwd_ms:.3f} ms")

    # capture: static inputs (x, dx2, flat weights) and static outputs
    dx_ref, g_ref = eager_fb()
    torch.cuda.synchronize()

    flat_w = torch.cat([w[k].detach().reshape(-1) for k in w.keys()]).contiguous()
    # views into the flat buffer so the graph reads the static buffer
    off, w_views = 0, {}
    for k in w.keys():
        n = w[k].numel()
        w_views[k] = flat_w[off:off + n].view(w[k].shape)
        off += n

    x_s = x.clone(); dx2_s = dx2.clone()
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        _, ctx_s = layer_forward_ctx(x_s, w_views, cfg, cos, sin, mask)
        out_dx, out_grads = layer_backward(dx2_s, x_s, w_views, ctx_s, cfg)
        out_gcat = torch.cat([out_grads[k].detach().reshape(-1) for k in w_views.keys()])
    torch.cuda.synchronize()

    # mutate static inputs, replay, compare with eager on the mutated inputs
    x2 = torch.randn_like(x); dx2_b = torch.randn_like(dx2)
    x_s.copy_(x2); dx2_s.copy_(dx2_b); flat_w.add_(0.01)
    g.replay(); torch.cuda.synchronize()
    _, c2 = layer_forward_ctx(x2, w_views, cfg, cos, sin, mask)
    dx_e, g_e = layer_backward(dx2_b, x2, w_views, c2, cfg)
    gcat_e = torch.cat([g_e[k].detach().reshape(-1) for k in w_views.keys()])
    print(f"parity after mutate+replay: dx rel {(out_dx.float()-dx_e.float()).norm()/dx_e.float().norm():.2e} "
          f"grads rel {(out_gcat.float()-gcat_e.float()).norm()/gcat_e.float().norm():.2e}")

    g_ms = timeit(lambda: g.replay())
    print(f"graph replay fwd_ctx+bwd {g_ms:.3f} ms ({fb_ms / g_ms:.3f}x)")
    # graph replay cost with the input copies that the engine would do per layer
    def graph_with_copies():
        x_s.copy_(x2); dx2_s.copy_(dx2_b); flat_w.copy_(flat_w)  # no-op weight copy placeholder
        g.replay()
    print(f"graph replay + input copies {timeit(graph_with_copies):.3f} ms")


if __name__ == "__main__":
    main()
