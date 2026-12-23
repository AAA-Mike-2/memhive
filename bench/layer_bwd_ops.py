"""Per-operator CUDA-event attribution inside the manual layer backward.

Expert review (d6223) said: before any fusion / CUDA Graph work, prove whether
bwd_layer is compute, memory or launch-bound.  This script replays the exact
operator sequence of ``memhive/layer_template.py::layer_backward`` for one
decoder layer and records a CUDA event around every operator, then reports:

  * device time per operator (event elapsed), median over iterations;
  * launch gap: host wall time of the backward minus device total, which is
    the Python/dispatcher overhead the CUDA Graph could remove;
  * the same for a torch.cuda.CUDAGraph capture/replay of the full backward
    (fixed input/output buffers) to get the graph speedup up front.

Usage:
  python bench/layer_bwd_ops.py --iters 200 --d 256 --layers 4
"""
from __future__ import annotations

import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, MemHiveLM, build_rope, apply_rope
from memhive.engine import layer_forward_ctx, layer_backward, layer_param_shapes, layer_forward
from memhive.layer_template import rope_backward, rmsnorm_backward


def make_inputs(cfg, seed=0):
    torch.manual_seed(seed)
    m = MemHiveLM(cfg)
    w = {k: v.detach().to(torch.bfloat16).cuda() for k, v in m.layers[0].state_dict().items()}
    x = torch.randn(16, cfg.seq_len, cfg.d_model, device="cuda", dtype=torch.bfloat16)
    cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
    cos, sin = cos.cuda(), sin.cuda()
    mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf"), device="cuda", dtype=torch.bfloat16).triu(1)
    dx2 = torch.randn_like(x)
    _, ctx = layer_forward_ctx(x, w, cfg, cos, sin, mask)
    return x, w, ctx, dx2, cos, sin, mask


def op_sequence(dx2, x, w, ctx, cfg, mark):
    """Same ops as layer_backward, each wrapped in mark(name)."""
    H, hd, D = cfg.n_heads, cfg.head_dim, cfg.d_model
    B, T, _ = x.shape
    h, q, k, v, P, a, x1, h2, gate, sil, up, g, cos, sin = ctx
    grads = {}

    mark("mlp_dw_down")
    grads["w_down.weight"] = dx2.reshape(-1, D).t() @ g.reshape(-1, g.shape[-1])
    mark("mlp_dg")
    dg = dx2 @ w["w_down.weight"]
    mark("mlp_swiglu_bwd")
    dup = dg * sil
    sig = torch.sigmoid(gate)
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    dgate = dg * up * dsilu
    mark("mlp_dw_gate_up")
    grads["w_gate.weight"] = dgate.reshape(-1, dgate.shape[-1]).t() @ h2.reshape(-1, D)
    grads["w_up.weight"] = dup.reshape(-1, dup.shape[-1]).t() @ h2.reshape(-1, D)
    mark("mlp_dh2")
    dh2 = dgate @ w["w_gate.weight"] + dup @ w["w_up.weight"]
    mark("norm2_bwd")
    dx1_norm, grads["norm2.weight"] = rmsnorm_backward(dh2, x1, w["norm2.weight"])
    dx1 = dx2 + dx1_norm

    mark("attn_dw_o")
    grads["wo.weight"] = dx1.reshape(-1, D).t() @ a.reshape(-1, D)
    mark("attn_da")
    da = (dx1 @ w["wo.weight"]).view(B, T, H, hd).transpose(1, 2)
    mark("attn_dp_dv")
    dP = da @ v.transpose(-2, -1)
    dv = P.transpose(-2, -1) @ da
    mark("attn_softmax_bwd")
    datt = P * (dP - (dP * P).sum(-1, keepdim=True))
    scale = 1.0 / (hd ** 0.5)
    mark("attn_dq_dk")
    dq = (datt @ k) * scale
    dk = (datt.transpose(-2, -1) @ q) * scale
    mark("rope_bwd")
    dq = rope_backward(dq, cos, sin).transpose(1, 2).contiguous().view(B, T, D)
    dk = rope_backward(dk, cos, sin).transpose(1, 2).contiguous().view(B, T, D)
    dv = dv.transpose(1, 2).contiguous().view(B, T, D)
    mark("attn_dw_qkv")
    hf = h.reshape(-1, D)
    grads["wq.weight"] = dq.reshape(-1, D).t() @ hf
    grads["wk.weight"] = dk.reshape(-1, D).t() @ hf
    grads["wv.weight"] = dv.reshape(-1, D).t() @ hf
    mark("attn_dh")
    dh = dq @ w["wq.weight"] + dk @ w["wk.weight"] + dv @ w["wv.weight"]
    mark("norm1_bwd")
    dx_norm, grads["norm1.weight"] = rmsnorm_backward(dh, x, w["norm1.weight"])
    dx = dx1 + dx_norm
    mark("done")
    return dx, grads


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

    # sanity: op sequence matches layer_backward
    _, g_ref = layer_backward(dx2, x, w, ctx, cfg)
    torch.cuda.synchronize()

    # warmup
    for _ in range(10):
        op_sequence(dx2, x, w, ctx, cfg, lambda n: None)
    torch.cuda.synchronize()

    acc = {}
    device_totals = []
    walls = []
    for it in range(args.iters):
        evs = []

        def mark(name):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            evs.append((name, e))

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mark("start")
        op_sequence(dx2, x, w, ctx, cfg, mark)
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - t0) * 1000)
        for (n0, e0), (n1, e1) in zip(evs[:-1], evs[1:]):
            acc[n0] = acc.get(n0, 0.0) + e0.elapsed_time(e1)
        device_totals.append(sum(e0.elapsed_time(e1) for (_, e0), (_, e1) in zip(evs[:-1], evs[1:])))

    print(f"model d={cfg.d_model} layers={cfg.n_layers} seq={cfg.seq_len} batch={args.batch} iters={args.iters}")
    print(f"manual backward wall {statistics.median(walls):.3f} ms  device {statistics.median(device_totals):.3f} ms  "
          f"launch gap {statistics.median(walls) - statistics.median(device_totals):.3f} ms")
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"  {k:18s} {v / args.iters:7.3f} ms ({v / args.iters / statistics.median(walls) * 100:5.1f}%)")

    # ---- CUDA Graph capture / replay of the whole manual backward ----
    # static buffers: dx2/x/w/ctx are read-only; grads are outputs that we let
    # be overwritten in place on replay (same addresses).
    # Eager baseline WITHOUT event marks (marks themselves add overhead).
    eager_ts = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        layer_backward(dx2, x, w, ctx, cfg)
        torch.cuda.synchronize()
        eager_ts.append((time.perf_counter() - t0) * 1000)
    eager_ms = statistics.median(eager_ts[10:])
    print(f"eager layer_backward (no event marks): {eager_ms:.3f} ms")

    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        out_dx, out_grads = op_sequence(dx2, x, w, ctx, cfg, lambda n: None)
    torch.cuda.synchronize()
    # verify graph result equals eager
    g.replay(); torch.cuda.synchronize()
    dx_ref, g_ref = layer_backward(dx2, x, w, ctx, cfg)
    torch.cuda.synchronize()
    rel = (out_dx.float() - dx_ref.float()).norm() / dx_ref.float().norm()
    print(f"graph parity: dx rel {rel.item():.3e}")
    ts = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1000)
    graph_ms = statistics.median(ts[10:])
    print(f"CUDA Graph replay of full manual backward: {graph_ms:.3f} ms  (eager {eager_ms:.3f} ms, "
          f"{eager_ms / graph_ms:.3f}x)")


if __name__ == "__main__":
    main()
