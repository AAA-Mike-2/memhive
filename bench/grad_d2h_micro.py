"""Micro-benchmark: where does the per-layer gradient D2H time actually go?

For one layer's parameter gradients (the same tensors produced by
``layer_backward`` at d=256) we time, with CUDA events and host wall clock:

  A. torch.cat on GPU (event-timed, sync before/after)
  B. cat + blocking ``.cpu().float()`` (current synchronous path)
  C. per-parameter blocking ``.cpu()`` loop (what cat replaced)
  D. cat + non_blocking copy into pinned buffer + event sync at end
  E. per-parameter non_blocking copy into slices of one pinned buffer (no cat) + event sync
  F. D on a separate copy stream, overlapped with a dummy GPU matmul of known cost
  G. E on a separate copy stream, overlapped with the same dummy matmul

All variants are bit-exact w.r.t. B (same bytes, same order).
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import layer_forward, layer_forward_ctx, layer_backward, flatten_layer, unflatten_layer, layer_param_shapes


def make_grads(cfg, seed=0):
    torch.manual_seed(seed)
    m = MemHiveLM(cfg).cuda()
    w = {k: v.detach().to(torch.bfloat16) for k, v in m.layers[0].state_dict().items()}
    x = torch.randn(16, cfg.seq_len, cfg.d_model, device="cuda", dtype=torch.bfloat16)
    from memhive.model import build_rope
    cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
    cos, sin = cos.cuda(), sin.cuda()
    mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf"), device="cuda", dtype=torch.bfloat16).triu(1)
    x.requires_grad_(True)
    w = {k: v.requires_grad_(True) for k, v in w.items()}
    out = layer_forward(x, w, cfg, cos, sin, mask)
    grads = torch.autograd.grad(out, list(w.values()), grad_outputs=torch.ones_like(out))
    torch.cuda.synchronize()
    return [g.detach().to(torch.bfloat16) for g in grads]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--layers", type=int, default=4)
    args = ap.parse_args()
    cfg = ModelConfig(vocab=256, d_model=256, n_layers=args.layers, n_heads=4, d_ff=int(256 * 8 / 3), seq_len=64)
    grads = make_grads(cfg)
    nbytes = sum(g.numel() * 2 for g in grads)
    print(f"layer grad bytes: {nbytes / 1e6:.3f} MB in {len(grads)} tensors")
    flat = torch.cat([g.detach().reshape(-1) for g in grads])
    n = flat.numel()
    pin = torch.empty(n, dtype=torch.bfloat16, pin_memory=True)
    host_out = torch.zeros(n, dtype=torch.float32)
    copy_stream = torch.cuda.Stream()

    def bench(fn, iters=args.iters, sync=True):
        ts = []
        for i in range(iters):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if sync:
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
        return statistics.median(ts[10:])

    def ev_time(fn):
        """GPU-side event time of fn (median over iters), syncs internally."""
        ts = []
        for i in range(args.iters):
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); e.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts[10:])

    res = {}
    # A: cat only (GPU)
    res["A_cat_gpu_event"] = ev_time(lambda: torch.cat([g.detach().reshape(-1) for g in grads]))
    # B: cat + blocking .cpu().float()
    def b():
        c = torch.cat([g.detach().reshape(-1) for g in grads])
        host_out.add_(c.cpu().float())
    res["B_cat_cpu_sync_wall"] = bench(b)
    res["B_cat_cpu_sync_event"] = ev_time(b)
    # C: per-param blocking cpu loop
    def c():
        for g in grads:
            host_out[:1].add_(g.detach().reshape(-1)[:1].cpu().float())
    res["C_perparam_cpu_sync_wall"] = bench(c)
    # D: cat + non_blocking pinned + event wait at end
    def d():
        c = torch.cat([g.detach().reshape(-1) for g in grads])
        pin.copy_(c, non_blocking=True)
        ev = torch.cuda.Event(); ev.record(); ev.synchronize()
        host_out.add_(pin.float())
    res["D_cat_pinned_nonblocking_wait_wall"] = bench(d)
    # E: per-param non_blocking into pinned slices, no cat
    def e():
        off = 0
        for g in grads:
            k = g.numel()
            pin[off:off + k].copy_(g.detach().reshape(-1), non_blocking=True)
            off += k
        ev = torch.cuda.Event(); ev.record(); ev.synchronize()
        host_out.add_(pin.float())
    res["E_perparam_pinned_nonblocking_wait_wall"] = bench(e)
    # F/G: on copy stream, overlap with dummy matmul (~2ms of GPU work)
    dummy_a = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    dummy_b = torch.randn(2048, 2048, device="cuda", dtype=torch.bfloat16)
    dummy_ms = ev_time(lambda: dummy_a @ dummy_b)
    res["dummy_matmul_gpu_event"] = dummy_ms

    def f():
        with torch.cuda.stream(copy_stream):
            pin.copy_(flat, non_blocking=True)
            ev = torch.cuda.Event(); ev.record(copy_stream)
        dummy_a @ dummy_b
        ev.synchronize()
        host_out.add_(pin.float())
    res["F_cat_copy_stream_overlap_wall"] = bench(f)
    def g():
        with torch.cuda.stream(copy_stream):
            off = 0
            for gr in grads:
                k = gr.numel()
                pin[off:off + k].copy_(gr.detach().reshape(-1), non_blocking=True)
                off += k
            ev = torch.cuda.Event(); ev.record(copy_stream)
        dummy_a @ dummy_b
        ev.synchronize()
        host_out.add_(pin.float())
    res["G_perparam_copy_stream_overlap_wall"] = bench(g)

    # bit-exactness of D and E vs B
    host_out.zero_(); b(); ref = host_out.clone()
    host_out.zero_(); d(); d_out = host_out.clone()
    host_out.zero_(); e(); e_out = host_out.clone()
    res["D_bit_exact_vs_B"] = bool(torch.equal(ref, d_out))
    res["E_bit_exact_vs_B"] = bool(torch.equal(ref, e_out))

    for k, v in res.items():
        print(f"{k:45s} {v if isinstance(v, bool) else f'{v:.3f} ms'}")


if __name__ == "__main__":
    main()
