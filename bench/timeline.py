"""CUDA-event timeline of one MemHive training step (no mid-step synchronisation).

The earlier ``bench/breakdown.py`` used ``perf_counter`` around each stage,
which synchronises the stream at every tick and inflates the sum.  This script
records CUDA events on the compute stream at stage boundaries instead and
reports the *device* time between consecutive events (ms per step), plus wall
time.  The gap ``wall - sum(device stages)`` is host-exposed overhead (sync
copies, Python, optimizer).

Usage:
  python bench/timeline.py --d 256 --layers 4 --steps 20 --manual_bwd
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
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manual_bwd", action="store_true")
    args = ap.parse_args()

    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    data, _ = load_data()
    gen = torch.Generator().manual_seed(args.seed)
    batches = make_batches(data, args.warmup + args.steps, args.batch, cfg.seq_len, gen)
    torch.manual_seed(args.seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=args.seed, ema_decay=0.0,
                        manual_bwd=args.manual_bwd)
    for s in range(args.warmup):
        tr.train_step(batches[s:s + 1])
    torch.cuda.synchronize()

    device, dtype = tr.device, tr.dtype
    n_layers = tr.n_layers
    acc = {}
    walls = []

    for s in range(args.warmup, args.warmup + args.steps):
        idx = batches[s:s + 1]
        x_ids = idx[0].long().to(device)
        marks = []

        def mark(name):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            marks.append((name, e))

        wall0 = time.perf_counter()
        mark("start")
        with torch.no_grad():
            mark("fwd_emb")
            x = F.embedding(x_ids, tr.emb.to(device=device, dtype=dtype))
            hs = [x.cpu()]
            for l in range(n_layers):
                mark("fwd_w_h2d")
                buf = tr.flat_params[l].to(device=device, dtype=dtype)
                w = unflatten_layer(buf, cfg)
                mark("fwd_layer")
                x = layer_forward(x, w, cfg, tr._cos, tr._sin, tr._mask)
                mark("fwd_act_d2h")
                hs.append(x.cpu())
            mark("fwd_head")
            xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * tr.normf.to(device=device, dtype=dtype)
            logits = F.linear(xf, tr.head.to(device=device, dtype=dtype))
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))

        mark("bwd_head")
        xl = hs[-1].to(device).detach().requires_grad_(True)
        head_w = tr.head.to(device=device, dtype=dtype).detach().requires_grad_(True)
        normf_w = tr.normf.to(device=device, dtype=dtype).detach().requires_grad_(True)
        xf2 = xl * torch.rsqrt(xl.pow(2).mean(-1, keepdim=True) + 1e-6) * normf_w
        logits2 = F.linear(xf2, head_w)
        loss2 = F.cross_entropy(logits2[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
        dh, g_head, g_normf = torch.autograd.grad(loss2, [xl, head_w, normf_w])

        for l in range(n_layers - 1, -1, -1):
            mark("bwd_w_h2d")
            h_in = hs[l].to(device).detach()
            buf = tr.flat_params[l].to(device=device, dtype=dtype)
            w = {k: v.detach() for k, v in unflatten_layer(buf, cfg).items()}
            mark("bwd_layer")
            if tr.manual_bwd:
                _, ctx = layer_forward_ctx(h_in, w, cfg, tr._cos, tr._sin, tr._mask)
                dh, grads = layer_backward(dh, h_in, w, ctx, cfg)
                grads = [dh] + [grads[k] for k in w.keys()]
            else:
                h_in = h_in.detach().requires_grad_(True)
                w = {k: v.requires_grad_(True) for k, v in w.items()}
                out = layer_forward(h_in, w, cfg, tr._cos, tr._sin, tr._mask)
                grads = torch.autograd.grad(out, [h_in] + list(w.values()), grad_outputs=dh.to(out.dtype))
            mark("bwd_grad_d2h")
            gflat = tr.flat_grads[l]
            gflat.add_(torch.cat([gi.detach().reshape(-1) for gi in grads[1:]]).cpu().float())
            dh = grads[0].detach()
        mark("bwd_emb")
        emb_w = tr.emb.to(device=device, dtype=dtype).detach().requires_grad_(True)
        emb = F.embedding(x_ids, emb_w)
        g_emb = torch.autograd.grad(emb, [emb_w], grad_outputs=dh.to(emb.dtype))[0]
        tr.emb_grad.add_(g_emb.detach().float().cpu())
        mark("opt")
        tr._adamw_step()
        mark("end")
        torch.cuda.synchronize()
        walls.append((time.perf_counter() - wall0) * 1000)

        for (n0, e0), (n1, e1) in zip(marks[:-1], marks[1:]):
            dt = e0.elapsed_time(e1)
            # label the interval by the mark it starts from: everything between
            # mark(n0) and mark(n1) is the work performed right after mark(n0)
            # (e.g. mark("bwd_layer") -> launch kernels -> mark("bwd_grad_d2h")
            # is backward compute, not the gradient copy).
            acc[n0] = acc.get(n0, 0.0) + dt

    n = args.steps
    print(f"model d={cfg.d_model} layers={cfg.n_layers} seq={cfg.seq_len} batch={args.batch} steps={n} "
          f"manual_bwd={args.manual_bwd} dtype={dtype}")
    print(f"wall/step {statistics.median(walls):.2f} ms (median over {n} steps)")
    dev_total = sum(acc.values())
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"  {k:16s} {v / n:8.2f} ms/step  ({v / n / statistics.median(walls) * 100:5.1f}%)")
    print(f"  {'device_total':16s} {dev_total / n:8.2f} ms/step")
    print(f"  {'host_exposed':16s} {statistics.median(walls) - dev_total / n:8.2f} ms/step")
    tr.close()


if __name__ == "__main__":
    main()
