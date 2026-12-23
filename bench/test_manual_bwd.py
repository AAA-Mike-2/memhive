"""End-to-end parity + speed test: autograd per-layer backward vs manual stateless template.

Runs the same MemHiveTrainer twice (same seed, same init, same batches), once
with ``manual_bwd=False`` (current torch.autograd.grad path) and once with
``manual_bwd=True`` (hand-written backward).  Reports loss trajectory,
parameter max-abs difference after N steps, and per-step wall time.

Usage:
  python bench/test_manual_bwd.py --steps 20 --batch 16 --seq 64 --d 256 --layers 4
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
from memhive.engine import MemHiveTrainer, flatten_layer
from bench.train_shakespeare import load_data, make_batches


def run(cfg, batches, steps, manual, seed):
    torch.manual_seed(seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=seed, ema_decay=0.0, manual_bwd=manual)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    t0 = time.perf_counter()
    for s in range(steps):
        losses.append(tr.train_step(batches[s:s + 1]))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e6
    out = {
        "losses": losses, "wall_s": wall, "ms_per_step": wall / steps * 1000,
        "peak_vram_mb": peak, "params": [p.clone() for p in tr.flat_params],
        "emb": tr.emb.clone(), "head": tr.head.clone(), "normf": tr.normf.clone(),
    }
    tr.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    data, _ = load_data()
    gen = torch.Generator().manual_seed(args.seed)
    batches = make_batches(data, args.steps + args.warmup, args.batch, cfg.seq_len, gen)

    res = {}
    for manual in (False, True):
        torch.manual_seed(args.seed)
        # warm-up (excluded from timing) then measured run
        tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=args.seed, ema_decay=0.0, manual_bwd=manual)
        for s in range(args.warmup):
            tr.train_step(batches[s:s + 1])
        torch.cuda.synchronize()
        losses = []
        t0 = time.perf_counter()
        for s in range(args.steps):
            losses.append(tr.train_step(batches[args.warmup + s:args.warmup + s + 1]))
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1e6
        res["manual" if manual else "auto"] = {
            "losses": losses, "ms_per_step": wall / args.steps * 1000, "peak_vram_mb": peak,
            "flat_params": [p.clone() for p in tr.flat_params], "emb": tr.emb.clone(),
            "head": tr.head.clone(), "normf": tr.normf.clone(),
        }
        tr.close()

    a, m = res["auto"], res["manual"]
    print(f"params={sum(p.numel() for p in MemHiveTrainer(cfg).model.parameters())/1e6:.3f}M  "
          f"d={cfg.d_model} layers={cfg.n_layers} seq={cfg.seq_len} batch={args.batch} steps={args.steps}")
    print(f"loss auto  : {a['losses'][0]:.5f} -> {a['losses'][-1]:.5f}")
    print(f"loss manual: {m['losses'][0]:.5f} -> {m['losses'][-1]:.5f}")
    max_loss_diff = max(abs(x - y) for x, y in zip(a["losses"], m["losses"]))
    print(f"max |loss diff| over {args.steps} steps: {max_loss_diff:.3e}")
    max_pdiff = max((pa - pm).abs().max().item() for pa, pm in zip(a["flat_params"], m["flat_params"]))
    print(f"max |param diff| after {args.steps} steps: {max_pdiff:.3e}")
    print(f"speed: auto {a['ms_per_step']:.2f} ms/step -> manual {m['ms_per_step']:.2f} ms/step "
          f"({a['ms_per_step']/m['ms_per_step']:.2f}x)   peak VRAM {a['peak_vram_mb']:.1f} -> {m['peak_vram_mb']:.1f} MB")
    if args.out:
        json.dump({
            "auto_ms": a["ms_per_step"], "manual_ms": m["ms_per_step"],
            "speedup": a["ms_per_step"] / m["ms_per_step"],
            "max_loss_diff": max_loss_diff, "max_param_diff": max_pdiff,
            "peak_vram_auto_mb": a["peak_vram_mb"], "peak_vram_manual_mb": m["peak_vram_mb"],
            "loss_auto": a["losses"], "loss_manual": m["losses"],
        }, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
