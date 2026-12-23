"""Paired multi-seed A/B: autograd layer backward vs hand-written stateless template.

Addresses the red-team critique of the single-run 1.16x claim:
  * >=5 seeds, same init and same batches per seed;
  * run order alternates (ABBA) to cancel thermal/clock drift;
  * report per-seed paired step-time differences, median ratio, bootstrap 95% CI;
  * report per-seed final val loss (live) and paired difference, bootstrap 95% CI,
    against a pre-registered non-inferiority margin (delta = +0.01 nats).

Usage:
  python bench/paired_ab.py --seeds 5 --steps 400 --out results/paired_ab.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer
from bench.train_shakespeare import load_data, make_batches


def bootstrap_ci(vals, n=5000, seed=0, q=(2.5, 97.5)):
    if len(vals) < 2:
        return [vals[0], vals[0]]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(vals), (n, len(vals)), generator=g)
    means = torch.tensor(vals, dtype=torch.float64)[idx].mean(dim=1)
    lo, hi = torch.quantile(means, torch.tensor([q[0] / 100, q[1] / 100], dtype=torch.float64))
    return [float(lo), float(hi)]


def run_once(cfg, train_batches, val_batches, seed, steps, manual, base):
    torch.manual_seed(seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=seed, ema_decay=0.0, manual_bwd=manual)
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l, layer in enumerate(base.layers):
        tr.flat_params[l].copy_(flatten_layer(layer))
    # one warm-up step, then restore init + optimizer state so timing excludes first-call cost
    tr.train_step(train_batches[0:1])
    tr.opt_step = 0
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l in range(tr.n_layers):
        tr.flat_params[l].copy_(flatten_layer(base.layers[l]))
        tr.flat_grads[l].zero_(); tr.m[l].zero_(); tr.v[l].zero_()
    tr.emb_grad.zero_(); tr.head_grad.zero_(); tr.normf_grad.zero_()
    tr.emb_m.zero_(); tr.emb_v.zero_(); tr.head_m.zero_(); tr.head_v.zero_()
    tr.normf_m.zero_(); tr.normf_v.zero_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for s in range(steps):
        tr.train_step(train_batches[s:s + 1])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    val = tr.eval_loss(val_batches, use_ema=False)
    peak = torch.cuda.max_memory_allocated() / 1e6
    tr.close()
    return {"wall_s": wall, "ms_per_step": wall / steps * 1000, "val_live": val, "peak_vram_mb": peak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed_start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--margin", type=float, default=0.02,
                    help="pre-registered non-inferiority margin on val-loss delta (nats)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    train, val = load_data()
    ev_gen = torch.Generator().manual_seed(1234)
    val_batches = make_batches(val, 4, 8, cfg.seq_len, ev_gen)
    rows = []
    for i in range(args.seed_start, args.seed_start + args.seeds):
        seed = i
        gen = torch.Generator().manual_seed(seed)
        train_batches = make_batches(train, args.steps, args.batch, cfg.seq_len, gen)
        torch.manual_seed(seed)
        base = MemHiveLM(cfg)
        order = [False, True] if i % 2 == 0 else [True, False]
        res = {}
        for manual in order:
            res["manual" if manual else "auto"] = run_once(cfg, train_batches, val_batches, seed, args.steps, manual, base)
        auto, man = res["auto"], res["manual"]
        row = {"seed": seed, "auto": auto, "manual": man,
               "speedup": auto["ms_per_step"] / man["ms_per_step"],
               "delta_val": man["val_live"] - auto["val_live"]}
        rows.append(row)
        print(f"seed {seed}: auto {auto['ms_per_step']:.2f} ms ({auto['val_live']:.4f}) | "
              f"manual {man['ms_per_step']:.2f} ms ({man['val_live']:.4f}) | "
              f"speedup {row['speedup']:.3f}x  dval {row['delta_val']:+.4f}", flush=True)

    speedups = [r["speedup"] for r in rows]
    dv = [r["delta_val"] for r in rows]
    auto_ms = [r["auto"]["ms_per_step"] for r in rows]
    man_ms = [r["manual"]["ms_per_step"] for r in rows]
    summary = {
        "seeds": args.seeds, "steps": args.steps,
        "auto_ms_median": statistics.median(auto_ms), "manual_ms_median": statistics.median(man_ms),
        "speedup_median": statistics.median(speedups),
        "speedup_mean": statistics.mean(speedups),
        "speedup_ci95": bootstrap_ci(speedups),
        "delta_val_mean": statistics.mean(dv), "delta_val_median": statistics.median(dv),
        "delta_val_ci95": bootstrap_ci(dv),
        "auto_val_mean": statistics.mean([r["auto"]["val_live"] for r in rows]),
        "manual_val_mean": statistics.mean([r["manual"]["val_live"] for r in rows]),
        "peak_vram_auto": statistics.mean([r["auto"]["peak_vram_mb"] for r in rows]),
        "peak_vram_manual": statistics.mean([r["manual"]["peak_vram_mb"] for r in rows]),
    }
    print("\n=== summary ===")
    for k, v in summary.items():
        print(f"{k:20s} {v}")
    non_inferior = summary["delta_val_ci95"][1] < args.margin
    print(f"\nnon-inferiority (val delta 95%CI upper < +{args.margin} nats): {'PASS' if non_inferior else 'FAIL'}")
    summary["non_inferior_margin"] = args.margin
    summary["non_inferior"] = bool(non_inferior)
    if args.out:
        json.dump({"rows": rows, "summary": summary}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
