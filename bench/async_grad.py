"""Paired test of asynchronous pinned gradient D2H staging (``async_grad``).

Checks:
  1. bit-exactness: after N steps, every master tensor / Adam state matches the
     synchronous path exactly (same kernel order, only the copy is deferred);
  2. speed: ABBA-ordered paired runs over seeds at d=256 with 4 and 16 layers,
     prefetch off/on, 100 steps after 5 warm-up steps.

Usage:
  python bench/async_grad.py --seeds 5 --steps 100 --out results/async_grad.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer
from bench.train_shakespeare import load_data, make_batches


def make_trainer(cfg, seed, manual, prefetch, async_grad, base):
    torch.manual_seed(seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=prefetch, seed=seed, ema_decay=0.0,
                        manual_bwd=manual, async_grad=async_grad)
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l, layer in enumerate(base.layers):
        tr.flat_params[l].copy_(flatten_layer(layer))
    return tr


def run(d, L, steps, manual, prefetch, async_grad, seed, tb, vb):
    cfg = ModelConfig(vocab=256, d_model=d, n_layers=L, n_heads=4, d_ff=int(d * 8 / 3), seq_len=64)
    torch.manual_seed(seed)
    base = MemHiveLM(cfg)
    tr = make_trainer(cfg, seed, manual, prefetch, async_grad, base)
    for s in range(5):
        tr.train_step(tb[s:s + 1])
    tr.opt_step = 0
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l in range(tr.n_layers):
        tr.flat_params[l].copy_(flatten_layer(base.layers[l]))
        tr.flat_grads[l].zero_(); tr.m[l].zero_(); tr.v[l].zero_()
    tr.emb_grad.zero_(); tr.head_grad.zero_(); tr.normf_grad.zero_()
    tr.emb_m.zero_(); tr.emb_v.zero_(); tr.head_m.zero_(); tr.head_v.zero_()
    tr.normf_m.zero_(); tr.normf_v.zero_()
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for s in range(steps):
        tr.train_step(tb[5 + s:6 + s])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    val = tr.eval_loss(vb, use_ema=False)
    peak = torch.cuda.max_memory_allocated() / 1e6
    state = [p.clone() for p in tr.flat_params] + [tr.emb.clone(), tr.head.clone(), tr.normf.clone(),
                                                   tr.m[0].clone(), tr.v[0].clone()]
    tr.close()
    return {"ms_per_step": wall / steps * 1000, "val": val, "peak_mb": peak}, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    train, val = load_data()
    ev = torch.Generator().manual_seed(1234)
    vb = make_batches(val, 4, 8, 64, ev)
    report = {"config": {"d": 256, "seq": 64, "batch": 16, "steps": args.steps, "seeds": args.seeds,
                         "dtype": "bfloat16", "ema": 0.0, "manual_bwd": True},
              "bit_exact": None, "runs": []}

    # 1) bit-exactness check on 10 steps, 4 layers
    d, L = 256, 4
    gen = torch.Generator().manual_seed(0)
    tb = make_batches(train, 20, 16, 64, gen)
    _, s_sync = run(d, L, 10, True, False, False, 0, tb, vb)
    _, s_async = run(d, L, 10, True, False, True, 0, tb, vb)
    diffs = [(a - b).abs().max().item() for a, b in zip(s_sync, s_async)]
    report["bit_exact"] = {"tensors": len(diffs), "max_abs_diff": max(diffs),
                           "all_zero": all(x == 0.0 for x in diffs)}
    print(f"bit-exact after 10 steps: max |diff| = {max(diffs):.3e} over {len(diffs)} tensors", flush=True)

    # 2) paired speed runs
    for L in (4, 16):
        for prefetch in (False, True):
            rows = []
            for seed in range(args.seeds):
                gen = torch.Generator().manual_seed(seed)
                tb = make_batches(train, args.steps + 5, 16, 64, gen)
                order = [False, True] if seed % 2 == 0 else [True, False]
                res = {}
                for ag in order:
                    r, _ = run(d, L, args.steps, True, prefetch, ag, seed, tb, vb)
                    res[ag] = r
                rows.append({"seed": seed, "sync": res[False], "async": res[True],
                             "speedup": res[False]["ms_per_step"] / res[True]["ms_per_step"],
                             "delta_val": res[True]["val"] - res[False]["val"]})
                print(f"L={L} prefetch={prefetch} seed={seed}: sync {res[False]['ms_per_step']:.2f} ms "
                      f"async {res[True]['ms_per_step']:.2f} ms ({rows[-1]['speedup']:.3f}x) "
                      f"val {res[False]['val']:.4f}/{res[True]['val']:.4f}", flush=True)
            sp = [r["speedup"] for r in rows]
            dv = [r["delta_val"] for r in rows]
            summary = {
                "layers": L, "prefetch": prefetch,
                "sync_ms_median": statistics.median(r["sync"]["ms_per_step"] for r in rows),
                "async_ms_median": statistics.median(r["async"]["ms_per_step"] for r in rows),
                "speedup_median": statistics.median(sp),
                "delta_val_mean": statistics.mean(dv),
                "delta_val_max_abs": max(abs(x) for x in dv),
                "peak_sync_mb": statistics.mean(r["sync"]["peak_mb"] for r in rows),
                "peak_async_mb": statistics.mean(r["async"]["peak_mb"] for r in rows),
            }
            report["runs"].append({"summary": summary, "rows": rows})
            print(f"  -> L={L} prefetch={prefetch}: median speedup {summary['speedup_median']:.3f}x, "
                  f"delta_val mean {summary['delta_val_mean']:+.5f}", flush=True)

    if args.out:
        json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
