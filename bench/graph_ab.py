"""Paired A/B: manual backward eager vs manual backward replayed via CUDA Graph.

For each seed, both trainers start from the same init and see the same batches;
ABBA order alternates per seed to cancel drift.  Checks bit-exactness of the
host weights after N steps and reports per-step time and validation loss.

Usage:
  python bench/graph_ab.py --seeds 8 --steps 100 --layers 4 --out results/graph_ab.json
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


def run(cfg, seed, steps, tb, vb, graph, d):
    torch.manual_seed(seed)
    base = MemHiveLM(cfg)
    torch.manual_seed(seed)
    tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=seed, ema_decay=0.0,
                        manual_bwd=True, cuda_graph=graph)
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l, layer in enumerate(base.layers):
        tr.flat_params[l].copy_(flatten_layer(layer))
    for s in range(5):
        tr.train_step(tb[s:s + 1])
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for s in range(steps):
        tr.train_step(tb[5 + s:6 + s])
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    val = tr.eval_loss(vb, use_ema=False)
    peak = torch.cuda.max_memory_allocated() / 1e6
    state = [p.clone() for p in tr.flat_params] + [tr.emb.clone(), tr.head.clone(), tr.normf.clone()]
    tr.close()
    return {"ms_per_step": wall / steps * 1000, "val": val, "peak_mb": peak}, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    train, val = load_data()
    ev = torch.Generator().manual_seed(1234)
    vb = make_batches(val, 4, 8, 64, ev)
    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=4,
                      d_ff=int(args.d * 8 / 3), seq_len=64)
    report = {"config": {"d": args.d, "layers": args.layers, "steps": args.steps, "seeds": args.seeds,
                         "batch": 16, "seq": 64, "manual_bwd": True}, "bit_exact": None, "rows": []}

    # bit-exact check: 10 steps, same init/batches
    gen = torch.Generator().manual_seed(0)
    tb = make_batches(train, 20, 16, 64, gen)
    r_e, s_e = run(cfg, 0, 10, tb, vb, False, args.d)
    r_g, s_g = run(cfg, 0, 10, tb, vb, True, args.d)
    diffs = [(a - b).abs().max().item() for a, b in zip(s_e, s_g)]
    report["bit_exact"] = {"tensors": len(diffs), "max_abs_diff": max(diffs)}
    print(f"bit-exact after 10 steps: max |diff| = {max(diffs):.3e} over {len(diffs)} tensors", flush=True)

    for seed in range(args.seeds):
        gen = torch.Generator().manual_seed(seed)
        tb = make_batches(train, args.steps + 5, 16, 64, gen)
        order = [False, True] if seed % 2 == 0 else [True, False]
        res = {}
        for g in order:
            r, _ = run(cfg, seed, args.steps, tb, vb, g, args.d)
            res[g] = r
        rows = report["rows"]
        rows.append({"seed": seed, "eager": res[False], "graph": res[True],
                     "speedup": res[False]["ms_per_step"] / res[True]["ms_per_step"],
                     "delta_val": res[True]["val"] - res[False]["val"]})
        print(f"seed {seed}: eager {res[False]['ms_per_step']:.2f} ms graph {res[True]['ms_per_step']:.2f} ms "
              f"({rows[-1]['speedup']:.3f}x) val {res[False]['val']:.4f}/{res[True]['val']:.4f}", flush=True)

    rows = report["rows"]
    sp = [r["speedup"] for r in rows]
    dv = [r["delta_val"] for r in rows]
    summary = {
        "layers": args.layers,
        "eager_ms_median": statistics.median(r["eager"]["ms_per_step"] for r in rows),
        "graph_ms_median": statistics.median(r["graph"]["ms_per_step"] for r in rows),
        "speedup_median": statistics.median(sp),
        "speedup_min": min(sp), "speedup_max": max(sp),
        "delta_val_mean": statistics.mean(dv), "delta_val_max_abs": max(abs(x) for x in dv),
        "peak_eager_mb": statistics.mean(r["eager"]["peak_mb"] for r in rows),
        "peak_graph_mb": statistics.mean(r["graph"]["peak_mb"] for r in rows),
    }
    report["summary"] = summary
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
