"""Paired, same-token evaluation protocol for EMA decay comparison.

Each run uses the identical initial weights and identical token stream.  Live
and EMA weights are evaluated on the same fixed validation batches at the end
of training.  Runs are executed back-to-back to reduce (but not eliminate)
shared-GPU drift; report per-seed numbers and the mean.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch

from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer
from train_shakespeare import load_data, make_batches


def run_once(cfg, train_batches, val_batches, ema_decay, ema_warmup, seed, lr, prefetch):
    torch.manual_seed(seed)
    base = MemHiveLM(cfg)
    tr = MemHiveTrainer(cfg, lr=lr, prefetch=prefetch, seed=seed, ema_decay=ema_decay,
                        ema_warmup=ema_warmup)
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l, layer in enumerate(base.layers):
        tr.flat_params[l].copy_(flatten_layer(layer))
    if tr.ema is not None:
        tr.ema["emb"].copy_(tr.emb); tr.ema["head"].copy_(tr.head); tr.ema["normf"].copy_(tr.normf)
        for l in range(tr.n_layers):
            tr.ema["flat"][l].copy_(tr.flat_params[l])
    t0 = time.perf_counter()
    losses = [tr.train_step(train_batches[s:s + 1]) for s in range(len(train_batches))]
    wall = time.perf_counter() - t0
    live = tr.eval_loss(val_batches, use_ema=False)
    ema = tr.eval_loss(val_batches, use_ema=True) if tr.ema is not None else float("nan")
    tr.close()
    return {"losses": losses, "wall_s": wall, "val_live": live, "val_ema": ema}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--decays", type=float, nargs="+", default=[0.99, 0.999])
    ap.add_argument("--warmup", action="store_true")
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    cfg = ModelConfig(vocab=256, d_model=256, n_layers=4, n_heads=4, d_ff=682, seq_len=64)
    train, val = load_data()
    ev_gen = torch.Generator().manual_seed(1234)
    val_batches = make_batches(val, 4, 8, cfg.seq_len, ev_gen)
    rows = []
    for seed in args.seeds:
        gen = torch.Generator().manual_seed(seed)
        train_batches = make_batches(train, args.steps, 16, cfg.seq_len, gen)
        for d in args.decays:
            r = run_once(cfg, train_batches, val_batches, d, args.warmup, seed, 3e-3, args.prefetch)
            row = {"seed": seed, "decay": d, "warmup": args.warmup,
                   "val_live": r["val_live"], "val_ema": r["val_ema"],
                   "ppl_live": math.exp(r["val_live"]), "ppl_ema": math.exp(r["val_ema"]),
                   "wall_s": r["wall_s"], "final_train_loss": r["losses"][-1]}
            rows.append(row)
            print(json.dumps(row), flush=True)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
