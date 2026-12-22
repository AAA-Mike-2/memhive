"""Memory-scaling audit: peak VRAM and host RSS vs model depth, MemHive vs full-GPU.

The point: MemHive's device footprint is ~flat in depth (one layer at a time),
while a full-GPU trainer grows linearly with depth.  This is the evidence for
"1TB RAM buys model size, 8GB VRAM only bounds one layer".
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer
from train_shakespeare import load_data, make_batches, full_gpu_step, rss_mb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers_list", type=int, nargs="+", default=[4, 8, 16, 32])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()
    train, _ = load_data()
    gen = torch.Generator().manual_seed(0)
    rows = []
    for L in args.layers_list:
        cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=L, n_heads=4,
                          d_ff=int(args.d * 8 / 3), seq_len=args.seq)
        torch.manual_seed(0)
        base = MemHiveLM(cfg)
        nparams = base.n_params()
        idx = make_batches(train, args.steps, args.batch, cfg.seq_len, gen)
        # warm-up CUDA context (excluded from timings)
        _ = torch.zeros(1, device="cuda"); torch.cuda.synchronize()
        # ---- full GPU fp32 ----
        torch.manual_seed(0)
        ref = MemHiveLM(cfg).cuda().float()
        ref.load_state_dict(base.state_dict())
        opt = torch.optim.AdamW(ref.parameters(), lr=3e-3, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for s in range(args.steps):
            full_gpu_step(ref, idx[s:s + 1], opt, cfg)
        full_wall = time.perf_counter() - t0
        full_peak = torch.cuda.max_memory_allocated() / 1e6
        del ref, opt
        torch.cuda.empty_cache()
        # ---- MemHive ----
        rss0 = rss_mb()
        torch.manual_seed(0)
        tr = MemHiveTrainer(cfg, lr=3e-3, prefetch=False, seed=0, ema_decay=0.0)
        tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
        for l, layer in enumerate(base.layers):
            tr.flat_params[l].copy_(flatten_layer(layer))
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for s in range(args.steps):
            tr.train_step(idx[s:s + 1])
        mh_wall = time.perf_counter() - t0
        mh_peak = torch.cuda.max_memory_allocated() / 1e6
        rss1 = rss_mb()
        tr.close()
        row = {"layers": L, "params_m": nparams / 1e6,
               "fp32_state_mb": nparams * 16 / 1e6,
               "full_peak_mb": round(full_peak, 1), "full_wall_s": round(full_wall, 2),
               "mh_peak_mb": round(mh_peak, 1), "mh_wall_s": round(mh_wall, 2),
               "mh_rss_mb": round(rss1 - rss0, 1)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
