"""Correctness + quality test for QuantizedDiskOptimizerState (int8 m/v on disk).

Compares:
  - fp32 RAM optimizer (reference)
  - fp32 disk optimizer (parity check, bit-exact expected)
  - int8 block-quantized disk optimizer (1.004 B/param per moment)
Reports persisted optimizer bytes, per-step wall time and val loss after N steps.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from memhive.engine import MemHiveTrainer  # noqa: E402
from memhive.model import ModelConfig, MemHiveLM  # noqa: E402
from memhive import storage as S  # noqa: E402
from train_shakespeare import load_data, make_batches  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--out", default=os.path.join(RESULTS, "quant_opt_test.json"))
    args = ap.parse_args()
    cfg = ModelConfig(vocab=256, d_model=args.d, n_layers=args.layers, n_heads=4,
                      d_ff=int(args.d * 8 / 3), seq_len=64)
    train, val = load_data()
    gen = torch.Generator().manual_seed(0)
    batches = make_batches(train, args.steps, 8, cfg.seq_len, gen)
    ev_gen = torch.Generator().manual_seed(1234)
    val_batches = make_batches(val, 4, 8, cfg.seq_len, ev_gen)

    def fresh(seed=0):
        torch.manual_seed(seed)
        base = MemHiveLM(cfg)
        return base

    res = {"layers": args.layers, "d": args.d, "steps": args.steps}
    runs = {}
    for mode in ("ram", "disk_fp32", "disk_int8"):
        torch.manual_seed(0)
        tr = MemHiveTrainer(cfg, device="cuda", lr=3e-3, prefetch=False,
                            ema_decay=0.99, manual_bwd=True, cuda_graph=True)
        base = fresh(0)
        tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight)
        tr.normf.copy_(base.norm_f.weight)
        for l, layer in enumerate(base.layers):
            from memhive.engine import flatten_layer
            tr.flat_params[l].copy_(flatten_layer(layer))
        if mode != "ram":
            if mode == "disk_int8":
                q = S.QuantizedDiskOptimizerState(
                    tr, S.make_volumes(["E:/memhive_bench_tmp/qopt", "F:/memhive_bench_tmp/qopt"]),
                    run_name=f"q_{args.layers}")
                tr._disk_opt_quant = q
            else:
                tr._disk_opt = S.DiskOptimizerState(
                    tr, S.make_volumes(["E:/memhive_bench_tmp/qopt", "F:/memhive_bench_tmp/qopt"]),
                    run_name=f"f_{args.layers}")
        t0 = time.perf_counter()
        losses = []
        for s in range(args.steps):
            losses.append(tr.train_step(batches[s:s + 1]))
        wall = time.perf_counter() - t0
        val_live = tr.eval_loss(val_batches, use_ema=False)
        val_ema = tr.eval_loss(val_batches, use_ema=True)
        rss = 0.0
        try:
            import psutil
            rss = psutil.Process(os.getpid()).memory_info().rss / 1e6
        except Exception:
            pass
        info = {"wall_s": wall, "ms_step": 1e3 * wall / args.steps,
                "val_live": val_live, "val_ema": val_ema,
                "train_first": losses[0], "train_last": losses[-1],
                "rss_mb": rss,
                "opt_step": tr.opt_step,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6}
        if mode == "disk_int8":
            info["persisted_opt_bytes"] = tr._disk_opt_quant.persisted_bytes
            info["persisted_opt_bytes_per_param"] = tr._disk_opt_quant.persisted_bytes / sum(
                p.numel() for p in tr.flat_params)
        if mode == "disk_fp32":
            info["persisted_opt_bytes"] = sum(os.path.getsize(p) for p in tr._disk_opt.files.values())
        runs[mode] = info
        print(mode, json.dumps(info), flush=True)
        tr.close()
    res["runs"] = runs
    res["int8_vs_fp32_disk_val_ema_delta"] = runs["disk_int8"]["val_ema"] - runs["disk_fp32"]["val_ema"]
    res["ram_vs_fp32_disk_bit_exact"] = runs["ram"]["val_ema"] == runs["disk_fp32"]["val_ema"]
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
