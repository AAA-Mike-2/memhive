"""Calibrate MemHive's memory model on the actual machine.

Measures host RSS (after init, after training steps) and CUDA peak
allocated/reserved for a grid of (layers, ema, manual_bwd/cuda_graph), fits the
linear capacity model used by ``memhive.planner`` and writes
``results/capacity_calibration.json``.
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
from memhive.model import ModelConfig  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def rss_mb() -> float:
    import psutil
    return psutil.Process(os.getpid()).memory_info().rss / 1e6


def run_case(layers: int, d: int, batch: int, seq: int, ema: float,
             manual: bool, graph: bool, steps: int = 3) -> dict:
    cfg = ModelConfig(vocab=256, d_model=d, n_layers=layers, n_heads=4,
                      d_ff=int(d * 8 / 3), seq_len=seq)
    rss0 = rss_mb()
    tr = MemHiveTrainer(cfg, device="cuda", lr=3e-3, prefetch=False, seed=0,
                        ema_decay=ema, manual_bwd=manual, cuda_graph=graph)
    rss1 = rss_mb()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        idx = torch.randint(0, 256, (1, batch, seq), generator=g)
        tr.train_step(idx)
    wall = time.perf_counter() - t0
    rss2 = rss_mb()
    peak_alloc = torch.cuda.max_memory_allocated() / 1e6
    peak_res = torch.cuda.max_memory_reserved() / 1e6
    nparams = sum(p.numel() for p in tr.flat_params) + tr.emb.numel() + tr.head.numel() + tr.normf.numel()
    tr.close()
    del tr
    torch.cuda.empty_cache()
    return {
        "layers": layers, "d": d, "batch": batch, "seq": seq, "ema": ema,
        "manual_bwd": manual, "cuda_graph": graph, "steps": steps,
        "params": nparams, "params_m": nparams / 1e6,
        "rss_before_mb": round(rss0, 1), "rss_init_mb": round(rss1, 1),
        "rss_after_mb": round(rss2, 1),
        "rss_delta_init_mb": round(rss1 - rss0, 1),
        "rss_delta_train_mb": round(rss2 - rss1, 1),
        "vram_peak_alloc_mb": round(peak_alloc, 1),
        "vram_peak_reserved_mb": round(peak_res, 1),
        "wall_s": round(wall, 3),
    }


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs) or 1e-12
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    b = my - a * mx
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(RESULTS, "capacity_calibration.json"))
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 16, 64])
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()
    rows = []
    # warm CUDA context once so rss0 includes CUDA runtime overhead
    torch.zeros(1, device="cuda")
    for manual, graph in ((True, True), (False, False)):
        for ema in (0.0, 0.99):
            for L in args.layers:
                r = run_case(L, args.d, args.batch, args.seq, ema, manual, graph, args.steps)
                rows.append(r)
                print(json.dumps(r), flush=True)
    # fits: RSS delta after training vs params, split by ema
    fits = {}
    for ema in (0.0, 0.99):
        sel = [r for r in rows if r["ema"] == ema and r["manual_bwd"]]
        if len(sel) >= 2:
            a, b = fit_line([r["params"] for r in sel], [r["rss_after_mb"] for r in sel])
            fits[f"ram_bytes_per_param_ema{ema}"] = round(a, 3)
            fits[f"ram_intercept_mb_ema{ema}"] = round(b, 2)
    # VRAM: peak allocated as a function of batch*seq*d (layer-independent for streaming)
    sel = [r for r in rows if r["manual_bwd"]]
    a, b = fit_line([r["batch"] * r["seq"] * r["d"] for r in sel],
                    [r["vram_peak_alloc_mb"] for r in sel])
    fits["vram_mb_per_btd"] = round(a, 8)
    fits["vram_intercept_mb"] = round(b, 2)
    out = {"machine": {"torch": torch.__version__,
                       "gpu": torch.cuda.get_device_name(0),
                       "vram_total_mb": torch.cuda.get_device_properties(0).total_memory / 1e6},
           "config": vars(args), "fits": fits, "rows": rows}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("fits", json.dumps(fits))
    print("saved", args.out)


if __name__ == "__main__":
    main()
