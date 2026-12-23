"""Benchmark + correctness tests for the Tier-2 storage layer.

  python bench/ckpt_bench.py --layers 16 --mb-shard 8
Checks:
  1. save/load roundtrip restores params, EMA, Adam m/v and step counters bit-exactly
  2. manifest checksum detects a corrupted shard
  3. single-volume vs dual-volume (E:+F:) checkpoint wall time
  4. DiskOptimizerState (numpy memmap m/v) matches in-RAM trainer bit-for-bit
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from memhive.engine import MemHiveTrainer  # noqa: E402
from memhive.model import ModelConfig  # noqa: E402
from memhive import storage as S  # noqa: E402

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")


def make_tr(layers, d=256, ema=0.99):
    cfg = ModelConfig(vocab=256, d_model=d, n_layers=layers, n_heads=4,
                      d_ff=688, seq_len=64)
    return MemHiveTrainer(cfg, device="cuda", lr=3e-3, prefetch=False,
                          ema_decay=ema)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--shard-mb", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(RESULTS, "ckpt_bench.json"))
    args = ap.parse_args()
    res = {"layers": args.layers, "d": args.d, "shard_mb": args.shard_mb}

    tr = make_tr(args.layers, args.d)
    # deterministic non-zero state: run 2 real steps
    gen = torch.Generator().manual_seed(0)
    for _ in range(2):
        idx = torch.randint(0, 256, (2, 8, 64), generator=gen)
        tr.train_step(idx)
    tr.opt_step = 5  # make counter distinct from 2

    idx_root = os.path.join(RESULTS, "_ckpt_index")
    shutil.rmtree(idx_root, ignore_errors=True)
    vol_e = S.make_volumes([os.path.join("E:", "memhive_bench_tmp", "store")])
    vol_f = S.make_volumes([os.path.join("F:", "memhive_bench_tmp", "store")])
    vol_ef = vol_e + vol_f

    # ---- roundtrip + checksum
    r = S.save_checkpoint(tr, idx_root, "rt", vol_ef, shard_bytes=args.shard_mb << 20)
    ref = {nm: t.clone() for nm, t in S.flatten_state(tr)}
    for nm, t in S.flatten_state(tr):
        t.zero_()
    r2 = S.load_checkpoint(tr, idx_root, "rt")
    diffs = {nm: float((t - ref[nm]).abs().max()) for nm, t in S.flatten_state(tr)}
    res["roundtrip"] = {"max_abs_diff": max(diffs.values()),
                        "n_tensors": len(diffs), "opt_step": tr.opt_step,
                        "ema_steps": tr.ema_steps, "shards": r.shards,
                        "bytes": r.total_bytes, "volumes": r.volumes}
    print("roundtrip max|diff|", max(diffs.values()), "tensors", len(diffs), flush=True)

    # ---- corruption detection
    m = json.load(open(r.manifest, "r", encoding="utf-8"))
    victim = m["shards"][0]["path"]
    data = bytearray(open(victim, "rb").read())
    data[100] ^= 0xFF
    open(victim, "wb").write(data)
    try:
        S.load_checkpoint(tr, idx_root, "rt")
        res["checksum_detected"] = False
    except ValueError as e:
        res["checksum_detected"] = "checksum mismatch" in str(e)
        res["checksum_error"] = str(e)[:120]
    print("checksum detected:", res["checksum_detected"], flush=True)

    # ---- timing: single volume vs dual volume (median of reps)
    def timed(vols, name):
        ts, ls, bs = [], [], []
        for i in range(args.reps):
            rr = S.save_checkpoint(tr, idx_root, f"{name}_{i}", vols,
                                   shard_bytes=args.shard_mb << 20)
            ll = S.load_checkpoint(tr, idx_root, f"{name}_{i}")
            ts.append(rr.wall_s); ls.append(ll.wall_s); bs.append(rr.total_bytes)
            # clean this checkpoint's shards to keep disk usage bounded
            mm = json.load(open(rr.manifest, "r", encoding="utf-8"))
            for s in mm["shards"]:
                try: os.remove(s["path"])
                except OSError: pass
            shutil.rmtree(os.path.join(idx_root, f"{name}_{i}"), ignore_errors=True)
        ts.sort(); ls.sort()
        return {"save_med_s": ts[len(ts) // 2], "load_med_s": ls[len(ls) // 2],
                "save_mb_s": bs[0] / 1e6 / ts[len(ts) // 2],
                "load_mb_s": bs[0] / 1e6 / ls[len(ls) // 2], "bytes": bs[0]}

    res["single_vol"] = timed(vol_e, "single")
    res["dual_vol"] = timed(vol_ef, "dual")
    res["speedup_save"] = res["single_vol"]["save_med_s"] / res["dual_vol"]["save_med_s"]
    res["speedup_load"] = res["single_vol"]["load_med_s"] / res["dual_vol"]["load_med_s"]
    print("single", res["single_vol"], flush=True)
    print("dual  ", res["dual_vol"], "speedup save", round(res["speedup_save"], 3),
          "load", round(res["speedup_load"], 3), flush=True)

    # ---- disk-backed optimizer correctness: two trainers, same seed/steps
    a = make_tr(4, 256)
    b = make_tr(4, 256)
    off_dir = os.path.join(RESULTS, "_offload_test")
    shutil.rmtree(off_dir, ignore_errors=True)
    ov = S.make_volumes([os.path.join("E:", "memhive_bench_tmp", "offload"),
                         os.path.join("F:", "memhive_bench_tmp", "offload")])
    disk = S.DiskOptimizerState(b, ov, run_name="cmp")
    gen = torch.Generator().manual_seed(1)
    for _ in range(3):
        idx = torch.randint(0, 256, (2, 8, 64), generator=gen)
        la = a.train_step(idx)
        lb = b.train_step(idx)
        assert abs(la - lb) < 1e-6, (la, lb)
    disk.flush()
    maxd = max(float((p - q).abs().max()) for p, q in zip(
        [t for _, t in S.flatten_state(a, include_ema=False)],
        [t for _, t in S.flatten_state(b, include_ema=False)]))
    res["disk_optim"] = {"max_abs_diff_after_3_steps": maxd,
                         "files": len(disk.files),
                         "volumes": sorted({os.path.splitdrive(p)[0] for p in disk.files.values()})}
    print("disk optimizer max|diff|", maxd, "files", len(disk.files), flush=True)
    disk.close()
    a.close(); b.close(); tr.close()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
