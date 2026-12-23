"""Disk bandwidth microbenchmark for the 4-volume MemHive storage tier.

Measures, per drive and with all drives in parallel:
  - sequential write (buffered Python file + fsync at end)
  - sequential read (buffered)
  - random 4 KiB writes (checkpoint/metadata style)
  - random 4 KiB reads
  - small-file (tensor shard) write/read with per-shard fsync

Usage:  python bench/disk_bw.py --drives C,D,E,F --mb 512 --iters 3
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import time

CHUNK = 4 << 20


def _write_seq(path: str, mb: int) -> float:
    buf = os.urandom(CHUNK)
    n = mb * (1 << 20)
    t = time.perf_counter()
    with open(path, "wb", buffering=0) as f:
        left = n
        while left > 0:
            k = min(CHUNK, left)
            f.write(buf[:k])
            left -= k
        os.fsync(f.fileno())
    return time.perf_counter() - t


def _read_seq(path: str) -> float:
    t = time.perf_counter()
    total = 0
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            total += len(b)
    return time.perf_counter() - t, total


def _rand_io(path: str, mb: int, mode: str, block: int = 4096) -> float:
    n = mb * (1 << 20)
    nblk = n // block
    rng = __import__("random").Random(0)
    offs = [rng.randrange(nblk) * block for _ in range(4096)]
    buf = os.urandom(block)
    t = time.perf_counter()
    if mode == "w":
        with open(path, "r+b", buffering=0) as f:
            for o in offs:
                f.seek(o)
                f.write(buf)
            os.fsync(f.fileno())
    else:
        with open(path, "rb", buffering=0) as f:
            for o in offs:
                f.seek(o)
                f.read(block)
    return time.perf_counter() - t


def _shard_files(root: str, mb: int, n: int) -> float:
    """Write n equal shards, each fsynced (models per-layer shard writes)."""
    size = mb * (1 << 20) // n
    buf = os.urandom(size)
    t = time.perf_counter()
    for i in range(n):
        p = os.path.join(root, f"shard_{i:04d}.bin")
        with open(p, "wb") as f:
            f.write(buf)
            f.flush()
            os.fsync(f.fileno())
    return time.perf_counter() - t


def _measure_one(drive: str, mb: int, root: str) -> dict:
    d = os.path.join(root, f"drive_{drive}")
    os.makedirs(d, exist_ok=True)
    out = {}
    p = os.path.join(d, "seq.bin")
    try:
        tw = _write_seq(p, mb)
        tr, total = _read_seq(p)
        out["seq_write_mb_s"] = mb / tw
        out["seq_read_mb_s"] = (total / 1e6) / tr
        out["rand4k_write_iops"] = 4096 / _rand_io(p, mb, "w")
        out["rand4k_read_iops"] = 4096 / _rand_io(p, mb, "r")
        out["shard_write_mb_s"] = mb / _shard_files(d, mb, 64)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        for fn in os.listdir(d):
            try:
                os.remove(os.path.join(d, fn))
            except OSError:
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drives", default="C,D,E,F")
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--root", default=None, help="temp root template, e.g. '{drive}:/memhive_bench_tmp'")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    drives = [x.strip() for x in args.drives.split(",") if x.strip()]
    root_tpl = args.root or os.environ.get("MEMHIVE_BW_ROOT", "") or "{drive}:/memhive_bench_tmp"

    def root_for(drv: str) -> str:
        return root_tpl.format(drive=drv)

    res = {"mb": args.mb, "drives": drives, "single": {}, "parallel": {}}
    # --- single-drive sequential (median of iters)
    for drv in drives:
        rows = []
        for _ in range(args.iters):
            r = _measure_one(drv, args.mb, root_for(drv))
            rows.append(r)
        res["single"][drv] = rows
        print(f"[single] {drv}: " + json.dumps(rows[-1]), flush=True)

    # --- all drives in parallel: each thread writes to its own drive
    def one(drv):
        return _measure_one(drv, args.mb, root_for(drv))

    rows = []
    for _ in range(args.iters):
        t = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=len(drives)) as ex:
            r = dict(zip(drives, ex.map(one, drives)))
        wall = time.perf_counter() - t
        r["_wall_s"] = wall
        r["_agg_write_mb_s"] = args.mb * len(drives) / wall
        rows.append(r)
        print(f"[parallel] " + json.dumps(r), flush=True)
    res["parallel"] = rows
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
        print("saved", args.out)


if __name__ == "__main__":
    main()
