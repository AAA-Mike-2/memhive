"""Probe host-memory growth of MemHiveTrainer (manual_bwd + cuda_graph + EMA).

Runs N optimizer steps on random batches and prints process RSS / private
commit every few steps to locate a suspected CPU memory leak.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import psutil
import torch

sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo")
from memhive.engine import MemHiveTrainer
from memhive.model import ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--manual", action="store_true")
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--no_gc", action="store_true", help="do not call gc.collect() at print points")
    ap.add_argument("--save_every", type=int, default=0, help="save a checkpoint every N steps (to test save-side leaks)")
    ap.add_argument("--eval_every", type=int, default=0, help="run eval_loss every N steps (to test eval-side leaks)")
    args = ap.parse_args()
    if args.no_gc:
        gc.disable()
    cfg = ModelConfig(vocab=4096, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=args.ff, seq_len=args.seq)
    tr = MemHiveTrainer(cfg, lr=5e-4, prefetch=False, seed=1, ema_decay=args.ema,
                        manual_bwd=args.manual, cuda_graph=args.graph)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        tr.load_host_state(ck["state"])
        del ck
    proc = psutil.Process()
    data = np.memmap(r"D:\DeepSeek对话\memhive\results\first_model\train_tokens.bin", dtype=np.uint16, mode="r")
    rng = torch.Generator().manual_seed(7)
    t0 = time.time()
    for s in range(1, args.steps + 1):
        starts = torch.randint(0, len(data) - args.seq - 1, (args.batch,), generator=rng)
        idx = (starts.unsqueeze(1) + torch.arange(args.seq)).numpy()
        x = torch.from_numpy(data[idx].astype(np.int32)).unsqueeze(0)
        loss = tr.train_step(x)
        if args.eval_every and s % args.eval_every == 0:
            val = torch.from_numpy(np.fromfile(r"D:\DeepSeek对话\memhive\results\first_model\valid_tokens.bin", dtype="<u2").astype("int32"))
            g = torch.Generator().manual_seed(1234)
            st = torch.randint(0, len(val) - args.seq - 1, (4, args.batch), generator=g)
            vb = torch.stack([val[st[b].unsqueeze(1) + torch.arange(args.seq)] for b in range(4)])
            tr.eval_loss(vb, use_ema=False)
            tr.eval_loss(vb, use_ema=True)
        if args.save_every and s % args.save_every == 0:
            from bench.train_tinystories import save as _save
            _save(tr, cfg, r"D:\DeepSeek对话\memhive\results\first_model\tokenizer.json",
                  r"D:\DeepSeek对话\memhive_repo\results\leak_probe_ckpt", 0, 0.0, 0.0, "best")
        if s % 25 == 0 or s == 1:
            m = proc.memory_info()
            gc.collect()
            print(f"step {s:4d} loss {loss:.4f} rss {m.rss/2**30:.2f}GB private {m.private/2**30:.2f}GB "
                  f"wall {time.time()-t0:.1f}s objs {len(gc.get_objects())}", flush=True)


if __name__ == "__main__":
    main()
