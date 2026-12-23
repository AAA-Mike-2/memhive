"""End-to-end next-token training on tiny shakespeare (byte vocab) with MemHive.

Reports: train loss, held-out eval loss for live vs EMA weights, step time
breakdown, peak VRAM, and host RSS delta.  Also runs a full-GPU baseline
with the same model/batch/steps for throughput comparison when --baseline is on.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "tinyshakespeare.txt")


def load_data(path=DATA, val_frac=0.1):
    raw = open(path, "rb").read()
    data = torch.tensor(list(raw), dtype=torch.long)
    n_val = int(len(data) * val_frac)
    return data[:-n_val], data[-n_val:]


def make_batches(data, n_mb, B, T, gen):
    starts = torch.randint(0, len(data) - T - 1, (n_mb * B,), generator=gen)
    out = torch.stack([data[s:s + T] for s in starts]).view(n_mb, B, T)
    return out


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return float("nan")


def full_gpu_step(model, idx, opt, cfg):
    """Plain full-GPU baseline (same model, fp32 params, bf16 autocast off)."""
    device = "cuda"
    cos, sin = model.rope_cos.to(device), model.rope_sin.to(device)
    mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf"), device=device).triu(1)
    total = 0.0
    for mb in range(idx.shape[0]):
        x_ids = idx[mb].to(device)
        h = model.tok_emb(x_ids)
        for layer in model.layers:
            h = layer(h, cos, sin, mask)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * model.norm_f.weight
        logits = model.head(h)
        loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
        loss.backward()
        total += float(loss.detach()) / idx.shape[0]
    opt.step()
    opt.zero_grad(set_to_none=True)
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    ap.add_argument("--eval_every", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manual_bwd", action="store_true", help="use hand-written stateless layer backward")
    ap.add_argument("--async_grad", action="store_true", help="pinned async gradient D2H staging")
    ap.add_argument("--cuda_graph", action="store_true", help="CUDA Graph replay of the manual layer template")
    ap.add_argument("--disk_optim", type=str, default="", help="comma-separated volume roots for disk-backed Adam m/v")
    ap.add_argument("--disk_optim_name", type=str, default="run")
    ap.add_argument("--ckpt_dir", type=str, default="", help="sharded checkpoint index dir")
    ap.add_argument("--ckpt_volumes", type=str, default="", help="comma-separated volume roots for checkpoint shards")
    ap.add_argument("--ckpt_every", type=int, default=0)
    ap.add_argument("--ckpt_shard_mb", type=int, default=16)
    ap.add_argument("--resume_from", type=str, default="", help="checkpoint name in --ckpt_dir to resume from")
    args = ap.parse_args()

    cfg = ModelConfig(vocab=args.vocab, d_model=args.d, n_layers=args.layers,
                      n_heads=args.heads, d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    train, val = load_data()
    gen = torch.Generator().manual_seed(args.seed)
    torch.manual_seed(args.seed)
    base = MemHiveLM(cfg)
    nparams = base.n_params()
    print(f"params={nparams/1e6:.3f}M layers={cfg.n_layers} d={cfg.d_model} seq={cfg.seq_len} "
          f"batch={args.batch}x{args.accum} steps={args.steps} ema={args.ema} prefetch={args.prefetch}")
    result = {"params": nparams, "args": vars(args)}

    # fixed eval batches (4 batches of 8)
    ev_gen = torch.Generator().manual_seed(1234)
    val_batches = make_batches(val, 4, 8, cfg.seq_len, ev_gen)
    train_batches = make_batches(train, args.steps * args.accum, args.batch, cfg.seq_len, gen)

    rss0 = rss_mb()
    tr = MemHiveTrainer(cfg, lr=args.lr, prefetch=args.prefetch, seed=args.seed, ema_decay=args.ema,
                        manual_bwd=args.manual_bwd, async_grad=args.async_grad, cuda_graph=args.cuda_graph,
                        disk_optim=[x.strip() for x in args.disk_optim.split(",") if x.strip()] or None,
                        disk_optim_name=args.disk_optim_name)
    tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
    for l, layer in enumerate(base.layers):
        tr.flat_params[l].copy_(flatten_layer(layer))
    if tr.ema is not None:
        tr.ema["emb"].copy_(tr.emb); tr.ema["head"].copy_(tr.head); tr.ema["normf"].copy_(tr.normf)
        for l in range(tr.n_layers):
            tr.ema["flat"][l].copy_(tr.flat_params[l])
    rss1 = rss_mb()
    # Warm-up: first CUDA call pays context/cuBLAS init; exclude it from timing.
    for _ in range(args.warmup):
        tr.train_step(train_batches[0:1])
        tr.opt_step = 0
        for l in range(tr.n_layers):
            tr.flat_params[l].copy_(flatten_layer(base.layers[l]))
            tr.flat_grads[l].zero_(); tr.m[l].zero_(); tr.v[l].zero_()
        tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
        tr.emb_grad.zero_(); tr.head_grad.zero_(); tr.normf_grad.zero_()
        tr.emb_m.zero_(); tr.emb_v.zero_(); tr.head_m.zero_(); tr.head_v.zero_()
        tr.normf_m.zero_(); tr.normf_v.zero_()
        if tr.ema is not None:
            tr.ema_steps = 0
            tr.ema["emb"].copy_(tr.emb); tr.ema["head"].copy_(tr.head); tr.ema["normf"].copy_(tr.normf)
            for l in range(tr.n_layers):
                tr.ema["flat"][l].copy_(tr.flat_params[l])
        tr.timings = {k: 0.0 for k in tr.timings}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    losses = []
    t0 = time.perf_counter()
    ckpt_vols = None
    if args.ckpt_dir and args.ckpt_volumes:
        from memhive import storage as S
        ckpt_vols = S.make_volumes([x.strip() for x in args.ckpt_volumes.split(",") if x.strip()])
        if args.resume_from:
            rr = S.load_checkpoint(tr, args.ckpt_dir, args.resume_from)
            print(f"resumed from {args.resume_from}: {rr.total_bytes/1e6:.1f}MB in {rr.wall_s:.2f}s "
                  f"verified={rr.verified} opt_step={tr.opt_step}", flush=True)
    for s in range(args.steps):
        mb_idx = train_batches[s * args.accum:(s + 1) * args.accum]
        loss = tr.train_step(mb_idx)
        losses.append(loss)
        if (s + 1) % args.eval_every == 0 or s == 0:
            live = tr.eval_loss(val_batches, use_ema=False)
            ema = tr.eval_loss(val_batches, use_ema=True) if tr.ema is not None else float("nan")
            print(f"step {s+1:4d} train {loss:.4f} val_live {live:.4f} (ppl {math.exp(live):.2f}) "
                  f"val_ema {ema:.4f} (ppl {math.exp(ema):.2f})", flush=True)
        if ckpt_vols is not None and args.ckpt_every and (s + 1) % args.ckpt_every == 0:
            sr = S.save_checkpoint(tr, args.ckpt_dir, f"step{s+1}", ckpt_vols,
                                   shard_bytes=args.ckpt_shard_mb << 20)
            print(f"  ckpt step{s+1}: {sr.total_bytes/1e6:.1f}MB {sr.shards} shards "
                  f"{sr.wall_s:.2f}s ({sr.throughput_mb_s:.0f} MB/s)", flush=True)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e6
    final_live = tr.eval_loss(val_batches, use_ema=False)
    final_ema = tr.eval_loss(val_batches, use_ema=True) if tr.ema is not None else float("nan")
    rss2 = rss_mb()
    toks = args.steps * args.accum * args.batch * cfg.seq_len
    print(f"final val_live {final_live:.4f} (ppl {math.exp(final_live):.2f}) val_ema {final_ema:.4f} "
          f"(ppl {math.exp(final_ema):.2f})")
    print(f"wall {wall:.2f}s  {toks/wall:.0f} tok/s  peak_vram {peak:.1f}MB  "
          f"rss after_init {rss1-rss0:.1f}MB after_train {rss2-rss1:.1f}MB")
    print("timings", {k: round(v, 4) for k, v in tr.timings.items()})
    result.update({"final_val_live": final_live, "final_val_ema": final_ema,
                   "wall_s": wall, "tok_s": toks / wall, "peak_vram_mb": peak,
                   "rss_init_mb": rss1 - rss0, "rss_train_mb": rss2 - rss1,
                   "timings": dict(tr.timings), "losses": losses})

    if args.baseline:
        # full-GPU baseline with the same init and batches, no EMA, fp32 params.
        torch.manual_seed(args.seed)
        ref = MemHiveLM(cfg).cuda().float()
        ref.load_state_dict(base.state_dict())
        opt = torch.optim.AdamW(ref.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
        torch.cuda.reset_peak_memory_stats()
        tb = time.perf_counter()
        ref_losses = []
        for s in range(args.steps):
            ref_losses.append(full_gpu_step(ref, train_batches[s * args.accum:(s + 1) * args.accum], opt, cfg))
        bw = time.perf_counter() - tb
        bpeak = torch.cuda.max_memory_allocated() / 1e6
        print(f"[baseline full-GPU fp32] wall {bw:.2f}s  {toks/bw:.0f} tok/s  peak_vram {bpeak:.1f}MB  "
              f"loss {ref_losses[0]:.4f}->{ref_losses[-1]:.4f}")
        result["baseline"] = {"wall_s": bw, "tok_s": toks / bw, "peak_vram_mb": bpeak,
                              "losses": ref_losses}
    tr.close()
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
