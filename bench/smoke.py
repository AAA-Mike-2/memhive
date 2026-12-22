"""Correctness + throughput smoke test for MemHiveTrainer.

Compares MemHiveTrainer against a plain GPU fp32 reference model for the first
few optimizer steps (loss, parameter delta) and reports timings/VRAM.
"""
from __future__ import annotations

import argparse
import json
import time

import torch
import torch.nn.functional as F

from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer


def make_ref_step(model: MemHiveLM, idx, opt, device="cuda"):
    cfg = model.cfg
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
    ap.add_argument("--vocab", type=int, default=64)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    cfg = ModelConfig(vocab=args.vocab, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    torch.manual_seed(0)
    model = MemHiveLM(cfg)
    nparams = model.n_params()
    print(f"params={nparams/1e6:.3f}M  layers={cfg.n_layers} d={cfg.d_model} seq={cfg.seq_len}")
    idx = torch.randint(0, cfg.vocab, (args.accum, args.batch, cfg.seq_len))
    # ---------- reference ----------
    ref = MemHiveLM(cfg).cuda().float()
    ref.load_state_dict(model.state_dict())
    opt = torch.optim.AdamW(ref.parameters(), lr=args.lr, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.01)
    ref_losses = []
    for s in range(args.steps):
        ref_losses.append(make_ref_step(ref, idx, opt))
    # ---------- memhive ----------
    tr = MemHiveTrainer(cfg, lr=args.lr, prefetch=args.prefetch, seed=0)
    tr.emb.copy_(model.tok_emb.weight); tr.head.copy_(model.head.weight); tr.normf.copy_(model.norm_f.weight)
    for l, layer in enumerate(model.layers):
        from memhive.engine import flatten_layer
        tr.flat_params[l].copy_(flatten_layer(layer))
    torch.cuda.reset_peak_memory_stats()
    losses = []
    for s in range(args.steps):
        losses.append(tr.train_step(idx))
    peak = torch.cuda.max_memory_allocated() / 1e6
    print("ref losses ", [round(x, 5) for x in ref_losses])
    print("our losses ", [round(x, 5) for x in losses])
    print("max loss diff", max(abs(a - b) for a, b in zip(ref_losses, losses)))
    print("peak VRAM MB", round(peak, 1), " timings", {k: round(v, 4) for k, v in tr.timings.items()})
    tr.sync_to_model()
    maxdiff = 0.0
    worst = None
    for (n, a), b in zip(tr.model.named_parameters(), ref.parameters()):
        d = (a.detach().cpu().float() - b.detach().cpu().float()).abs().max().item()
        if d > maxdiff:
            maxdiff, worst = d, n
    print("max param diff after steps", maxdiff, "at", worst)


if __name__ == "__main__":
    main()

