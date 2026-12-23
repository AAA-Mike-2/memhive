"""Calibrate the clock-conditioning metric C = CE(no clock) - CE(true clock).

Runs a small ClockStream model (d=64, 1 layer, 800 steps) on three testbeds
whose clock->label mutual information is known by construction:
  - independent : clock carries 0 bits about the next token
  - partial1bit : clock carries 1 bit (low phase bit only)
  - full        : clock determines the transition shift (full phase)
and reports C on a held-out split, plus the HMM oracle CE as a sanity anchor.

Usage: python bench/calibrate_clock.py [--steps 800]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.agency import AgencyConfig, ClockStreamModel, HostMasterTrainer
from memhive.clockdiag import ClockedHMMControlled, clock_conditioning_ce, data_from_testbed


def run_one(mode: str, args, device):
    torch.manual_seed(args.seed)
    tb = ClockedHMMControlled(vocab=args.vocab, n_states=args.n_states, period=args.period,
                              mode=mode, seed=args.seed + 17)
    x_tr, y_tr, t0_tr = data_from_testbed(tb, args.n_train, args.seq, seed=1000 + args.seed)
    x_val, y_val, t0_val = data_from_testbed(tb, args.n_val, args.seq, seed=2000 + args.seed)
    cfg = AgencyConfig(vocab=args.vocab, d_model=args.d_model, n_layers=1,
                       clock_period=args.period, seq_len=args.seq)
    model = ClockStreamModel(cfg).to(device)
    trainer = HostMasterTrainer(model, lr=args.lr)
    t_start = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, args.n_train, (args.batch,))
        xb = x_tr[idx].to(device)
        yb = y_tr[idx].to(device)
        ticks = t0_tr[idx].float().to(device)[:, None] + torch.arange(args.seq, device=device, dtype=torch.float32)[None, :]
        trainer.zero_grad()
        out = model.forward_sequence(xb, ticks, sample_action=True)
        ce = F.cross_entropy(out["logits"].reshape(-1, cfg.vocab), yb.reshape(-1))
        drive = F.mse_loss(out["preds"], out["h"].detach())
        rew = out["rewards"]
        adv = rew - rew.mean(dim=0, keepdim=True)
        pg = -(out["logp"] * adv).mean()
        loss = ce + 1.0 * drive + 0.02 * pg - 0.01 * out["entropy"].mean()
        loss.backward()
        trainer.accumulate()
        trainer.adamw_step(grad_clip=1.0)
    train_s = time.time() - t_start
    ticks_val = t0_val.float()[:, None] + torch.arange(args.seq, dtype=torch.float32)[None, :]
    metrics = clock_conditioning_ce(model, x_val, y_val, ticks_val, device)
    metrics["mode"] = mode
    metrics["steps"] = args.steps
    metrics["train_seconds"] = train_s
    metrics["n_params"] = sum(p.numel() for p in model.parameters())
    # exact information anchor: oracle NLL with clock vs marginalising the clock
    toks_val = torch.cat([x_val[:, :1], y_val], 1)
    nll_c, nll_m = tb.oracle_nlls(toks_val, t0_val)
    metrics["oracle_nll_clock"] = nll_c
    metrics["oracle_nll_marg"] = nll_m
    metrics["oracle_mi_nats"] = nll_m - nll_c
    metrics["C_over_mi"] = metrics["C"] / max(metrics["oracle_mi_nats"], 1e-9)
    print(f"[{mode:11s}] CE_true={metrics['ce_true']:.4f} CE_zero={metrics['ce_zero']:.4f} "
          f"C={metrics['C']:+.4f} C_perm={metrics['C_perm']:+.4f} C_marg={metrics['C_marg']:+.4f} "
          f"MI={metrics['oracle_mi_nats']:.4f} C/MI={metrics['C_over_mi']:.3f} train={train_s:.1f}s", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d_model", type=int, default=64)
    ap.add_argument("--n_states", type=int, default=8)
    ap.add_argument("--period", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=32)
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--n_val", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", default="independent,partial1bit,full")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/clock_calibration.json")
    args = ap.parse_args()
    device = torch.device(args.device)
    res = {"args": vars(args), "runs": {}}
    for mode in args.modes.split(","):
        res["runs"][mode] = run_one(mode.strip(), args, device)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("saved", args.out)


if __name__ == "__main__":
    main()
