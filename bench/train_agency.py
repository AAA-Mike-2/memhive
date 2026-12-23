"""Train the clock-driven autonomous stream on the controlled ClockedHMM testbed.

Objective (no external reward, no human text):
    L = CE(logits_t, x_{t+1})                      # world-model / next-token
      + lambda_drive * MSE(pred_t, h_{t+1})        # forward model learns dynamics
      - lambda_act * logp(a_t) * (r_t - mean(r))   # REINFORCE on intrinsic reward
        where r_t = -||h_{t+1} - pred(h_t, a_t)||^2 / d

Ablations (flags): --no_clock (clock features zeroed), --no_agency (no action
head / drive head), --no_reinforce (policy gradient term off).

Usage:
  python bench/train_agency.py --steps 600 --out results/agency_clock_agency.json
  python bench/train_agency.py --steps 600 --no_clock --out results/agency_no_clock.json
  python bench/train_agency.py --steps 600 --no_agency --out results/agency_no_agency.json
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
from memhive.agency import (AgencyConfig, ClockStreamModel, ClockedHMM,
                            HostMasterTrainer, stream_metrics)


def build_data(hmm: ClockedHMM, n_seq: int, T: int, seed: int):
    tokens, _, t0 = hmm.sample(n_seq, T, seed=seed)  # [N, T+1], t0 [N]
    x_in = tokens[:, :-1].contiguous()
    targets = tokens[:, 1:].contiguous()
    return x_in, targets, t0


def evaluate(model: ClockStreamModel, hmm: ClockedHMM, x_val, y_val, t0_val, device,
             period: int, seed_token: int, n_stream_ticks: int = 400):
    model.eval()
    with torch.no_grad():
        T = x_val.shape[1]
        ticks = (t0_val.to(device)[:, None].float() + torch.arange(T, device=device, dtype=torch.float32)[None, :])
        out = model.forward_sequence(x_val.to(device), ticks, sample_action=False)
        ce = F.cross_entropy(out["logits"].reshape(-1, model.cfg.vocab), y_val.to(device).reshape(-1)).item()
        # clock ablation at test time: same weights, clock input zeroed
        out0 = model.forward_sequence(x_val.to(device), torch.zeros_like(ticks), sample_action=False)
        ce_noclock = F.cross_entropy(out0["logits"].reshape(-1, model.cfg.vocab), y_val.to(device).reshape(-1)).item()
        # absolute-tick extrapolation probe: same phase, unseen absolute offsets
        offsets = {}
        for off in (1000, 5000, 8000, 10000, 20000):
            o = model.forward_sequence(x_val.to(device), ticks + off, sample_action=False)
            offsets[str(off)] = F.cross_entropy(o["logits"].reshape(-1, model.cfg.vocab), y_val.to(device).reshape(-1)).item()
        drive_mse = F.mse_loss(out["preds"], out["h"].detach()).item()
        acc = (out["logits"].argmax(-1) == y_val.to(device)).float().mean().item()
        act_ent = float(torch.distributions.Categorical(logits=model.action_head(out["h"][:, 0])).entropy().mean())
    res = {"val_ce": ce, "val_ppl": float(torch.exp(torch.tensor(ce))), "val_acc": acc,
           "val_ce_clock_zeroed": ce_noclock,
           "val_ppl_clock_zeroed": float(torch.exp(torch.tensor(ce_noclock))),
           "val_ce_offset_sweep": offsets,
           "drive_mse": drive_mse, "action_entropy_bits": act_ent}
    for mode in ("policy", "greedy", "random", "zero"):
        s = model.run_stream(seed_token, n_stream_ticks, 0, device=device, action_mode=mode, greedy=False)
        m = stream_metrics(s["tokens"], period)
        m["action_entropy_bits"] = float(
            -((torch.bincount(s["actions"], minlength=model.cfg.n_actions).float() / len(s["actions"]) + 1e-12) *
              torch.log2(torch.bincount(s["actions"], minlength=model.cfg.n_actions).float() / len(s["actions"]) + 1e-12)).sum())
        m["mean_intrinsic_reward"] = float(s["rewards"].mean())
        m["state_norm"] = float(s["states"].norm(dim=-1).mean())
        res[f"stream_{mode}"] = m
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--d_model", type=int, default=96)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--n_actions", type=int, default=4)
    ap.add_argument("--period", type=int, default=4)
    ap.add_argument("--n_states", type=int, default=8)
    ap.add_argument("--vocab", type=int, default=32)
    ap.add_argument("--n_train", type=int, default=4096)
    ap.add_argument("--n_val", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no_clock", action="store_true")
    ap.add_argument("--no_agency", action="store_true")
    ap.add_argument("--no_reinforce", action="store_true")
    ap.add_argument("--clock_drift", action="store_true", help="use the legacy unbounded ticks/1000 drift feature")
    ap.add_argument("--lambda_drive", type=float, default=1.0)
    ap.add_argument("--lambda_act", type=float, default=0.02)
    ap.add_argument("--lambda_ent", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--save_ckpt", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    hmm = ClockedHMM(vocab=args.vocab, n_states=args.n_states, period=args.period)
    x_tr, y_tr, t0_tr = build_data(hmm, args.n_train, args.seq, seed=1000 + args.seed)
    x_val, y_val, t0_val = build_data(hmm, args.n_val, args.seq, seed=2000 + args.seed)

    cfg = AgencyConfig(vocab=args.vocab, d_model=args.d_model, n_layers=args.layers,
                       n_actions=args.n_actions, clock_period=args.period, seq_len=args.seq,
                       use_clock=not args.no_clock, use_agency=not args.no_agency,
                       clock_drift=args.clock_drift)
    model = ClockStreamModel(cfg).to(device)
    trainer = HostMasterTrainer(model, lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[cfg] params={n_params} device={device} clock={cfg.use_clock} agency={cfg.use_agency} "
          f"reinforce={not args.no_reinforce} steps={args.steps} batch={args.batch} T={args.seq}")
    print(f"[hmm] entropy_rate={hmm.entropy_rate():.4f} bits/token (uniform=log2(V)={torch.log2(torch.tensor(float(args.vocab))).item():.4f})")

    t0 = time.time()
    history = []
    model.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, args.n_train, (args.batch,))
        xb, yb, t0b = x_tr[idx].to(device), y_tr[idx].to(device), t0_tr[idx].to(device)
        ticks = t0b.float()[:, None] + torch.arange(args.seq, device=device, dtype=torch.float32)[None, :]
        trainer.zero_grad()
        out = model.forward_sequence(xb, ticks, sample_action=True)
        ce = F.cross_entropy(out["logits"].reshape(-1, cfg.vocab), yb.reshape(-1))
        if cfg.use_agency:
            drive = F.mse_loss(out["preds"], out["h"].detach())
        else:
            drive = torch.tensor(0.0, device=device)
        if cfg.use_agency and not args.no_reinforce:
            rew = out["rewards"]                      # [B, T], detached (computed from detached h)
            adv = rew - rew.mean(dim=0, keepdim=True)
            pg = -(out["logp"] * adv).mean()
        else:
            pg = torch.tensor(0.0, device=device)
        ent_bonus = out["entropy"].mean() if (cfg.use_agency and not args.no_reinforce) else torch.tensor(0.0, device=device)
        loss = ce + args.lambda_drive * drive + args.lambda_act * pg - args.lambda_ent * ent_bonus
        loss.backward()
        trainer.accumulate()
        trainer.adamw_step(grad_clip=args.grad_clip)
        if step % max(1, args.steps // 10) == 0 or step == 1:
            history.append({"step": step, "ce": float(ce.item()), "drive_mse": float(drive.item()),
                            "pg": float(pg.item()), "total": float(loss.item()),
                            "action_entropy_bits": float(out["entropy"].mean().item()) if cfg.use_agency else 0.0})
            print(f"step {step:4d} ce={float(ce):.4f} drive={float(drive):.4f} pg={float(pg):+.4f} "
                  f"ent={float(out['entropy'].mean()) if cfg.use_agency else 0:.3f} elapsed={time.time()-t0:.1f}s")

    train_s = time.time() - t0
    eval_res = evaluate(model, hmm, x_val, y_val, t0_val, device, args.period,
                        seed_token=int(x_tr[0, 0].item()))
    eval_res["hmm_oracle_nll_same_eval"] = hmm.nll(torch.cat([x_val[:, :1], y_val], 1), t0_val)
    res = {
        "args": vars(args),
        "n_params": n_params,
        "host_master_bytes": trainer.host_param_bytes(),
        "train_seconds": train_s,
        "hmm_entropy_rate_bits": hmm.entropy_rate(),
        "uniform_bits": float(torch.log2(torch.tensor(float(args.vocab)))),
        "history": history,
        "eval": eval_res,
        "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0,
    }
    print("[eval]", json.dumps(eval_res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print("wrote", args.out)
    if args.save_ckpt:
        os.makedirs(os.path.dirname(args.save_ckpt) or ".", exist_ok=True)
        torch.save({"cfg": cfg.__dict__, "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, args.save_ckpt)
        print("saved", args.save_ckpt)


if __name__ == "__main__":
    main()
