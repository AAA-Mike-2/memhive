"""Consolidated audit of MemHive's emotion and time (clock) modules.

Emotion  : memhive/emotion.py  (weight-space conditioning prototype, text model)
Time     : memhive/agency.py   (ClockStream, clock-driven GRU on synthetic HMM)
           memhive/clockdiag.py (C-metric calibration on controlled HMMs)

The audit answers two questions:
  1. Is the mechanism numerically/algebraically sound?
  2. Is it actually wired into the trained MemHive language model and usable
     for an external system / template?

Usage: python bench/audit_emotion_time.py --out results/emotion_time_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from memhive.model import ModelConfig, MemHiveLM, build_rope
from memhive.emotion import (EmotionWeightAdapter, apply_to_model, effective_forward,
                             forward_with_emotion)


def audit_emotion():
    out = {}
    torch.manual_seed(0)
    cfg = ModelConfig(vocab=256, d_model=64, n_layers=2, n_heads=4, d_ff=170, seq_len=32)
    model = MemHiveLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = EmotionWeightAdapter(cfg.d_model, cfg.d_ff, cfg.n_layers, 8, 4)
    cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
    mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf")).triu(1)
    idx = torch.randint(0, cfg.vocab, (2, cfg.seq_len))

    def base_logits():
        with torch.no_grad():
            h = model.tok_emb(idx)
            for layer in model.layers:
                h = layer(h, cos, sin, mask)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * model.norm_f.weight
            return model.head(h)

    with torch.no_grad():
        lg0 = base_logits()
        e0 = torch.zeros(8)
        lg_e0 = forward_with_emotion(model, adapter, idx, e0, cos, sin, mask)
        out["identity_max_logit_diff"] = float((lg_e0 - lg0).abs().max())
        e1, e2 = torch.randn(8) * 0.1, torch.randn(8) * 0.1
        d1, d2, d12 = adapter.deltas(e1), adapter.deltas(e2), adapter.deltas(e1 + e2)
        out["linearity_max_residual"] = float(max((d12[k] - d1[k] - d2[k]).abs().max() for k in d1))
        e = torch.randn(8) * 0.5
        lg_e = forward_with_emotion(model, adapter, idx, e, cos, sin, mask)
        out["causal_max_logit_diff"] = float((lg_e - lg0).abs().max())
        out["causal_mean_logit_diff"] = float((lg_e - lg0).abs().mean())

    # gradient path through e
    adapter.zero_grad()
    e = (torch.randn(8, requires_grad=True) * 0.1)
    lg = forward_with_emotion(model, adapter, idx, e, cos, sin, mask)
    loss = F.cross_entropy(lg.float().reshape(-1, cfg.vocab), idx.reshape(-1))
    g, = torch.autograd.grad(loss, [e])
    with torch.no_grad():
        eps = 1e-2
        d = torch.randn(8)
        lp = F.cross_entropy(forward_with_emotion(model, adapter, idx, e.detach() + eps * d, cos, sin, mask).float().reshape(-1, cfg.vocab), idx.reshape(-1))
        lm = F.cross_entropy(forward_with_emotion(model, adapter, idx, e.detach() - eps * d, cos, sin, mask).float().reshape(-1, cfg.vocab), idx.reshape(-1))
        actual = (lp - lm).item() / (2 * eps)
        pred = (g * d).sum().item()
        out["gradient_rel_err"] = abs(actual - pred) / max(abs(actual), 1e-12)

    # adapter parameter gradients (with base frozen)
    adapter.zero_grad()
    loss = F.cross_entropy(forward_with_emotion(model, adapter, idx, torch.randn(8) * 0.1, cos, sin, mask).float().reshape(-1, cfg.vocab), idx.reshape(-1))
    loss.backward()
    out["adapter_params"] = sum(1 for _ in adapter.parameters())
    out["adapter_params_with_grad"] = sum(1 for p in adapter.parameters() if p.grad is not None and p.grad.abs().sum() > 0)

    # API health: two advertised helpers are broken / stubs
    api = {}
    try:
        effective_forward(model, adapter, torch.zeros(8), cos, sin, mask)
        api["effective_forward"] = "ok"
    except Exception as ex:
        api["effective_forward"] = f"{type(ex).__name__}: {ex}"
    try:
        fn = apply_to_model(model, adapter, torch.zeros(8))
        fn(idx)
        api["apply_to_model"] = "ok"
    except Exception as ex:
        api["apply_to_model"] = f"{type(ex).__name__}: {ex}"
    out["api"] = api

    # integration check: is emotion wired into the trainer / model?
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    srcs = ["memhive/model.py", "memhive/engine.py", "bench/train_tinystories.py", "bench/sample_tinystories.py"]
    out["referenced_in"] = [s for s in srcs if "emotion" in open(os.path.join(root, s), encoding="utf-8").read()]
    return out


def audit_time(ckpt="results/ckpt_clock_agency.pt"):
    from memhive.agency import AgencyConfig, ClockStreamModel, ClockedHMM, clock_features, config_from_checkpoint
    out = {}
    t = torch.arange(8, dtype=torch.float32)
    f = clock_features(t[:, None], 4, 4)[:, 0, :]
    out["feature_shape"] = list(f.shape)
    out["period4_max_diff_sincos"] = float((f[:4, :8] - f[4:, :8]).abs().max())
    out["drift_per_4ticks"] = float(f[4, 8] - f[0, 8])

    if not os.path.exists(ckpt):
        out["checkpoint"] = "missing"
        return out
    ck = torch.load(ckpt, weights_only=False)
    m = ClockStreamModel(config_from_checkpoint(ck))
    m.load_state_dict(ck["state_dict"])
    m.eval()
    out["params"] = sum(p.numel() for p in m.parameters())
    out["use_clock"] = bool(m.cfg.use_clock)
    hmm = ClockedHMM()
    toks, z, t0 = hmm.sample(512, 32, seed=2000)
    x, y = toks[:, :-1], toks[:, 1:]

    def ce(ticks):
        with torch.no_grad():
            lg = m.forward_sequence(x, ticks, sample_action=False)["logits"]
            return float(F.cross_entropy(lg.reshape(-1, 32), y.reshape(-1)))

    base = t0.float()[:, None] + torch.arange(32)[None, :]
    out["ce_true"] = ce(base)
    out["ce_zeroed"] = ce(torch.zeros_like(base))
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(512, generator=g)
    out["ce_phase_perm"] = ce(base[perm])
    out["ce_plus1"] = ce(base + 1)
    out["ce_plus2"] = ce(base + 2)
    out["oracle_nll"] = float(hmm.nll(toks, t0))
    out["delta_zero_minus_true"] = out["ce_zeroed"] - out["ce_true"]

    # absolute-time extrapolation sweep (the drift term breaks periodicity)
    sweep = {}
    for off in [0, 100, 500, 1000, 2000, 3000, 5000, 8000, 10000, 20000, 50000]:
        sweep[str(off)] = ce(base + off)
    out["offset_sweep"] = sweep
    out["ce_wrapped_10000"] = ce(torch.remainder(base + 10000.0, 4.0))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/emotion_time_audit.json")
    ap.add_argument("--ckpt", default="results/ckpt_clock_agency.pt")
    args = ap.parse_args()
    res = {"emotion": audit_emotion(), "time": audit_time(args.ckpt)}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print("saved", args.out)


if __name__ == "__main__":
    main()
