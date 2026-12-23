"""Numerical validation of weight-space emotion conditioning.

Checks:
  1. e = 0 reproduces the base model's logits exactly.
  2. DeltaW(e) is linear in e and DeltaW(0) = 0.
  3. Changing e changes logits and loss (the causal chain e -> weights -> output).
  4. First-order (linearised) prediction of the loss change matches the actual
     change for small e, confirming the gradient path is real.
  5. Parameter / VRAM budget of the adapter for several model sizes.
"""
from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from memhive.model import ModelConfig, MemHiveLM, build_rope
from memhive.emotion import EmotionWeightAdapter, forward_with_emotion


def base_logits(model, idx, cos, sin, mask):
    with torch.no_grad():
        h = model.tok_emb(idx)
        for layer in model.layers:
            h = layer(h, cos, sin, mask)
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * model.norm_f.weight
        return model.head(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--D", type=int, default=8, help="emotion dimensions")
    ap.add_argument("--rank", type=int, default=4)
    args = ap.parse_args()
    torch.manual_seed(0)
    cfg = ModelConfig(vocab=args.vocab, d_model=args.d, n_layers=args.layers, n_heads=args.heads,
                      d_ff=int(args.d * 8 / 3), seq_len=args.seq)
    model = MemHiveLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    adapter = EmotionWeightAdapter(cfg.d_model, cfg.d_ff, cfg.n_layers, args.D, args.rank)
    cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
    mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf")).triu(1)
    idx = torch.randint(0, cfg.vocab, (2, cfg.seq_len))

    with torch.no_grad():
        lg0 = base_logits(model, idx, cos, sin, mask)
        # 1. e=0 identity
        e0 = torch.zeros(args.D)
        lg_e0 = forward_with_emotion(model, adapter, idx, e0, cos, sin, mask)
        print(f"[1] e=0 identity: max|logit diff| = {(lg_e0 - lg0).abs().max().item():.3e}")

        # 2. linearity of deltas
        e1 = torch.randn(args.D) * 0.1
        e2 = torch.randn(args.D) * 0.1
        d1, d2, d12 = adapter.deltas(e1), adapter.deltas(e2), adapter.deltas(e1 + e2)
        lin = max((d12[k] - d1[k] - d2[k]).abs().max().item() for k in d1)
        print(f"[2] DeltaW linearity: max residual = {lin:.3e}")

        # 3. changing e changes logits
        e = torch.randn(args.D) * 0.5
        lg_e = forward_with_emotion(model, adapter, idx, e, cos, sin, mask)
        print(f"[3] e -> logits: max|diff| = {(lg_e - lg0).abs().max().item():.4f}, "
              f"mean|diff| = {(lg_e - lg0).abs().mean().item():.4f}")

    # 4. gradient path + first-order agreement
    adapter.zero_grad()
    e = torch.randn(args.D, requires_grad=True) * 0.1
    lg = forward_with_emotion(model, adapter, idx, e, cos, sin, mask)
    loss = F.cross_entropy(lg.float().reshape(-1, cfg.vocab), idx.reshape(-1))
    g, = torch.autograd.grad(loss, [e])
    with torch.no_grad():
        eps = 1e-2
        d = torch.randn(args.D)
        l_plus = F.cross_entropy(forward_with_emotion(model, adapter, idx, e.detach() + eps * d, cos, sin, mask).float().reshape(-1, cfg.vocab), idx.reshape(-1))
        l_minus = F.cross_entropy(forward_with_emotion(model, adapter, idx, e.detach() - eps * d, cos, sin, mask).float().reshape(-1, cfg.vocab), idx.reshape(-1))
        actual = (l_plus - l_minus).item() / (2 * eps)
        pred = (g * d).sum().item()
        print(f"[4] directional derivative: actual={actual:.6f} linear_pred={pred:.6f} rel_err={abs(actual-pred)/max(abs(actual),1e-12):.2%}")

    # 5. budgets
    print(f"\n[5] adapter params: {adapter.n_params():,}  (base model {model.n_params():,})")
    print(f"    fp32 bytes: {adapter.n_params()*4/1e6:.2f} MB ; bf16: {adapter.n_params()*2/1e6:.2f} MB")
    print("\n    size        base_params   adapter_params   adapter_MB(fp32)  adapter/base")
    for d, L in [(256, 4), (512, 8), (768, 12), (1024, 24)]:
        c = ModelConfig(vocab=32000, d_model=d, n_layers=L, n_heads=8, d_ff=int(d * 8 / 3), seq_len=512)
        m = MemHiveLM(c)
        a = EmotionWeightAdapter(d, c.d_ff, L, args.D, args.rank)
        print(f"    d={d:<4d} L={L:<3d}  {m.n_params()/1e6:9.1f}M  {a.n_params()/1e6:12.2f}M  {a.n_params()*4/1e6:14.1f}  {a.n_params()/m.n_params():.4f}")


if __name__ == "__main__":
    main()
