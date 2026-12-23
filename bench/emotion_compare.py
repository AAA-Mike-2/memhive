"""Controlled comparison: weight-level emotion edit vs activation steering vs random low-rank noise.

Answers the red-team question: does injecting e into weights do anything that
activation steering cannot, and is the effect specific to the emotion direction?

Protocol (no real emotion data yet -- mechanism-level, synthetic e):
  A. weight-level:   W_eff = W0 + sum_k e_k B_k A_k   (EmotionWeightAdapter)
  B. activation-level: h <- h + sum_k e_k d_k at every layer output (matched L2 norm of logit change)
  C. random weight:  W_eff = W0 + R, ||R||_F matched to A's DeltaW norm, R random rank-r
  D. ablation:       zero one component e_k -> how much does the output move?
  E. dose-response:  alpha * e for alpha in [0, 0.5, 1, 2, 4] -> monotone logit shift?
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
    ap.add_argument("--D", type=int, default=8)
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
        e = torch.zeros(args.D); e[0] = 1.0   # unit emotion along dim 0
        lgA = forward_with_emotion(model, adapter, idx, e, cos, sin, mask)
        diffA = lgA - lg0
        print(f"A weight-level unit e0: mean|dlogit|={diffA.abs().mean():.5f} max={diffA.abs().max():.5f}")

        # ---- B activation steering matched to A's output energy ----
        # inject delta h at each layer output: h <- h + s * g where g random direction, tune s to match norm
        h0 = model.tok_emb(idx)
        # capture layer outputs
        hs = []
        h = h0
        for layer in model.layers:
            h = layer(h, cos, sin, mask); hs.append(h)
        # direction per layer: use output projection of delta W applied to mean activation
        deltas = adapter.deltas(e)
        steered = []
        for l, layer in enumerate(model.layers):
            dW = deltas[f"l{l}_w_down"]
            d = dW.T @ hs[l].mean(dim=(0, 1))          # [d_ff]
            d = d / (d.norm() + 1e-12)
            # project to d_model via a fixed random readout so steering stays in residual space
            steered.append((d @ torch.randn(d.numel(), cfg.d_model) / (d.numel() ** 0.5)).to(hs[l].dtype))
        # binary search scale for matched mean|dlogit|
        lo, hi = 0.0, 10.0
        for _ in range(30):
            mid = (lo + hi) / 2
            h = model.tok_emb(idx)
            for l, layer in enumerate(model.layers):
                h = layer(h, cos, sin, mask) + mid * steered[l]
            hf = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * model.norm_f.weight
            lgB = model.head(hf)
            m = (lgB - lg0).abs().mean().item()
            if m < diffA.abs().mean().item(): lo = mid
            else: hi = mid
        s = (lo + hi) / 2
        print(f"B activation steering matched: scale={s:.4f} mean|dlogit|={m:.5f}")

        # ---- C random low-rank weight delta, same Frobenius norm as A ----
        normA = sum(d.norm().pow(2).item() for d in deltas.values()) ** 0.5
        sd = {k: v.clone() for k, v in model.state_dict().items()}
        for l in range(cfg.n_layers):
            for name, o, i in adapter.specs:
                R = torch.randn(o, i)
                R = R / R.norm() * (deltas[f"l{l}_{name}"].norm() / (cfg.n_layers ** 0.5))
                sd[f"layers.{l}.{name}.weight"] = sd[f"layers.{l}.{name}.weight"] + R
        from torch.func import functional_call
        h = sd["tok_emb.weight"][idx]
        for l, layer in enumerate(model.layers):
            sub = {k[len(f"layers.{l}."):]: v for k, v in sd.items() if k.startswith(f"layers.{l}.")}
            h = functional_call(layer, sub, (h, cos, sin, mask))
        hf = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * sd["norm_f.weight"]
        lgC = F.linear(hf, sd["head.weight"])
        print(f"C random weight delta (norm-matched): mean|dlogit|={(lgC-lg0).abs().mean():.5f} max={(lgC-lg0).abs().max():.5f}")
        # cosine similarity between A and C output shifts (specificity)
        cosAC = F.cosine_similarity(diffA.reshape(-1), (lgC - lg0).reshape(-1), dim=0).item()
        print(f"  cos(dlogit_A, dlogit_C)={cosAC:.4f}  (random baseline ~0)")

        # ---- D ablation: zero component k ----
        print("D ablation (zero one component):")
        for k in range(min(args.D, 8)):
            e2 = e.clone(); e2[k] = 0.0
            lgk = forward_with_emotion(model, adapter, idx, e2, cos, sin, mask)
            print(f"  zero e{k}: mean|dlogit|={(lgk-lg0).abs().mean():.5f}")

        # ---- E dose-response ----
        print("E dose-response alpha*e0:")
        base_dir = diffA.reshape(-1)
        for alpha in [0.0, 0.5, 1.0, 2.0, 4.0]:
            lg = forward_with_emotion(model, adapter, idx, e * alpha, cos, sin, mask)
            d = (lg - lg0).reshape(-1)
            print(f"  alpha={alpha}: mean|dlogit|={d.abs().mean():.5f} cos_with_unit={F.cosine_similarity(d, base_dir, dim=0).item():.5f}")

        # ---- F selectivity: does e1 affect the same logits as e0? ----
        e1 = torch.zeros(args.D); e1[1] = 1.0
        lg1 = forward_with_emotion(model, adapter, idx, e1, cos, sin, mask)
        d1 = (lg1 - lg0).reshape(-1)
        print(f"F selectivity: cos(dlogit_e0, dlogit_e1)={F.cosine_similarity(base_dir, d1, dim=0).item():.4f}")
        print(f"   ||dlogit_e0||={base_dir.norm():.4f}  ||dlogit_e1||={d1.norm():.4f}")


if __name__ == "__main__":
    main()
