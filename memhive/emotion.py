"""Weight-space emotion conditioning for a tiny Transformer.

Core idea ("Emotion-in-Weights"): a continuous multi-dimensional emotion vector
e in R^D does not only steer activations -- it *edits the model's weights*
before the forward pass:

    W_eff = W0 + DeltaW(e),      DeltaW(e) = sum_k e_k * A_k

with A_k a per-dimension weight delta (low-rank in the full design).  For a
first, auditable prototype we implement the exact rank-1-per-dimension form

    DeltaW_k = u_k v_k^T        (so sum_k e_k u_k v_k^T = U diag(e) V^T)

for the output projections (wo, w_down) of every layer, and evaluate a linear
mapping from a compact D-dimensional emotion space to the effective deltas.

We then verify the *causal chain* numerically:
  e -> DeltaW(e) -> forward logits -> loss change,
and check linearity / orthogonality properties that any honest "emotion in
weights" claim must satisfy.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ModelConfig, MemHiveLM


class EmotionWeightAdapter(nn.Module):
    """Learned low-rank weight deltas indexed by a D-dim emotion vector.

    For each target linear layer (out_features=o, in_features=i):
        W_eff = W0 + sum_{k=1..D} e_k * (B_k @ A_k)
    where B_k in R^{o x r}, A_k in R^{r x i} and r = rank.
    """

    def __init__(self, d_model: int, d_ff: int, n_layers: int, n_emotions: int = 8, rank: int = 4):
        super().__init__()
        self.n_layers = n_layers
        self.n_emotions = n_emotions
        self.rank = rank
        self.specs = [("wo", d_model, d_model), ("w_down", d_model, d_ff)]
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for l in range(n_layers):
            for name, o, i in self.specs:
                key = f"l{l}_{name}"
                self.A[key] = nn.Parameter(torch.randn(n_emotions, rank, i) * 0.02)
                self.B[key] = nn.Parameter(torch.randn(n_emotions, o, rank) * 0.02)

    def deltas(self, e: torch.Tensor) -> dict:
        """e: [D] or [D, B] -> dict key -> delta of shape [o, i] (or [B, o, i])."""
        out = {}
        for l in range(self.n_layers):
            for name, o, i in self.specs:
                key = f"l{l}_{name}"
                A, B = self.A[key], self.B[key]  # [D,r,i], [D,o,r]
                if e.dim() == 1:
                    delta = torch.einsum("k,kri,kor->oi", e, A, B)
                else:  # [D, B]
                    delta = torch.einsum("kb,kri,kor->boi", e, A, B)
                out[key] = delta
        return out

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def effective_forward(model: MemHiveLM, adapter: EmotionWeightAdapter, e: torch.Tensor,
                      cos, sin, mask) -> torch.Tensor:
    """Forward pass of model with W_eff = W0 + DeltaW(e)."""
    raise NotImplementedError


def apply_to_model(model: MemHiveLM, adapter: EmotionWeightAdapter, e: torch.Tensor):
    """Return a *new* functional copy of the model weights with deltas applied.

    Uses torch.func.functional_call on a state_dict so the base model is never
    mutated; cheap enough for small prototypes.
    """
    from torch.func import functional_call
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    deltas = adapter.deltas(e)
    for l, layer in enumerate(model.layers):
        for name, _o, _i in adapter.specs:
            sd[f"layers.{l}.{name}.weight"] = sd[f"layers.{l}.{name}.weight"] + deltas[f"l{l}_{name}"].to(sd[f"layers.{l}.{name}.weight"].dtype)
    return functional_call(model, sd)


def forward_with_emotion(model: MemHiveLM, adapter: EmotionWeightAdapter, idx: torch.Tensor,
                         e: torch.Tensor, cos, sin, mask):
    from torch.func import functional_call
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    deltas = adapter.deltas(e)
    for l in range(len(model.layers)):
        for name, _o, _i in adapter.specs:
            key = f"layers.{l}.{name}.weight"
            sd[key] = sd[key] + deltas[f"l{l}_{name}"].to(sd[key].dtype)
    h = F.embedding(idx, sd["tok_emb.weight"])
    for l, layer in enumerate(model.layers):
        # local functional call: temporarily swap weights by building dict subset
        sub = {k[len(f"layers.{l}."):]: v for k, v in sd.items() if k.startswith(f"layers.{l}.")}
        h = functional_call(layer, sub, (h, cos, sin, mask))
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * sd["norm_f.weight"]
    return F.linear(h, sd["head.weight"])
