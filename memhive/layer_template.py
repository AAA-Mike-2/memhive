"""Stateless layer template: forward-with-context and manual backward.

The MemHive engine computes each decoder layer with a throw-away autograd
graph (``torch.autograd.grad``).  This module replaces that graph with plain
tensor ops for the backward pass: one forward pass that keeps the few
intermediates needed for backprop, then a hand-written backward.  No autograd
graph is built, so the per-layer cost is just the kernels themselves and the
template can be replayed for any layer by binding new weights/activations.

Parity vs ``autograd.grad`` in bf16: relative L2 error ~1e-3..6e-3 per tensor
(bf16 accumulation order), speed 1.3-1.9x per layer on RTX 5060 Laptop 8GB.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .model import ModelConfig, apply_rope


def rope_backward(dout: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Backward of apply_rope(x, cos, sin) == apply_rope(dout, cos, -sin)."""
    return apply_rope(dout, cos, -sin)


def rmsnorm_backward(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6):
    s = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    dw = (dy * x * s).reshape(-1, x.shape[-1]).sum(0)
    dyw = dy * w
    dx = dyw * s - x * (s ** 3) * (dyw * x).mean(-1, keepdim=True)
    return dx, dw


def layer_forward_ctx(x, w, cfg: ModelConfig, cos, sin, mask):
    """Forward pass that also returns the intermediates needed by layer_backward."""
    B, T, D = x.shape
    H, hd = cfg.n_heads, cfg.head_dim
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
    q = F.linear(h, w["wq.weight"]).view(B, T, H, hd).transpose(1, 2)
    k = F.linear(h, w["wk.weight"]).view(B, T, H, hd).transpose(1, 2)
    v = F.linear(h, w["wv.weight"]).view(B, T, H, hd).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    att = (q @ k.transpose(-2, -1)) * (1.0 / (hd ** 0.5)) + mask
    P = F.softmax(att, dim=-1)
    a = (P @ v).transpose(1, 2).contiguous().view(B, T, D)
    x1 = x + F.linear(a, w["wo.weight"])
    h2 = x1 * torch.rsqrt(x1.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
    gate = F.linear(h2, w["w_gate.weight"])
    up = F.linear(h2, w["w_up.weight"])
    sil = F.silu(gate)
    g = sil * up
    x2 = x1 + F.linear(g, w["w_down.weight"])
    return x2, (h, q, k, v, P, a, x1, h2, gate, sil, up, g, cos, sin)


def layer_backward(dx2, x, w, ctx, cfg: ModelConfig):
    """Hand-written backward of the decoder layer.

    Returns ``(dx, grads)`` where ``grads`` maps parameter names (same order as
    ``layer_param_shapes``) to bf16 gradients.
    """
    H, hd, D = cfg.n_heads, cfg.head_dim, cfg.d_model
    B, T, _ = x.shape
    h, q, k, v, P, a, x1, h2, gate, sil, up, g, cos, sin = ctx
    grads = {}

    # MLP block: x2 = x1 + g @ Wd^T, g = sil * up, sil = silu(gate)
    grads["w_down.weight"] = dx2.reshape(-1, D).t() @ g.reshape(-1, g.shape[-1])
    dg = dx2 @ w["w_down.weight"]
    dup = dg * sil
    sig = torch.sigmoid(gate)
    dsilu = sig * (1.0 + gate * (1.0 - sig))
    dgate = dg * up * dsilu
    grads["w_gate.weight"] = dgate.reshape(-1, dgate.shape[-1]).t() @ h2.reshape(-1, D)
    grads["w_up.weight"] = dup.reshape(-1, dup.shape[-1]).t() @ h2.reshape(-1, D)
    dh2 = dgate @ w["w_gate.weight"] + dup @ w["w_up.weight"]
    dx1_norm, grads["norm2.weight"] = rmsnorm_backward(dh2, x1, w["norm2.weight"])
    dx1 = dx2 + dx1_norm

    # Attention block: x1 = x + a @ Wo^T
    grads["wo.weight"] = dx1.reshape(-1, D).t() @ a.reshape(-1, D)
    da = (dx1 @ w["wo.weight"]).view(B, T, H, hd).transpose(1, 2)
    dP = da @ v.transpose(-2, -1)
    dv = P.transpose(-2, -1) @ da
    datt = P * (dP - (dP * P).sum(-1, keepdim=True))
    scale = 1.0 / (hd ** 0.5)
    dq = (datt @ k) * scale
    dk = (datt.transpose(-2, -1) @ q) * scale
    dq = rope_backward(dq, cos, sin).transpose(1, 2).contiguous().view(B, T, D)
    dk = rope_backward(dk, cos, sin).transpose(1, 2).contiguous().view(B, T, D)
    dv = dv.transpose(1, 2).contiguous().view(B, T, D)
    hf = h.reshape(-1, D)
    grads["wq.weight"] = dq.reshape(-1, D).t() @ hf
    grads["wk.weight"] = dk.reshape(-1, D).t() @ hf
    grads["wv.weight"] = dv.reshape(-1, D).t() @ hf
    dh = dq @ w["wq.weight"] + dk @ w["wk.weight"] + dv @ w["wv.weight"]
    dx_norm, grads["norm1.weight"] = rmsnorm_backward(dh, x, w["norm1.weight"])
    dx = dx1 + dx_norm
    return dx, grads
