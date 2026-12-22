"""Compact GPT-like language model whose layers can be trained one at a time.

The model is deliberately small in code but Transformer-shaped: RMSNorm, RoPE,
causal self-attention, SwiGLU MLP.  A layer's parameters live in *host* memory
as fp32; a forward/backward pass can be executed for a single layer on the GPU
with a *stateless* autograd graph that is thrown away afterwards.

This is the "stateless layer template" idea used by memory-centric trainers:
no persistent autograd graph, no GPU-resident optimizer state.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab: int = 64
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 688
    seq_len: int = 128

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def build_rope(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # [T, hd/2]
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, hd]"""
    x1, x2 = x[..., ::2], x[..., 1::2]
    c = cos[None, None, :, :]
    s = sin[None, None, :, :]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    out = torch.empty_like(x)
    out[..., ::2] = o1
    out[..., 1::2] = o2
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class TransformerLayer(nn.Module):
    """One pre-norm decoder block with RoPE + SwiGLU."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.norm1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d)
        self.w_gate = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(d, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, d, bias=False)
        nn.init.normal_(self.wq.weight, std=0.02)
        nn.init.normal_(self.wk.weight, std=0.02)
        nn.init.normal_(self.wv.weight, std=0.02)
        nn.init.normal_(self.wo.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
        nn.init.normal_(self.w_gate.weight, std=0.02)
        nn.init.normal_(self.w_up.weight, std=0.02)
        nn.init.normal_(self.w_down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def forward(self, x, cos, sin, mask):
        B, T, D = x.shape
        H, hd = self.cfg.n_heads, self.cfg.head_dim
        h = self.norm1(x)
        q = self.wq(h).view(B, T, H, hd).transpose(1, 2)
        k = self.wk(h).view(B, T, H, hd).transpose(1, 2)
        v = self.wv(h).view(B, T, H, hd).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(hd)
        att = att + mask
        att = F.softmax(att, dim=-1)
        a = att @ v
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(a)
        h = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        return x

    def param_names(self):
        return [n for n, _ in self.named_parameters()]


class MemHiveLM(nn.Module):
    """Embedding + N layers + final norm + untied LM head, layer-addressable."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab, cfg.d_model)
        self.layers = nn.ModuleList([TransformerLayer(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def mask(self, T, device):
        return torch.full((T, T), float("-inf"), device=device).triu(1)

    def forward(self, idx, only_layer: int | None = None, start_layer: int = 0):
        """If only_layer is given, run only that layer on hidden states x."""
        raise NotImplementedError

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def count_params_per_part(model: MemHiveLM) -> dict[str, int]:
    out = {
        "tok_emb": model.tok_emb.weight.numel(),
        "head": sum(p.numel() for p in model.head.parameters()),
        "norm_f": sum(p.numel() for p in model.norm_f.parameters()),
        "per_layer": sum(p.numel() for p in model.layers[0].parameters()),
    }
    return out
