"""Capacity planner for MemHive: turn real hardware numbers into a training plan.

Inputs are *measured* / user-given resources:
  - RAM budget for training state (bytes)
  - VRAM budget (bytes)
  - disk volumes used for training (E:, F:) and their free space; C: is never written
  - optional data volume (D:)

The planner answers three questions:
  1. For a given model shape (d, layers, heads, vocab, ff), where does every
     training state tensor live (VRAM / RAM / SSD) and does it fit?
  2. What is the largest model (by parameter count) that fits the RAM budget
     under a chosen optimizer placement and EMA setting?
  3. On the E+F training disks, how should the 400 GB be split between
     optimizer state, rolling checkpoints, tokenized corpus and headroom?

All byte counts are explicit; no hidden 16-bytes-per-param assumptions.  The
default per-param coefficients come from `results/capacity_calibration.json`
on this machine (RTX 5060 Laptop 8GB, 32GB RAM, 32 logical CPUs) and from
`results/disk_bw_EF.json`.

Usage:
  python -m memhive.planner --json results/capacity_plan_EF.json
  python -m memhive.planner --d 384 --layers 8 --heads 6 --ff 1024 --vocab 4096
"""
from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

GIB = 1 << 30
MIB = 1 << 20

# Per-parameter bytes by state tensor (fp32 master weights, fp32 grads,
# fp32 Adam m/v, fp32 EMA shadow).  These are the *allocation* sizes; the
# measured RSS per parameter is higher because of allocator overhead and
# transient working copies, which is captured in the safety margin below.
BYTES = {
    "master_fp32": 4,
    "grad_fp32": 4,
    "adam_m_fp32": 4,
    "adam_v_fp32": 4,
    "ema_fp32": 4,
    "adam_m_int8": 1,
    "adam_v_int8": 1,
    "bf16": 2,
}

# Measured disk bandwidth on this machine (E/F, results/disk_bw_EF.json):
# sequential write ~0.63-1.5 GB/s, read ~4 GB/s.  Used only for bottleneck
# estimates, not for feasibility.
DISK_WRITE_GBPS = 1.0
DISK_READ_GBPS = 3.5
PCIE_GBPS = 10.0  # PCIe 4.0 x8 laptop class, conservative
HBM_TBPS = 0.5


@dataclass
class Hardware:
    ram_total_gb: float = 31.1
    ram_available_gb: float = 20.0
    ram_safety: float = 0.85          # fraction of available RAM the planner may use
    vram_total_mb: float = 8151.0
    vram_available_mb: float = 6500.0  # leave headroom for CUDA context / display
    disk_train_gb: float = 400.0       # E: + F: total usable for training
    disk_data_gb: float = 160.0        # D: free for datasets / tokens / artifacts
    c_disk_writes: bool = False


@dataclass
class ModelShape:
    vocab: int = 4096
    d_model: int = 384
    n_layers: int = 8
    n_heads: int = 6
    d_ff: int = 1024
    seq_len: int = 256
    batch: int = 32
    tied_embedding: bool = False

    def params(self) -> Dict[str, int]:
        d, ff, V = self.d_model, self.d_ff, self.vocab
        per_layer = 4 * d * d + 3 * d * ff + 2 * d  # qkvo + gate/up/down + 2 norms
        emb = V * d
        head = 0 if self.tied_embedding else V * d
        normf = d
        return {"emb": emb, "head": head, "normf": normf,
                "per_layer": per_layer, "layers": self.n_layers * per_layer,
                "total": emb + head + normf + self.n_layers * per_layer}

    def layer_bf16_bytes(self) -> int:
        return self.params()["per_layer"] * BYTES["bf16"]

    def activation_bytes(self, dtype_bytes: int = 2) -> int:
        """Rough transient working set of one layer's forward+backward on GPU."""
        B, T, d, ff = self.batch, self.seq_len, self.d_model, self.d_ff
        # hidden states (fwd + bwd), qkv/attn/attn_out, swiglu intermediates
        return dtype_bytes * (8 * B * T * d + 3 * B * T * ff + 4 * B * self.n_heads * T * T)


@dataclass
class Placement:
    name: str
    ram_gb: float
    disk_gb: float
    vram_mb: float
    feasible: bool
    reason: str = ""


@dataclass
class CapacityPlan:
    hw: Hardware
    shape: ModelShape
    params: Dict[str, int]
    states: Dict[str, Dict[str, float]]   # tensor -> {ram_gb, disk_gb, vram_mb, bytes_per_param}
    vram_estimate_mb: float
    ram_estimate_gb: float
    disk_estimate_gb: float
    feasible: bool
    reason: str
    bottleneck: str
    disk_split_gb: Dict[str, float] = field(default_factory=dict)
    frontier: List[Dict[str, float]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _placement(name: str, hw: Hardware, params: int, ram_bytes_per_param: int,
               disk_bytes_per_param: int, ema: bool, vram_mb: float) -> Placement:
    """Compute one placement option's RAM / disk / VRAM footprint."""
    n = params
    ram_b = n * ram_bytes_per_param + (n * BYTES["ema_fp32"] if ema else 0)
    disk_b = n * disk_bytes_per_param
    ram_budget = hw.ram_available_gb * hw.ram_safety * GIB
    ok = ram_b <= ram_budget and disk_b <= hw.disk_train_gb * GIB and vram_mb <= hw.vram_available_mb
    why = ""
    if not ok:
        parts = []
        if ram_b > ram_budget:
            parts.append(f"RAM {ram_b/GIB:.2f}GB > budget {ram_budget/GIB:.2f}GB")
        if disk_b > hw.disk_train_gb * GIB:
            parts.append(f"disk {disk_b/GIB:.2f}GB > {hw.disk_train_gb:.0f}GB")
        if vram_mb > hw.vram_available_mb:
            parts.append(f"VRAM {vram_mb:.0f}MB > {hw.vram_available_mb:.0f}MB")
        why = "; ".join(parts)
    return Placement(name, ram_b / GIB, disk_b / GIB, vram_mb, ok, why)


def placements(hw: Hardware, shape: ModelShape) -> List[Placement]:
    n = shape.params()["total"]
    vram = shape.layer_bf16_bytes() / 1e6 + shape.activation_bytes() / 1e6 + 64.0  # + CUDA context
    return [
        # P + G + m + v in RAM (+EMA)
        _placement("all_ram_no_ema", hw, n, 16, 0, False, vram),
        _placement("all_ram_ema", hw, n, 16, 0, True, vram),
        # m/v int8 on SSD, working copy loaded per step (RAM holds fp32 during opt)
        _placement("disk_int8_optim_no_ema", hw, n, 12, 2, False, vram),
        _placement("disk_int8_optim_ema", hw, n, 12, 2, True, vram),
        # fp32 m/v on SSD
        _placement("disk_fp32_optim_no_ema", hw, n, 12, 8, False, vram),
    ]


def max_params_for_ram(hw: Hardware, ram_bytes_per_param: int, ema: bool,
                       overhead_gb: float = 1.5) -> float:
    budget_b = hw.ram_available_gb * hw.ram_safety * GIB - overhead_gb * GIB
    per = ram_bytes_per_param + (BYTES["ema_fp32"] if ema else 0)
    return max(0.0, budget_b / per)


def disk_split(hw: Hardware, shape: ModelShape, placement: Placement,
               ckpt_copies: int = 3, checkpoint_every: int = 500) -> Dict[str, float]:
    """Split the training disks (E+F, 400GB) between artifacts."""
    n = shape.params()["total"]
    optim_gb = placement.disk_gb
    # one checkpoint = fp32 master (+ EMA) + optional fp32 optim if persisted
    ckpt_gb = n * (4 + 4 + (4 if "ema" in placement.name else 0)) / GIB
    ckpt_gb = max(ckpt_gb, 0.01)
    rolling = ckpt_gb * ckpt_copies
    raw_gb = 2.5   # TinyStoriesV2 full text (train+valid) if fully downloaded
    tokens_gb = 0.6  # 276M tokens uint16
    logs_gb = 0.05
    used = optim_gb + rolling + raw_gb + tokens_gb + logs_gb
    reserve = hw.disk_train_gb - used
    return {"optimizer_state": round(optim_gb, 2), "rolling_checkpoints": round(rolling, 2),
            "raw_corpus": raw_gb, "token_stream": tokens_gb, "logs": logs_gb,
            "headroom": round(max(reserve, 0.0), 2),
            "reserve_pct": round(max(reserve, 0.0) / hw.disk_train_gb * 100, 1)}


def plan(hw: Hardware, shape: ModelShape) -> CapacityPlan:
    p = shape.params()
    n = p["total"]
    pls = placements(hw, shape)
    chosen = next((x for x in pls if x.feasible), pls[-1])
    vram = shape.layer_bf16_bytes() / 1e6 + shape.activation_bytes() / 1e6 + 64.0
    states = {
        "master_fp32": {"where": "RAM", "ram_gb": n * 4 / GIB, "disk_gb": 0.0},
        "grad_fp32": {"where": "RAM", "ram_gb": n * 4 / GIB, "disk_gb": 0.0},
        "adam_m_v": {"where": "RAM" if chosen.name.startswith("all_ram") else "SSD",
                     "ram_gb": n * 8 / GIB if chosen.name.startswith("all_ram") else 0.0,
                     "disk_gb": chosen.disk_gb},
        "ema_fp32": {"where": "RAM" if "ema" in chosen.name else "off",
                     "ram_gb": n * 4 / GIB if "ema" in chosen.name else 0.0, "disk_gb": 0.0},
        "layer_bf16_working": {"where": "VRAM", "ram_gb": 0.0, "disk_gb": 0.0},
    }
    ram_est = n * (12 + (4 if "ema" in chosen.name else 0)) / GIB + 1.5  # + runtime/interpreter
    disk_est = chosen.disk_gb
    # bottleneck: per step bytes moved across each interface
    per_step = {}
    per_step["pcie_h2d_gb"] = n * 2 * 2 / GIB  # fwd weights + bwd recompute weights (bf16)
    per_step["pcie_d2h_gb"] = n * 4 / GIB      # fp32 grads
    per_step["disk_optim_gb"] = chosen.disk_gb * 2 if not chosen.name.startswith("all_ram") else 0.0
    per_step["vram_compute_gb"] = (2 * p["per_layer"] * 4) / GIB  # rough
    t_pcie = per_step["pcie_h2d_gb"] + per_step["pcie_d2h_gb"]
    t_disk = per_step["disk_optim_gb"]
    if t_disk / DISK_READ_GBPS > t_pcie / PCIE_GBPS:
        bottleneck = f"disk ({t_disk/DISK_READ_GBPS*1000:.1f} ms/step at {DISK_READ_GBPS} GB/s)"
    else:
        bottleneck = f"PCIe ({t_pcie/PCIE_GBPS*1000:.1f} ms/step at {PCIE_GBPS} GB/s)"
    frontier = []
    for name, rpp, ema, dpp in [
        ("all_ram_no_ema", 16, False, 0), ("all_ram_ema", 16, True, 0),
        ("disk_int8_optim_no_ema", 12, False, 2), ("disk_int8_optim_ema", 12, True, 2),
    ]:
        mp = max_params_for_ram(hw, rpp, ema)
        frontier.append({"placement": name, "max_params_b": round(mp / 1e9, 3),
                         "max_params_m": round(mp / 1e6, 1)})
    return CapacityPlan(
        hw=hw, shape=shape, params=p, states=states,
        vram_estimate_mb=round(vram, 1), ram_estimate_gb=round(ram_est, 2),
        disk_estimate_gb=round(disk_est, 2), feasible=chosen.feasible,
        reason=chosen.reason or f"fits under placement '{chosen.name}'",
        bottleneck=bottleneck,
        disk_split_gb=disk_split(hw, shape, chosen),
        frontier=frontier,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    hw = Hardware()
    shape = ModelShape(vocab=args.vocab, d_model=args.d, n_layers=args.layers,
                       n_heads=args.heads, d_ff=args.ff, seq_len=args.seq, batch=args.batch)
    pl = plan(hw, shape)
    print(f"params {pl.params['total']/1e6:.3f}M  vram_est {pl.vram_estimate_mb:.0f}MB  "
          f"ram_est {pl.ram_estimate_gb:.2f}GB  feasible {pl.feasible}")
    print("placements:")
    for x in placements(hw, shape):
        print(f"  {x.name:28s} ram {x.ram_gb:7.2f}GB  disk {x.disk_gb:6.2f}GB  "
              f"vram {x.vram_mb:6.0f}MB  {'OK' if x.feasible else 'NO'}  {x.reason}")
    print("disk split:", json.dumps(pl.disk_split_gb))
    print("frontier:", json.dumps(pl.frontier))
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(pl.to_dict(), f, indent=2)
        print("saved", args.json)


if __name__ == "__main__":
    main()
