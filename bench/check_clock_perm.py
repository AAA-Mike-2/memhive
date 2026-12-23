"""Clock causal probes: zeroed, phase-permuted (same marginal, broken time alignment), and shifted clocks.

If the model uses the clock as a timing signal (not just an input feature), breaking the
alignment between tick and token stream must hurt next-token CE as much as or nearly as much
as zeroing the clock.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.agency import AgencyConfig, ClockStreamModel, ClockedHMM, config_from_checkpoint


def ce(model, x, y, ticks):
    with torch.no_grad():
        out = model.forward_sequence(x, ticks, sample_action=False)
        return F.cross_entropy(out["logits"].reshape(-1, model.cfg.vocab), y.reshape(-1)).item()


def main(ckpt: str = "results/ckpt_clock_agency.pt", n_val: int = 512, T: int = 32, seed: int = 2000):
    ck = torch.load(ckpt, weights_only=False)
    cfg = config_from_checkpoint(ck)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClockStreamModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    hmm = ClockedHMM()
    toks, z, t0 = hmm.sample(n_val, T, seed=seed)
    x, y = toks[:, :-1].to(device), toks[:, 1:].to(device)
    ticks = (t0.float()[:, None] + torch.arange(T)[None, :]).to(device)
    g = torch.Generator().manual_seed(7)
    perm = torch.randperm(n_val, generator=g).to(device)
    print(f"true clock        CE={ce(model, x, y, ticks):.4f}")
    print(f"clock zeroed      CE={ce(model, x, y, torch.zeros_like(ticks)):.4f}")
    print(f"clock phase-perm  CE={ce(model, x, y, ticks[perm]):.4f}")
    print(f"clock +1 shifted  CE={ce(model, x, y, ticks + 1):.4f}")
    print(f"clock +2 shifted  CE={ce(model, x, y, ticks + 2):.4f}")
    print(f"oracle NLL        ={hmm.nll(torch.cat([toks[:, :1], toks[:, 1:]], 1), t0):.4f}")


if __name__ == "__main__":
    main()
