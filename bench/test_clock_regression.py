"""Regression tests for the clock module: strictly periodic features and offset stability.

Run without pytest:  python bench/test_clock_regression.py
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.agency import AgencyConfig, ClockStreamModel, ClockedHMM, clock_features


def test_periodicity():
    t = torch.arange(0, 16, dtype=torch.float32)
    f = clock_features(t[:, None], period=4, harmonics=4)[:, 0]
    # exact period-4 invariance of every feature (drift=False default)
    assert torch.allclose(f[:12], f[4:], atol=1e-5), (f[:12] - f[4:]).abs().max()
    # large offsets do not change features at all
    big = clock_features(torch.tensor([[10000.0, 10001.0, 10002.0, 10003.0]]), 4, 4)
    small = clock_features(torch.tensor([[0.0, 1.0, 2.0, 3.0]]), 4, 4)
    assert torch.allclose(big, small, atol=1e-5)
    # legacy drift mode still exposes the unbounded term (for A/B)
    fd = clock_features(torch.tensor([[0.0], [10000.0]]), 4, 4, drift=True)[:, 0]
    assert (fd[1, -1] - fd[0, -1]).item() == 10.0


def test_offset_stability(ckpt="results/ckpt_clock_agency_v2.pt"):
    if not os.path.exists(ckpt):
        print(f"[skip] {ckpt} missing")
        return
    ck = torch.load(ckpt, weights_only=False)
    cfg = AgencyConfig(**ck["cfg"])
    assert not cfg.clock_drift, "v2 checkpoint must be trained without drift"
    m = ClockStreamModel(cfg)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    hmm = ClockedHMM()
    toks, _, t0 = hmm.sample(512, 32, seed=2000)
    x, y = toks[:, :-1], toks[:, 1:]
    base = t0.float()[:, None] + torch.arange(32)[None, :]

    def ce(ticks):
        with torch.no_grad():
            lg = m.forward_sequence(x, ticks, sample_action=False)["logits"]
            return F.cross_entropy(lg.reshape(-1, 32), y.reshape(-1)).item()

    ce0 = ce(base)
    ce_zero = ce(torch.zeros_like(base))
    print(f"CE true={ce0:.4f}  zeroed={ce_zero:.4f}")
    assert ce0 < ce_zero - 0.3, "clock should be used"
    for off in (1000, 5000, 10000, 50000):
        c = ce(base + off)
        print(f"offset {off:>6d}: CE={c:.4f}")
        # strictly periodic features -> offset must be numerically identical
        assert abs(c - ce0) < 1e-4, f"offset {off} changed CE: {c} vs {ce0}"


def test_zero_offset_identity():
    m = ClockStreamModel(AgencyConfig())
    m.eval()
    x = torch.randint(0, 32, (2, 8))
    ticks = torch.randint(0, 4, (2, 8)).float()
    with torch.no_grad():
        a = m.forward_sequence(x, ticks, sample_action=False)["logits"]
        b = m.forward_sequence(x, ticks + 4000, sample_action=False)["logits"]
    assert torch.allclose(a, b, atol=1e-5)


if __name__ == "__main__":
    test_periodicity()
    test_zero_offset_identity()
    test_offset_stability()
    print("ALL CLOCK REGRESSION TESTS PASSED")
