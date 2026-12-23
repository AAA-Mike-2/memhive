"""Clock-conditioning diagnostics for ClockStream models.

C(question) = CE(clock ablated) - CE(true clock) over the same validation
tokens.  This module also provides the calibration suite: three testbeds in
which the clock's mutual information with the label is controlled.

  (a) independent  : clock is a pure distractor (tick is random noise)
  (b) dependent    : clock determines the next label deterministically
  (c) partial 1-bit: label = clock_bit * true_label + noise otherwise

It also exposes a shift-invariance control (clock +1) and a phase-permutation
control, so the raw C can be read against a known-information baseline.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F


@torch.no_grad()
def clock_conditioning_ce(model, x, y, ticks, device) -> Dict[str, float]:
    """Return CE with true clock, clock zeroed, phase-permuted clock, and C.

    C is the zeroed-clock difference; C_perm is the phase-permutation
    difference (a control that stays inside the trained input distribution),
    and C_marg averages CE over all clock phases (marginalising the clock),
    which does not assume that "zero" is an in-distribution input.
    """
    model.eval()
    x, y, ticks = x.to(device), y.to(device), ticks.to(device).float()

    def _ce(t):
        out = model.forward_sequence(x, t, sample_action=False)
        return F.cross_entropy(out["logits"].reshape(-1, model.cfg.vocab),
                               y.reshape(-1)).item()

    ce_true = _ce(ticks)
    ce_zero = _ce(torch.zeros_like(ticks))
    # phase permutation: add a random integer offset per sequence (stays on the
    # trained clock manifold but destroys alignment with the label)
    g = torch.Generator(device="cpu").manual_seed(1234)
    offsets = torch.randint(0, model.cfg.clock_period, (x.shape[0], 1),
                           generator=g).to(device).float()
    ce_perm = _ce(ticks + offsets)
    # marginal CE: average over all P clock offsets
    ce_marg = float(sum(_ce(ticks + o) for o in range(model.cfg.clock_period))
                    / model.cfg.clock_period)
    return {"ce_true": ce_true, "ce_zero": ce_zero, "ce_perm": ce_perm,
            "ce_marg": ce_marg, "C": ce_zero - ce_true,
            "C_perm": ce_perm - ce_true, "C_marg": ce_marg - ce_true}


# --------------------------------------------------------------------------- #
# Calibration testbeds: same vocabulary / sequence format as ClockedHMM
# --------------------------------------------------------------------------- #
class ClockedHMMControlled:
    """ClockedHMM variant with a controllable clock->label information channel.

    The transition is z_{t+1} = (z_t + 1 + s_t) % K where s_t in {0..P-1}.

    mode:
      'full'        : s_t = t % P                        (clock matters fully)
      'independent' : s_t uniform over {0..P-1}          (clock irrelevant)
      'partial1bit' : s_t = (t % P) & 1  |  random even part
                      (only the low phase bit is used; the rest is random)

    ``noise`` (0..1) replaces the clock-derived s_t by a uniform random shift
    with that probability, giving a continuum from full clock info (q=0) to
    none (q=1-1/P ... in fact q=1 is fully random).
    """

    def __init__(self, vocab: int = 32, n_states: int = 8, period: int = 4,
                 mode: str = "full", seed: int = 0, noise: float = 0.0):
        assert mode in ("full", "independent", "partial1bit")
        self.V, self.K, self.P, self.mode = vocab, n_states, period, mode
        self.noise = float(noise)
        emit = torch.full((n_states, vocab), 0.25 / (vocab - 3))
        for z in range(n_states):
            for j in range(3):
                emit[z, (z + j * n_states) % vocab] = 0.25
        self.emit = emit

    # -- exact shift distribution given the clock phase ------------------- #
    def shift_dist(self, phase: int) -> torch.Tensor:
        """P(s_t = s | clock phase) for s in 0..P-1, shape [P]."""
        p = phase % self.P
        if self.mode == "full":
            base = torch.zeros(self.P)
            base[p] = 1.0
        elif self.mode == "independent":
            base = torch.full((self.P,), 1.0 / self.P)
        else:  # partial1bit: low bit fixed, other bits uniform
            bit = p & 1
            base = torch.zeros(self.P)
            for s in range(self.P):
                if (s & 1) == bit:
                    base[s] = 1.0 / (self.P // 2)
        if self.noise > 0:
            base = (1 - self.noise) * base + self.noise * torch.full((self.P,), 1.0 / self.P)
        return base

    def _shift(self, t: int, g: torch.Generator) -> int:
        w = self.shift_dist(t)
        return int(torch.multinomial(w, 1, generator=g).item())

    @torch.no_grad()
    def sample(self, n_seq: int, T: int, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        tokens = torch.empty(n_seq, T + 1, dtype=torch.long)
        t0 = torch.randint(0, self.P, (n_seq,), generator=g)
        z = torch.randint(0, self.K, (n_seq,), generator=g)
        for t in range(T + 1):
            probs = self.emit[z]
            tokens[:, t] = torch.multinomial(probs, 1, generator=g).squeeze(-1)
            shift = torch.tensor([self._shift(int(t0[b]) + t, g) for b in range(n_seq)])
            z = (z + shift) % self.K
        return tokens, t0

    # -- exact oracle NLL via the forward algorithm ----------------------- #
    @torch.no_grad()
    def oracle_nlls(self, tokens: torch.Tensor, t0: torch.Tensor):
        """Return (NLL with clock, NLL marginalising clock) in nats/token.

        NLL_with_clock - NLL_no_clock = I(Y_t ; clock | past) exactly, because
        the emission is independent of the clock given the state.
        """
        B, N = tokens.shape
        lik0 = self.emit[:, tokens[:, 0]].T
        a_c = lik0 / lik0.sum(-1, keepdim=True).clamp_min(1e-12)
        a_m = a_c.clone()
        tot_c = 0.0
        tot_m = 0.0
        for t in range(1, N):
            w_clock = torch.stack([self.shift_dist(int(t0[b]) + (t - 1))
                                   for b in range(B)])  # [B, P]
            w_marg = w_clock.mean(0, keepdim=True).expand(B, -1)
            lik = self.emit[:, tokens[:, t]].T
            nlls = {}
            for w, alpha, acc in ((w_clock, a_c, "c"), (w_marg, a_m, "m")):
                nxt = torch.zeros_like(alpha)
                for s in range(self.P):
                    nxt = nxt + w[:, s:s + 1] * torch.roll(alpha, shifts=-(1 + s), dims=-1)
                nxt = nxt * lik
                ss = nxt.sum(-1)
                nlls[acc] = -torch.log(ss.clamp_min(1e-12)).mean()
                alpha = nxt / ss.clamp_min(1e-12).unsqueeze(-1)
                if acc == "c":
                    a_c = alpha
                else:
                    a_m = alpha
            tot_c += float(nlls["c"])
            tot_m += float(nlls["m"])
        return tot_c / (N - 1), tot_m / (N - 1)


def data_from_testbed(tb, n_seq: int, T: int, seed: int):
    tokens, t0 = tb.sample(n_seq, T, seed=seed)
    x = tokens[:, :-1].contiguous()
    y = tokens[:, 1:].contiguous()
    return x, y, t0
