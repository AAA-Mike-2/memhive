"""Clock-driven autonomous stream: putting "agency" into the weights.

What this module is
-------------------
A small recurrent language model that keeps a persistent internal state and
receives an external **clock** (tick index) at every step.  Without any prompt
it keeps updating its state and emitting the next token from its own
distribution, feeding the token back -- a *stream-like* autonomous dynamics.

Three mechanisms are trained into the weights:

1. **Clock conditioning** -- a sinusoidal clock encoder injects phase/time into
   every recurrent update.  On the controlled ``ClockedHMM`` testbed the correct
   continuation depends on ``t mod P``, so the clock weights are *necessary*.
2. **Persistent state + self-feedback** -- a GRU-style core state h_t is carried
   across ticks; in free-running mode the emitted token x_t is the input of
   tick t+1, so the stream is self-sustained.
3. **Intrinsic drive / agency** -- a forward-model head predicts the next hidden
   state from (h_t, action embedding) and a policy head selects an internal
   action a_t in {0..K-1}.  The policy is trained by REINFORCE on an *intrinsic*
   reward ``r_t = -||h_{t+1} - drive(h_t, a_t)||^2 / d``: the agent learns to
   choose internal operators whose consequences its own forward model predicts
   (active inference / epistemic control).  No external reward is used.

Scientific boundary
-------------------
These are behavioural and dynamical properties ("stream of consciousness-like"
self-sustained, clock-modulated, non-degenerate generation).  Nothing here is
evidence of phenomenal consciousness; the module makes no such claim.

Training follows the MemHive invariant: fp32 master weights, gradients and
AdamW moments live in **host RAM**; the GPU only ever holds the working copy of
the tiny model (fp32 here, for numerical stability of the recurrent graph).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config / clock
# --------------------------------------------------------------------------- #
@dataclass
class AgencyConfig:
    vocab: int = 32
    d_model: int = 96
    n_layers: int = 1
    n_actions: int = 4
    clock_period: int = 4
    clock_harmonics: int = 4
    seq_len: int = 64
    use_clock: bool = True
    use_agency: bool = True
    clock_drift: bool = False  # False = strictly periodic features (default, extrapolation-safe)


def clock_features(ticks: torch.Tensor, period: int, harmonics: int, drift: bool = False) -> torch.Tensor:
    """ticks: [B, T] float -> [B, T, 2*harmonics+1] sinusoidal clock features.

    The features are *strictly periodic* in ``ticks`` (period ``period``) so that
    an absolute tick offset cannot move the input out of the training support.
    The former ``ticks/1000`` drift term was unbounded: trained on ticks <= 35 it
    extrapolated badly (CE 2.29 at offset 0 -> 3.30 at offset 10000, worse than
    zeroing the clock).  ``drift=True`` restores the old behaviour for A/B runs.
    """
    feats = []
    # reduce the phase first: sin/cos of a huge float32 argument lose precision
    # (sin(2*pi*10000/4) would otherwise drift from sin(0) by ~1e-3)
    phase = torch.remainder(ticks, float(period))
    for h in range(1, harmonics + 1):
        w = 2.0 * math.pi * h / period
        feats.append(torch.sin(phase * w))
        feats.append(torch.cos(phase * w))
    feats.append(ticks / 1000.0 if drift else torch.zeros_like(ticks))
    return torch.stack(feats, dim=-1)


def config_from_checkpoint(ckpt: dict) -> AgencyConfig:
    """Build an AgencyConfig from a checkpoint, filling keys that older
    checkpoints (pre-``clock_drift``) do not contain.

    Legacy checkpoints were trained WITH the unbounded ``ticks/1000`` drift
    feature, so the missing flag must default to ``True`` to reproduce their
    behaviour.  New checkpoints always store the field explicitly.
    """
    raw = dict(ckpt.get("cfg", {}))
    raw.setdefault("clock_drift", True)
    return AgencyConfig(**raw)


class GRUCell(nn.Module):
    """Minimal GRU cell (r, z, n gates), functional in (x, h)."""

    def __init__(self, d: int):
        super().__init__()
        self.wx = nn.Linear(d, 3 * d, bias=True)
        self.wh = nn.Linear(d, 3 * d, bias=False)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        gi = self.wx(x)
        gh = self.wh(h)
        d = h.shape[-1]
        r = torch.sigmoid(gi[..., :d] + gh[..., :d])
        z = torch.sigmoid(gi[..., d:2 * d] + gh[..., d:2 * d])
        n = torch.tanh(gi[..., 2 * d:] + r * gh[..., 2 * d:])
        return (1 - z) * h + z * n


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class ClockStreamModel(nn.Module):
    def __init__(self, cfg: AgencyConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.tok_emb = nn.Embedding(cfg.vocab, d)
        self.clock_enc = nn.Sequential(
            nn.Linear(2 * cfg.clock_harmonics + 1, d), nn.GELU(), nn.Linear(d, d)
        )
        self.cells = nn.ModuleList([GRUCell(d) for _ in range(cfg.n_layers)])
        self.action_emb = nn.Embedding(cfg.n_actions, d)
        self.register_buffer("act_scale", torch.ones(1))
        self.lm_head = nn.Linear(d, cfg.vocab, bias=False)
        self.action_head = nn.Linear(d, cfg.n_actions)
        self.drive_head = nn.Linear(2 * d, d)
        nn.init.normal_(self.tok_emb.weight, std=0.05)
        nn.init.normal_(self.lm_head.weight, std=0.05)
        nn.init.zeros_(self.action_head.bias)
        nn.init.normal_(self.action_emb.weight, std=1.0)
        nn.init.zeros_(self.drive_head.weight)
        nn.init.zeros_(self.drive_head.bias)

    # -- state helpers ---------------------------------------------------- #
    def init_state(self, B: int, device) -> List[torch.Tensor]:
        return [torch.zeros(B, self.cfg.d_model, device=device) for _ in range(self.cfg.n_layers)]

    def _clock_emb(self, tick: torch.Tensor) -> torch.Tensor:
        """tick: [B] float -> [B, d].  Zero when clock is ablated."""
        if not self.cfg.use_clock:
            return torch.zeros(tick.shape[0], self.cfg.d_model, device=tick.device, dtype=torch.float32)
        f = clock_features(tick[:, None], self.cfg.clock_period, self.cfg.clock_harmonics,
                           drift=getattr(self.cfg, "clock_drift", False))[:, 0]
        return self.clock_enc(f)

    def step(self, x_ids: torch.Tensor, tick: torch.Tensor, states: List[torch.Tensor],
             action: Optional[torch.Tensor] = None, sample_action: bool = False):
        """One clock tick.  Returns (new_states, action, logp, entropy, action_logits)."""
        e = self.tok_emb(x_ids) + self._clock_emb(tick)
        top = states[-1]
        if not self.cfg.use_agency:
            action = torch.zeros_like(x_ids)
            logp = ent = None
            logits_a = None
        elif action is None:
            logits_a = self.action_head(top)
            if sample_action:
                dist = torch.distributions.Categorical(logits=logits_a)
                action = dist.sample()
                logp, ent = dist.log_prob(action), dist.entropy()
            else:
                action = logits_a.argmax(-1)
                logp = ent = None
        else:
            logits_a = self.action_head(top)
            logp = ent = None
        inp = e + self.act_scale * self.action_emb(action)
        new_states, x = [], inp
        for cell, h in zip(self.cells, states):
            x = cell(x, h)
            new_states.append(x)
        return new_states, action, logp, ent, logits_a

    def drive_pred(self, h: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Residual forward model: predicted next state = h + delta(h, action)."""
        return h + self.drive_head(torch.cat([h, self.action_emb(action)], dim=-1))

    # -- teacher-forced sequence pass ------------------------------------- #
    def forward_sequence(self, x_in: torch.Tensor, ticks: torch.Tensor,
                         sample_action: bool = True):
        """x_in: [B, T] previous tokens, ticks: [B, T] clock values.

        Returns dict with logits [B,T,V], h_seq [B,T,d], preds [B,T,d],
        actions [B,T], logp [B,T], entropy [B,T], rewards [B,T].
        """
        B, T = x_in.shape
        states = self.init_state(B, x_in.device)
        logits_l, hs, preds, acts, logps, ents, rews = [], [], [], [], [], [], []
        for t in range(T):
            h_prev = states[-1]
            new_states, a, logp, ent, logits_a = self.step(
                x_in[:, t], ticks[:, t], states, action=None, sample_action=sample_action)
            h_new = new_states[-1]
            if self.cfg.use_agency:
                pred = self.drive_pred(h_prev, a)
                # relative prediction error: scale-free intrinsic reward
                rew = -((h_new - pred).detach() ** 2).mean(-1) / (h_prev.detach().pow(2).mean(-1).clamp_min(0.1))
            else:
                pred = torch.zeros_like(h_new)
                rew = torch.zeros(B, device=h_new.device)
            logits_l.append(self.lm_head(h_new))
            hs.append(h_new)
            preds.append(pred)
            acts.append(a)
            logps.append(logp if logp is not None else torch.zeros(B, device=h_new.device))
            ents.append(ent if ent is not None else torch.zeros(B, device=h_new.device))
            rews.append(rew)
            states = new_states
        return {
            "logits": torch.stack(logits_l, 1),
            "h": torch.stack(hs, 1),
            "preds": torch.stack(preds, 1),
            "actions": torch.stack(acts, 1),
            "logp": torch.stack(logps, 1),
            "entropy": torch.stack(ents, 1),
            "rewards": torch.stack(rews, 1),
        }

    # -- free-running stream ---------------------------------------------- #
    @torch.no_grad()
    def run_stream(self, seed_token: int, ticks: int, tick0: int = 0,
                   device="cpu", temperature: float = 1.0, greedy: bool = False,
                   action_mode: str = "policy") -> Dict[str, torch.Tensor]:
        """Autonomous stream: the model only gets its own previous token and the clock.

        action_mode: 'policy' (sample from action head), 'greedy', 'random', 'zero'.
        Returns tokens [ticks+1], actions [ticks], states [ticks, d], rewards [ticks].
        """
        self.eval()
        states = self.init_state(1, device)
        x = torch.tensor([seed_token], dtype=torch.long, device=device)
        tokens = [seed_token]
        actions, states_l, rewards, logits_l = [], [], [], []
        for k in range(ticks):
            tick = torch.tensor([float(tick0 + k + 1)], device=device)
            h_prev = states[-1]
            if not self.cfg.use_agency:
                a = torch.zeros(1, dtype=torch.long, device=device)
                logits_a = None
            else:
                logits_a = self.action_head(h_prev)
                if action_mode == "policy":
                    a = torch.distributions.Categorical(logits=logits_a).sample()
                elif action_mode == "greedy":
                    a = logits_a.argmax(-1)
                elif action_mode == "random":
                    a = torch.randint(0, self.cfg.n_actions, (1,), device=device)
                else:
                    a = torch.zeros(1, dtype=torch.long, device=device)
            new_states, _, _, _, _ = self.step(x, tick, states, action=a)
            h_new = new_states[-1]
            if self.cfg.use_agency:
                pred = self.drive_pred(h_prev, a)
                rew = -((h_new - pred) ** 2).mean(-1) / (h_prev.pow(2).mean(-1).clamp_min(0.1))
            else:
                rew = torch.zeros(1, device=device)
            logits = self.lm_head(h_new) / max(temperature, 1e-6)
            if greedy:
                x = logits.argmax(-1)
            else:
                x = torch.distributions.Categorical(logits=logits).sample()
            tokens.append(int(x.item()))
            actions.append(int(a.item()))
            states_l.append(h_new[0].detach().cpu())
            rewards.append(float(rew.item()))
            logits_l.append(logits[0].detach().cpu())
            states = new_states
        return {
            "tokens": torch.tensor(tokens, dtype=torch.long),
            "actions": torch.tensor(actions, dtype=torch.long),
            "states": torch.stack(states_l, 0),
            "rewards": torch.tensor(rewards, dtype=torch.float32),
            "logits": torch.stack(logits_l, 0),
        }


# --------------------------------------------------------------------------- #
# Controlled clocked HMM testbed
# --------------------------------------------------------------------------- #
class ClockedHMM:
    """HMM whose transition depends on the clock phase: z_{t+1} = (z_t + 1 + t%P) % K.

    Emission: 75% mass on three tokens (z, z+K, z+2K), 25% uniform over the rest.
    A model that ignores the clock cannot predict z_{t+1} from history alone.
    """

    def __init__(self, vocab: int = 32, n_states: int = 8, period: int = 4):
        self.V, self.K, self.P = vocab, n_states, period
        emit = torch.full((n_states, vocab), 0.25 / (vocab - 3))
        for z in range(n_states):
            for j in range(3):
                emit[z, (z + j * n_states) % vocab] = 0.25
        self.emit = emit  # [K, V]
        self.log_emit = torch.log(emit.clamp_min(1e-12))

    def next_state(self, z: int, t: int) -> int:
        return (z + 1 + (t % self.P)) % self.K

    @torch.no_grad()
    def sample(self, n_seq: int, T: int, seed: int = 0, random_t0: bool = True):
        """Return tokens [n_seq, T+1] (x_0..x_T), hidden states [n_seq, T+1] and t0 [n_seq].

        With ``random_t0=True`` every sequence starts at a uniformly random clock
        phase, so the phase cannot be inferred from the position inside the
        window: the clock input is the *only* way to know it.
        """
        g = torch.Generator().manual_seed(seed)
        tokens = torch.empty(n_seq, T + 1, dtype=torch.long)
        states = torch.empty(n_seq, T + 1, dtype=torch.long)
        t0 = torch.randint(0, self.P, (n_seq,), generator=g) if random_t0 else torch.zeros(n_seq, dtype=torch.long)
        z = torch.randint(0, self.K, (n_seq,), generator=g)
        for t in range(T + 1):
            states[:, t] = z
            probs = self.emit[z]
            tokens[:, t] = torch.multinomial(probs, 1, generator=g).squeeze(-1)
            z = (z + 1 + ((t0 + t) % self.P)) % self.K
        return tokens, states, t0

    @torch.no_grad()
    def nll(self, tokens: torch.Tensor, t0: Optional[torch.Tensor] = None) -> float:
        """Mean -log p(x_t | x_<t, clock) under the true HMM (forward algorithm).

        tokens: [B, N]; t0: [B] start tick of each sequence (default zeros).
        Returns average NLL over all tokens after x_0.
        """
        if tokens.dim() == 1:
            tokens = tokens[None]
        B, N = tokens.shape
        if t0 is None:
            t0 = torch.zeros(B, dtype=torch.long)
        t0 = torch.as_tensor(t0, dtype=torch.long)
        alpha = torch.full((B, self.K), 1.0 / self.K)
        alpha = alpha * self.emit[:, tokens[:, 0]].T  # [B, K]
        alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-12)
        total = 0.0
        for t in range(1, N):
            # z_t from z_{t-1} via shift (t0 + t - 1) % P: new[z] = old[(z-shift) % K]
            shift = 1 + ((t0 + (t - 1)) % self.P)
            alpha = torch.stack([torch.roll(alpha[b], shifts=int(shift[b]), dims=-1) for b in range(B)], 0)
            lik = self.emit[:, tokens[:, t]].T  # [B, K]
            alpha = alpha * lik
            s = alpha.sum(-1)
            total += float(-torch.log(s.clamp_min(1e-12)).mean())
            alpha = alpha / s.clamp_min(1e-12).unsqueeze(-1)
        return total / (N - 1)

    def entropy_rate(self, steps: int = 20000, seed: int = 123) -> float:
        toks, _, t0 = self.sample(4, steps, seed)
        return self.nll(toks, t0)


# --------------------------------------------------------------------------- #
# Stream metrics
# --------------------------------------------------------------------------- #
def stream_metrics(tokens: torch.Tensor, period: int = 4) -> Dict[str, float]:
    """Dynamical/statistical properties of a token stream."""
    toks = tokens.tolist()
    n = len(toks)
    # empirical token entropy
    counts = torch.bincount(tokens, minlength=max(toks) + 1).float()
    p = counts[counts > 0] / counts.sum()
    ent = float(-(p * p.log()).sum())
    # distinct-2
    bigrams = list(zip(toks[:-1], toks[1:]))
    distinct2 = len(set(bigrams)) / max(len(bigrams), 1)
    # 4-gram repetition rate
    grams4 = [tuple(toks[i:i + 4]) for i in range(n - 3)]
    rep4 = 1.0 - len(set(grams4)) / max(len(grams4), 1)
    # phase <-> token mutual information (bits), phase = t mod period
    phases = [i % period for i in range(n)]
    V = max(toks) + 1
    joint = torch.zeros(period, V)
    for ph, tk in zip(phases, toks):
        joint[ph, tk] += 1
    joint = joint / joint.sum()
    p_ph = joint.sum(1, keepdim=True)
    p_tk = joint.sum(0, keepdim=True)
    denom = (p_ph * p_tk).clamp_min(1e-12)
    mask = joint > 0
    mi = float((joint[mask] * torch.log2(joint[mask] / denom[mask])).sum())
    return {"entropy_tokens": ent, "distinct2": distinct2, "rep4": rep4, "phase_mi_bits": mi}


# --------------------------------------------------------------------------- #
# Host-resident master-weight trainer (MemHive invariant for arbitrary modules)
# --------------------------------------------------------------------------- #
class HostMasterTrainer:
    """fp32 masters, gradients and AdamW moments in host RAM; GPU holds a copy."""

    def __init__(self, model: nn.Module, lr: float = 3e-3, beta1: float = 0.9,
                 beta2: float = 0.95, eps: float = 1e-8, wd: float = 0.01):
        self.model = model
        self.lr = lr
        self.beta1, self.beta2, self.eps, self.wd = beta1, beta2, eps, wd
        self.masters: Dict[str, torch.Tensor] = {}
        self.grads: Dict[str, torch.Tensor] = {}
        self.m: Dict[str, torch.Tensor] = {}
        self.v: Dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            self.masters[name] = p.detach().clone().float().cpu()
            self.grads[name] = torch.zeros_like(self.masters[name])
            self.m[name] = torch.zeros_like(self.masters[name])
            self.v[name] = torch.zeros_like(self.masters[name])
        self.steps = 0

    def zero_grad(self):
        for g in self.grads.values():
            g.zero_()
        self.model.zero_grad(set_to_none=True)

    def accumulate(self):
        for name, p in self.model.named_parameters():
            if p.grad is not None:
                self.grads[name].add_(p.grad.detach().float().cpu())

    def adamw_step(self, grad_clip: Optional[float] = None):
        self.steps += 1
        s = self.steps
        if grad_clip is not None:
            total = math.sqrt(sum(float((g * g).sum()) for g in self.grads.values()))
            if total > grad_clip:
                scale = grad_clip / (total + 1e-12)
                for g in self.grads.values():
                    g.mul_(scale)
        bc1, bc2 = 1 - self.beta1 ** s, 1 - self.beta2 ** s
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                mp, g = self.masters[name], self.grads[name]
                m, v = self.m[name], self.v[name]
                m.mul_(self.beta1).add_(g, alpha=1 - self.beta1)
                v.mul_(self.beta2).addcmul_(g, g, value=1 - self.beta2)
                mp.mul_(1 - self.lr * self.wd)
                mp.addcdiv_(m, (v / bc2).sqrt_().add_(self.eps), value=-self.lr / bc1)
                p.data.copy_(mp.to(device=p.device, dtype=p.dtype))

    def host_param_bytes(self) -> int:
        return sum(t.numel() * 4 for t in self.masters.values()) * 4  # P+G+m+v
