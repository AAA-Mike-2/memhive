"""Counterfactual check: does the learned policy actually prefer the action with the best intrinsic reward?

For a batch of ClockedHMM sequences, run the trained ClockStreamModel under each fixed action
(0..n_actions-1) and under the greedy policy, and report mean intrinsic reward and action distribution.
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from memhive.agency import AgencyConfig, ClockStreamModel, ClockedHMM, config_from_checkpoint


def main(ckpt: str = "results/ckpt_clock_agency.pt", n_seq: int = 256, T: int = 32, seed: int = 5):
    ck = torch.load(ckpt, weights_only=False)
    cfg = config_from_checkpoint(ck)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ClockStreamModel(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    hmm = ClockedHMM()
    toks, z, t0 = hmm.sample(n_seq, T, seed=seed)
    x_in = toks[:, :-1].to(device)
    ticks = (t0.float()[:, None] + torch.arange(T)[None, :]).to(device)
    B = x_in.shape[0]

    def intrinsic(h_prev, h_new, pred):
        return -((h_new - pred) ** 2).mean(-1) / h_prev.pow(2).mean(-1).clamp_min(0.1)

    with torch.no_grad():
        for a_val in range(cfg.n_actions):
            states = model.init_state(B, device)
            rews = []
            for t in range(T):
                hp = states[-1]
                a = torch.full((B,), a_val, dtype=torch.long, device=device)
                new_states, _, _, _, _ = model.step(x_in[:, t], ticks[:, t], states, action=a)
                hn = new_states[-1]
                pred = model.drive_pred(hp, a)
                rews.append(intrinsic(hp, hn, pred))
                states = new_states
            print(f"fixed action {a_val}: mean intrinsic reward {torch.stack(rews).mean().item():.4f}")
        for name in ("greedy", "sample"):
            states = model.init_state(B, device)
            rews, acts = [], []
            for t in range(T):
                hp = states[-1]
                logits = model.action_head(hp)
                a = logits.argmax(-1) if name == "greedy" else torch.distributions.Categorical(logits=logits).sample()
                new_states, _, _, _, _ = model.step(x_in[:, t], ticks[:, t], states, action=a)
                hn = new_states[-1]
                pred = model.drive_pred(hp, a)
                rews.append(intrinsic(hp, hn, pred))
                acts.append(a)
                states = new_states
            dist = torch.bincount(torch.stack(acts).reshape(-1), minlength=cfg.n_actions).tolist()
            print(f"{name}: mean intrinsic reward {torch.stack(rews).mean().item():.4f} action_dist {dist}")


if __name__ == "__main__":
    main()
