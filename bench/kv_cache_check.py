"""KV-cache parity + speed check for memhive.infer.Generator.

bf16 GEMM rounding depends on the M dimension, so a single-token decode step is
not bit-identical to a full-sequence forward.  This script quantifies the
difference (logits, validation NLL, greedy agreement) instead of demanding
bitwise equality, and measures the decode speedup.
"""
import argparse
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo")
from memhive.infer import Generator


@torch.no_grad()
def nll_compare(gen, valid_path, n_seq=16, T=128):
    toks = torch.from_numpy(__import__("numpy").fromfile(valid_path, dtype="<u2").astype("int64"))
    T = min(T, gen.max_ctx)
    starts = torch.linspace(0, len(toks) - T - 1, n_seq).long()
    full_nll, cache_nll = [], []
    for s in starts:
        seq = toks[s:s + T + 1].unsqueeze(0).to(gen.device)
        # full forward over the sequence
        with torch.no_grad():
            logits_full = []
            # reuse _forward on growing prefixes is O(T^3); instead do one full pass
            x = F.embedding(seq[:, :-1], gen.emb)
            cfg = gen.cfg
            Tt = seq.shape[1] - 1
            h_all = x
            for w in gen.layers:
                h = h_all * torch.rsqrt(h_all.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
                B, Tn, D = h.shape
                H, hd = cfg.n_heads, cfg.head_dim
                q = F.linear(h, w["wq.weight"]).view(B, Tn, H, hd).transpose(1, 2)
                k = F.linear(h, w["wk.weight"]).view(B, Tn, H, hd).transpose(1, 2)
                v = F.linear(h, w["wv.weight"]).view(B, Tn, H, hd).transpose(1, 2)
                from memhive.model import apply_rope
                q = apply_rope(q, gen.cos[:Tn], gen.sin[:Tn])
                k = apply_rope(k, gen.cos[:Tn], gen.sin[:Tn])
                att = (q @ k.transpose(-2, -1)) * (1.0 / (hd ** 0.5)) + gen.mask[:Tn, :Tn]
                att = F.softmax(att, dim=-1)
                a = (att @ v).transpose(1, 2).contiguous().view(B, Tn, D)
                h_all = h_all + F.linear(a, w["wo.weight"])
                h = h_all * torch.rsqrt(h_all.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
                h_all = h_all + F.linear(F.silu(F.linear(h, w["w_gate.weight"])) * F.linear(h, w["w_up.weight"]), w["w_down.weight"])
            xf = h_all * torch.rsqrt(h_all.pow(2).mean(-1, keepdim=True) + 1e-6) * gen.normf
            logits_all = F.linear(xf, gen.head).float()
        lf = F.cross_entropy(logits_all[0], seq[0, 1:], reduction="mean").item()
        # cached incremental
        cache = gen.new_cache()
        gen._forward_kv(seq[:, :1], cache, 0)
        lc_sum = 0.0
        for t in range(T):
            lg = gen._forward_kv(seq[:, t + 1:t + 2], cache, t + 1)
            lc_sum += F.cross_entropy(lg.unsqueeze(0), seq[:, t + 1]).item()
        full_nll.append(lf)
        cache_nll.append(lc_sum / T)
    return sum(full_nll) / len(full_nll), sum(cache_nll) / len(cache_nll)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=r"D:\DeepSeek对话\memhive\results\first_model\ckpt_best.pt")
    ap.add_argument("--tok", default=r"D:\DeepSeek对话\memhive\results\first_model\tokenizer.json")
    ap.add_argument("--valid", default=r"D:\DeepSeek对话\memhive\results\first_model\valid_tokens.bin")
    ap.add_argument("--prompt", default="Once upon a time there was a little girl named Mia.")
    args = ap.parse_args()
    gen = Generator(args.ckpt, args.tok, use_ema=True)
    print(f"loaded step {gen.ckpt_meta['step']} params {gen.n_params/1e6:.3f}M vram_alloc {gen.vram_mb:.0f}MB")

    ids = torch.tensor([gen.tok.encode(args.prompt).ids], dtype=torch.long, device=gen.device)
    with torch.no_grad():
        full = gen._forward(ids)
        cache = gen.new_cache()
        cached = gen._forward_kv(ids, cache, 0)
    print(f"prompt-last logits max|diff| = {(full - cached).abs().max().item():.4f} (bf16)")

    fn, cn = nll_compare(gen, args.valid)
    print(f"val NLL full {fn:.4f} vs cached {cn:.4f} (delta {cn-fn:+.4f} nats)")

    # greedy agreement over 40 tokens on 3 prompts
    prompts = [args.prompt, "Lily and her friend Tom went to the park.",
               "One day, a little boy named Ben found a big red ball."]
    for p in prompts:
        a = gen.generate(p, max_new=40, temperature=0.0, use_cache=False)
        b = gen.generate(p, max_new=40, temperature=0.0, use_cache=True)
        na = gen.tok.encode(a["text"]).ids[:40]
        nb = gen.tok.encode(b["text"]).ids[:40]
        same = sum(1 for x, y in zip(na, nb) if x == y)
        print(f"greedy agree {same}/{min(len(na),len(nb))}  prompt={p[:40]!r}")

    for n in (200, 400):
        for _ in range(1):
            r = gen.generate(args.prompt, max_new=n, temperature=0.8, top_k=50, top_p=0.95, seed=0, use_cache=True)
            print(f"cached {n} tok: {r['elapsed_s']:.2f}s = {r['tok_s']:.1f} tok/s")
            r = gen.generate(args.prompt, max_new=n, temperature=0.8, top_k=50, top_p=0.95, seed=0, use_cache=False)
            print(f"no-cache {n} tok: {r['elapsed_s']:.2f}s = {r['tok_s']:.1f} tok/s")


if __name__ == "__main__":
    main()
