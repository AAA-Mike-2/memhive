"""Train the first MemHive model on real text (TinyStoriesV2) with a BPE tokenizer.

This is the first *actual* model: a subword tokenizer trained on the corpus,
a transformer whose master weights / grads / AdamW state live in host RAM and
whose layers stream through the 8 GB GPU one at a time.

Usage:
  python bench/train_tinystories.py --steps 3000 --batch 32 --seq 256 \
      --d 384 --layers 8 --heads 6 --out results/first_model
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
import numpy as np

from memhive.model import ModelConfig, MemHiveLM
from memhive.engine import MemHiveTrainer, flatten_layer

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def train_tokenizer(corpus_path, vocab_size=4096, out_path=None):
    """Byte-level BPE trained on a sample of the corpus (tokenizers lib)."""
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        special_tokens=["<|endoftext|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    files = [corpus_path]
    tok.train(files, trainer)
    if out_path:
        tok.save(out_path)
    return tok


def encode_corpus(tok, path, out_path, max_bytes=0, chunk_lines=20000):
    """Encode a text file to a uint16 token stream (vocab <= 65535) in chunks."""
    import numpy as np
    ids = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        buf = []
        read = 0
        for line in f:
            buf.append(line)
            read += len(line)
            if len(buf) >= chunk_lines:
                enc = tok.encode("\n".join(buf))
                ids.extend(enc.ids)
                buf = []
            if max_bytes and read >= max_bytes:
                break
        if buf:
            ids.extend(tok.encode("\n".join(buf)).ids)
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(out_path)
    return arr


def load_tokens(path):
    import numpy as np
    # int32 keeps host RAM small (276M tokens: 1.1 GB instead of 2.2 GB)
    return torch.from_numpy(np.fromfile(path, dtype=np.uint16).astype(np.int32))


def make_batches(data, n_steps, B, T, seed):
    """Deterministic random-offset batches (CPU int32 tensors)."""
    g = torch.Generator().manual_seed(seed)
    out = torch.empty((n_steps, B, T), dtype=torch.int32)
    max_start = len(data) - T - 1
    starts = torch.randint(0, max_start, (n_steps, B), generator=g)
    for s in range(n_steps):
        idx = starts[s].unsqueeze(1) + torch.arange(T)
        out[s] = data[idx]
    return out


class BatchStream:
    """On-the-fly deterministic batches from a memmapped token stream (tiny host RAM)."""

    def __init__(self, path, B, T, seed):
        import numpy as np
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.B, self.T = B, T
        self.g = torch.Generator().manual_seed(seed)
        self.max_start = len(self.data) - T - 1

    def batch(self):
        starts = torch.randint(0, self.max_start, (self.B,), generator=self.g)
        idx = starts.unsqueeze(1) + torch.arange(self.T)
        return torch.from_numpy(self.data[idx.numpy()].astype(np.int32)).unsqueeze(0)


def lr_at(step, total, base, warmup=200, min_ratio=0.1):
    if step < warmup:
        return base * (step + 1) / warmup
    prog = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--prefetch", action="store_true")
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--eval_batches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default=os.path.join(HERE, "..", "results", "first_model"))
    ap.add_argument("--max-train-bytes", type=int, default=0)
    ap.add_argument("--train-file", type=str, default=None)
    ap.add_argument("--tok-file", type=str, default=None)
    ap.add_argument("--tokens-file", type=str, default=None)
    ap.add_argument("--resume", type=str, default=None)
    ap.add_argument("--save-optim", action="store_true")
    ap.add_argument("--manual_bwd", action="store_true", help="hand-written stateless layer backward")
    ap.add_argument("--cuda_graph", action="store_true", help="CUDA Graph replay of the manual layer template")
    ap.add_argument("--async_grad", action="store_true", help="pinned async gradient D2H staging")
    ap.add_argument("--ckpt_dir", type=str, default="", help="where ckpt_*.pt are written (default: --out)")
    ap.add_argument("--init-step", type=int, default=0)
    ap.add_argument("--start-step", type=int, default=0)
    ap.add_argument("--no_save_tokens", action="store_true")
    ap.add_argument("--gc_every", type=int, default=0, help="call gc.collect() every N steps (memory-leak mitigation)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok_path = args.tok_file or os.path.join(args.out, "tokenizer.json")
    train_txt = args.train_file or os.path.join(DATA, "tinystories_train.txt")
    valid_txt = os.path.join(DATA, "tinystories_valid.txt")
    train_tok_file = args.tokens_file or os.path.join(args.out, "train_tokens.bin")
    valid_tok_file = os.path.join(args.out, "valid_tokens.bin")

    if not os.path.exists(tok_path):
        t0 = time.time()
        print(f"training BPE tokenizer vocab={args.vocab} on {train_txt}", flush=True)
        tok = train_tokenizer(train_txt, args.vocab, tok_path)
        print(f"tokenizer trained in {time.time()-t0:.1f}s", flush=True)
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(tok_path)
    print("vocab size", tok.get_vocab_size(), flush=True)

    if not os.path.exists(train_tok_file):
        t0 = time.time()
        arr = encode_corpus(tok, train_txt, train_tok_file, max_bytes=args.max_train_bytes)
        print(f"encoded train: {len(arr)} tokens in {time.time()-t0:.1f}s", flush=True)
    if not os.path.exists(valid_tok_file):
        arr = encode_corpus(tok, valid_txt, valid_tok_file, max_bytes=8_000_000)
        print(f"encoded valid: {len(arr)} tokens", flush=True)

    train_data = load_tokens(train_tok_file)
    val_data = load_tokens(valid_tok_file)
    print(f"train tokens {len(train_data)/1e6:.2f}M  val tokens {len(val_data)/1e6:.2f}M", flush=True)

    cfg = ModelConfig(vocab=args.vocab, d_model=args.d, n_layers=args.layers,
                      n_heads=args.heads, d_ff=args.ff, seq_len=args.seq)
    torch.manual_seed(args.seed)
    base = MemHiveLM(cfg)
    nparams = base.n_params()
    print(f"model params {nparams/1e6:.3f}M d={args.d} layers={args.layers} heads={args.heads} "
          f"seq={args.seq} batch={args.batch} steps={args.steps}", flush=True)

    ckpt_dir = args.ckpt_dir or args.out
    os.makedirs(ckpt_dir, exist_ok=True)
    tr = MemHiveTrainer(cfg, lr=args.lr, prefetch=args.prefetch, seed=args.seed, ema_decay=args.ema,
                        manual_bwd=args.manual_bwd, cuda_graph=args.cuda_graph, async_grad=args.async_grad)
    with torch.no_grad():
        tr.emb.copy_(base.tok_emb.weight.detach()); tr.head.copy_(base.head.weight.detach()); tr.normf.copy_(base.norm_f.weight.detach())
        for l, layer in enumerate(base.layers):
            tr.flat_params[l].copy_(flatten_layer(layer).detach())
    del base
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        tr.load_host_state(ck["state"])
        if args.init_step:
            tr.opt_step = args.init_step
        print(f"resumed from {args.resume} at step {tr.opt_step}", flush=True)
        del ck

    val_batches = make_batches(val_data, args.eval_batches, args.batch, args.seq, seed=1234)
    train_stream = BatchStream(train_tok_file, args.batch, args.seq, seed=args.seed)

    # initial eval
    t0 = time.time()
    val_live = tr.eval_loss(val_batches, use_ema=False)
    val_ema = tr.eval_loss(val_batches, use_ema=True) if tr.ema is not None else float("nan")
    print(f"step 0 val_live {val_live:.4f} (ppl {math.exp(val_live):.1f}) val_ema {val_ema:.4f} "
          f"(ppl {math.exp(val_ema):.1f}) [{time.time()-t0:.1f}s]", flush=True)

    torch.cuda.reset_peak_memory_stats()
    losses = []
    t_start = time.time()
    best = float("inf")
    # resume "best" from the checkpoint we loaded, so a restart does not overwrite a better model
    if args.resume and os.path.exists(args.resume):
        try:
            _ck = torch.load(args.resume, map_location="cpu", weights_only=False)
            best = min(best, float(_ck.get("val_ema", float("inf"))))
            del _ck
        except Exception:
            pass
    for s in range(args.steps):
        gstep = args.start_step + s
        tr.lr = lr_at(gstep, args.start_step + args.steps, args.lr)
        loss = tr.train_step(train_stream.batch())
        losses.append(loss)
        if getattr(args, "gc_every", 0) and (s + 1) % args.gc_every == 0:
            import gc
            gc.collect()
        if (s + 1) % 50 == 0:
            dt = time.time() - t_start
            tok_s = (s + 1) * args.batch * args.seq / dt
            rss = 0.0
            try:
                import psutil
                rss = psutil.Process().memory_info().rss / 2**30
            except Exception:
                pass
            print(f"step {gstep+1:5d} train {loss:.4f} lr {tr.lr:.2e} {tok_s:.0f} tok/s "
                  f"elapsed {dt:.0f}s peak {torch.cuda.max_memory_allocated()/1e6:.0f}MB rss {rss:.2f}GB", flush=True)
        if (s + 1) % args.eval_every == 0 or s + 1 == args.steps:
            val_live = tr.eval_loss(val_batches, use_ema=False)
            val_ema = tr.eval_loss(val_batches, use_ema=True) if tr.ema is not None else float("nan")
            print(f"step {gstep+1:5d} val_live {val_live:.4f} (ppl {math.exp(val_live):.1f}) "
                  f"val_ema {val_ema:.4f} (ppl {math.exp(val_ema):.1f})", flush=True)
            if val_ema < best:
                best = val_ema
                save(tr, cfg, tok_path, ckpt_dir, gstep + 1, val_live, val_ema, "best",
                     save_optim=args.save_optim)
    wall = time.time() - t_start
    result = {"params": nparams, "args": vars(args), "wall_s": wall,
              "start_step": args.start_step, "end_step": args.start_step + args.steps,
              "tok_s": args.steps * args.batch * args.seq / wall,
              "peak_vram_mb": torch.cuda.max_memory_allocated() / 1e6,
              "final_val_live": val_live, "final_val_ema": val_ema, "losses": losses}
    print(f"done wall {wall:.1f}s  {result['tok_s']:.0f} tok/s  peak {result['peak_vram_mb']:.1f}MB", flush=True)
    with open(os.path.join(args.out, "train_result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    save(tr, cfg, tok_path, ckpt_dir, args.start_step + args.steps, val_live, val_ema, "final",
         save_optim=args.save_optim)
    tr.close()


def save(tr, cfg, tok_path, out_dir, step, val_live, val_ema, tag, save_optim=False):
    import shutil
    ckpt = {"cfg": vars(cfg), "step": step, "val_live": val_live, "val_ema": val_ema,
            "state": tr.state_dict_host(include_optim=save_optim), "opt_step": tr.opt_step}
    path = os.path.join(out_dir, f"ckpt_{tag}.pt")
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)
    del ckpt
    dst = os.path.join(out_dir, "tokenizer.json")
    if os.path.exists(tok_path) and os.path.abspath(tok_path) != os.path.abspath(dst):
        shutil.copy(tok_path, dst)
    print(f"  saved {path} (step {step})", flush=True)


if __name__ == "__main__":
    main()
