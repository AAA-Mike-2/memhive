# First model on TinyStoriesV2 (17.3M params, host-memory training)

This is the first *real* language model trained end-to-end with MemHive:
a 17,308,032-parameter Transformer trained on TinyStoriesV2 with a 4,096-token
byte-level BPE tokenizer, on an RTX 5060 Laptop (8 GB VRAM) + 32 GB host RAM.

## What is in this directory

| File | What |
|---|---|
| `train.log` | Run 1 (steps 0–3000, plus the 200-step smoke warm-up). Raw stdout, UTF-16 from `Tee-Object`. |
| `train_part2.log` | Run 2 (steps 3000–4000, resumed from `ckpt_best.pt` at step 3000). |
| `train_result.json` | Per-step losses of run 2 (steps 3000–4000), args, wall time, peak VRAM. |
| `samples.txt` | 2 generated stories from `ckpt_best.pt` (EMA weights), prompt "Once upon a time there was a little girl named", max_new=100, T=0.8, top_k=50. |
| `tokenizer.json` | BPE tokenizer, vocab 4096. |

Checkpoints (`ckpt_best.pt`, `ckpt_final.pt`, 138.5 MB each) and the token
streams (`train_tokens.bin` 553 MB, `valid_tokens.bin` 4 MB) are NOT committed;
they stay on the training machine. The checkpoint dict is:

```python
{"cfg": {...}, "step": 4000, "val_live": 1.5836, "val_ema": 1.5777,
 "opt_step": 4000, "state": {"flat_params": [8 fp32 tensors], "emb", "head", "normf", "ema": {...}}}
```

## Model

vocab=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, seq_len=256,
tied=False (embedding and LM head are separate), RMSNorm + RoPE + causal
attention + SwiGLU. Params = 17,308,032.

## Data

- TinyStoriesV2-GPT4: `train` = first 1 GB of the 2.23 GB file (1,073,741,824
  bytes), `valid` = full 22.5 MB file. Both from `hf-mirror.com` (Hugging Face
  was unreachable from this machine).
- Tokenizer: byte-level BPE, vocab 4096, trained on the training slice (32.7 s).
- Encoded: train 276.61M tokens (553,210,406 bytes uint16), valid 2.06M tokens
  (4,123,506 bytes).

## Training

- 4,000 steps total, batch 32 × seq 256 = 8,192 tokens/step → 32.8M tokens seen
  (0.12 epochs of the 276.6M-token training slice).
- AdamW, lr 1e-3 with 200-step warmup + cosine decay to 10%, weight decay 0.01,
  EMA 0.99 with warmup. Master weights / grads / AdamW state (m, v) / EMA live
  in host RAM as fp32; GPU holds one layer's bf16 weights + activations.
- Throughput ≈ 45.5–46.8k tok/s, peak GPU allocation ≈ 596 MB.

| Step | val loss (live) | ppl (live) | val loss (EMA) | ppl (EMA) |
|---|---|---|---|---|
| 200 | 2.9924 | 19.9 | 2.9654 | 19.4 |
| 500 | 2.2746 | 9.7 | 2.1718 | 8.8 |
| 1000 | 2.0116 | 7.5 | 1.9132 | 6.8 |
| 1500 | 1.8736 | 6.5 | 1.7879 | 6.0 |
| 2000 | 1.7719 | 5.9 | 1.7101 | 5.5 |
| 2500 | 1.6954 | 5.4 | 1.6548 | 5.2 |
| 3000 | 1.6388 | 5.1 | 1.6176 | 5.0 |
| 3250 | 1.6217 | 5.1 | 1.6071 | 5.0 |
| 3500 | 1.6030 | 5.0 | 1.5945 | 4.9 |
| 3750 | 1.5914 | 4.9 | 1.5851 | 4.9 |
| 4000 | 1.5836 | 4.9 | 1.5777 | 4.8 |

Validation: 16 batches × 32 × 256 = 131k tokens (fixed seed 1234).
EMA (warmup, decay 0.99) is consistently better than live weights.

## Problems hit and fixed during the run

1. `save()` crashed with `shutil.SameFileError` when `--tok-file` pointed at the
   output dir's own `tokenizer.json`; fixed by comparing absolute paths.
2. The first long run died at step ~3460 with
   `RuntimeError: [enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator:
   not enough memory: you tried to allocate 6291456 bytes.` on a 32 GB machine
   (the README's 1 TB target was not available here). Cause: the trainer held
   several full-size copies of the 276.6M-token training array as int64, plus
   checkpoint saves. Fixes: token stream is memmapped and batches are built on
   the fly (`BatchStream`, int32), checkpoints are written to `.tmp` then
   `os.replace`, resume loads and deletes the checkpoint before training.
3. A resumed run reported `ckpt_final.pt (step 1000)` because `save()` wrote
   the local loop step instead of the global step; fixed (`start_step + steps`)
   and the final checkpoint metadata was corrected to step 4000.

## Reproduce

```powershell
$env:PYTHONPATH="D:\DeepSeek对话\memhive"
$env:PYTHONIOENCODING="utf-8"
# 1. download TinyStoriesV2-GPT4 (valid + first 1 GB of train)
python bench\download_tinystories.py
# 2. train 4000 steps (~13.5 min on RTX 5060 Laptop 8GB)
python -X utf8 bench\train_tinystories.py --steps 4000 --eval_every 500 --eval_batches 16 --out results\first_model
# 3. sample
python -X utf8 bench\sample_tinystories.py --ckpt results\first_model\ckpt_best.pt `
    --tok results\first_model\tokenizer.json --prompt "Once upon a time" --max-new 100
```

## Verdict for tonight

Yes. A first model was trained end-to-end tonight on this machine: 17.3M
parameters, 4,000 steps, 32.8M tokens, 13.5 minutes of wall time (≈ 596 MB
peak GPU memory), val ppl 4.8 (EMA) and coherent TinyStories-style samples.
This is a smoke-scale model (0.12 epochs), not a strong model; the evidence
for the architecture's scaling claim is the earlier depth-scaling audit, not
this run.
