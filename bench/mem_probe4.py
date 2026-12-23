import sys, time, gc, os
import numpy as np
import psutil
import torch

sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo")
from memhive.engine import MemHiveTrainer, flatten_layer
from memhive.model import ModelConfig, MemHiveLM
sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo\bench")
import train_tinystories as T

variant = sys.argv[1] if len(sys.argv) > 1 else "base"
ckpt = r"D:\DeepSeek对话\memhive_repo\results\run2\ckpt_best.pt"
tok_path = r"D:\DeepSeek对话\memhive_repo\results\first_model\tokenizer.json"
train_tok_file = r"D:\DeepSeek对话\memhive\results\first_model\train_tokens.bin"
valid_tok_file = r"D:\DeepSeek对话\memhive_repo\results\run2\valid_tokens.bin"
cfg = ModelConfig(vocab=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, seq_len=256)
p = psutil.Process()
torch.manual_seed(1)
if "base" in variant:
    base = MemHiveLM(cfg)
    _ = base.n_params()
tr = MemHiveTrainer(cfg, lr=6e-4, prefetch=False, seed=1, ema_decay=0.99, manual_bwd=True, cuda_graph=True)
if "base" in variant:
    with torch.no_grad():
        tr.emb.copy_(base.tok_emb.weight); tr.head.copy_(base.head.weight); tr.normf.copy_(base.norm_f.weight)
        for l, layer in enumerate(base.layers):
            tr.flat_params[l].copy_(flatten_layer(layer))
    del base
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
tr.load_host_state(ck["state"])
del ck
val_data = T.load_tokens(valid_tok_file)
if "loadtrain" in variant:
    train_data = T.load_tokens(train_tok_file)
else:
    train_data = None
val_batches = T.make_batches(val_data, 4, 32, 256, seed=1234)
tr.eval_loss(val_batches, use_ema=False)
tr.eval_loss(val_batches, use_ema=True)
torch.cuda.reset_peak_memory_stats()
stream = T.BatchStream(train_tok_file, 32, 256, seed=1)
t0 = time.time()
for s in range(1, 151):
    loss = tr.train_step(stream.batch())
    if s % 25 == 0:
        m = p.memory_info()
        print(variant, s, "rss %.2fGB priv %.2fGB wall %.1fs objs %d" % (m.rss / 2**30, m.private / 2**30, time.time() - t0, len(gc.get_objects())), flush=True)
