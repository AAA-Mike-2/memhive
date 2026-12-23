import sys, time, math, os
import numpy as np
import psutil
import torch

sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo")
from memhive.engine import MemHiveTrainer, flatten_layer
from memhive.model import ModelConfig, MemHiveLM
sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo\bench")
import train_tinystories as T

mode = sys.argv[1] if len(sys.argv) > 1 else "all"
ckpt = r"D:\DeepSeek对话\memhive_repo\results\run2\ckpt_best.pt"
train_tok_file = r"D:\DeepSeek对话\memhive\results\first_model\train_tokens.bin"
valid_tok_file = r"D:\DeepSeek对话\memhive_repo\results\run2\valid_tokens.bin"
cfg = ModelConfig(vocab=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, seq_len=256)
tr = MemHiveTrainer(cfg, lr=6e-4, prefetch=False, seed=1, ema_decay=0.99, manual_bwd=True, cuda_graph=True)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
tr.load_host_state(ck["state"])
del ck
val_data = T.load_tokens(valid_tok_file)
train_data = T.load_tokens(train_tok_file) if "loadtrain" in mode or "all" in mode else None
val_batches = T.make_batches(val_data, 4, 32, 256, seed=1234)
if "eval" in mode or "all" in mode:
    tr.eval_loss(val_batches, use_ema=False)
    tr.eval_loss(val_batches, use_ema=True)
if "stream" in mode or "all" in mode:
    stream = T.BatchStream(train_tok_file, 32, 256, seed=1)
p = psutil.Process()
t0 = time.time()
for s in range(1, 151):
    if "stream" in mode or "all" in mode:
        x = stream.batch()
    else:
        data = np.memmap(train_tok_file, dtype=np.uint16, mode="r")
        starts = torch.randint(0, len(data) - 257, (32,), generator=torch.Generator().manual_seed(s))
        idx = (starts.unsqueeze(1) + torch.arange(256)).numpy()
        x = torch.from_numpy(data[idx].astype(np.int32)).unsqueeze(0)
    tr.train_step(x)
    if s % 25 == 0:
        m = p.memory_info()
        print(mode, s, "rss %.2fGB priv %.2fGB wall %.1fs" % (m.rss / 2**30, m.private / 2**30, time.time() - t0), flush=True)
