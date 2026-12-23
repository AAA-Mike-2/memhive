import sys, time
import numpy as np
import psutil
import torch

sys.path.insert(0, r"D:\DeepSeek对话\memhive_repo")
from memhive.engine import MemHiveTrainer
from memhive.model import ModelConfig

ckpt = sys.argv[1] if len(sys.argv) > 1 else r"D:\DeepSeek对话\memhive\results\run2\ckpt_best.pt"
cfg = ModelConfig(vocab=4096, d_model=384, n_layers=8, n_heads=6, d_ff=1024, seq_len=256)
tr = MemHiveTrainer(cfg, lr=5e-4, prefetch=False, seed=1, ema_decay=0.99, manual_bwd=True, cuda_graph=True)
ck = torch.load(ckpt, map_location="cpu", weights_only=False)
tr.load_host_state(ck["state"])
del ck
data = np.memmap(r"D:\DeepSeek对话\memhive\results\first_model\train_tokens.bin", dtype=np.uint16, mode="r")
p = psutil.Process()
t0 = time.time()
for s in range(1, 121):
    starts = torch.randint(0, len(data) - 257, (32,), generator=torch.Generator().manual_seed(s))
    idx = (starts.unsqueeze(1) + torch.arange(256)).numpy()
    x = torch.from_numpy(data[idx].astype(np.int32)).unsqueeze(0)
    tr.train_step(x)
    if s % 20 == 0:
        m = p.memory_info()
        print(s, "rss %.2fGB priv %.2fGB wall %.1fs" % (m.rss / 2**30, m.private / 2**30, time.time() - t0), flush=True)
