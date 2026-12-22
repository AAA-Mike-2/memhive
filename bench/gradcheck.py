"""Gradient-level equivalence check (float64 CPU) between nn.Module layer and functional layer."""
import torch, torch.nn.functional as F
from memhive.model import ModelConfig, MemHiveLM, build_rope
from memhive.engine import flatten_layer, unflatten_layer, layer_forward, LAYER_KEYS

torch.manual_seed(0)
cfg = ModelConfig(vocab=64, d_model=128, n_layers=2, n_heads=4, d_ff=342, seq_len=64)
m = MemHiveLM(cfg).double()
cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
cos, sin = cos.double(), sin.double()
mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf"), dtype=torch.float64).triu(1)
idx = torch.randint(0, cfg.vocab, (4, cfg.seq_len))

with torch.no_grad():
    h0 = m.tok_emb(idx)
    h1 = m.layers[0](h0, cos, sin, mask)
h1 = h1.detach().requires_grad_(True)
l1_out = m.layers[1](h1, cos, sin, mask)
h_fin = l1_out * torch.rsqrt(l1_out.pow(2).mean(-1, keepdim=True) + 1e-6) * m.norm_f.weight
loss_ref = F.cross_entropy(m.head(h_fin).reshape(-1, cfg.vocab), idx.reshape(-1))
grads_ref = torch.autograd.grad(loss_ref, [h1] + list(m.layers[1].parameters()), retain_graph=True)
# upstream gradient wrt layer-1 output (not wrt h1!)
dh_out = torch.autograd.grad(loss_ref, l1_out)[0]
# Build a fresh functional copy BEFORE any grad call (w values may share storage).
w = unflatten_layer(flatten_layer(m.layers[1]), cfg)
with torch.no_grad():
    out = layer_forward(h1.detach(), w, cfg, cos, sin, mask)
    print("fwd max diff:", (out - l1_out.detach()).abs().max().item())
w2 = {k: v.detach().clone().requires_grad_(True) for k, v in w.items()}
h1b = h1.detach().clone().requires_grad_(True)
out = layer_forward(h1b, w2, cfg, cos, sin, mask)
g = torch.autograd.grad(out, [h1b] + list(w2.values()), grad_outputs=dh_out.clone())
wgrads_ref = grads_ref[1:]
dh_ref = grads_ref[0]
print("dh_in max diff:", (g[0] - dh_ref).abs().max().item())
worst = 0.0
for gi, key, gr in zip(g[1:], LAYER_KEYS, wgrads_ref):
    d = (gi - gr).abs().max().item()
    worst = max(worst, d)
    print(f"{key:16s} max diff {d:.3e}")
print("WORST wgrad diff:", worst)

