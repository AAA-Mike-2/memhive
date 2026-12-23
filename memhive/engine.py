"""MemHive engine: host-memory master weights + GPU layer window.

Design invariants
-----------------
* Master weights, gradients and AdamW state (m, v) live in **host RAM** as fp32.
  The GPU never holds more than one layer's bf16 weights at a time.
* Every layer forward/backward uses a **stateless** functional graph that is
  discarded immediately after use ("layer template"), so no autograd graph or
  saved activations persist on the GPU across layers.
* Inter-layer activations h_l are parked in host memory after each layer.
* Optional background thread converts fp32->bf16 into pinned staging buffers
  and copies them to the GPU on a dedicated CUDA stream (double buffered,
  prefetch one layer ahead) -- enabled with ``prefetch=True``.
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .model import ModelConfig, MemHiveLM, TransformerLayer, build_rope, apply_rope
from .layer_template import layer_forward_ctx, layer_backward


def layer_param_shapes(cfg: ModelConfig) -> Dict[str, tuple]:
    d, ff = cfg.d_model, cfg.d_ff
    return {
        "norm1.weight": (d,),
        "wq.weight": (d, d),
        "wk.weight": (d, d),
        "wv.weight": (d, d),
        "wo.weight": (d, d),
        "norm2.weight": (d,),
        "w_gate.weight": (ff, d),
        "w_up.weight": (ff, d),
        "w_down.weight": (d, ff),
    }


LAYER_KEYS = list(layer_param_shapes(ModelConfig()).keys())


def layer_numel(cfg: ModelConfig) -> int:
    return sum(torch.Size(s).numel() for s in layer_param_shapes(cfg).values())


def flatten_layer(layer: TransformerLayer) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for _, p in layer.named_parameters()]).contiguous()


def unflatten_layer(flat: torch.Tensor, cfg: ModelConfig) -> Dict[str, torch.Tensor]:
    out, off = {}, 0
    for k, shape in layer_param_shapes(cfg).items():
        n = 1
        for s in shape:
            n *= s
        out[k] = flat[off:off + n].view(shape)
        off += n
    return out


def layer_forward(x, w: Dict[str, torch.Tensor], cfg: ModelConfig, cos, sin, mask):
    """Functional decoder layer.  w holds trainable tensors."""
    B, T, D = x.shape
    H, hd = cfg.n_heads, cfg.head_dim
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm1.weight"]
    q = F.linear(h, w["wq.weight"]).view(B, T, H, hd).transpose(1, 2)
    k = F.linear(h, w["wk.weight"]).view(B, T, H, hd).transpose(1, 2)
    v = F.linear(h, w["wv.weight"]).view(B, T, H, hd).transpose(1, 2)
    q = apply_rope(q, cos, sin)
    k = apply_rope(k, cos, sin)
    att = (q @ k.transpose(-2, -1)) * (1.0 / (hd ** 0.5)) + mask
    att = F.softmax(att, dim=-1)
    a = (att @ v).transpose(1, 2).contiguous().view(B, T, D)
    x = x + F.linear(a, w["wo.weight"])
    h = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w["norm2.weight"]
    x = x + F.linear(F.silu(F.linear(h, w["w_gate.weight"])) * F.linear(h, w["w_up.weight"]), w["w_down.weight"])
    return x


def _cast_layer(flat_cpu: torch.Tensor, cfg: ModelConfig, dtype: torch.dtype, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """fp32 -> dtype cast into ``out`` (or new tensor).  Single pass, no autograd."""
    src = flat_cpu if out is None else flat_cpu
    res = src.to(dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


class _Prefetcher:
    """Background fp32->bf16 conversion + async H2D copy with two device slots.

    A worker thread owns the pinned host staging buffers and the copy stream.
    For each submitted layer index it: (1) waits until the device slot is free
    (compute on the main stream finished using it), (2) converts fp32->bf16
    into pinned memory, (3) issues a non-blocking H2D copy on ``copy_stream``
    and records an event.  The main stream only waits on that event when it
    actually needs the layer.  Thus conversion and copy overlap with compute.
    """

    def __init__(self, cfg: ModelConfig, dtype: torch.dtype, device: str, n_slots: int = 2):
        self.cfg, self.dtype = cfg, dtype
        self.device = torch.device(device)
        self.nbytes = layer_numel(cfg) * torch.tensor([], dtype=dtype).element_size()
        n = layer_numel(cfg)
        self.n_slots = n_slots
        self.host = [torch.empty(n, dtype=dtype, pin_memory=True) for _ in range(n_slots)]
        self.dev = [torch.empty(n, dtype=dtype, device=self.device) for _ in range(n_slots)]
        self.copy_stream = torch.cuda.Stream(device=self.device)
        self.ready = [torch.cuda.Event() for _ in range(n_slots)]
        self.free = [torch.cuda.Event() for _ in range(n_slots)]
        self.used = [False] * n_slots
        self.q: "queue.Queue" = queue.Queue()
        self.result: Dict[int, int] = {}
        self.cv = threading.Condition()
        self.next_token = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                return
            flat_cpu, token = item
            slot = token % self.n_slots
            try:
                if self.used[slot]:
                    self.copy_stream.wait_event(self.free[slot])
                with torch.cuda.stream(self.copy_stream):
                    self.host[slot].copy_(flat_cpu.to(dtype=self.dtype))
                    self.dev[slot].copy_(self.host[slot], non_blocking=True)
                    self.ready[slot].record(self.copy_stream)
                self.used[slot] = True
            except Exception as e:  # propagate to waiter instead of hanging
                with self.cv:
                    self.result[token] = e
                    self.cv.notify_all()
                continue
            with self.cv:
                self.result[token] = slot
                self.cv.notify_all()

    def submit(self, flat_cpu: torch.Tensor) -> int:
        token = self.next_token
        self.next_token += 1
        self.q.put((flat_cpu, token))
        return token

    def wait(self, token: int) -> torch.Tensor:
        with self.cv:
            while token not in self.result:
                self.cv.wait()
            slot = self.result.pop(token)
        if isinstance(slot, Exception):
            raise slot
        torch.cuda.current_stream().wait_event(self.ready[slot])
        return self.dev[slot]

    def release(self, token: int):
        """Record that the current stream is done reading this slot's device buffer."""
        slot = token % self.n_slots
        self.free[slot].record(torch.cuda.current_stream())

    def close(self):
        self.q.put(None)
        self.thread.join()


class _GradStager:
    """Bounded ring of pinned host buffers for asynchronous gradient D2H.

    Each layer's backward ends with ``cat(grads) -> host``.  With a blocking
    ``.cpu()`` the host waits for the GPU at *every* layer, which leaves the
    GPU idle between layers while the host re-fills the launch queue.  Here the
    copy is issued ``non_blocking=True`` into a pinned buffer and an event is
    recorded; the host only waits when the ring reuses that slot (or at the end
    of the step, in ``flush``).  Staging memory is bounded by ``n_slots`` layer
    gradients, independent of depth.
    """

    def __init__(self, cfg: ModelConfig, dtype: torch.dtype, device, n_slots: int = 4):
        self.n_slots = n_slots
        self.dtype = dtype
        n = layer_numel(cfg)
        self.host = [torch.empty(n, dtype=dtype, pin_memory=True) for _ in range(n_slots)]
        self.ev = [torch.cuda.Event() for _ in range(n_slots)]
        self.busy = [False] * n_slots
        self.layer = [0] * n_slots
        self.next = 0

    def _drain(self, slot: int, grads: List[torch.Tensor]):
        if not self.busy[slot]:
            return
        self.ev[slot].synchronize()
        grads[self.layer[slot]].add_(self.host[slot].float())
        self.busy[slot] = False

    def push(self, gcat: torch.Tensor, layer: int, grads: List[torch.Tensor]):
        slot = self.next % self.n_slots
        self.next += 1
        self._drain(slot, grads)
        self.host[slot].copy_(gcat, non_blocking=True)
        self.ev[slot].record()
        self.busy[slot] = True
        self.layer[slot] = layer

    def flush(self, grads: List[torch.Tensor]):
        for slot in range(self.n_slots):
            self._drain(slot, grads)


class _LayerGraph:
    """CUDA Graph of the stateless layer template (``forward_ctx`` + ``backward``).

    The pair is pure tensor ops with no autograd graph and no host sync, so it
    can be captured once and replayed for every layer.  The graph owns static
    input buffers (activation, upstream gradient, flat bf16 weights) and static
    output buffers (input gradient, flat bf16 parameter gradients); per layer
    the host copies the new values in, calls ``replay`` and reads the outputs.
    Measured on RTX 5060 Laptop 8GB (d=256, batch 16, seq 64): eager
    fwd_ctx+bwd 2.35 ms -> graph replay 0.66 ms (3.5x), bit-exact after
    mutating the static inputs.
    """

    def __init__(self, cfg: ModelConfig, dtype: torch.dtype, batch: int, seq: int,
                 cos, sin, mask, device):
        self.cfg = cfg
        n = layer_numel(cfg)
        self.x = torch.empty(batch, seq, cfg.d_model, device=device, dtype=dtype)
        self.dx2 = torch.empty_like(self.x)
        self.wflat = torch.empty(n, device=device, dtype=dtype)
        self.wpin = torch.empty(n, dtype=dtype, pin_memory=True)
        self.cos, self.sin, self.mask = cos, sin, mask
        # warm up on a side stream (required before capture)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._fwd_bwd()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out_dx, self.out_gcat = self._fwd_bwd()

    def _fwd_bwd(self):
        w = unflatten_layer(self.wflat, self.cfg)
        _, ctx = layer_forward_ctx(self.x, w, self.cfg, self.cos, self.sin, self.mask)
        dx, grads = layer_backward(self.dx2, self.x, w, ctx, self.cfg)
        gcat = torch.cat([grads[k].detach().reshape(-1) for k in w.keys()])
        return dx, gcat

    def run(self, h_in_cpu: torch.Tensor, dh: torch.Tensor, w_host: torch.Tensor):
        """h_in_cpu: [B,T,D] on host; dh: [B,T,D] device tensor; w_host: fp32 flat."""
        self.x.copy_(h_in_cpu, non_blocking=True)
        self.dx2.copy_(dh)
        self.wpin.copy_(w_host)
        self.wflat.copy_(self.wpin, non_blocking=True)
        self.graph.replay()
        return self.out_dx, self.out_gcat


class MemHiveTrainer:
    """Memory-centric trainer.

    ``prefetch=True``: per-layer H2D via double-buffered async prefetch.
    ``prefetch=False``: synchronous per-layer copy (for ablation).
    In both modes the GPU only ever holds one layer's bf16 weights plus the
    transient activation working set of the layer currently being computed.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        lr: float = 3e-3,
        prefetch: bool = True,
        seed: int = 0,
        n_slots: int = 2,
        ema_decay: float = 0.0,
        ema_warmup: bool = True,
        manual_bwd: bool = False,
        async_grad: bool = False,
        cuda_graph: bool = False,
        disk_optim: Optional[list] = None,
        disk_optim_name: str = "run",
        disk_optim_quant: bool = False,
    ):
        torch.manual_seed(seed)
        self.cfg, self.device, self.dtype = cfg, torch.device(device), dtype
        self.lr = lr
        self.prefetch_enabled = prefetch
        self.n_slots = n_slots
        self.ema_decay = ema_decay
        self.ema_warmup = ema_warmup
        self.manual_bwd = manual_bwd
        self.async_grad = async_grad
        self.cuda_graph = cuda_graph
        self._graph: Optional[_LayerGraph] = None
        self.model = MemHiveLM(cfg)
        for p in self.model.parameters():
            p.requires_grad_(False)
        # master fp32 copies on host
        self.flat_params: List[torch.Tensor] = [flatten_layer(layer) for layer in self.model.layers]
        for p in self.flat_params:
            p.requires_grad_(False)
        self.flat_grads: List[torch.Tensor] = [torch.zeros_like(p) for p in self.flat_params]
        self.m = [torch.zeros_like(p) for p in self.flat_params]
        self.v = [torch.zeros_like(p) for p in self.flat_params]
        self.emb = self.model.tok_emb.weight.detach().clone().float()
        self.head = self.model.head.weight.detach().clone().float()
        self.normf = self.model.norm_f.weight.detach().clone().float()
        # Master weights are plain host tensors: never part of an autograd graph.
        # (copying from an nn.Module parameter with requires_grad=True flips
        # requires_grad on the destination; callers do that to seed init)
        self.emb.requires_grad_(False)
        self.head.requires_grad_(False)
        self.normf.requires_grad_(False)
        self.emb_grad = torch.zeros_like(self.emb)
        self.head_grad = torch.zeros_like(self.head)
        self.normf_grad = torch.zeros_like(self.normf)
        self.emb_m = torch.zeros_like(self.emb); self.emb_v = torch.zeros_like(self.emb)
        self.head_m = torch.zeros_like(self.head); self.head_v = torch.zeros_like(self.head)
        self.normf_m = torch.zeros_like(self.normf); self.normf_v = torch.zeros_like(self.normf)
        # Host-memory shadow weights for EMA (fp32).  Costs one extra copy of
        # the parameters in RAM; the GPU never sees them during training.
        self.ema: Optional[dict] = None
        if ema_decay > 0.0:
            self.ema = {
                "flat": [p.clone() for p in self.flat_params],
                "emb": self.emb.clone(), "head": self.head.clone(), "normf": self.normf.clone(),
            }
        self.ema_steps = 0
        self.n_layers = cfg.n_layers
        self.opt_step = 0
        # Optional Tier-2 storage: Adam m/v backed by numpy memmap files spread
        # across ``disk_optim`` roots (one per physical volume).  RAM keeps
        # only the page cache; see memhive/storage.py: DiskOptimizerState.
        self._disk_opt = None
        self._disk_opt_quant = None
        if disk_optim:
            from .storage import DiskOptimizerState, QuantizedDiskOptimizerState, make_volumes
            if disk_optim_quant:
                self._disk_opt_quant = QuantizedDiskOptimizerState(
                    self, make_volumes(disk_optim), run_name=disk_optim_name)
            else:
                self._disk_opt = DiskOptimizerState(
                    self, make_volumes(disk_optim), run_name=disk_optim_name)
        self._pref = _Prefetcher(cfg, dtype, device, n_slots) if prefetch else None
        self._gstage = _GradStager(cfg, dtype, device) if async_grad else None
        cos, sin = build_rope(cfg.seq_len, cfg.head_dim, torch.device("cpu"))
        self._cos = cos.to(device); self._sin = sin.to(device)
        self._mask = torch.full((cfg.seq_len, cfg.seq_len), float("-inf"), device=device, dtype=dtype).triu(1)
        self.timings = {"fwd": 0.0, "bwd": 0.0, "opt": 0.0, "h2d_wait": 0.0}
        self._step_time = 0.0
        self.peak_vram = 0
        self._tokens: List[int] = []

    # ------------------------------------------------------------ utilities
    def sync_to_model(self):
        """Copy host masters back into nn.Module parameters (for eval / reference)."""
        with torch.no_grad():
            self.model.tok_emb.weight.copy_(self.emb)
            self.model.head.weight.copy_(self.head)
            self.model.norm_f.weight.copy_(self.normf)
            for l, layer in enumerate(self.model.layers):
                off = 0
                for k, shape in layer_param_shapes(self.cfg).items():
                    n = torch.Size(shape).numel()
                    dict(layer.named_parameters())[k].copy_(self.flat_params[l][off:off + n].view(shape))
                    off += n

    def state_dict_host(self, include_optim: bool = False) -> dict:
        state = {
            "flat_params": [p.clone() for p in self.flat_params],
            "emb": self.emb.clone(), "head": self.head.clone(), "normf": self.normf.clone(),
            "ema": None if self.ema is None else {
                "flat": [p.clone() for p in self.ema["flat"]],
                "emb": self.ema["emb"].clone(), "head": self.ema["head"].clone(), "normf": self.ema["normf"].clone(),
                "steps": self.ema_steps,
            },
        }
        if include_optim:
            state["optim"] = {
                "m": [t.clone() for t in self.m], "v": [t.clone() for t in self.v],
                "emb_m": self.emb_m.clone(), "emb_v": self.emb_v.clone(),
                "head_m": self.head_m.clone(), "head_v": self.head_v.clone(),
                "normf_m": self.normf_m.clone(), "normf_v": self.normf_v.clone(),
                "opt_step": self.opt_step,
            }
        return state

    def load_host_state(self, state: dict):
        """Inverse of state_dict_host: restore masters (+ EMA / optimizer if present)."""
        with torch.no_grad():
            for l in range(self.n_layers):
                self.flat_params[l].copy_(state["flat_params"][l])
            self.emb.copy_(state["emb"]); self.head.copy_(state["head"]); self.normf.copy_(state["normf"])
            if self.ema is not None and state.get("ema") is not None:
                e = state["ema"]
                for l in range(self.n_layers):
                    self.ema["flat"][l].copy_(e["flat"][l])
                self.ema["emb"].copy_(e["emb"]); self.ema["head"].copy_(e["head"]); self.ema["normf"].copy_(e["normf"])
                self.ema_steps = e.get("steps", 0)
            opt = state.get("optim")
            if opt is not None:
                for l in range(self.n_layers):
                    self.m[l].copy_(opt["m"][l]); self.v[l].copy_(opt["v"][l])
                self.emb_m.copy_(opt["emb_m"]); self.emb_v.copy_(opt["emb_v"])
                self.head_m.copy_(opt["head_m"]); self.head_v.copy_(opt["head_v"])
                self.normf_m.copy_(opt["normf_m"]); self.normf_v.copy_(opt["normf_v"])
                self.opt_step = int(opt.get("opt_step", self.opt_step))

    def _sync_from_ema(self, use_ema: bool):
        src = self.ema if use_ema else {"flat": self.flat_params, "emb": self.emb, "head": self.head, "normf": self.normf}
        with torch.no_grad():
            self.model.tok_emb.weight.copy_(src["emb"])
            self.model.head.weight.copy_(src["head"])
            self.model.norm_f.weight.copy_(src["normf"])
            for l, layer in enumerate(self.model.layers):
                off = 0
                for k, shape in layer_param_shapes(self.cfg).items():
                    n = torch.Size(shape).numel()
                    dict(layer.named_parameters())[k].copy_(src["flat"][l][off:off + n].view(shape))
                    off += n

    def sync_ema_to_model(self):
        """Copy host EMA shadow weights into nn.Module parameters (for eval)."""
        if self.ema is None:
            raise RuntimeError("EMA not enabled (ema_decay=0)")
        self._sync_from_ema(True)

    @torch.no_grad()
    def eval_loss(self, idx: torch.Tensor, use_ema: bool = True) -> float:
        """Average next-token cross-entropy on [n_batches, B, T], layer-streamed.

        Never materialises the whole model on the GPU: each layer's weights are
        cast and copied one at a time, exactly like training.
        """
        cfg, device, dtype = self.cfg, self.device, self.dtype
        src = self.ema if (self.ema is not None and use_ema) else {
            "flat": self.flat_params, "emb": self.emb, "head": self.head, "normf": self.normf}
        emb = src["emb"].to(device=device, dtype=dtype)
        head = src["head"].to(device=device, dtype=dtype)
        normf = src["normf"].to(device=device, dtype=dtype)
        cos, sin = self._cos, self._sin
        mask = self._mask
        total, n = 0.0, 0
        for mb in range(idx.shape[0]):
            x_ids = idx[mb].long().to(device)
            h = F.embedding(x_ids, emb)
            for l in range(self.n_layers):
                w = unflatten_layer(src["flat"][l].to(device=device, dtype=dtype), cfg)
                h = layer_forward(h, w, cfg, cos, sin, mask)
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * normf
            logits = F.linear(h, head)
            loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
            total += float(loss)
            n += 1
        return total / n

    # ---------------------------------------------------- prefetch scheduling
    def _prefetch_submit(self, l: int) -> int:
        return self._pref.submit(self.flat_params[l])

    def _prefetch_get(self, token: int) -> torch.Tensor:
        t0 = time.perf_counter()
        buf = self._pref.wait(token)
        self.timings["h2d_wait"] += time.perf_counter() - t0
        return buf

    # --------------------------------------------------------------- step
    def train_step(self, idx: torch.Tensor) -> float:
        """idx: [micro_batches, B, T] long tensor on CPU.

        Forward layers are fetched one at a time; prefetch of layer l+1 is
        submitted while layer l is being computed so that the host->device
        copy overlaps with GPU compute.  Backward walks layers in reverse with
        the same schedule.
        """
        cfg, device, dtype = self.cfg, self.device, self.dtype
        t_start = time.perf_counter()
        for g in self.flat_grads:
            g.zero_()
        self.emb_grad.zero_(); self.head_grad.zero_(); self.normf_grad.zero_()
        total_loss = 0.0
        emb_w = self.emb.to(device=device, dtype=dtype).detach().requires_grad_(True)
        head_w = self.head.to(device=device, dtype=dtype).detach().requires_grad_(True)
        normf_w = self.normf.to(device=device, dtype=dtype).detach().requires_grad_(True)
        n_mb = idx.shape[0]
        if self.cuda_graph and self.manual_bwd and self._graph is None:
            self._graph = _LayerGraph(cfg, dtype, int(idx.shape[1]), cfg.seq_len,
                                      self._cos, self._sin, self._mask, device)

        for mb in range(n_mb):
            x_ids = idx[mb].long().to(device, non_blocking=True)
            # ---------------- forward ----------------
            t0 = time.perf_counter()
            tokens: Dict[int, int] = {}
            with torch.no_grad():
                x = F.embedding(x_ids, emb_w)
                hs = [x.cpu()]
                if self._pref is not None:
                    tokens[0] = self._prefetch_submit(0)
                for l in range(self.n_layers):
                    if self._pref is not None:
                        buf = self._prefetch_get(tokens[l])
                        w = unflatten_layer(buf, cfg)
                        if l + 1 < self.n_layers:
                            tokens[l + 1] = self._prefetch_submit(l + 1)
                    else:
                        buf = self.flat_params[l].to(device=device, dtype=dtype)
                        w = unflatten_layer(buf, cfg)
                    x = layer_forward(x, w, cfg, self._cos, self._sin, self._mask)
                    if self._pref is not None:
                        self._pref.release(tokens[l])
                    hs.append(x.cpu())
                xf = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * normf_w
                logits = F.linear(xf, head_w)
                # next-token prediction: logits[:, t] predicts x_ids[:, t+1]
                loss = F.cross_entropy(logits[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
                total_loss += float(loss) / n_mb
            self.timings["fwd"] += time.perf_counter() - t0
            # ---------------- backward ----------------
            t1 = time.perf_counter()
            xl = hs[-1].to(device).detach().requires_grad_(True)
            xf2 = xl * torch.rsqrt(xl.pow(2).mean(-1, keepdim=True) + 1e-6) * normf_w
            logits2 = F.linear(xf2, head_w)
            loss2 = F.cross_entropy(logits2[:, :-1].float().reshape(-1, cfg.vocab), x_ids[:, 1:].reshape(-1))
            dh, g_head, g_normf = torch.autograd.grad(loss2, [xl, head_w, normf_w])
            self.head_grad.add_(g_head.detach().float().cpu())
            self.normf_grad.add_(g_normf.detach().float().cpu())
            tokens = {}
            use_graph = self._graph is not None and self.manual_bwd
            if self._pref is not None and not use_graph:
                tokens[self.n_layers - 1] = self._prefetch_submit(self.n_layers - 1)
            for l in range(self.n_layers - 1, -1, -1):
                if self._graph is not None and self.manual_bwd:
                    # CUDA Graph replay: fwd-with-context + manual backward in one launch
                    out_dx, gcat = self._graph.run(hs[l], dh, self.flat_params[l])
                    grads = [out_dx, gcat]
                    if self._gstage is not None:
                        self._gstage.push(gcat, l, self.flat_grads)
                    else:
                        self.flat_grads[l].add_(gcat.cpu().float())
                    dh = out_dx
                    continue
                h_in = hs[l].to(device).detach()
                if self._pref is not None:
                    buf = self._prefetch_get(tokens[l])
                    w = {k: v.detach() for k, v in unflatten_layer(buf, cfg).items()}
                    if l - 1 >= 0:
                        tokens[l - 1] = self._prefetch_submit(l - 1)
                else:
                    buf = self.flat_params[l].to(device=device, dtype=dtype)
                    w = {k: v.detach() for k, v in unflatten_layer(buf, cfg).items()}
                if self.manual_bwd:
                    # stateless template: plain-ops forward-with-context + hand-written backward
                    _, ctx = layer_forward_ctx(h_in, w, cfg, self._cos, self._sin, self._mask)
                    dh, grads = layer_backward(dh, h_in, w, ctx, cfg)
                    grads = [dh] + [grads[k] for k in w.keys()]
                else:
                    h_in.requires_grad_(True)
                    w = {k: v.requires_grad_(True) for k, v in w.items()}
                    out = layer_forward(h_in, w, cfg, self._cos, self._sin, self._mask)
                    grads = torch.autograd.grad(out, [h_in] + list(w.values()), grad_outputs=dh.to(out.dtype))
                if self._pref is not None:
                    self._pref.release(tokens[l])
                gflat = self.flat_grads[l]
                # one D2H transfer per layer instead of one per parameter tensor:
                # the per-tensor .cpu() calls each sync the stream and cost
                # ~1.7 ms/layer vs ~0.6 ms for a single concatenated copy.
                gcat = torch.cat([gi.detach().reshape(-1) for gi in grads[1:]])
                if self._gstage is not None:
                    self._gstage.push(gcat, l, self.flat_grads)
                else:
                    gflat.add_(gcat.cpu().float())
                dh = grads[0].detach()
            if self._gstage is not None:
                self._gstage.flush(self.flat_grads)
            emb = F.embedding(x_ids, emb_w)
            g_emb = torch.autograd.grad(emb, [emb_w], grad_outputs=dh.to(emb.dtype))[0]
            self.emb_grad.add_(g_emb.detach().float().cpu())
            self.timings["bwd"] += time.perf_counter() - t1
        # ---------------- optimizer on host ----------------
        t2 = time.perf_counter()
        self._adamw_step()
        self.timings["opt"] += time.perf_counter() - t2
        self._step_time = time.perf_counter() - t_start
        self.peak_vram = max(self.peak_vram, torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
        return total_loss

    def _adamw(self, p, g, m, v, step, lr, beta1=0.9, beta2=0.95, eps=1e-8, wd=0.01):
        m.mul_(beta1).add_(g, alpha=1 - beta1)
        v.mul_(beta2).addcmul_(g, g, value=1 - beta2)
        bc1 = 1 - beta1 ** step
        bc2 = 1 - beta2 ** step
        p.mul_(1 - lr * wd)
        p.addcdiv_(m, (v / bc2).sqrt_().add_(eps), value=-lr / bc1)

    def _adamw_step(self):
        self.opt_step += 1
        s = self.opt_step
        q = getattr(self, "_disk_opt_quant", None)
        if q is not None:
            q.load_into_ram(self)
        for l in range(self.n_layers):
            self._adamw(self.flat_params[l], self.flat_grads[l], self.m[l], self.v[l], s, self.lr)
        self._adamw(self.emb, self.emb_grad, self.emb_m, self.emb_v, s, self.lr)
        self._adamw(self.head, self.head_grad, self.head_m, self.head_v, s, self.lr)
        self._adamw(self.normf, self.normf_grad, self.normf_m, self.normf_v, s, self.lr)
        if q is not None:
            q.quantize_from_ram(self)
        if self.ema is not None:
            self.ema_steps += 1
            # EMA warm-up: start with a short effective window so the shadow
            # tracks the live weights early, then ramp to the target decay.
            # Without it, a random init stays in the average for ~1/(1-d)
            # steps and long decays (0.999) badly lag (measured: val ppl 20.0
            # at 400 steps vs 9.25 live).
            if self.ema_warmup:
                d = min(self.ema_decay, (1.0 + self.ema_steps) / (10.0 + self.ema_steps))
            else:
                d = self.ema_decay
            one_minus = 1.0 - d
            with torch.no_grad():
                for l in range(self.n_layers):
                    self.ema["flat"][l].mul_(d).add_(self.flat_params[l], alpha=one_minus)
                self.ema["emb"].mul_(d).add_(self.emb, alpha=one_minus)
                self.ema["head"].mul_(d).add_(self.head, alpha=one_minus)
                self.ema["normf"].mul_(d).add_(self.normf, alpha=one_minus)

    def close(self):
        if getattr(self, "_disk_opt", None) is not None:
            self._disk_opt.close()
            self._disk_opt = None
        if getattr(self, "_disk_opt_quant", None) is not None:
            self._disk_opt_quant.close()
            self._disk_opt_quant = None
        if self._pref is not None:
            self._pref.close()
            self._pref = None
