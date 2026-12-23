"""Tier-2 storage for MemHive: multi-volume sharded checkpoints + disk-backed
optimizer state.

Design (see docs/architecture_4tier.md):
  * Tier 0 VRAM  : current layer bf16 weights + activations (engine.py)
  * Tier 1 RAM   : fp32 masters, grads, Adam m/v, optional EMA (engine.py)
  * Tier 2 SSD   : (a) sharded checkpoints spread over several volumes and
                   written/read in parallel; (b) optional disk-backed Adam
                   state (numpy memmap) for models whose optimizer state no
                   longer fits in the RAM budget.

Volumes are plain directories, one per physical volume, e.g.
    E:/memhive_store, F:/memhive_store
The system volume (C:) is never used by default.

Checkpoint layout (atomic commit):
    <index_dir>/<name>/manifest.json            <- committed last (os.replace)
    <volume_root>/<name>/shard-0000.bin ...     <- raw little-endian float32
Manifest records per-tensor (name, shape, shard, offset, nbytes) and a
sha256 per shard; load verifies every checksum before touching the trainer.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

FORMAT_VERSION = 1


# --------------------------------------------------------------------------- volumes
@dataclass
class Volume:
    name: str
    root: str

    def free_bytes(self) -> int:
        try:
            return shutil.disk_usage(self.root).free
        except OSError:
            return 0

    def total_bytes(self) -> int:
        try:
            return shutil.disk_usage(self.root).total
        except OSError:
            return 0


def make_volumes(roots: Sequence[str], mkdir: bool = True) -> List[Volume]:
    vols = []
    seen: Dict[str, int] = {}
    for r in roots:
        r = os.path.abspath(r)
        if mkdir:
            os.makedirs(r, exist_ok=True)
        name = os.path.splitdrive(r)[0].rstrip(":") or os.path.basename(r)
        # two store roots on the same drive must stay distinguishable
        if name in seen:
            seen[name] += 1
            name = f"{name}{seen[name]}"
        else:
            seen[name] = 0
        vols.append(Volume(name=name, root=r))
    return vols


def plan_weights(vols: Sequence[Volume], reserve_bytes: int = 2 << 30) -> List[float]:
    """Share of bytes each volume should take, proportional to usable free space."""
    usable = [max(0, v.free_bytes() - reserve_bytes) for v in vols]
    tot = sum(usable)
    if tot <= 0:
        return [1.0 / len(vols)] * len(vols)
    return [u / tot for u in usable]


# --------------------------------------------------------------------------- state flattening
def flatten_state(tr, include_optim: bool = True, include_ema: bool = True
                  ) -> List[Tuple[str, torch.Tensor]]:
    """Ordered (name, tensor) view of trainer state WITHOUT cloning tensors."""
    out: List[Tuple[str, torch.Tensor]] = []
    for i, p in enumerate(tr.flat_params):
        out.append((f"flat_params.{i}", p))
    out += [("emb", tr.emb), ("head", tr.head), ("normf", tr.normf)]
    if include_ema and tr.ema is not None:
        for i, p in enumerate(tr.ema["flat"]):
            out.append((f"ema.flat.{i}", p))
        out += [("ema.emb", tr.ema["emb"]), ("ema.head", tr.ema["head"]),
                ("ema.normf", tr.ema["normf"])]
    if include_optim:
        for i, p in enumerate(tr.m):
            out.append((f"optim.m.{i}", p))
        for i, p in enumerate(tr.v):
            out.append((f"optim.v.{i}", p))
        for n in ("emb", "head", "normf"):
            out.append((f"optim.{n}_m", getattr(tr, f"{n}_m")))
            out.append((f"optim.{n}_v", getattr(tr, f"{n}_v")))
    return out


def state_meta(tr, include_optim: bool = True, include_ema: bool = True) -> dict:
    return {
        "n_layers": tr.n_layers,
        "opt_step": int(tr.opt_step),
        "ema_steps": int(tr.ema_steps),
        "has_ema": tr.ema is not None,
        "include_optim": include_optim,
        "include_ema": include_ema,
    }


def _tensor_bytes(t: torch.Tensor) -> memoryview:
    a = t.detach().to("cpu", torch.float32).contiguous().numpy()
    return memoryview(a.view(np.uint8).reshape(-1))


# --------------------------------------------------------------------------- sharded checkpoint
@dataclass
class SaveResult:
    wall_s: float
    total_bytes: int
    shards: int
    volumes: Dict[str, int]
    throughput_mb_s: float
    manifest: str


def _write_shard(path: str, payload: bytes) -> None:
    tmp = path + ".tmp"
    with open(tmp, "wb", buffering=0) as f:
        f.write(payload)
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(tr, index_dir: str, name: str, vols: Sequence[Volume],
                    include_optim: bool = True, include_ema: bool = True,
                    shard_bytes: int = 64 << 20, workers: Optional[int] = None
                    ) -> SaveResult:
    """Write a sharded checkpoint atomically. Manifest is committed last."""
    t0 = time.perf_counter()
    ckpt_index = os.path.join(index_dir, name)
    os.makedirs(ckpt_index, exist_ok=True)
    tensors = flatten_state(tr, include_optim, include_ema)
    w = plan_weights(vols)
    # assign each tensor to a volume (largest-first greedy on weighted capacity)
    vol_used = [0] * len(vols)
    vol_bytes = [0] * len(vols)
    assigned: List[Tuple[int, str, torch.Tensor]] = []
    for nm, t in sorted(tensors, key=lambda kv: -kv[1].numel()):
        nb = t.numel() * 4
        # pick volume with smallest (used / weight)
        vi = min(range(len(vols)), key=lambda i: vol_used[i] / max(w[i], 1e-9))
        vol_used[vi] += nb
        vol_bytes[vi] += nb
        assigned.append((vi, nm, t))
    # per-volume shard grouping, ordered by name for determinism
    entries: List[dict] = []
    shard_jobs: List[Tuple[str, str, bytearray]] = []
    per_vol: Dict[int, List[Tuple[str, torch.Tensor]]] = {}
    for vi, nm, t in assigned:
        per_vol.setdefault(vi, []).append((nm, t))
    for vi in sorted(per_vol):
        vol = vols[vi]
        vdir = os.path.join(vol.root, name)
        os.makedirs(vdir, exist_ok=True)
        items = sorted(per_vol[vi], key=lambda kv: kv[0])
        cur = bytearray()
        shard_idx = 0
        cur_entries: List[dict] = []

        def flush_shard():
            nonlocal cur, shard_idx, cur_entries
            if not cur_entries:
                return
            fname = f"shard-{shard_idx:04d}.bin"
            shard_jobs.append((vol.root, name, fname, bytes(cur)))
            for e in cur_entries:
                e["shard"] = os.path.join(vol.root, name, fname)
                entries.append(e)
            shard_idx += 1
            cur = bytearray()
            cur_entries = []

        for nm, t in items:
            mv = _tensor_bytes(t)
            if cur and len(cur) + len(mv) > shard_bytes:
                flush_shard()
            off = len(cur)
            cur += mv
            cur_entries.append({"name": nm, "shape": list(t.shape),
                                "dtype": "float32", "offset": off,
                                "nbytes": len(mv)})
        flush_shard()

    # parallel write + fsync per shard (threads on different volumes overlap)
    n_workers = workers or max(1, len(vols))
    hashes: Dict[str, str] = {}
    lock = threading.Lock()

    def job(j):
        vol_root, cname, fname, payload = j
        path = os.path.join(vol_root, cname, fname)
        _write_shard(path, payload)
        h = hashlib.sha256(payload).hexdigest()
        with lock:
            hashes[path] = h

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(job, shard_jobs))

    manifest = {
        "format": FORMAT_VERSION,
        "name": name,
        "created": time.time(),
        "meta": state_meta(tr, include_optim, include_ema),
        "tensors": entries,
        "shards": [{"path": os.path.join(vr, name, fn), "sha256": hashes[os.path.join(vr, name, fn)],
                    "bytes": len(payload)}
                   for vr, cname, fn, payload in shard_jobs],
        "total_bytes": sum(len(p) for *_, p in shard_jobs),
        "volumes": {v.name: vol_bytes[i] for i, v in enumerate(vols)},
    }
    mpath = os.path.join(ckpt_index, "manifest.json")
    tmp = mpath + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, mpath)  # atomic commit point
    wall = time.perf_counter() - t0
    return SaveResult(wall_s=wall, total_bytes=manifest["total_bytes"],
                      shards=len(shard_jobs), volumes=manifest["volumes"],
                      throughput_mb_s=manifest["total_bytes"] / 1e6 / wall,
                      manifest=mpath)


@dataclass
class LoadResult:
    wall_s: float
    total_bytes: int
    shards: int
    throughput_mb_s: float
    verified: bool
    manifest: str


def load_checkpoint(tr, index_dir: str, name: str,
                    workers: Optional[int] = None) -> LoadResult:
    """Verify every shard checksum, then restore state into ``tr`` in place."""
    t0 = time.perf_counter()
    mpath = os.path.join(index_dir, name, "manifest.json")
    with open(mpath, "r", encoding="utf-8") as f:
        m = json.load(f)
    if m.get("format") != FORMAT_VERSION:
        raise ValueError(f"unsupported checkpoint format {m.get('format')}")
    meta = m["meta"]
    if int(meta["n_layers"]) != int(tr.n_layers):
        raise ValueError(f"layer count mismatch: ckpt {meta['n_layers']} vs model {tr.n_layers}")

    def read_shard(s):
        with open(s["path"], "rb") as f:
            data = f.read()
        if hashlib.sha256(data).hexdigest() != s["sha256"]:
            raise ValueError(f"checksum mismatch for {s['path']}")
        return s["path"], data

    n_workers = workers or max(1, min(len(m["shards"]), 8))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        blobs = dict(ex.map(read_shard, m["shards"]))

    targets: Dict[str, torch.Tensor] = {}
    for nm, t in flatten_state(tr, include_optim=True, include_ema=True):
        targets[nm] = t
    with torch.no_grad():
        for e in m["tensors"]:
            nm = e["name"]
            if nm not in targets:
                continue
            data = blobs[e["shard"]]
            raw = np.frombuffer(data, dtype=np.float32, count=e["nbytes"] // 4,
                                offset=e["offset"])
            src = torch.from_numpy(raw.copy()).view(*e["shape"])
            targets[nm].copy_(src)
    if meta.get("include_optim"):
        tr.opt_step = int(meta.get("opt_step", tr.opt_step))
    if tr.ema is not None and meta.get("has_ema"):
        tr.ema_steps = int(meta.get("ema_steps", tr.ema_steps))
    wall = time.perf_counter() - t0
    total = sum(s["bytes"] for s in m["shards"])
    return LoadResult(wall_s=wall, total_bytes=total, shards=len(m["shards"]),
                      throughput_mb_s=total / 1e6 / wall, verified=True,
                      manifest=mpath)


def list_checkpoints(index_dir: str) -> List[str]:
    if not os.path.isdir(index_dir):
        return []
    return sorted(d for d in os.listdir(index_dir)
                  if os.path.isfile(os.path.join(index_dir, d, "manifest.json")))


def prune_checkpoints(index_dir: str, name: str, keep: int = 2) -> int:
    """Delete the oldest checkpoints beyond ``keep`` (manifests + shards)."""
    names = list_checkpoints(index_dir)
    victims = names[:-keep] if keep > 0 else names
    removed = 0
    for v in victims:
        mpath = os.path.join(index_dir, v, "manifest.json")
        try:
            m = json.load(open(mpath, "r", encoding="utf-8"))
            for s in m["shards"]:
                try:
                    os.remove(s["path"])
                except OSError:
                    pass
            shutil.rmtree(os.path.join(index_dir, v), ignore_errors=True)
            removed += 1
        except OSError:
            pass
    return removed


# --------------------------------------------------------------------------- disk-backed optimizer
class DiskOptimizerState:
    """Adam m/v tensors backed by numpy memmap files spread over volumes.

    RAM only holds what the OS page cache keeps; under pressure pages are
    evictable file-backed pages, so optimizer state no longer has to fit in
    the RAM budget.  In-place torch ops on these tensors write through the
    mapping; call flush() before checkpointing / exit.
    """

    def __init__(self, tr, vols: Sequence[Volume], run_name: str = "run"):
        self.vols = list(vols)
        self.dir = os.path.join(vols[0].root, "_offload", run_name)
        self.files: Dict[str, str] = {}
        self.mmaps: Dict[str, np.memmap] = {}
        self._idx = 0
        n = len(tr.flat_params)
        # m then v per layer, then emb/head/normf m/v — deterministic round robin
        specs: List[Tuple[str, torch.Tensor, torch.Tensor]] = []
        for i in range(n):
            specs.append((f"m.{i}", tr.m[i], tr.flat_params[i]))
            specs.append((f"v.{i}", tr.v[i], tr.flat_params[i]))
        for nm in ("emb", "head", "normf"):
            specs.append((f"m.{nm}", getattr(tr, f"{nm}_m"), getattr(tr, nm)))
            specs.append((f"v.{nm}", getattr(tr, f"{nm}_v"), getattr(tr, nm)))
        for key, tensor, like in specs:
            vol = self.vols[self._idx % len(self.vols)]
            self._idx += 1
            d = os.path.join(vol.root, "_offload", run_name)
            os.makedirs(d, exist_ok=True)
            path = os.path.join(d, f"{key}.bin")
            arr = np.memmap(path, dtype=np.float32, mode="w+", shape=tuple(like.shape))
            arr[:] = 0.0
            arr.flush()
            t = torch.from_numpy(arr)
            self.files[key] = path
            self.mmaps[key] = arr
            if key.startswith("m."):
                dst = tr.m[int(key[2:])] if key[2:].isdigit() else getattr(tr, f"{key[2:]}_m")
            else:
                dst = tr.v[int(key[2:])] if key[2:].isdigit() else getattr(tr, f"{key[2:]}_v")
            # re-point trainer attribute to the mmap-backed tensor
            self._replace(tr, key, t)

    @staticmethod
    def _replace(tr, key: str, t: torch.Tensor):
        kind, name = key.split(".", 1)
        if name.isdigit():
            (tr.m if kind == "m" else tr.v)[int(name)] = t
        else:
            setattr(tr, f"{name}_{kind}", t)

    def flush(self):
        for arr in self.mmaps.values():
            try:
                arr.flush()
            except Exception:
                pass

    def close(self):
        self.flush()
        for arr in self.mmaps.values():
            try:
                arr._mmap.close()
            except Exception:
                pass
        self.mmaps.clear()


class QuantizedDiskOptimizerState:
    """Block-wise int8 Adam m/v persisted on disk (FlashOptim / 8-bit Adam style).

    Persistent state per parameter: int8 values + one fp32 scale per ``block``
    elements (~1.004 B/param instead of 4 B/param for each of m and v, i.e.
    16 B -> ~9 B per parameter for P+G+M+V).  The trainer keeps a transient
    fp32 working copy in RAM; ``load_into_ram()`` runs before the AdamW math
    and ``quantize_from_ram()`` writes the rounded state back after it.
    Files are round-robined over ``vols`` like DiskOptimizerState.
    """

    def __init__(self, tr, vols: Sequence[Volume], run_name: str = "run",
                 block: int = 1024):
        self.vols = list(vols)
        self.block = int(block)
        self.files: Dict[str, str] = {}
        self._q: Dict[str, np.memmap] = {}
        self._s: Dict[str, np.memmap] = {}
        self._shape: Dict[str, Tuple[int, ...]] = {}
        self._idx = 0
        self._persisted_bytes = 0
        specs: List[Tuple[str, torch.Tensor]] = []
        for i in range(len(tr.flat_params)):
            specs.append((f"m.{i}", tr.m[i]))
            specs.append((f"v.{i}", tr.v[i]))
        for nm in ("emb", "head", "normf"):
            specs.append((f"m.{nm}", getattr(tr, f"{nm}_m")))
            specs.append((f"v.{nm}", getattr(tr, f"{nm}_v")))
        for key, t in specs:
            vol = self.vols[self._idx % len(self.vols)]
            self._idx += 1
            d = os.path.join(vol.root, "_offload_q", run_name)
            os.makedirs(d, exist_ok=True)
            numel = t.numel()
            nblk = (numel + self.block - 1) // self.block
            qpath = os.path.join(d, f"{key}.int8")
            spath = os.path.join(d, f"{key}.scale")
            q = np.memmap(qpath, dtype=np.int8, mode="w+", shape=(numel,))
            sc = np.memmap(spath, dtype=np.float32, mode="w+", shape=(nblk,))
            q[:] = 0
            sc[:] = 1.0
            self._q[key] = q
            self._s[key] = sc
            self._shape[key] = tuple(t.shape)
            self.files[key] = qpath
            self._persisted_bytes += numel + nblk * 4

    def _ram_tensors(self, tr) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for i in range(len(tr.flat_params)):
            out[f"m.{i}"] = tr.m[i]
            out[f"v.{i}"] = tr.v[i]
        for nm in ("emb", "head", "normf"):
            out[f"m.{nm}"] = getattr(tr, f"{nm}_m")
            out[f"v.{nm}"] = getattr(tr, f"{nm}_v")
        return out

    def load_into_ram(self, tr):
        ram = self._ram_tensors(tr)
        for key, dst in ram.items():
            q = self._q[key]
            sc = self._s[key]
            x = q.astype(np.float32)
            # pad-free block dequantize: broadcast per block over the flat vector
            nblk = sc.shape[0]
            padded = nblk * self.block
            if x.shape[0] != padded:
                x = np.concatenate([x, np.zeros(padded - x.shape[0], dtype=np.float32)])
            x = (x.reshape(nblk, self.block) * sc[:, None]).reshape(-1)[:dst.numel()]
            if key.startswith("v."):
                # v was stored as sqrt(v): second moment is tiny early in training
                # and linear int8 would round it to zero, making Adam divide by eps.
                x = np.square(x)
            dst.copy_(torch.from_numpy(x).view(dst.shape))

    def quantize_from_ram(self, tr):
        ram = self._ram_tensors(tr)
        for key, src in ram.items():
            x = src.detach().float().cpu().contiguous().numpy().reshape(-1)
            if key.startswith("v."):
                x = np.sqrt(np.maximum(x, 0.0))
            nblk = self._s[key].shape[0]
            padded = nblk * self.block
            if x.shape[0] != padded:
                x = np.concatenate([x, np.zeros(padded - x.shape[0], dtype=np.float32)])
            xb = x.reshape(nblk, self.block)
            sc = (np.abs(xb).max(axis=1) / 127.0).astype(np.float32)
            sc[sc == 0] = 1.0
            q = np.rint(xb / sc[:, None]).clip(-127, 127).astype(np.int8).reshape(-1)
            self._s[key][:] = sc
            self._q[key][:] = q[: self._q[key].shape[0]]

    @property
    def persisted_bytes(self) -> int:
        return self._persisted_bytes

    def flush(self):
        for arr in list(self._q.values()) + list(self._s.values()):
            try:
                arr.flush()
            except Exception:
                pass

    def close(self):
        self.flush()
        for arr in list(self._q.values()) + list(self._s.values()):
            try:
                arr._mmap.close()
            except Exception:
                pass
        self._q.clear()
        self._s.clear()
