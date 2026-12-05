"""Standalone PyTorch/CUDA Dual-Stream Expert-Offload + Lookahead Engine for Qwen4-35B-A3B.

Shares the EXACT same 41.46 MB `lookahead_routers.safetensors` weights and rolling 64-step
`PrecisionCircuitBreaker` as the Apple Silicon MLX backend.

Key architectural features:
1. Pinned Host Expert Bank + GPU Resident Cache (`12.5% / 25% / 50%` residency):
   - Strips any `accelerate` `AlignDevicesHook` from `layer.mlp.experts`, moves all 256 routed
     experts (+ FP8 `*_scale_inv` tensors if present) into page-locked pinned CPU memory, and
     retains only `K = int(256 * resident_fraction)` hot slots per layer on GPU.
   - Keeps Qwen4's 20.48B second-block (0-indexed Layer 1; `ple_layer_ids=[2]` 1-based) N-gram PLE table in CPU memory, allowing the full
     `Qwen/Qwen4-35B-A3B-FP8` model to run comfortably on a single 24 GB GPU (`L4` / RTX 4090).
2. Race-Free Dual-Stream PCIe Overlap (`prefetch_h2d_stream`):
   - Shared double-buffered 16-slot GPU staging pool (~40 MB total VRAM across all 40 layers)
     with explicit per-half `release_events[2]` so `h2d_stream` never overwrites a half-buffer
     before `compute_stream` finishes its D2D copy (zero WAR data race).
   - Dispatches Layer L-1's demand misses FIRST (strict PCIe priority), then runs Layer L's
     Lookahead probe and queues Layer L's async H2D DMA on `prefetch_h2d_stream` to overlap
     with Layer L-1's MoE compute + Layer L's Attention/GDN/PLE + Layer L's Router.
   - Measures real hardware PCIe transfer/wait timing using paired `torch.cuda.Event(enable_timing=True)`.
3. Three Switchable Runtime Modes:
   - `lossless` (Mode A, default): 100% 0-bit identical outputs vs stock `Qwen4-35B-A3B-FP8`.
   - `fast-cache` (Mode B): skips fetching cold tail experts whose normalized top-8 router
     weight is below `cold_skip_thresh` while preserving `>= mode_b_min_keep` experts and
     renormalizing weights; supports `apply_mode_b_in_prefill=True` for honest PPL evaluation.
   - `turbo` (A+B) / combined with `ConciseThinkController` (Mode C).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .circuit_breaker import PrecisionCircuitBreaker


_DECAY_FACTOR = 0.70
_DECAY_EVERY = 4


def _strip_accelerate_hooks(mod: nn.Module) -> None:
    """Remove `accelerate` AlignDevicesHook so GPU-slot compute never bounces inputs back to CPU."""
    try:
        from accelerate.hooks import remove_hook_from_module

        remove_hook_from_module(mod, recurse=True)
        return
    except Exception:
        pass
    for sub in mod.modules():
        if hasattr(sub, "_old_forward"):
            sub.forward = sub._old_forward
            delattr(sub, "_old_forward")
        if hasattr(sub, "_hf_hook"):
            delattr(sub, "_hf_hook")


class MmapShardedFP8Embedding(nn.Module):
    """Zero-RAM mmap lookup for Qwen4's 20.48B FP8 sharded second-block (0-indexed Layer 1) N-gram PLE table.

    Opens the original checkpoint `.safetensors` files via OS `mmap` (`safetensors.safe_open`),
    fetching only the exact rows requested per token (~1 KB/token) and applying the exact
    `FP8Embedding` dequantization (`rows.to(weight_scale.dtype) * weight_scale`).

    Result: 100% 0-bit identical to HF `FP8Embedding` while saving ~20-41 GiB of host RAM
    on consumer 32-64 GB RAM workstations (e.g. RTX 4090 / Colab L4 52 GiB RAM).
    """

    def __init__(self, model_dir: str | Path, key_prefix: str = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"):
        super().__init__()
        self.model_dir = Path(model_dir)
        idx_path = self.model_dir / "model.safetensors.index.json"
        wm = json.loads(idx_path.read_text())["weight_map"]

        shard_pat = re.compile(re.escape(key_prefix) + r"\.shard_(\d+)\.weight$")
        shard_entries: list[tuple[int, str, str]] = []
        scale_file: str | None = None
        scale_key = f"{key_prefix}.weight_scale"
        for k, fname in wm.items():
            m = shard_pat.match(k)
            if m:
                shard_entries.append((int(m.group(1)), k, fname))
            elif k == scale_key:
                scale_file = fname
        shard_entries.sort(key=lambda x: x[0])
        assert shard_entries, f"No PLE shards found matching {key_prefix}.shard_*.weight in {idx_path}"
        assert scale_file is not None, f"Missing {scale_key} in {idx_path}"

        # Keep one open mmap handle per unique safetensors file (typically 11 files)
        self._handles: dict[str, Any] = {}
        self._slices: list[Any] = []
        offsets = [0]
        emb_dim = 0
        for _sid, k, fname in shard_entries:
            if fname not in self._handles:
                self._handles[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
            sl = self._handles[fname].get_slice(k)
            shape = sl.get_shape()
            emb_dim = int(shape[1])
            self._slices.append(sl)
            offsets.append(offsets[-1] + int(shape[0]))

        self.num_embeddings = offsets[-1]
        self.embedding_dim = emb_dim
        self._offsets = np.asarray(offsets, dtype=np.int64)
        self._uniform_shard_rows = (
            int(offsets[1] - offsets[0])
            if len(set(np.diff(self._offsets[:-1]).tolist())) <= 1
            else 0
        )

        with safe_open(str(self.model_dir / scale_file), framework="pt", device="cpu") as sf:
            ws = sf.get_tensor(scale_key).detach().clone()
        self.weight_scale = nn.Parameter(ws, requires_grad=False)
        # Dummy 0-byte CPU parameter so `Qwen4MoeTextNGramEmbedding` sees `weight.device == cpu`
        self.weight = nn.Parameter(torch.empty((0,), dtype=ws.dtype, device="cpu"), requires_grad=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        flat_np = input_ids.detach().to("cpu", dtype=torch.long).reshape(-1).numpy()
        n = flat_np.size
        out = torch.empty((n, self.embedding_dim), dtype=self.weight_scale.dtype, device="cpu")
        if n == 0:
            return out.reshape(*orig_shape, self.embedding_dim)

        if self._uniform_shard_rows > 0:
            s_ids = np.minimum(flat_np // self._uniform_shard_rows, len(self._slices) - 1)
            local_rows = flat_np - self._offsets[s_ids]
        else:
            s_ids = np.searchsorted(self._offsets, flat_np, side="right") - 1
            s_ids = np.clip(s_ids, 0, len(self._slices) - 1)
            local_rows = flat_np - self._offsets[s_ids]

        # Group lookups by shard for minimal slice calls; exact FP8 -> weight_scale.dtype dequant
        uniq_shards = np.unique(s_ids)
        ws = self.weight_scale
        ws_dtype = ws.dtype
        for sid in uniq_shards.tolist():
            pos = np.nonzero(s_ids == sid)[0]
            rows_idx = local_rows[pos]
            sl = self._slices[sid]
            if pos.size == 1:
                r = sl[int(rows_idx[0])].to(ws_dtype) * ws
                out[int(pos[0])] = r
            else:
                # Fetch each unique row cleanly via safetensors slice (fast OS mmap page hit)
                gathered = torch.stack([sl[int(ri)] for ri in rows_idx.tolist()], dim=0)
                out[torch.from_numpy(pos)] = gathered.to(ws_dtype) * ws
        return out.reshape(*orig_shape, self.embedding_dim)


def prepare_mmap_ple_model_dir(
    model_dir: str | Path,
    cache_root: str | Path | None = None,
    omit_experts: bool = False,
) -> Path:
    """Create a lightweight symlink mirror of `model_dir` omitting PLE (and optionally MoE experts).

    Allows `from_pretrained()` to load ONLY the ~5.65 GB GPU backbone in ~12 seconds with <3 GiB
    host RAM on 48-64 GB workstations; immediately follow with `install_mmap_ple_embedding()` and
    `attach_cuda_offload_engine(..., direct_safetensors_dir=model_dir)`.
    """
    src = Path(model_dir).resolve()
    idx_file = src / "model.safetensors.index.json"
    assert idx_file.exists(), f"Missing {idx_file}"

    tag = "ple_exp" if omit_experts else "ple"
    h = hashlib.sha1(f"{src}:{tag}".encode()).hexdigest()[:10]
    dst = (Path(cache_root) if cache_root else Path(tempfile.gettempdir())) / f"q4la_mmap_{tag}_{h}"
    dst.mkdir(parents=True, exist_ok=True)

    for item in src.iterdir():
        if item.name == "model.safetensors.index.json":
            continue
        target = dst / item.name
        if not target.exists() and not target.is_symlink():
            os.symlink(item, target)

    idx_data = json.loads(idx_file.read_text())
    wm = idx_data["weight_map"]
    filtered_wm = {
        k: v
        for k, v in wm.items()
        if "ple_embedding.ngram_embedding." not in k
        and (not omit_experts or ".mlp.experts." not in k)
    }
    out_idx = dict(idx_data)
    out_idx["weight_map"] = filtered_wm
    (dst / "model.safetensors.index.json").write_text(json.dumps(out_idx, indent=2))
    return dst


def install_mmap_ple_embedding(model: nn.Module, orig_model_dir: str | Path) -> MmapShardedFP8Embedding:
    """Attach `MmapShardedFP8Embedding` onto Layer 1 PLE (`layers[1].ple.ple_embedding.ngram_embedding`)."""
    lm = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
    ple_emb = lm.layers[1].ple.ple_embedding
    _strip_accelerate_hooks(ple_emb.ngram_embedding)
    mmap_emb = MmapShardedFP8Embedding(orig_model_dir)
    ple_emb.ngram_embedding = mmap_emb
    return mmap_emb


class defer_fp8_embedding_allocation:
    """Context manager avoiding dummy CPU RAM allocations for mmap-PLE (and direct-loaded FP8 experts)."""

    def __init__(self, defer_experts: bool = False):
        self.defer_experts = defer_experts

    def __enter__(self):
        try:
            from transformers.integrations import finegrained_fp8 as f8

            self._f8 = f8
            self._orig_init = f8.FP8Embedding.__init__
            self._orig_alloc_exp = f8._alloc_expert_proj

            def _tiny_init(emb_self, num_embeddings: int, embedding_dim: int, padding_idx=None):
                tiny_n = 1 if num_embeddings > 1_000_000 else num_embeddings
                self._orig_init(emb_self, tiny_n, embedding_dim, padding_idx=padding_idx)
                if num_embeddings > 1_000_000:
                    emb_self.weight = nn.Parameter(
                        torch.zeros(tiny_n, embedding_dim, dtype=torch.bfloat16), requires_grad=False
                    )

            f8.FP8Embedding.__init__ = _tiny_init
            if self.defer_experts:
                def _tiny_alloc_exp(num_experts, proj_out, proj_in, *args, **kwargs):
                    w = nn.Parameter(torch.zeros((1, 1, 1), dtype=torch.bfloat16), requires_grad=False)
                    sf = nn.Parameter(torch.ones((1, 1, 1), dtype=torch.float32), requires_grad=False)
                    return w, sf

                f8._alloc_expert_proj = _tiny_alloc_exp
        except Exception:
            self._f8 = None
        return self

    def __exit__(self, exc_type, exc, tb):
        if getattr(self, "_f8", None) is not None:
            self._f8.FP8Embedding.__init__ = self._orig_init
            self._f8._alloc_expert_proj = self._orig_alloc_exp
        return False


class CudaLookaheadRuntime:
    """PyTorch/CUDA FP16 Lookahead probe runtime sharing the exact 41.46 MB safetensors artifact."""

    def __init__(self, weights_path: str | Path, device: torch.device | str = "cuda:0"):
        weights_path = Path(weights_path)
        config_path = None
        if weights_path.is_dir():
            config_path = weights_path / "lookahead_config.json"
            weights_path = weights_path / "lookahead_routers.safetensors"

        self.config: dict = {}
        if config_path is not None and config_path.exists():
            self.config = json.loads(config_path.read_text())

        self.device = torch.device(device)
        self.lead = int(self.config.get("lead", 1))
        self.n_layers = int(self.config.get("n_layers", 40))
        self.n_experts = int(self.config.get("n_experts", 256))

        raw = load_file(str(weights_path))
        self.u_t: dict[int, torch.Tensor] = {}
        self.v_t: dict[int, torch.Tensor] = {}
        self.bias: dict[int, torch.Tensor] = {}
        self.x_scale: dict[int, float] = {}
        self.cal_scale: dict[int, float] = {}
        self.cal_bias: dict[int, float] = {}
        self.wv_kn: dict[int, torch.Tensor] = {}

        for l in range(self.lead, self.n_layers):
            p = f"layer_{l:02d}."
            if f"{p}u_proj.weight" not in raw:
                continue
            self.u_t[l] = raw[f"{p}u_proj.weight"].to(device=self.device, dtype=torch.float16).T.contiguous()
            self.v_t[l] = raw[f"{p}v_proj.weight"].to(device=self.device, dtype=torch.float16).T.contiguous()
            self.bias[l] = raw[f"{p}v_proj.bias"].to(device=self.device, dtype=torch.float16).contiguous()
            self.x_scale[l] = float(raw[f"{p}x_scale"].item())
            self.cal_scale[l] = float(raw[f"{p}cal_scale"].item())
            self.cal_bias[l] = float(raw[f"{p}cal_bias"].item())

    def bind_router_weights(self, router_weights: dict[int, torch.Tensor]) -> None:
        """Pre-fuse `[W_router_L.T * x_scale; V_L.T]` into one [2048+r, 256] FP16 GPU tensor per layer."""
        for l, rw in router_weights.items():
            if l not in self.v_t:
                continue
            rw_t = rw.detach().to(device=self.device, dtype=torch.float16).T
            if abs(self.x_scale[l] - 1.0) > 1e-6:
                rw_t = rw_t * self.x_scale[l]
            self.wv_kn[l] = torch.cat([rw_t, self.v_t[l]], dim=0).contiguous()

    def margin_threshold(self, layer_id: int, tau: float) -> float:
        tau_c = min(max(float(tau), 1e-6), 1.0 - 1e-6)
        logit_tau = math.log(tau_c / (1.0 - tau_c))
        scale = max(self.cal_scale[layer_id], 1e-6)
        return (logit_tau - self.cal_bias[layer_id]) / scale

    @torch.no_grad()
    def predict_candidates(
        self,
        target_layer: int,
        x_mix: torch.Tensor,
        h_hc: torch.Tensor,
        z_prev: torch.Tensor,
        margin_thresh: float,
        k_max: int = 8,
    ) -> list[int]:
        """Single-token FP16 fused CUDA probe + zero-sigmoid Top-k margin selection."""
        x16 = x_mix.reshape(1, 2048).to(device=self.device, dtype=torch.float16)
        h4 = h_hc.reshape(1, 4, 2048).to(device=self.device, dtype=torch.float16)
        z16 = z_prev.reshape(1, self.n_experts).to(device=self.device, dtype=torch.float16)

        h_norm = F.rms_norm(h4, (2048,), eps=1e-6).reshape(1, 8192)
        z_norm = F.layer_norm(z16, (self.n_experts,), eps=1e-5)
        feat = torch.cat([h_norm, z_norm], dim=-1)
        u_out = feat @ self.u_t[target_layer]
        xu = torch.cat([x16, u_out], dim=-1)
        logits = (xu @ self.wv_kn[target_layer] + self.bias[target_layer]).squeeze(0).float()

        top9_vals, top9_idx = torch.topk(logits, k=9, largest=True, sorted=True)
        # Compute margin filter on-device and transfer ONE tiny int64[k] tensor (1 sync total!)
        n_k = min(k_max, 8)
        cutoff = 0.5 * (top9_vals[7] + top9_vals[8])
        mask = top9_vals[:n_k] >= (cutoff + margin_thresh)
        selected = torch.where(mask, top9_idx[:n_k], torch.full_like(top9_idx[:n_k], -1)).tolist()
        return [int(e) for e in selected if e >= 0]


@dataclass
class CudaLookaheadTelemetry:
    decode_steps: int = 0
    true_misses: int = 0
    hits: int = 0
    prefetches_issued: int = 0
    prefetches_hit_miss: int = 0
    prefetches_wasted: int = 0
    mode_b_skipped_cold: int = 0
    h2d_prefetched_bytes: int = 0
    h2d_demand_bytes: int = 0
    probe_host_ms: float = 0.0
    prefetch_already_ready: int = 0
    circuit_breaker: PrecisionCircuitBreaker | None = field(default=None, repr=False)
    _demand_evt_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list, repr=False)
    _pref_wait_evt_pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = field(default_factory=list, repr=False)

    def reset(self) -> None:
        self.decode_steps = 0
        self.true_misses = 0
        self.hits = 0
        self.prefetches_issued = 0
        self.prefetches_hit_miss = 0
        self.prefetches_wasted = 0
        self.mode_b_skipped_cold = 0
        self.h2d_prefetched_bytes = 0
        self.h2d_demand_bytes = 0
        self.probe_host_ms = 0.0
        self.prefetch_already_ready = 0
        self._demand_evt_pairs.clear()
        self._pref_wait_evt_pairs.clear()
        if self.circuit_breaker is not None:
            self.circuit_breaker.reset()

    def _sum_cuda_events_ms(self, pairs: list[tuple[torch.cuda.Event, torch.cuda.Event]]) -> float:
        if not pairs:
            return 0.0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return sum(float(s.elapsed_time(e)) for s, e in pairs)

    def summary(self) -> dict:
        prec = self.prefetches_hit_miss / max(self.prefetches_issued, 1)
        rec = self.prefetches_hit_miss / max(self.true_misses, 1)
        hr = self.hits / max(self.hits + self.true_misses, 1)
        ready_rate = self.prefetch_already_ready / max(self.prefetches_hit_miss, 1)
        demand_gpu_ms = self._sum_cuda_events_ms(self._demand_evt_pairs)
        pref_wait_gpu_ms = self._sum_cuda_events_ms(self._pref_wait_evt_pairs)
        out = {
            "decode_steps": self.decode_steps,
            "cache_hit_rate": round(hr, 4),
            "hits": self.hits,
            "true_misses": self.true_misses,
            "prefetches_issued": self.prefetches_issued,
            "prefetches_hit_miss": self.prefetches_hit_miss,
            "prefetches_wasted": self.prefetches_wasted,
            "miss_precision": round(prec, 4),
            "miss_recall": round(rec, 4),
            "wasted_ratio": round(self.prefetches_wasted / max(self.prefetches_issued, 1), 4),
            "prefetch_already_ready_rate": round(ready_rate, 4),
            "mode_b_skipped_cold": self.mode_b_skipped_cold,
            "h2d_prefetched_mb": round(self.h2d_prefetched_bytes / 1e6, 2),
            "h2d_demand_mb": round(self.h2d_demand_bytes / 1e6, 2),
            "probe_host_ms": round(self.probe_host_ms, 2),
            "cuda_event_demand_h2d_ms": round(demand_gpu_ms, 2),
            "cuda_event_prefetch_wait_and_d2d_ms": round(pref_wait_gpu_ms, 2),
        }
        if self.circuit_breaker is not None:
            out["circuit_breaker"] = self.circuit_breaker.summary()
        return out


class CudaExpertCache:
    """Per-layer pinned-host -> GPU VRAM expert cache with exact Decayed-LFU eviction."""

    def __init__(
        self,
        experts_mod: nn.Module,
        resident_fraction: float,
        device: torch.device,
        n_experts: int = 256,
        direct_safetensors: tuple[Path, dict[str, str], dict[str, Any], int] | None = None,
    ):
        _strip_accelerate_hooks(experts_mod)
        self.device = device
        self.n_experts = n_experts
        self.capacity = max(8, min(n_experts, int(round(n_experts * resident_fraction))))
        self.warm = self.capacity >= n_experts

        self.tensor_names: list[str] = []
        self.host_bank: dict[str, torch.Tensor] = {}
        self.gpu_slots: dict[str, torch.Tensor] = {}
        self._registered_ptrs: list[int] = []
        self.expert_bytes = 0
        self.pinned = True

        if direct_safetensors is not None:
            self._load_direct_fp8_safetensors(experts_mod, *direct_safetensors)
        else:
            for name, param in list(experts_mod.named_parameters(recurse=False)):
                if param.ndim >= 2 and param.shape[0] == n_experts:
                    data = param.data
                    experts_mod._parameters[name] = nn.Parameter(
                        torch.empty((0,), dtype=data.dtype, device=self.device), requires_grad=False
                    )
                    self._offload_tensor(name, data)
                    del data
            for name, buf in list(experts_mod.named_buffers(recurse=False)):
                if buf is not None and buf.ndim >= 2 and buf.shape[0] == n_experts:
                    data = buf.data
                    experts_mod._buffers[name] = torch.empty((0,), dtype=data.dtype, device=self.device)
                    self._offload_tensor(name, data)
                    del data

        assert self.tensor_names, (
            f"CudaExpertCache found no stacked [{n_experts}, ...] tensors on {type(experts_mod).__name__}; "
            f"params={[n for n, _ in experts_mod.named_parameters(recurse=False)]}"
        )

        self.score = np.zeros(n_experts, dtype=np.float64)
        self._calls = 0
        self.slot_of: dict[int, int] = {}
        self.slot_expert = np.full(self.capacity, -1, dtype=np.int64)
        self.free = list(range(self.capacity))

        for s in range(self.capacity):
            e = s
            for name in self.tensor_names:
                self.gpu_slots[name][s].copy_(self.host_bank[name][e])
            self.slot_of[e] = s
            self.slot_expert[s] = e
        self.free.clear()

    def _load_direct_fp8_safetensors(
        self,
        experts_mod: nn.Module,
        model_dir: Path,
        weight_map: dict[str, str],
        handles: dict[str, Any],
        layer_idx: int,
    ) -> None:
        """Read 256 FP8 experts straight from safetensors into 1 contiguous in-place pinned host_bank.

        Zero duplicate CPU copies (flat 0.75 GiB/layer -> 30.0 GiB across all 40 layers) and ~10x
        faster than `transformers.from_pretrained` CPU materialization!
        """
        prefix = f"model.language_model.layers.{layer_idx}.mlp.experts"

        def _get(key: str) -> torch.Tensor:
            fname = weight_map[key]
            h = handles.get(fname)
            if h is None:
                h = safe_open(str(model_dir / fname), framework="pt", device="cpu")
                handles[fname] = h
            return h.get_tensor(key)

        g0 = _get(f"{prefix}.0.gate_proj.weight")
        gs0 = _get(f"{prefix}.0.gate_proj.weight_scale_inv")
        d0 = _get(f"{prefix}.0.down_proj.weight")
        ds0 = _get(f"{prefix}.0.down_proj.weight_scale_inv")

        inter, hidden = int(g0.shape[0]), int(g0.shape[1])
        gs_h, gs_w = int(gs0.shape[0]), int(gs0.shape[1])
        ds_h, ds_w = int(ds0.shape[0]), int(ds0.shape[1])

        gate_up = torch.empty((self.n_experts, 2 * inter, hidden), dtype=g0.dtype, device="cpu")
        gate_up_s = torch.empty((self.n_experts, 2 * gs_h, gs_w), dtype=gs0.dtype, device="cpu")
        down = torch.empty((self.n_experts, hidden, inter), dtype=d0.dtype, device="cpu")
        down_s = torch.empty((self.n_experts, ds_h, ds_w), dtype=ds0.dtype, device="cpu")

        for e in range(self.n_experts):
            gate_up[e, :inter].copy_(_get(f"{prefix}.{e}.gate_proj.weight"))
            gate_up[e, inter:].copy_(_get(f"{prefix}.{e}.up_proj.weight"))
            gate_up_s[e, :gs_h].copy_(_get(f"{prefix}.{e}.gate_proj.weight_scale_inv"))
            gate_up_s[e, gs_h:].copy_(_get(f"{prefix}.{e}.up_proj.weight_scale_inv"))
            down[e].copy_(_get(f"{prefix}.{e}.down_proj.weight"))
            down_s[e].copy_(_get(f"{prefix}.{e}.down_proj.weight_scale_inv"))

        for name, tensor in (
            ("gate_up_proj", gate_up),
            ("gate_up_proj_scale_inv", gate_up_s),
            ("down_proj", down),
            ("down_proj_scale_inv", down_s),
        ):
            experts_mod._parameters[name] = nn.Parameter(
                torch.empty((0,), dtype=tensor.dtype, device=self.device), requires_grad=False
            )
            self._offload_tensor(name, tensor)

    def _offload_tensor(self, name: str, data: torch.Tensor) -> None:
        raw = data.detach()
        host = raw.to("cpu")
        if not host.is_contiguous():
            host = host.contiguous()
        # If `.contiguous()` or `.to("cpu")` allocated a fresh buffer, immediately reclaim
        # the original CPU storage back to the OS so 52 GiB hosts never see a 2x RAM spike.
        if (
            raw.device.type == "cpu"
            and raw.untyped_storage().data_ptr() != host.untyped_storage().data_ptr()
            and raw.untyped_storage().nbytes() == raw.numel() * raw.element_size()
        ):
            try:
                raw.untyped_storage().resize_(0)
            except Exception:
                pass
        del raw

        nbytes = int(host.numel() * host.element_size())
        pinned_ok = False
        # Prefer zero-copy in-place CUDA page-locking (`cudaHostRegister`) -> 0 extra host RAM!
        if nbytes > 0 and torch.cuda.is_available() and hasattr(torch.cuda, "cudart"):
            try:
                ptr = int(host.data_ptr())
                torch.cuda.cudart().cudaHostRegister(ptr, nbytes, 0)
                if host.is_pinned():
                    self._registered_ptrs.append(ptr)
                    pinned_ok = True
            except Exception:
                pinned_ok = False
        if not pinned_ok and nbytes > 0:
            try:
                old_host = host
                host = old_host.pin_memory()
                pinned_ok = host.is_pinned()
                if old_host.untyped_storage().data_ptr() != host.untyped_storage().data_ptr():
                    try:
                        old_host.untyped_storage().resize_(0)
                    except Exception:
                        pass
                del old_host
            except RuntimeError:
                pinned_ok = False
        if not pinned_ok:
            self.pinned = False
        gpu = torch.empty((self.capacity, *host.shape[1:]), dtype=host.dtype, device=self.device)
        self.tensor_names.append(name)
        self.host_bank[name] = host
        self.gpu_slots[name] = gpu
        self.expert_bytes += int(host[0].numel() * host[0].element_size())

    def __del__(self) -> None:
        ptrs = getattr(self, "_registered_ptrs", None)
        if ptrs and torch.cuda.is_available() and hasattr(torch.cuda, "cudart"):
            rt = torch.cuda.cudart()
            for ptr in ptrs:
                try:
                    rt.cudaHostUnregister(ptr)
                except Exception:
                    pass
            ptrs.clear()

    def reserve_slot(self, protected: frozenset[int]) -> int:
        if self.free:
            return self.free.pop()
        scores = np.where(self.slot_expert >= 0, self.score[np.maximum(self.slot_expert, 0)], np.inf)
        for pe in protected:
            ps = self.slot_of.get(pe)
            if ps is not None:
                scores[ps] = np.inf
        slot = int(np.argmin(scores))
        old_e = int(self.slot_expert[slot])
        del self.slot_of[old_e]
        self.slot_expert[slot] = -1
        return slot

    def commit_slot(self, expert_id: int, slot: int) -> None:
        self.slot_of[expert_id] = slot
        self.slot_expert[slot] = expert_id

    def reset_and_resize(self, resident_fraction: float | None = None) -> None:
        """Reset LFU state and initial [0..capacity-1] resident GPU slots cleanly (zero host reload)."""
        if resident_fraction is not None:
            new_cap = max(8, min(self.n_experts, int(round(self.n_experts * resident_fraction))))
            if new_cap != self.capacity:
                self.capacity = new_cap
                self.warm = self.capacity >= self.n_experts
                self.gpu_slots.clear()
                for name in self.tensor_names:
                    hb = self.host_bank[name]
                    self.gpu_slots[name] = torch.empty(
                        (self.capacity, *hb.shape[1:]), dtype=hb.dtype, device=self.device
                    )
        self.score.fill(0.0)
        self._calls = 0
        self.slot_of.clear()
        self.slot_expert = np.full(self.capacity, -1, dtype=np.int64)
        self.free.clear()
        for s in range(self.capacity):
            for name in self.tensor_names:
                self.gpu_slots[name][s].copy_(self.host_bank[name][s])
            self.slot_of[s] = s
            self.slot_expert[s] = s


class SharedCudaStagingPool:
    """Race-free double-buffered 16-slot GPU staging pool (~40 MB total across all 40 layers).

    Maintains per-half `release_events[2]` recorded on `compute_stream` after D2D consumption
    and waited on by `h2d_stream` before reuse -> zero WAR data race!
    """

    def __init__(self, sample_cache: CudaExpertCache, max_slots: int = 16):
        self.max_slots = max_slots
        self.device = sample_cache.device
        self.buffers: dict[str, torch.Tensor] = {
            name: torch.empty(
                (max_slots, *sample_cache.gpu_slots[name].shape[1:]),
                dtype=sample_cache.gpu_slots[name].dtype,
                device=self.device,
            )
            for name in sample_cache.tensor_names
        }
        self.half = max_slots // 2
        self.release_events = [torch.cuda.Event(), torch.cuda.Event()]
        cur = torch.cuda.current_stream(self.device)
        for ev in self.release_events:
            ev.record(cur)

    def stage_experts_async(
        self,
        layer_idx: int,
        cache: CudaExpertCache,
        expert_ids: list[int],
        h2d_stream: torch.cuda.Stream,
    ) -> dict[int, tuple[int, torch.cuda.Event]]:
        parity = layer_idx % 2
        base = parity * self.half
        out: dict[int, tuple[int, torch.cuda.Event]] = {}
        with torch.cuda.stream(h2d_stream):
            # Strict WAR barrier: never overwrite this half-buffer until compute_stream finished reading it!
            h2d_stream.wait_event(self.release_events[parity])
            for i, e in enumerate(expert_ids[: self.half]):
                s_idx = base + i
                for name in cache.tensor_names:
                    self.buffers[name][s_idx].copy_(cache.host_bank[name][e], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(h2d_stream)
                out[e] = (s_idx, ev)
        return out

    def record_release(self, layer_idx: int, compute_stream: torch.cuda.Stream) -> None:
        self.release_events[layer_idx % 2].record(compute_stream)


def _apply_expert_compute_exact(
    experts_mod: nn.Module,
    cache: CudaExpertCache,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Run exact Qwen4 expert SwiGLU compute on the resident GPU slots (0-bit identical to HF stock!)."""
    flat_e = top_k_index.reshape(-1).tolist()
    remapped = torch.tensor(
        [cache.slot_of[int(e)] for e in flat_e],
        dtype=top_k_index.dtype,
        device=top_k_index.device,
    ).reshape_as(top_k_index)

    saved = {}
    for name in cache.tensor_names:
        if name in experts_mod._parameters:
            saved[name] = (True, experts_mod._parameters[name])
            experts_mod._parameters[name] = nn.Parameter(cache.gpu_slots[name], requires_grad=False)
        else:
            saved[name] = (False, experts_mod._buffers[name])
            experts_mod._buffers[name] = cache.gpu_slots[name]
    try:
        return experts_mod._q4la_orig_forward(hidden_states, remapped, top_k_weights)
    finally:
        for name, (is_p, old_val) in saved.items():
            if is_p:
                experts_mod._parameters[name] = old_val
            else:
                experts_mod._buffers[name] = old_val


def attach_cuda_offload_engine(
    model: nn.Module,
    resident_fraction: float = 0.25,
    weights_path: str | Path | None = None,
    mode: str = "lossless",
    tau: float | None = None,
    k_max: int = 8,
    enable_lookahead: bool = True,
    enable_circuit_breaker: bool = True,
    cold_skip_thresh: float = 0.045,
    mode_b_min_keep: int = 6,
    apply_mode_b_in_prefill: bool = False,
    record_cuda_events: bool = True,
    direct_safetensors_dir: str | Path | None = None,
    device: str | torch.device = "cuda:0",
) -> CudaLookaheadTelemetry:
    """Wrap HF `Qwen4-35B-A3B` (FP8 or BF16) with Pinned-CPU -> GPU Expert Cache + Dual-Stream Lookahead."""
    dev = torch.device(device)
    lm = getattr(getattr(model, "model", model), "language_model", getattr(model, "model", model))
    layers = list(lm.layers)
    n_layers = len(layers)

    import ctypes
    import gc

    try:
        _libc = ctypes.CDLL("libc.so.6")
    except Exception:
        _libc = None

    direct_wm: dict[str, str] | None = None
    direct_handles: dict[str, Any] = {}
    direct_dir: Path | None = None
    if direct_safetensors_dir is not None:
        direct_dir = Path(direct_safetensors_dir)
        direct_wm = json.loads((direct_dir / "model.safetensors.index.json").read_text())["weight_map"]

    caches: list[CudaExpertCache] = []
    t_off0 = time.perf_counter()
    for l_i, layer in enumerate(layers):
        ds_arg = (direct_dir, direct_wm, direct_handles, l_i) if (direct_dir is not None and direct_wm is not None) else None
        caches.append(
            CudaExpertCache(
                layer.mlp.experts,
                resident_fraction=resident_fraction,
                device=dev,
                direct_safetensors=ds_arg,
            )
        )
        if (l_i + 1) % 8 == 0 or l_i == 0 or (l_i + 1) == n_layers:
            gc.collect()
            if _libc is not None:
                try:
                    _libc.malloc_trim(0)
                except Exception:
                    pass
            rss_gb = 0.0
            try:
                for line in open("/proc/self/status"):
                    if line.startswith("VmRSS:"):
                        rss_gb = int(line.split()[1]) / (1024.0 * 1024.0)
                        break
            except Exception:
                pass
            print(
                f"[CUDA] Offloaded {l_i+1:2d}/{n_layers} layers in {time.perf_counter()-t_off0:.1f}s | "
                f"pinned={sum(c.pinned for c in caches)}/{l_i+1} | "
                f"VmRSS={rss_gb:.2f} GiB | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB",
                flush=True,
            )
    direct_handles.clear()
    gc.collect()
    torch.cuda.empty_cache()

    staging_pool = SharedCudaStagingPool(caches[0], max_slots=16)
    h2d_stream = torch.cuda.Stream(device=dev)
    probe_stream = torch.cuda.Stream(device=dev)

    runtime: CudaLookaheadRuntime | None = None
    margin_thresholds: dict[int, float] = {}
    cb: PrecisionCircuitBreaker | None = None
    if weights_path is not None:
        runtime = CudaLookaheadRuntime(weights_path, device=dev)
        router_ws = {l: layers[l].mlp.gate.weight for l in range(runtime.lead, n_layers)}
        runtime.bind_router_weights(router_ws)
    if enable_lookahead:
        assert runtime is not None, "weights_path is required when enable_lookahead=True"
        if tau is None:
            key = "recommended_tau_125pct" if resident_fraction <= 0.15 else "recommended_tau_25pct"
            tau = float(runtime.config.get(key, 0.80))
        cb = PrecisionCircuitBreaker(base_tau=tau) if enable_circuit_breaker else None
        for l in runtime.wv_kn:
            margin_thresholds[l] = runtime.margin_threshold(l, tau)

    cfg_box: dict[str, Any] = {
        "enable_lookahead": enable_lookahead,
        "use_mode_b": mode in ("fast-cache", "turbo"),
        "cold_skip_thresh": cold_skip_thresh,
        "mode_b_min_keep": mode_b_min_keep,
        "apply_mode_b_in_prefill": apply_mode_b_in_prefill,
        "cb": cb,
        "k_max": k_max,
    }

    def _refresh_thresholds() -> None:
        cur_cb = cfg_box["cb"]
        if runtime is None or cur_cb is None:
            return
        cur_tau = cur_cb.active_tau
        for l in runtime.wv_kn:
            margin_thresholds[l] = runtime.margin_threshold(l, cur_tau)

    telemetry = CudaLookaheadTelemetry(circuit_breaker=cb)
    telemetry.pinned_layers = sum(1 for c in caches if c.pinned)  # type: ignore[attr-defined]

    state: dict[str, Any] = {
        "x_mix": [None] * n_layers,
        "h_hc": [None] * n_layers,
        "z_prev": [None] * n_layers,
        "pending": [None] * n_layers,
        "handles": [],
    }

    for l_idx, layer in enumerate(layers):
        def _make_hc_hook(idx: int):
            def _hook(_mod, _inp, out):
                mixed, hyper = out[0], out[1]
                if mixed.ndim == 3 and mixed.shape[0] == 1 and mixed.shape[1] == 1:
                    state["x_mix"][idx] = mixed.detach()
                    state["h_hc"][idx] = hyper.detach()
                else:
                    state["x_mix"][idx] = None
                    state["h_hc"][idx] = None
                    state["pending"][idx] = None
            return _hook

        def _make_gate_hook(idx: int):
            def _hook(_mod, _inp, out):
                logits = out[0] if isinstance(out, tuple) else out
                if state["h_hc"][idx] is not None and logits.numel() == 256:
                    state["z_prev"][idx] = logits.detach()
                else:
                    state["z_prev"][idx] = None
            return _hook

        state["handles"].append(layer.mlp_hyper_connection.register_forward_hook(_make_hc_hook(l_idx)))
        state["handles"].append(layer.mlp.gate.register_forward_hook(_make_gate_hook(l_idx)))

        experts_mod = layer.mlp.experts
        if not hasattr(experts_mod, "_q4la_orig_forward"):
            experts_mod._q4la_orig_forward = experts_mod.forward

        next_idx = l_idx + (runtime.lead if runtime is not None else 1)
        has_probe = runtime is not None and next_idx < n_layers and next_idx in runtime.wv_kn

        def _make_experts_fwd(idx: int, emod: nn.Module, n_idx: int, has_p: bool):
            c = caches[idx]
            nc = caches[n_idx] if n_idx < n_layers else None

            def _apply_mode_b_single(idx_1x8: torch.Tensor, w_1x8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                # Single host sync per layer (zero per-element `.item()` GPU stalls!)
                ids_row = idx_1x8.reshape(-1).tolist()
                w_list = w_1x8.reshape(-1).float().tolist()
                w_sum = sum(w_list)
                if w_sum <= 1e-8:
                    return idx_1x8, w_1x8
                inv_sum = 1.0 / w_sum
                cold_pos = [p for p, e in enumerate(ids_row) if int(e) not in c.slot_of]
                if not cold_pos:
                    return idx_1x8, w_1x8
                cold_pos.sort(key=lambda p: w_list[p])
                kept = len(ids_row)
                any_res = next((int(e) for e in ids_row if int(e) in c.slot_of), int(next(iter(c.slot_of))))
                new_ids = list(ids_row)
                new_w = list(w_list)
                min_keep = int(cfg_box["mode_b_min_keep"])
                skip_th = float(cfg_box["cold_skip_thresh"])
                for p in cold_pos:
                    if kept <= min_keep:
                        break
                    if w_list[p] * inv_sum < skip_th:
                        new_ids[p] = any_res
                        new_w[p] = 0.0
                        kept -= 1
                        telemetry.mode_b_skipped_cold += 1
                if kept < len(ids_row):
                    new_sum = sum(new_w)
                    if new_sum > 1e-8:
                        scale = w_sum / new_sum
                        new_w = [v * scale for v in new_w]
                    return (
                        torch.tensor(new_ids, dtype=idx_1x8.dtype, device=idx_1x8.device).reshape_as(idx_1x8),
                        torch.tensor(new_w, dtype=w_1x8.dtype, device=w_1x8.device).reshape_as(w_1x8),
                    )
                return idx_1x8, w_1x8

            def _wrapped_forward(
                hidden_states: torch.Tensor,
                top_k_index: torch.Tensor,
                top_k_weights: torch.Tensor,
            ) -> torch.Tensor:
                pend = state["pending"][idx]
                state["pending"][idx] = None
                x_m = state["x_mix"][idx]
                h_hc = state["h_hc"][idx]
                z_p = state["z_prev"][idx]
                state["x_mix"][idx] = None
                state["h_hc"][idx] = None
                state["z_prev"][idx] = None

                bsz = hidden_states.shape[0]
                is_decode = bsz == 1 and top_k_index.numel() == 8
                cur_use_b = bool(cfg_box["use_mode_b"])
                cur_cb = cfg_box["cb"]

                # Honest Mode B PPL evaluation: when apply_mode_b_in_prefill=True, step token-by-token so
                # every token in a prefill/PPL chunk sees exact per-token Mode B cold-skip & Decayed-LFU!
                if cur_use_b and cfg_box["apply_mode_b_in_prefill"] and bsz > 1 and not c.warm:
                    out_full = torch.zeros_like(hidden_states)
                    for s0 in range(bsz):
                        out_full[s0 : s0 + 1] = _wrapped_forward(
                            hidden_states[s0 : s0 + 1], top_k_index[s0 : s0 + 1], top_k_weights[s0 : s0 + 1]
                        )
                    return out_full

                if is_decode and idx == 1:
                    telemetry.decode_steps += 1
                    if cur_cb is not None and cur_cb.on_decode_step():
                        _refresh_thresholds()

                eff_idx, eff_w = top_k_index, top_k_weights
                if cur_use_b and is_decode and not c.warm:
                    eff_idx, eff_w = _apply_mode_b_single(top_k_index, top_k_weights)

                flat = eff_idx.reshape(-1).tolist()
                needed = list(dict.fromkeys(int(e) for e in flat))

                # Prefill where unique experts exceed cache capacity: chunk safely
                if len(needed) > c.capacity:
                    out_full = torch.zeros_like(hidden_states)
                    step = max(1, c.capacity // 8)
                    for s0 in range(0, bsz, step):
                        s1 = min(bsz, s0 + step)
                        out_full[s0:s1] = _wrapped_forward(
                            hidden_states[s0:s1], eff_idx[s0:s1], eff_w[s0:s1]
                        )
                    return out_full

                # Update exact Decayed-LFU scores
                np.add.at(c.score, np.asarray(flat, dtype=np.int64), 1.0)
                c._calls += 1
                if c._calls % _DECAY_EVERY == 0:
                    c.score *= _DECAY_FACTOR

                misses = [e for e in needed if e not in c.slot_of]
                if is_decode:
                    telemetry.hits += len(needed) - len(misses)
                    telemetry.true_misses += len(misses)

                compute_stream = torch.cuda.current_stream(dev)
                miss_set = set(misses)
                pref_hits: dict[int, tuple[int, torch.cuda.Event]] = {}
                if pend:
                    lh = lw = 0
                    for e, pair in pend.items():
                        telemetry.prefetches_issued += 1
                        if e in miss_set:
                            pref_hits[e] = pair
                            lh += 1
                            telemetry.prefetches_hit_miss += 1
                        else:
                            lw += 1
                            telemetry.prefetches_wasted += 1
                    if cur_cb is not None and cur_cb.record_outcomes(lh, lw):
                        _refresh_thresholds()

                # Record lightweight event while x_m/h_hc/z_p are ready (BEFORE demand_misses H2D!)
                # so `probe_stream` runs the 0.05ms Lookahead GEMV concurrently without stalling behind demand H2D!
                ev_probe_ready: torch.cuda.Event | None = None
                will_probe = (
                    cfg_box["enable_lookahead"]
                    and has_p
                    and is_decode
                    and nc is not None
                    and not nc.warm
                    and (cur_cb is None or cur_cb.allow_prefetch())
                    and x_m is not None
                    and h_hc is not None
                    and z_p is not None
                )
                if will_probe:
                    ev_probe_ready = torch.cuda.Event()
                    ev_probe_ready.record(compute_stream)

                # Stage 1 (STRICT PCIe PRIORITY + DETERMINISTIC 0-BIT SLOT ORDER):
                # Pre-reserve cache slots in exact `misses` order so `c.slot_of` (and therefore
                # FP8Experts' `expert_hit` float32 accumulation order) is 100% bit-for-bit identical
                # between Stock Offload and Lookahead Mode A, while STILL queuing demand H2D first!
                if misses:
                    protected = frozenset(needed)
                    slot_for_miss = {e: c.reserve_slot(protected) for e in misses}
                    demand_misses = [e for e in misses if e not in pref_hits]
                    hit_misses = [e for e in misses if e in pref_hits]

                    # 1a. Queue unprefetched demand H2D copies first so speculative Layer L DMA NEVER blocks them
                    if demand_misses:
                        ev_ds = torch.cuda.Event(enable_timing=True) if (record_cuda_events and is_decode) else None
                        ev_de = torch.cuda.Event(enable_timing=True) if (record_cuda_events and is_decode) else None
                        if ev_ds is not None:
                            ev_ds.record(compute_stream)
                        for e in demand_misses:
                            slot = slot_for_miss[e]
                            for name in c.tensor_names:
                                c.gpu_slots[name][slot].copy_(c.host_bank[name][e], non_blocking=True)
                            c.commit_slot(e, slot)
                            if is_decode:
                                telemetry.h2d_demand_bytes += c.expert_bytes
                        if ev_de is not None:
                            ev_de.record(compute_stream)
                            telemetry._demand_evt_pairs.append((ev_ds, ev_de))

                    # 1b. Consume prefetched staging slots (wait_event + fast GPU D2D copy)
                    if hit_misses:
                        ev_ps = torch.cuda.Event(enable_timing=True) if (record_cuda_events and is_decode) else None
                        ev_pe = torch.cuda.Event(enable_timing=True) if (record_cuda_events and is_decode) else None
                        if ev_ps is not None:
                            ev_ps.record(compute_stream)
                        for e in hit_misses:
                            slot = slot_for_miss[e]
                            s_idx, ev = pref_hits[e]
                            if ev.query():
                                telemetry.prefetch_already_ready += 1
                            else:
                                compute_stream.wait_event(ev)
                            for name in c.tensor_names:
                                c.gpu_slots[name][slot].copy_(staging_pool.buffers[name][s_idx])
                            c.commit_slot(e, slot)
                        if ev_pe is not None:
                            ev_pe.record(compute_stream)
                            telemetry._pref_wait_evt_pairs.append((ev_ps, ev_pe))
                        # Release staging half-buffer parity AFTER compute_stream's D2D copies complete (zero WAR race!)
                        staging_pool.record_release(idx, compute_stream)

                # Step 2: Launch Layer L's Lookahead probe on isolated `probe_stream` + async PCIe prefetch
                #         on `h2d_stream` (never blocks behind Layer L-1's demand H2D copies!).
                if will_probe:
                    t_p0 = time.perf_counter()
                    with torch.cuda.stream(probe_stream):
                        if ev_probe_ready is not None:
                            probe_stream.wait_event(ev_probe_ready)
                        cands = runtime.predict_candidates(
                            n_idx, x_m, h_hc, z_p, margin_thresholds[n_idx], k_max=int(cfg_box["k_max"])
                        )
                    to_fetch = [e for e in cands if e not in nc.slot_of]
                    if to_fetch:
                        state["pending"][n_idx] = staging_pool.stage_experts_async(
                            n_idx, nc, to_fetch, h2d_stream
                        )
                        telemetry.h2d_prefetched_bytes += len(to_fetch) * nc.expert_bytes
                    telemetry.probe_host_ms += (time.perf_counter() - t_p0) * 1000.0

                return _apply_expert_compute_exact(emod, c, hidden_states, eff_idx, eff_w)

            return _wrapped_forward

        experts_mod.forward = _make_experts_fwd(l_idx, experts_mod, next_idx, has_probe)

    def reconfigure(
        resident_fraction: float | None = None,
        mode: str = "lossless",
        enable_lookahead: bool = True,
        tau: float = 0.80,
        enable_circuit_breaker: bool = True,
        cold_skip_thresh: float = 0.045,
        mode_b_min_keep: int = 6,
        apply_mode_b_in_prefill: bool = False,
    ) -> None:
        """Reset all GPU caches, streams, and telemetry cleanly for multi-config sweeps without model reload."""
        torch.cuda.synchronize(dev)
        for c in caches:
            c.reset_and_resize(resident_fraction)
        torch.cuda.empty_cache()
        for k in ("x_mix", "h_hc", "z_prev", "pending"):
            for i in range(n_layers):
                state[k][i] = None
        cur_s = torch.cuda.current_stream(dev)
        for ev in staging_pool.release_events:
            ev.record(cur_s)
        cfg_box["enable_lookahead"] = enable_lookahead
        cfg_box["use_mode_b"] = mode in ("fast-cache", "turbo")
        cfg_box["cold_skip_thresh"] = cold_skip_thresh
        cfg_box["mode_b_min_keep"] = mode_b_min_keep
        cfg_box["apply_mode_b_in_prefill"] = apply_mode_b_in_prefill
        if enable_lookahead:
            assert runtime is not None, "weights_path must be passed to attach_cuda_offload_engine for lookahead"
            new_cb = PrecisionCircuitBreaker(base_tau=tau) if enable_circuit_breaker else None
            cfg_box["cb"] = new_cb
            telemetry.circuit_breaker = new_cb
            for l in runtime.wv_kn:
                margin_thresholds[l] = runtime.margin_threshold(l, tau)
        else:
            cfg_box["cb"] = None
            telemetry.circuit_breaker = None
        telemetry.reset()
        torch.cuda.synchronize(dev)

    telemetry.reconfigure = reconfigure  # type: ignore[attr-defined]
    return telemetry
