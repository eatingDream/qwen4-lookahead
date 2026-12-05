"""Non-invasive Qwen4-Lookahead integration for SGLang 1.0+ Paged Experts.

Targets `sgl-project/sglang` (`--enable-paged-experts`, both `HostExpertStore` PCIe tier and
`TieredExpertStore` NVMe disk + pinned host tier) on `Qwen/Qwen4-35B-A3B-FP8`.

Key safety & 0-bit lossless invariants:
1. Hooks each Qwen4 decoder layer's `mlp_hyper_connection.mix` (`GatedResidual.mix`),
   `mlp.gate` (`ReplicatedLinear`), `mlp` (post-forward cleanup + 0-miss launch fallback),
   and `PagedExpertsMoEMethod.store.page_in`.
2. **Generation-stamped parity double-buffers (`gen_id` + `owner_layer`)**:
   - Both `_SglangGpuStagingPool` (16-slot GPU VRAM, `release_events[2]`) and
     `_SglangDiskStagingPool` (16-slot 4096-byte page-aligned `mmap` CPU staging compatible
     with SGLang `O_DIRECT` `preadv`) stamp every half-buffer with `(owner_layer, gen_id)`.
   - Overwriting parity `p` unconditionally drains any prior in-flight disk read on parity `p`
     and increments `gen_id[p]`; consumption requires strict `(owner_layer == idx, gen == gen_id[p])`,
     making stale cross-layer reads mathematically impossible even across 0-miss layers!
3. **Strict Demand-First I/O Priority**:
   - For disk misses: submits Layer `L`'s unprefetched demand `rem_reads` via SGLang's
     `expert_cache._submit` FIRST before waiting on speculative disk prefetches.
   - For host->GPU copies: submits Layer `L`'s unprefetched demand copies FIRST before D2D
     consumption, and launches Layer `L+1`'s speculative prefetch strictly AFTER Layer `L`'s
     demand I/O is queued.
4. Never mutates `LRUPolicy.resident`, `TieredExpertStore.plan()`, or SGLang's Triton/FP8 MoE
   kernels -> **guaranteed 0-bit greedy token-ID parity** vs stock SGLang.
"""

from __future__ import annotations

import atexit
import ctypes
import json
import logging
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from qwen4_lookahead.circuit_breaker import PrecisionCircuitBreaker
from qwen4_lookahead.cuda_engine import CudaLookaheadRuntime, CudaLookaheadTelemetry

logger = logging.getLogger(__name__)


def _find_sglang_qwen4_layers(model: nn.Module) -> list[nn.Module]:
    """Locate Qwen4 decoder layers inside an SGLang model wrapper."""
    for path in (
        ("language_model", "model", "layers"),
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("layers",),
    ):
        cur: Any = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok and len(cur) > 0:
            return list(cur)
    raise AttributeError(f"Could not locate Qwen4 decoder layers on {type(model).__name__}")


def _find_paged_experts_handle(layer: nn.Module) -> tuple[Any | None, Any | None]:
    """Return `(experts_layer, quant_method_or_handle)` for SGLang PagedExperts or mock handles."""
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return None, None
    for attr in ("experts", "fused_moe", "moe"):
        sub = getattr(mlp, attr, None)
        if sub is None:
            continue
        qm = getattr(sub, "quant_method", None)
        if qm is not None and any(
            hasattr(qm, m)
            for m in (
                "store",
                "policy",
                "prefetch_experts",
                "schedule_prefetch",
                "resident_experts",
                "expert_cache",
                "slot_map",
            )
        ):
            return sub, qm
        if any(hasattr(sub, m) for m in ("prefetch_experts", "schedule_prefetch")):
            return sub, sub
    return None, None


def _get_resident_expert_set(pe_handle: Any) -> set[int]:
    """Read currently GPU-resident logical expert IDs from a SGLang PagedExperts handle."""
    policy = getattr(pe_handle, "policy", None)
    if policy is not None and hasattr(policy, "resident"):
        return set(policy.resident.keys())
    if hasattr(pe_handle, "resident_expert_ids"):
        val = pe_handle.resident_expert_ids
        return set(val() if callable(val) else val)
    if hasattr(pe_handle, "slot_of") and isinstance(pe_handle.slot_of, dict):
        return set(pe_handle.slot_of.keys())
    if hasattr(pe_handle, "expert_cache") and hasattr(pe_handle.expert_cache, "slot_of"):
        return set(pe_handle.expert_cache.slot_of.keys())
    if hasattr(pe_handle, "slot_map") and isinstance(pe_handle.slot_map, torch.Tensor):
        return set(torch.nonzero(pe_handle.slot_map >= 0, as_tuple=False).reshape(-1).tolist())
    return set()


def _dispatch_generic_prefetch(pe_handle: Any, expert_ids: list[int]) -> bool:
    """Fallback prefetch dispatch for custom/mock PagedExperts adapters."""
    if not expert_ids:
        return False
    for method in ("prefetch_experts", "schedule_prefetch", "stage_prefetch"):
        fn = getattr(pe_handle, method, None)
        if callable(fn):
            fn(expert_ids)
            return True
    cache = getattr(pe_handle, "expert_cache", None)
    if cache is not None:
        for method in ("prefetch_experts", "schedule_prefetch", "stage_prefetch"):
            fn = getattr(cache, method, None)
            if callable(fn):
                fn(expert_ids)
                return True
    return False


def _alloc_page_aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    """Allocate a 4096-byte page-aligned CPU tensor safe for Linux `O_DIRECT` `preadv`."""
    nbytes = math.prod(shape) * dtype.itemsize
    alloc_bytes = max(4096, ((nbytes + 4095) // 4096) * 4096)
    if hasattr(os, "memfd_create"):
        fd = os.memfd_create("q4la-sglang-disk-stage", os.MFD_CLOEXEC)
        try:
            os.ftruncate(fd, alloc_bytes)
            storage = torch.UntypedStorage.from_file(
                f"/proc/self/fd/{fd}", shared=True, nbytes=alloc_bytes
            )
        finally:
            os.close(fd)
        return torch.empty(0, dtype=dtype, device="cpu").set_(storage, 0, tuple(shape))
    return torch.empty(shape, dtype=dtype, device="cpu")


class _SglangGpuStagingPool:
    """Race-free 16-slot generation-stamped double-buffered GPU staging pool (~40 MB VRAM)."""

    def __init__(self, sample_store: Any, device: torch.device, max_slots: int = 16):
        self.device = device
        self.half = max_slots // 2
        self.tensor_names = [n for n, t in sample_store.host.items() if t.numel() > 0]
        self.buffers: dict[str, torch.Tensor] = {
            name: torch.empty(
                (max_slots, *sample_store.host[name].shape[1:]),
                dtype=sample_store.host[name].dtype,
                device=device,
            )
            for name in self.tensor_names
        }
        self.release_events = [torch.cuda.Event(), torch.cuda.Event()]
        self.gen_id = [0, 0]
        self.owner_layer = [-1, -1]
        cur = torch.cuda.current_stream(device)
        for ev in self.release_events:
            ev.record(cur)

    def stage_from_host_async(
        self,
        layer_idx: int,
        store: Any,
        expert_rows: list[tuple[int, int]],
        h2d_stream: torch.cuda.Stream,
    ) -> tuple[int, dict[int, tuple[int, torch.cuda.Event]]]:
        parity = layer_idx % 2
        self.gen_id[parity] += 1
        gen = self.gen_id[parity]
        self.owner_layer[parity] = layer_idx
        base = parity * self.half
        out: dict[int, tuple[int, torch.cuda.Event]] = {}
        with torch.cuda.stream(h2d_stream):
            h2d_stream.wait_event(self.release_events[parity])
            for i, (expert_id, host_row) in enumerate(expert_rows[: self.half]):
                s_idx = base + i
                for name in self.tensor_names:
                    self.buffers[name][s_idx].copy_(store.host[name][host_row], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(h2d_stream)
                out[expert_id] = (s_idx, ev)
        return gen, out

    def is_valid(self, layer_idx: int, gen: int) -> bool:
        p = layer_idx % 2
        return self.owner_layer[p] == layer_idx and self.gen_id[p] == gen

    def record_release(self, layer_idx: int, compute_stream: torch.cuda.Stream) -> None:
        self.release_events[layer_idx % 2].record(compute_stream)


class _SglangDiskStagingPool:
    """Page-aligned (`O_DIRECT`-safe), generation-stamped 16-slot CPU staging pool for TieredExpertStore."""

    def __init__(self, sample_store: Any, max_slots: int = 16):
        self.half = max_slots // 2
        self.tensor_names = [n for n, t in sample_store.host.items() if t.numel() > 0]
        self.buffers: dict[str, list[torch.Tensor]] = {}
        self.row_nbytes: dict[str, int] = {}
        for name in self.tensor_names:
            row_shape = tuple(sample_store.host[name].shape[1:])
            dtype = sample_store.host[name].dtype
            # Allocate each slot separately on its own 4096-byte page boundary for O_DIRECT preadv safety!
            slots = [_alloc_page_aligned_tensor(row_shape, dtype) for _ in range(max_slots)]
            self.buffers[name] = slots
            self.row_nbytes[name] = int(slots[0].numel() * slots[0].element_size())
        self.gen_id = [0, 0]
        self.owner_layer = [-1, -1]
        self.active_started: list[Any] = [None, None]

    def dests(self, s_idx: int) -> dict[str, int]:
        return {name: int(self.buffers[name][s_idx].data_ptr()) for name in self.tensor_names}

    def drain_parity(self, parity: int) -> None:
        started = self.active_started[parity]
        self.active_started[parity] = None
        if started is not None:
            from sglang.srt.layers.moe.paged_experts import expert_cache as ec

            try:
                ec.wait_reads(started)
            except Exception:
                pass

    def stage_from_disk_async(
        self,
        layer_idx: int,
        store: Any,
        disk_experts: list[int],
    ) -> tuple[int, Any, dict[int, int]] | None:
        if not disk_experts:
            return None
        from sglang.srt.layers.moe.paged_experts import expert_cache as ec

        parity = layer_idx % 2
        # Unconditionally drain any prior in-flight read on this parity half BEFORE reusing its buffers!
        self.drain_parity(parity)
        self.gen_id[parity] += 1
        gen = self.gen_id[parity]
        self.owner_layer[parity] = layer_idx

        base = parity * self.half
        slot_map: dict[int, int] = {}
        reqs = []
        for i, e in enumerate(disk_experts[: self.half]):
            s_idx = base + i
            slot_map[e] = s_idx
            reqs.append((e, self.dests(s_idx)))
        jobs, copies = ec._jobs([(store.reader, reqs)])
        if not jobs and not copies:
            return None
        started = ec._submit(jobs, copies)
        self.active_started[parity] = started
        return gen, started, slot_map

    def is_valid(self, layer_idx: int, gen: int) -> bool:
        p = layer_idx % 2
        return self.owner_layer[p] == layer_idx and self.gen_id[p] == gen

    def copy_to_dests(self, s_idx: int, target_dests: dict[str, int]) -> None:
        for name, dst_ptr in target_dests.items():
            src_ptr = int(self.buffers[name][s_idx].data_ptr())
            ctypes.memmove(dst_ptr, src_ptr, self.row_nbytes[name])


def attach_sglang_qwen4_lookahead(
    sglang_model: nn.Module,
    weights_path: str | Path,
    tau: float = 0.80,
    k_max: int = 8,
    enable_circuit_breaker: bool = True,
    device: str | torch.device = "cuda:0",
) -> CudaLookaheadTelemetry:
    """Attach Qwen4-Lookahead two-tier cross-layer prefetching onto a live SGLang Paged Experts model."""
    dev = torch.device(device)
    layers = _find_sglang_qwen4_layers(sglang_model)
    n_layers = len(layers)
    runtime = CudaLookaheadRuntime(weights_path, device=dev)

    router_ws: dict[int, torch.Tensor] = {}
    exp_layers: list[Any | None] = []
    pe_handles: list[Any | None] = []
    for l_idx, layer in enumerate(layers):
        ex_sub, qm = _find_paged_experts_handle(layer)
        exp_layers.append(ex_sub)
        pe_handles.append(qm)
        if l_idx >= runtime.lead:
            gate = getattr(layer.mlp, "gate", None)
            if gate is not None and hasattr(gate, "weight"):
                router_ws[l_idx] = gate.weight

    runtime.bind_router_weights(router_ws)
    cb = PrecisionCircuitBreaker(base_tau=tau) if enable_circuit_breaker else None
    margin_thresholds = {l: runtime.margin_threshold(l, tau) for l in runtime.wv_kn}

    def _refresh_thresholds() -> None:
        if cb is None:
            return
        for l in runtime.wv_kn:
            margin_thresholds[l] = runtime.margin_threshold(l, cb.active_tau)

    telemetry = CudaLookaheadTelemetry(circuit_breaker=cb)
    telemetry.disk_prefetches_issued = 0  # type: ignore[attr-defined]
    telemetry.disk_prefetches_hit = 0  # type: ignore[attr-defined]
    telemetry.gpu_prefetches_issued = 0  # type: ignore[attr-defined]
    telemetry.gpu_prefetches_hit = 0  # type: ignore[attr-defined]
    telemetry.hooked_hc_layers = 0  # type: ignore[attr-defined]
    telemetry.hooked_pe_layers = 0  # type: ignore[attr-defined]

    sample_store = None
    for qm in pe_handles:
        st = getattr(qm, "store", None)
        if st is not None and hasattr(st, "host") and isinstance(st.host, dict):
            sample_store = st
            break

    is_real_sglang = sample_store is not None
    gpu_pool = _SglangGpuStagingPool(sample_store, device=dev, max_slots=16) if is_real_sglang else None
    disk_pool = (
        _SglangDiskStagingPool(sample_store, max_slots=16)
        if (is_real_sglang and hasattr(sample_store, "reader") and hasattr(sample_store, "plan"))
        else None
    )
    h2d_stream = torch.cuda.Stream(device=dev) if (is_real_sglang and torch.cuda.is_available()) else None
    probe_stream = torch.cuda.Stream(device=dev) if (is_real_sglang and torch.cuda.is_available()) else None

    state: dict[str, Any] = {
        "x_mix": [None] * n_layers,
        "h_hc": [None] * n_layers,
        "z_prev": [None] * n_layers,
        "launched": [False] * n_layers,
        "pending_ids": [None] * n_layers,
        "pending_gpu": [None] * n_layers,
        "pending_disk": [None] * n_layers,
        "handles": [],
    }

    def _launch_next_layer_prefetch(idx: int, n_idx: int) -> None:
        if state["launched"][idx]:
            return
        state["launched"][idx] = True
        x_m = state["x_mix"][idx]
        h_hc = state["h_hc"][idx]
        z_p = state["z_prev"][idx]
        state["x_mix"][idx] = None
        state["h_hc"][idx] = None
        state["z_prev"][idx] = None
        if n_idx >= n_layers or n_idx not in runtime.wv_kn:
            return
        n_qm = pe_handles[n_idx]
        if n_qm is None:
            return
        if cb is not None and not cb.allow_prefetch():
            return
        if x_m is None or h_hc is None or z_p is None:
            return

        t_p0 = time.perf_counter()
        if probe_stream is not None:
            ev_ready = torch.cuda.Event()
            ev_ready.record(torch.cuda.current_stream(dev))
            with torch.cuda.stream(probe_stream):
                probe_stream.wait_event(ev_ready)
                cands = runtime.predict_candidates(
                    n_idx, x_m, h_hc, z_p, margin_thresholds[n_idx], k_max=k_max
                )
        else:
            cands = runtime.predict_candidates(
                n_idx, x_m, h_hc, z_p, margin_thresholds[n_idx], k_max=k_max
            )
        telemetry.probe_host_ms += (time.perf_counter() - t_p0) * 1000.0

        next_res = _get_resident_expert_set(n_qm)
        to_fetch = [e for e in cands if e not in next_res]
        if not to_fetch:
            return

        if not is_real_sglang:
            if _dispatch_generic_prefetch(n_qm, to_fetch):
                state["pending_ids"][n_idx] = to_fetch
            return

        n_store = getattr(n_qm, "store", None)
        if n_store is None:
            return

        is_tiered = hasattr(n_store, "row_expert") and hasattr(n_store, "plan")
        host_pairs: list[tuple[int, int]] = []
        disk_only: list[int] = []
        if is_tiered:
            where = {e: r for r, e in enumerate(n_store.row_expert) if e >= 0}
            for e in to_fetch:
                r = where.get(e)
                if r is not None:
                    host_pairs.append((e, r))
                else:
                    disk_only.append(e)
        else:
            host_pairs = [(e, e) for e in to_fetch]

        if host_pairs and gpu_pool is not None and h2d_stream is not None:
            state["pending_gpu"][n_idx] = gpu_pool.stage_from_host_async(
                n_idx, n_store, host_pairs, h2d_stream
            )
            telemetry.gpu_prefetches_issued += len(host_pairs)  # type: ignore[attr-defined]
        if disk_only and disk_pool is not None:
            dp = disk_pool.stage_from_disk_async(n_idx, n_store, disk_only)
            if dp is not None:
                state["pending_disk"][n_idx] = dp
                telemetry.disk_prefetches_issued += len(disk_only)  # type: ignore[attr-defined]

    for l_idx, layer in enumerate(layers):
        next_idx = l_idx + runtime.lead
        hc_mod = getattr(layer, "mlp_hyper_connection", None)
        gate_mod = getattr(layer.mlp, "gate", None)
        qm = pe_handles[l_idx]
        if is_real_sglang:
            assert hc_mod is not None, f"Layer {l_idx} missing mlp_hyper_connection"
            assert gate_mod is not None, f"Layer {l_idx} missing mlp.gate"
        elif hc_mod is None or gate_mod is None:
            continue

        telemetry.hooked_hc_layers += 1  # type: ignore[attr-defined]
        if qm is not None:
            telemetry.hooked_pe_layers += 1  # type: ignore[attr-defined]

        # 1. Hook `mlp_hyper_connection.mix` (real SGLang 1.0+) OR `forward` (mock)
        if hasattr(hc_mod, "mix") and callable(hc_mod.mix):
            orig_mix = hc_mod.mix

            def _make_mix_wrap(idx: int, fn):
                def _wrapped_mix(hyper_input: torch.Tensor, *args, **kwargs):
                    out = fn(hyper_input, *args, **kwargs)
                    mixed = out[0]
                    state["launched"][idx] = False
                    if mixed.ndim == 2 and mixed.shape[0] == 1 and mixed.shape[1] == 2048:
                        state["x_mix"][idx] = mixed.detach()
                        state["h_hc"][idx] = hyper_input.detach()
                    else:
                        state["x_mix"][idx] = None
                        state["h_hc"][idx] = None
                        if disk_pool is not None:
                            disk_pool.drain_parity(idx % 2)
                        state["pending_disk"][idx] = None
                        state["pending_gpu"][idx] = None
                    return out

                return _wrapped_mix

            hc_mod.mix = _make_mix_wrap(l_idx, orig_mix)
        else:
            def _make_hc_hook(idx: int):
                def _hook(_mod, _inp, out):
                    state["launched"][idx] = False
                    if isinstance(out, tuple) and len(out) >= 2:
                        mixed, hyper = out[0], out[1]
                        if isinstance(hyper, tuple):
                            hyper = hyper[0]
                        if mixed.ndim >= 2 and mixed.shape[-1] == 2048 and mixed.numel() == 2048:
                            state["x_mix"][idx] = mixed.detach()
                            state["h_hc"][idx] = hyper.detach()
                            return
                    state["x_mix"][idx] = None
                    state["h_hc"][idx] = None

                return _hook

            state["handles"].append(hc_mod.register_forward_hook(_make_hc_hook(l_idx)))

        # 2. Hook `mlp.gate`
        def _make_gate_hook(idx: int, n_idx: int):
            my_qm = pe_handles[idx]

            def _hook(_mod, _inp, out):
                logits = out[0] if isinstance(out, tuple) else out
                if logits.numel() != runtime.n_experts:
                    state["z_prev"][idx] = None
                    state["pending_ids"][idx] = None
                    return
                state["z_prev"][idx] = logits.detach()

                if idx == 1:
                    telemetry.decode_steps += 1
                    if cb is not None and cb.on_decode_step():
                        _refresh_thresholds()

                if not is_real_sglang:
                    pend = state["pending_ids"][idx]
                    state["pending_ids"][idx] = None
                    if my_qm is not None:
                        top8 = torch.topk(logits.reshape(-1), k=8).indices.tolist()
                        res_set = _get_resident_expert_set(my_qm)
                        true_misses = {int(e) for e in top8 if int(e) not in res_set}
                        telemetry.hits += 8 - len(true_misses)
                        telemetry.true_misses += len(true_misses)
                        if pend:
                            lh = sum(1 for e in pend if e in true_misses)
                            lw = len(pend) - lh
                            telemetry.prefetches_issued += len(pend)
                            telemetry.prefetches_hit_miss += lh
                            telemetry.prefetches_wasted += lw
                            if cb is not None and cb.record_outcomes(lh, lw):
                                _refresh_thresholds()
                    _launch_next_layer_prefetch(idx, n_idx)

            return _hook

        state["handles"].append(gate_mod.register_forward_hook(_make_gate_hook(l_idx, next_idx)))

        # 3. Real SGLang 1.0+ `store.page_in` wrapper + `layer.mlp` post-forward 0-miss fallback!
        if is_real_sglang and qm is not None and getattr(qm, "store", None) is not None:
            store = qm.store
            orig_page_in = store.page_in
            is_tiered = hasattr(store, "plan") and hasattr(store, "reader")

            def _make_page_in_wrap(idx: int, n_idx: int, st: Any, orig_fn, tiered: bool):
                def _wrapped_page_in(exp_layer, loads):
                    is_dec = state["x_mix"][idx] is not None
                    miss_experts = {int(e) for e, _ in loads}
                    if is_dec:
                        telemetry.true_misses += len(miss_experts)
                        telemetry.hits += max(0, 8 - len(miss_experts))

                    # Consume incoming generation-checked GPU & Disk staging predictions
                    gpu_pend = state["pending_gpu"][idx]
                    state["pending_gpu"][idx] = None
                    disk_pend = state["pending_disk"][idx]
                    state["pending_disk"][idx] = None

                    lh = lw = 0
                    gpu_hits: dict[int, tuple[int, torch.cuda.Event]] = {}
                    if gpu_pend is not None and gpu_pool is not None:
                        gen, g_map = gpu_pend
                        if gpu_pool.is_valid(idx, gen):
                            for e, pair in g_map.items():
                                telemetry.prefetches_issued += 1
                                if e in miss_experts:
                                    gpu_hits[e] = pair
                                    lh += 1
                                    telemetry.prefetches_hit_miss += 1
                                    telemetry.gpu_prefetches_hit += 1  # type: ignore[attr-defined]
                                else:
                                    lw += 1
                                    telemetry.prefetches_wasted += 1

                    disk_hits: dict[int, int] = {}
                    disk_started = None
                    if disk_pend is not None and disk_pool is not None:
                        d_gen, d_started, d_slot_map = disk_pend
                        if disk_pool.is_valid(idx, d_gen):
                            disk_started = d_started
                            for e, s_idx in d_slot_map.items():
                                telemetry.prefetches_issued += 1
                                if e in miss_experts:
                                    disk_hits[e] = s_idx
                                    lh += 1
                                    telemetry.prefetches_hit_miss += 1
                                    telemetry.disk_prefetches_hit += 1  # type: ignore[attr-defined]
                                else:
                                    lw += 1
                                    telemetry.prefetches_wasted += 1

                    if (lh > 0 or lw > 0) and cb is not None and cb.record_outcomes(lh, lw):
                        _refresh_thresholds()

                    if loads:
                        compute_stream = torch.cuda.current_stream(dev)
                        if tiered:
                            from sglang.srt.layers.moe.paged_experts import expert_cache as ec

                            copies, reads = st.plan(loads)
                            slot_to_e = {int(sl): int(e) for e, sl in loads}

                            if reads and st.device is not None:
                                compute_stream.synchronize()

                            # DEMAND-FIRST DISK PRIORITY: split reads and submit unprefetched demand
                            # `rem_reads` BEFORE waiting on speculative `disk_started`!
                            hit_reads = []
                            rem_reads = []
                            for e, dests in reads:
                                s_idx = disk_hits.get(int(e))
                                if s_idx is not None and disk_pool is not None:
                                    hit_reads.append((s_idx, dests))
                                else:
                                    rem_reads.append((e, dests))

                            rem_started = None
                            if rem_reads:
                                r_jobs, r_copies = ec._jobs([(st.reader, rem_reads)])
                                if r_jobs or r_copies:
                                    rem_started = ec._submit(r_jobs, r_copies)

                            if disk_started is not None:
                                ec.wait_reads(disk_started)
                                if disk_pool is not None:
                                    disk_pool.active_started[idx % 2] = None
                                    for s_idx, dests in hit_reads:
                                        disk_pool.copy_to_dests(s_idx, dests)
                                disk_started = None

                            if rem_started is not None:
                                ec.wait_reads(rem_started)

                            # DEMAND-FIRST HOST->GPU PRIORITY: submit unprefetched demand `rem_copies`
                            # via stock `apply` FIRST, then fast GPU->GPU D2D for staged hits!
                            rem_copies = []
                            staged_copies = []
                            for row, slot in copies:
                                e = slot_to_e.get(int(slot), -1)
                                if e in gpu_hits and gpu_pool is not None:
                                    staged_copies.append((slot, gpu_hits[e]))
                                else:
                                    rem_copies.append((row, slot))

                            if rem_copies:
                                st.apply(exp_layer, rem_copies)
                            if staged_copies and gpu_pool is not None:
                                for slot, (s_idx, ev) in staged_copies:
                                    if ev.query():
                                        telemetry.prefetch_already_ready += 1
                                    else:
                                        compute_stream.wait_event(ev)
                                    for name in gpu_pool.tensor_names:
                                        getattr(exp_layer, name).data[slot].copy_(gpu_pool.buffers[name][s_idx])
                                gpu_pool.record_release(idx, compute_stream)
                        else:
                            rem_loads = []
                            staged_loads = []
                            for e, slot in loads:
                                if int(e) in gpu_hits and gpu_pool is not None:
                                    staged_loads.append((slot, gpu_hits[int(e)]))
                                else:
                                    rem_loads.append((e, slot))
                            if rem_loads:
                                orig_fn(exp_layer, rem_loads)
                            if staged_loads and gpu_pool is not None:
                                for slot, (s_idx, ev) in staged_loads:
                                    if ev.query():
                                        telemetry.prefetch_already_ready += 1
                                    else:
                                        compute_stream.wait_event(ev)
                                    for name in gpu_pool.tensor_names:
                                        getattr(exp_layer, name).data[slot].copy_(gpu_pool.buffers[name][s_idx])
                                gpu_pool.record_release(idx, compute_stream)
                    else:
                        if disk_started is not None and disk_pool is not None:
                            disk_pool.drain_parity(idx % 2)

                    if is_dec:
                        _launch_next_layer_prefetch(idx, n_idx)

                return _wrapped_page_in

            store.page_in = _make_page_in_wrap(l_idx, next_idx, store, orig_page_in, is_tiered)

            # Post-MLP cleanup & 0-miss fallback: guarantees stale pending state can NEVER survive
            # a 0-miss layer, and ensures Layer L+1 still gets prefetched on 0-miss layers!
            def _make_mlp_post_hook(idx: int, n_idx: int):
                def _post(_mod, _inp, _out):
                    # If Layer `idx` had 0 misses and skipped `page_in`, score all pending as wasted & drain!
                    gp = state["pending_gpu"][idx]
                    dp = state["pending_disk"][idx]
                    if gp is not None or dp is not None:
                        state["pending_gpu"][idx] = None
                        state["pending_disk"][idx] = None
                        lw = 0
                        if gp is not None and gpu_pool is not None and gpu_pool.is_valid(idx, gp[0]):
                            lw += len(gp[1])
                        if dp is not None and disk_pool is not None and disk_pool.is_valid(idx, dp[0]):
                            lw += len(dp[2])
                            disk_pool.drain_parity(idx % 2)
                        if lw > 0:
                            telemetry.prefetches_issued += lw
                            telemetry.prefetches_wasted += lw
                            if cb is not None and cb.record_outcomes(0, lw):
                                _refresh_thresholds()
                        if state["x_mix"][idx] is not None:
                            telemetry.hits += 8
                    if state["x_mix"][idx] is not None and not state["launched"][idx]:
                        _launch_next_layer_prefetch(idx, n_idx)

                return _post

            state["handles"].append(layer.mlp.register_forward_hook(_make_mlp_post_hook(l_idx, next_idx)))

    logger.info(
        "qwen4-lookahead (SGLang): hooked %d/%d HC layers (%d PagedExperts, real_store=%s, disk_tier=%s), tau=%.2f",
        telemetry.hooked_hc_layers,  # type: ignore[attr-defined]
        n_layers,
        telemetry.hooked_pe_layers,  # type: ignore[attr-defined]
        is_real_sglang,
        disk_pool is not None,
        tau,
    )
    telemetry._sglang_handles = state["handles"]  # type: ignore[attr-defined]
    return telemetry


def install_sglang_model_runner_hook() -> bool:
    """Install a non-invasive post-initialize hook on SGLang's `ModelRunner` controlled by env vars."""
    weights = os.environ.get("QWEN4_LOOKAHEAD_WEIGHTS", "").strip()
    if not weights:
        return False
    tau = float(os.environ.get("QWEN4_LOOKAHEAD_TAU", "0.80"))
    tel_out = os.environ.get("QWEN4_LOOKAHEAD_TELEMETRY_OUT", "").strip()

    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(ModelRunner, "_q4la_hooked", False):
        return True

    orig_init = ModelRunner.initialize

    def _wrapped_init(self, *args, **kwargs):
        res = orig_init(self, *args, **kwargs)
        if not getattr(self, "is_draft_worker", False) and hasattr(self, "model"):
            tel = attach_sglang_qwen4_lookahead(
                self.model,
                weights_path=weights,
                tau=tau,
                enable_circuit_breaker=True,
                device=getattr(self, "device", "cuda:0"),
            )
            self._q4la_telemetry = tel
            logger.info("qwen4-lookahead: attached inside SGLang ModelRunner (tau=%.2f)", tau)
            if tel_out:
                def _dump():
                    try:
                        s = tel.summary()
                        s["hooked_hc_layers"] = getattr(tel, "hooked_hc_layers", 0)
                        s["hooked_pe_layers"] = getattr(tel, "hooked_pe_layers", 0)
                        s["gpu_prefetches_issued"] = getattr(tel, "gpu_prefetches_issued", 0)
                        s["gpu_prefetches_hit"] = getattr(tel, "gpu_prefetches_hit", 0)
                        s["disk_prefetches_issued"] = getattr(tel, "disk_prefetches_issued", 0)
                        s["disk_prefetches_hit"] = getattr(tel, "disk_prefetches_hit", 0)
                        Path(tel_out).write_text(json.dumps(s, indent=2))
                    except Exception:
                        pass

                atexit.register(_dump)
        return res

    ModelRunner.initialize = _wrapped_init
    ModelRunner._q4la_hooked = True
    return True
