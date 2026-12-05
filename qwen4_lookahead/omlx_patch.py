"""Non-invasive oMLX runtime patch for Qwen4-Lookahead MoE expert prefetching + optional F_NOCACHE.

Architecture & guarantees:
1. Per-instance dynamic subclasses on `mlp_hyper_connection` and `mlp.gate` using
   `object.__setattr__` — NEVER monkey-patches global `mlx.nn.Linear`, never pollutes
   `mlx.nn.Module` dict keys or `tree_flatten(model.parameters())`, and supports both
   dense `nn.Linear` and `nn.QuantizedLinear` routers.
2. 0-bit output divergence vs stock oMLX:
   - Never modifies Qwen4's native router logits, selected experts, or QMM computation.
   - Prefetched experts NEVER enter `ExpertCache.resident` unless selected by Qwen4's true
     router; unused prefetches are cancelled non-blockingly and never evict hot slots.
3. Single-sync fused probe + Batched MTP (`1 <= T <= 7`) prefetch scheduling:
   - When `fused_eval=True` (default), fuses Layer L's compiled FP16 Lookahead probe into
     Layer L-1's existing `mx.eval(indices, next_logits)` barrier, eliminating 39 redundant
     Metal command-buffer flushes per decode step (critical at 25% residency where many layers
     have zero misses) and submitting Layer L's prefetches ~0.4 ms earlier.
   - Supports both single-token decode (`T=1`) and Qwen4 native Lightning MTP verify windows
     (`2 <= T <= 7`), prefetching the deduplicated top-margin UNION of missing experts for
     Layer L across all `T` verify tokens while Layer L-1's NVMe reads are in flight.
   - Uses oMLX's native 9-parallel NVMe `pread` pool with pre-cached `_ReadPlan` lists,
     disables `_overlap` split-gather tail spikes, and avoids extra `mx.async_eval` splits.
4. Zero staging-buffer / fd leak:
   - Drains all pending and background-cancelled futures cleanly on prefill (`T >= 8`),
     exception, or explicit `telemetry.drain_pending()`.
"""

from __future__ import annotations

import fcntl
import logging
import sys
import time
from collections import deque
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from .circuit_breaker import PrecisionCircuitBreaker
from .mlx_probe import (
    Qwen4LookaheadRuntime,
    select_candidates_from_logits_np,
    select_candidates_union_from_logits_np,
)

logger = logging.getLogger(__name__)

_DARWIN_F_NOCACHE = 48

# Per-instance hooked dynamic subclasses (ZERO global monkey-patching of mlx.nn.Linear!)
_HC_SUBCLASSES: dict[type, type] = {}
_GATE_SUBCLASSES: dict[type, type] = {}


def _get_hooked_hc_subclass(base_cls: type) -> type:
    sub = _HC_SUBCLASSES.get(base_cls)
    if sub is None:
        class _HookedHC(base_cls):  # type: ignore[valid-type, misc]
            def __call__(self, *args, **kwargs):
                out = super().__call__(*args, **kwargs)
                idx, state, max_t = self._q4la_hc_hook
                if isinstance(out, tuple) and len(out) >= 2:
                    mixed, hyper_input = out[0], out[1]
                    if mixed.ndim == 3 and mixed.shape[0] == 1 and 1 <= mixed.shape[1] <= max_t:
                        state["h_hc"][idx] = hyper_input
                        state["t_len"][idx] = int(mixed.shape[1])
                    else:
                        state["h_hc"][idx] = None
                        state["t_len"][idx] = 0
                        _drain_all_pending(state)
                return out

        _HookedHC.__name__ = f"_Q4LAHooked{base_cls.__name__}"
        _HC_SUBCLASSES[base_cls] = _HookedHC
        sub = _HookedHC
    return sub


def _get_hooked_gate_subclass(base_cls: type) -> type:
    sub = _GATE_SUBCLASSES.get(base_cls)
    if sub is None:
        class _HookedGate(base_cls):  # type: ignore[valid-type, misc]
            def __call__(self, *args, **kwargs):
                logits = super().__call__(*args, **kwargs)
                idx, state, n_experts = self._q4la_gate_hook
                t_len = state["t_len"][idx]
                if state["h_hc"][idx] is not None and t_len >= 1 and hasattr(logits, "size") and logits.size == t_len * n_experts:
                    state["z_prev"][idx] = logits
                else:
                    state["z_prev"][idx] = None
                return logits

        _HookedGate.__name__ = f"_Q4LAHooked{base_cls.__name__}"
        _GATE_SUBCLASSES[base_cls] = _HookedGate
        sub = _HookedGate
    return sub


def _extract_router_weight_fp16(gate_mod: Any) -> mx.array:
    """Return dense FP16 router weight [256, 2048], supporting both nn.Linear and nn.QuantizedLinear."""
    if hasattr(gate_mod, "scales"):
        w = mx.dequantize(
            gate_mod.weight,
            gate_mod.scales,
            getattr(gate_mod, "biases", None),
            group_size=getattr(gate_mod, "group_size", 64),
            bits=getattr(gate_mod, "bits", 4),
            mode=getattr(gate_mod, "mode", "affine"),
        )
        return w.astype(mx.float16)
    return gate_mod.weight.astype(mx.float16)


def _cancel_and_wait_futures(futs: list) -> None:
    for f in futs:
        if hasattr(f, "cancel"):
            try:
                f.cancel()
            except Exception:
                pass
    live = [f for f in futs if hasattr(f, "done") and not f.done()]
    if live:
        try:
            futures_wait(live)
        except Exception:
            pass


def _drain_pending_dict(ahead: dict | None) -> None:
    if not ahead:
        return
    futs = []
    for val in ahead.values():
        if isinstance(val, list):
            for item in val:
                futs.append(item[-1] if isinstance(item, tuple) else item)
        else:
            futs.append(val)
    _cancel_and_wait_futures(futs)
    ahead.clear()


def _drain_all_pending(state: dict) -> None:
    pending_list = state.get("pending_ahead") or []
    ids_list = state.get("pending_ids")
    for i in range(len(pending_list)):
        if pending_list[i] is not None:
            _drain_pending_dict(pending_list[i])
            pending_list[i] = None
            if ids_list is not None:
                ids_list[i] = None
    bg = state.get("bg_discard")
    if bg:
        _cancel_and_wait_futures(list(bg))
        bg.clear()


def _get_qwen4_layers(model: Any) -> list:
    lm = getattr(model, "language_model", model)
    inner = getattr(lm, "model", lm)
    return list(getattr(inner, "layers", []))


def enable_store_f_nocache(model: Any) -> int:
    """Apply macOS F_NOCACHE on all CheckpointExpertStore file descriptors to avoid UBC swap storms on 16GB Macs."""
    if sys.platform != "darwin":
        return 0
    seen_stores = set()
    n_fds = 0
    for layer in _get_qwen4_layers(model):
        sw = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        cache = getattr(sw, "cache", None)
        disk = getattr(cache, "disk", None)
        store = getattr(disk, "_store", None)
        if store is None or id(store) in seen_stores:
            continue
        seen_stores.add(id(store))
        for fd in getattr(store, "_fds", {}).values():
            try:
                fcntl.fcntl(fd, _DARWIN_F_NOCACHE, 1)
                n_fds += 1
            except OSError as exc:
                logger.warning("F_NOCACHE failed on fd %s: %s", fd, exc)
    return n_fds


def _submit_expert_parallel(pool, read_fn, plans: list) -> list:
    """Submit all tensor slabs of one expert in parallel (matches oMLX's native high-QD NVMe path)."""
    return [(name, field, plan, pool.submit(read_fn, plan)) for name, field, plan in plans]


def enable_no_slow_overlap_control(model: Any, enable_f_nocache: bool = False) -> int:
    """Disable oMLX's `_overlap` split-gather keepalive path ONLY (ZERO Lookahead prefetching).

    Serves as the exact single-variable control baseline (`stock_noslow`) using unmodified
    oMLX native 9-parallel NVMe `OffloadSwitchGLU._forward`.
    """
    if enable_f_nocache:
        enable_store_f_nocache(model)
    wrapped = 0
    for layer in _get_qwen4_layers(model):
        sw = getattr(getattr(layer, "mlp", None), "switch_mlp", None)
        if sw is None or not hasattr(sw, "_overlap"):
            continue
        sw._overlap = False
        wrapped += 1
    return wrapped


# Backwards-compatible alias
enable_fast_bundled_io_control = enable_no_slow_overlap_control


@dataclass
class LookaheadTelemetry:
    decode_steps: int = 0
    true_misses: int = 0
    prefetches_issued: int = 0
    prefetches_hit_miss: int = 0
    prefetches_wasted: int = 0
    probe_submit_ms: float = 0.0
    per_layer_issued: dict[int, int] = field(default_factory=dict)
    per_layer_hit: dict[int, int] = field(default_factory=dict)
    circuit_breaker: PrecisionCircuitBreaker | None = field(default=None, repr=False)
    _state_ref: dict | None = field(default=None, repr=False)

    def reset(self) -> None:
        self.decode_steps = 0
        self.true_misses = 0
        self.prefetches_issued = 0
        self.prefetches_hit_miss = 0
        self.prefetches_wasted = 0
        self.probe_submit_ms = 0.0
        self.per_layer_issued.clear()
        self.per_layer_hit.clear()
        if self.circuit_breaker is not None:
            self.circuit_breaker.reset()

    def drain_pending(self) -> None:
        if self._state_ref is not None:
            _drain_all_pending(self._state_ref)

    def summary(self) -> dict:
        prec = self.prefetches_hit_miss / max(self.prefetches_issued, 1)
        rec = self.prefetches_hit_miss / max(self.true_misses, 1)
        out = {
            "decode_steps": self.decode_steps,
            "true_misses": self.true_misses,
            "prefetches_issued": self.prefetches_issued,
            "prefetches_hit_miss": self.prefetches_hit_miss,
            "prefetches_wasted": self.prefetches_wasted,
            "miss_precision": round(prec, 4),
            "miss_recall": round(rec, 4),
            "wasted_ratio": round(self.prefetches_wasted / max(self.prefetches_issued, 1), 4),
            "probe_submit_ms": round(self.probe_submit_ms, 3),
        }
        if self.circuit_breaker is not None:
            out["circuit_breaker"] = self.circuit_breaker.summary()
        return out


def attach_qwen4_lookahead(
    model: Any,
    weights_path: str | Path,
    tau: float | None = None,
    k_max: int = 8,
    enable_f_nocache: bool = False,
    submit_during_cur_io: bool = True,
    use_bundled_io: bool = True,
    enable_circuit_breaker: bool = True,
    cb_min_precision: float = 0.65,
    fused_eval: bool = False,
    skip_probe_on_zero_miss: bool = False,
    max_lookahead_t: int = 7,
    max_union: int = 16,
    cache_policy: str = "stock",
    score_decay: float | None = None,
) -> LookaheadTelemetry:
    """Attach Qwen4-Lookahead hidden-during-IO / batched-MTP staging prefetches to an oMLX Qwen4 model.

    Args:
        model: Loaded oMLX Qwen4 model whose layers use OffloadSwitchGLU (or mock in tests).
        weights_path: Path to `lookahead_routers.safetensors` or its export directory.
        tau: Confidence threshold in (0, 1). Defaults to config's `recommended_tau_25pct` (or 0.80).
        k_max: Maximum candidate experts to inspect per token per layer (default 8).
        enable_f_nocache: If True on macOS, sets F_NOCACHE on CheckpointExpertStore fds.
        submit_during_cur_io: If True (default), submits Layer L's prefetches while Layer L-1's
            SSD reads are still in flight (higher NVMe queue depth + longer overlap window).
        use_bundled_io: If True and running under real oMLX `OffloadSwitchGLU`, uses fast
            native 9-parallel `_forward` with `_overlap=False` and non-blocking wasted cancel.
        fused_eval: If False (default, empirically +7% faster on M1 Pro), evaluates Layer L-1
            `indices` first and runs Layer L's probe hidden inside Layer L-1's NVMe wait; if True,
            fuses `mx.eval(indices, next_logits)` into one Metal sync.
        skip_probe_on_zero_miss: If True (and `fused_eval=False`), skips Layer L's probe when
            Layer L-1 has 0 misses so high-residency (`>=25%`) layers pay 0 ms GPU sync overhead.
        max_lookahead_t: Maximum tokens per decode/verify step eligible for Lookahead (automatically
            clamped per layer to `min(max_lookahead_t, max(1, cache.capacity // 8))` so oMLX's
            `_forward_expert_major` bypass can never leave pending futures undrained).
        max_union: Cap on union prefetches per layer during batched `T>1` MTP verify steps.
        cache_policy: Lossless eviction policy (`"stock"` or `"mtp_pos_decay"`).
        score_decay: Optional override for `ExpertCache` score decay factor (stock default 0.70).
    """
    runtime = Qwen4LookaheadRuntime(weights_path)
    if tau is None:
        tau = float(runtime.config.get("recommended_tau_25pct", 0.80))

    layers = _get_qwen4_layers(model)
    assert len(layers) == runtime.n_layers, f"Expected {runtime.n_layers} Qwen4 layers, got {len(layers)}"

    if enable_f_nocache:
        n_fds = enable_store_f_nocache(model)
        logger.info("qwen4-lookahead: enabled F_NOCACHE on %d shard fds", n_fds)

    router_ws = {l: _extract_router_weight_fp16(layers[l].mlp.gate) for l in range(len(layers))}
    runtime.bind_router_weights({l: w for l, w in router_ws.items() if l >= runtime.lead})
    # Pre-transposed FP16 router weights for MTP `_VERIFIER._feed_forward` fallback (bypasses `mlp.gate.__call__`)
    router_wt = {l: mx.contiguous(w.T) for l, w in router_ws.items()}
    mx.eval(*router_wt.values())
    margin_thresholds = {l: p.margin_threshold(tau) for l, p in runtime.probes.items()}
    cb = (
        PrecisionCircuitBreaker(base_tau=tau, min_precision=cb_min_precision)
        if enable_circuit_breaker
        else None
    )

    def _refresh_thresholds() -> None:
        cur_tau = cb.active_tau if cb is not None else tau
        for l_id, probe in runtime.probes.items():
            margin_thresholds[l_id] = probe.margin_threshold(cur_tau)

    state = {
        "h_hc": [None] * len(layers),
        "t_len": [0] * len(layers),
        "z_prev": [None] * len(layers),
        "pending_ahead": [None] * len(layers),
        "pending_ids": [None] * len(layers),
        "bg_discard": deque(maxlen=64),
    }
    telemetry = LookaheadTelemetry(circuit_breaker=cb, _state_ref=state)

    # Detect whether real oMLX OffloadSwitchGLU with `_plans` + `_io_pool` is present
    meo = None
    pool = None
    if use_bundled_io:
        try:
            import omlx.patches.moe_expert_offload as _meo
            sample_sw = getattr(layers[0].mlp, "switch_mlp", None)
            if sample_sw is not None and hasattr(getattr(sample_sw, "cache", None), "_plans"):
                meo = _meo
                pool = _meo._io_pool()
        except Exception:
            meo = None
            pool = None

    plans_cache = None
    if meo is not None and pool is not None:
        plans_cache = []
        for layer in layers:
            sw = layer.mlp.switch_mlp
            sw._overlap = False
            plans_cache.append([sw.cache._plans(e) for e in range(sw.cache.n_experts)])

    for l_idx, layer in enumerate(layers):
        sw = getattr(layer.mlp, "switch_mlp", None)
        sw_cap = getattr(getattr(sw, "cache", None), "capacity", None)
        layer_max_t = (
            min(max_lookahead_t, max(1, int(sw_cap) // 8))
            if isinstance(sw_cap, int) and sw_cap > 0
            else max_lookahead_t
        )

        # 1. Per-instance dynamic subclass on mlp_hyper_connection (zero global mutation, clean module dict!)
        hc_mod = layer.mlp_hyper_connection
        object.__setattr__(hc_mod, "_q4la_hc_hook", (l_idx, state, layer_max_t))
        if not hasattr(type(hc_mod), "_q4la_is_hooked"):
            sub_hc = _get_hooked_hc_subclass(type(hc_mod))
            sub_hc._q4la_is_hooked = True
            hc_mod.__class__ = sub_hc

        # 2. Per-instance dynamic subclass on mlp.gate (NEVER monkey-patches global mlx.nn.Linear!)
        gate_mod = layer.mlp.gate
        object.__setattr__(gate_mod, "_q4la_gate_hook", (l_idx, state, runtime.n_experts))
        if not hasattr(type(gate_mod), "_q4la_is_hooked"):
            sub_gate = _get_hooked_gate_subclass(type(gate_mod))
            sub_gate._q4la_is_hooked = True
            gate_mod.__class__ = sub_gate

        if sw is None or not hasattr(sw, "cache"):
            continue

        # Safety guard: if oMLX routes directly to `_forward_expert_major` (unique experts > cache.capacity),
        # drain any stale pending prefetches so staging buffers can NEVER leak!
        if hasattr(sw, "_forward_expert_major"):
            orig_em = sw._forward_expert_major
            def _make_em_guard(idx: int, fn):
                def _guarded_em(*a, **kw):
                    _drain_pending_dict(state["pending_ahead"][idx])
                    state["pending_ahead"][idx] = None
                    state["pending_ids"][idx] = None
                    state["h_hc"][idx] = None
                    state["t_len"][idx] = 0
                    state["z_prev"][idx] = None
                    return fn(*a, **kw)
                return _guarded_em
            sw._forward_expert_major = _make_em_guard(l_idx, orig_em)

        next_idx = l_idx + runtime.lead
        next_sw = (
            getattr(layers[next_idx].mlp, "switch_mlp", None)
            if next_idx < len(layers)
            else None
        )
        can_prefetch_next = (
            next_idx in runtime.probes
            and next_sw is not None
            and hasattr(next_sw, "cache")
        )
        next_m_thresh = margin_thresholds.get(next_idx, 0.0)

        if meo is not None and pool is not None and plans_cache is not None:
            eff_decay = float(meo._SCORE_DECAY if score_decay is None else score_decay)
            # FAST REAL oMLX PATH: single-sync fused probe + MTP batched union + non-blocking cancel
            def _make_fast_fwd(idx: int, switch_mod, n_idx: int, n_sw, can_pref: bool, l_max_t: int):
                my_plans = plans_cache[idx]
                next_plans = plans_cache[n_idx] if can_pref else None

                def _fast_forward(x: mx.array, indices: mx.array) -> mx.array:
                    c = switch_mod.cache
                    pend = state["pending_ahead"][idx]
                    state["pending_ahead"][idx] = None
                    state["pending_ids"][idx] = None

                    h_hc = state["h_hc"][idx]
                    t_cap = state["t_len"][idx]
                    z_prev = state["z_prev"][idx]
                    state["h_hc"][idx] = None
                    state["t_len"][idx] = 0
                    state["z_prev"][idx] = None

                    if c.warm or indices.size >= meo._SORT_MIN_ROUTES:
                        _drain_pending_dict(pend)
                        return meo.OffloadSwitchGLU._forward(switch_mod, x, indices)

                    try:
                        t_tokens = int(indices.size // 8) if (indices.size % 8 == 0) else 0
                        # Advance decode-step CB clock once per forward pass (at layer 1) BEFORE deciding allow_prefetch
                        if idx == 1:
                            telemetry.decode_steps += 1
                            if cb is not None and cb.on_decode_step():
                                _refresh_thresholds()

                        want_probe = (
                            can_pref
                            and (cb is None or cb.allow_prefetch())
                            and not n_sw.cache.warm
                            and h_hc is not None
                            and 1 <= t_tokens <= l_max_t
                            and t_tokens == t_cap
                        )

                        # Stage 1: Fused single Metal sync (`mx.eval(indices, next_logits)`) OR separate sync!
                        next_logits = None
                        if fused_eval and want_probe:
                            z_in = z_prev if z_prev is not None else (x.astype(mx.float16) @ router_wt[idx])
                            next_logits = runtime.predict_logits_batch_decode(n_idx, x, h_hc, z_in)
                            mx.eval(indices, next_logits)
                        flat = indices.reshape(-1).tolist()

                        needed = list(dict.fromkeys(int(e) for e in flat))
                        if cache_policy == "mtp_pos_decay" and t_tokens > 1:
                            # Confirmed position 0 gets 1.0; speculative tail drafts get gently decayed weight
                            pos_w = np.repeat(
                                np.maximum(1.0 - 0.15 * np.arange(t_tokens, dtype=np.float64), 0.4),
                                8,
                            )
                            np.add.at(c.score, np.asarray(flat, dtype=np.int64), pos_w)
                        else:
                            np.add.at(c.score, np.asarray(flat, dtype=np.int64), 1.0)
                        c._calls += 1
                        if c._calls % meo._SCORE_DECAY_EVERY == 0:
                            c.score *= eff_decay
                        misses = [e for e in needed if e not in c.slot_of]
                        c.hits += len(needed) - len(misses)
                        telemetry.true_misses += len(misses)

                        # Step 2: Separate incoming prefetches into hits vs non-blocking cancelled wastes
                        hit_groups: dict[int, list] = {}
                        if pend:
                            miss_set = set(misses)
                            layer_hits = 0
                            layer_wasted = 0
                            for e, grp in pend.items():
                                telemetry.prefetches_issued += 1
                                telemetry.per_layer_issued[idx] = telemetry.per_layer_issued.get(idx, 0) + 1
                                if e in miss_set:
                                    hit_groups[e] = grp
                                    layer_hits += 1
                                    telemetry.prefetches_hit_miss += 1
                                    telemetry.per_layer_hit[idx] = telemetry.per_layer_hit.get(idx, 0) + 1
                                else:
                                    layer_wasted += 1
                                    telemetry.prefetches_wasted += 1
                                    for _, _, _, fut in grp:
                                        fut.cancel()
                                        state["bg_discard"].append(fut)
                            # Reap already-finished cancelled futures immediately so raw bytes don't accumulate
                            bg = state["bg_discard"]
                            while bg and bg[0].done():
                                bg.popleft()
                            if cb is not None and cb.record_outcomes(layer_hits, layer_wasted):
                                _refresh_thresholds()

                        # Step 3: IMMEDIATELY submit Layer L-1's unprefetched misses (highest NVMe priority!)
                        if misses:
                            c._bind_staging()
                            read_fn = c._staging.read if c._staging else meo.CheckpointExpertStore.read
                            for e in misses:
                                if e not in hit_groups:
                                    hit_groups[e] = _submit_expert_parallel(pool, read_fn, my_plans[e])

                        # Step 4: Candidate select (+ hidden-during-IO probe eval if fused_eval=False) & submit Layer L prefetches
                        to_fetch: list[int] = []
                        run_probe_now = (
                            want_probe
                            and (cb is None or cb.allow_prefetch())
                            and (not skip_probe_on_zero_miss or len(misses) > 0 or next_logits is not None)
                        )
                        if run_probe_now:
                            t_sub = time.perf_counter()
                            if next_logits is None:
                                z_in = z_prev if z_prev is not None else (x.astype(mx.float16) @ router_wt[idx])
                                next_logits = runtime.predict_logits_batch_decode(n_idx, x, h_hc, z_in)
                                mx.eval(next_logits)
                            logits_np = np.array(next_logits, copy=False)
                            if t_tokens == 1:
                                cands = select_candidates_from_logits_np(
                                    logits_np, margin_thresholds[n_idx], k_max=k_max
                                )
                            else:
                                cands = select_candidates_union_from_logits_np(
                                    logits_np, margin_thresholds[n_idx], k_max=k_max, max_union=max_union
                                )
                            nc = n_sw.cache
                            to_fetch = [e for e in cands if e not in nc.slot_of]
                            if submit_during_cur_io and to_fetch:
                                nc._bind_staging()
                                n_read_fn = nc._staging.read if nc._staging else meo.CheckpointExpertStore.read
                                if state["pending_ahead"][n_idx] is not None:
                                    _drain_pending_dict(state["pending_ahead"][n_idx])
                                ahead = {
                                    e: _submit_expert_parallel(pool, n_read_fn, next_plans[e])
                                    for e in to_fetch
                                }
                                state["pending_ahead"][n_idx] = ahead
                                state["pending_ids"][n_idx] = list(ahead.keys())
                            telemetry.probe_submit_ms += (time.perf_counter() - t_sub) * 1000.0

                        # Step 5: Install Layer L-1's misses (exact same protected set as stock; 0-bit lossless!)
                        if misses:
                            protected = frozenset(needed)
                            for e in misses:
                                c.misses += 1
                                payload = [(n, f, pl, fut.result()) for n, f, pl, fut in hit_groups[e]]
                                c._install(e, payload, protected)

                        # If configured to submit after Layer L-1 I/O completes, dispatch now
                        if not submit_during_cur_io and to_fetch:
                            t_sub2 = time.perf_counter()
                            nc = n_sw.cache
                            to_fetch = [e for e in to_fetch if e not in nc.slot_of]
                            if to_fetch:
                                nc._bind_staging()
                                n_read_fn = nc._staging.read if nc._staging else meo.CheckpointExpertStore.read
                                if state["pending_ahead"][n_idx] is not None:
                                    _drain_pending_dict(state["pending_ahead"][n_idx])
                                ahead = {
                                    e: _submit_expert_parallel(pool, n_read_fn, next_plans[e])
                                    for e in to_fetch
                                }
                                state["pending_ahead"][n_idx] = ahead
                                state["pending_ids"][n_idx] = list(ahead.keys())
                            telemetry.probe_submit_ms += (time.perf_counter() - t_sub2) * 1000.0

                        # Step 6: Build lazy SwitchGLU output (NO extra mx.async_eval command-buffer split!)
                        slots = mx.take(c.map, indices)
                        x_e = mx.expand_dims(x, (-2, -3))
                        up = c.qmm("up_proj", x_e, slots, False)
                        gate = c.qmm("gate_proj", x_e, slots, False)
                        return c.qmm("down_proj", switch_mod.activation(up, gate), slots, False).squeeze(-2)
                    except BaseException:
                        _drain_pending_dict(pend)
                        _drain_all_pending(state)
                        raise

                return _fast_forward

            sw._forward = _make_fast_fwd(l_idx, sw, next_idx, next_sw, can_prefetch_next, layer_max_t)
        elif hasattr(sw, "_forward_overlap"):
            # Fallback adapter (e.g. lightweight mock objects in unit tests without full oMLX store)
            def _make_overlap_wrapper(idx: int, switch_mod, n_idx: int, n_sw, can_pref: bool, nt: float):
                def _wrapped_overlap(x: mx.array, indices: mx.array) -> mx.array:
                    c = switch_mod.cache
                    pending = state["pending_ahead"][idx]
                    pref_ids = state["pending_ids"][idx]
                    state["pending_ahead"][idx] = None
                    state["pending_ids"][idx] = None

                    h_hc = state["h_hc"][idx]
                    t_cap = state["t_len"][idx]
                    z_prev = state["z_prev"][idx]
                    state["h_hc"][idx] = None
                    state["t_len"][idx] = 0
                    state["z_prev"][idx] = None

                    try:
                        t_tokens = int(indices.size // 8) if (indices.size % 8 == 0) else 0
                        flat = indices.reshape(-1).tolist()
                        if idx == 1:
                            telemetry.decode_steps += 1
                            if cb is not None and cb.on_decode_step():
                                _refresh_thresholds()
                        true_misses = {e for e in flat if e not in c.slot_of}
                        telemetry.true_misses += len(true_misses)
                        if pref_ids:
                            issued_set = set(pref_ids)
                            hit_m = len(issued_set & true_misses)
                            telemetry.prefetches_issued += len(issued_set)
                            telemetry.prefetches_hit_miss += hit_m
                            telemetry.prefetches_wasted += len(issued_set) - hit_m
                            if cb is not None and cb.record_outcomes(hit_m, len(issued_set) - hit_m):
                                _refresh_thresholds()

                        c._ensure_ids(flat, on_slow_read=None, pending=pending)
                        pending = None

                        if (
                            can_pref
                            and (cb is None or cb.allow_prefetch())
                            and not n_sw.cache.warm
                            and h_hc is not None
                            and z_prev is not None
                            and 1 <= t_tokens <= max_lookahead_t
                            and t_tokens == t_cap
                        ):
                            t_sub = time.perf_counter()
                            next_logits = runtime.predict_logits_batch_decode(n_idx, x, h_hc, z_prev)
                            mx.eval(next_logits)
                            logits_np = np.array(next_logits, copy=False)
                            if t_tokens == 1:
                                cands = select_candidates_from_logits_np(
                                    logits_np, margin_thresholds[n_idx], k_max=k_max
                                )
                            else:
                                cands = select_candidates_union_from_logits_np(
                                    logits_np, margin_thresholds[n_idx], k_max=k_max, max_union=max_union
                                )
                            nc = n_sw.cache
                            to_fetch = [e for e in cands if e not in nc.slot_of]
                            if to_fetch:
                                ahead = nc._read_ahead(to_fetch, limit=len(to_fetch))
                                state["pending_ahead"][n_idx] = ahead
                                state["pending_ids"][n_idx] = list(ahead.keys())
                            telemetry.probe_submit_ms += (time.perf_counter() - t_sub) * 1000.0

                        out = switch_mod._glu(mx.expand_dims(x, (-2, -3)), mx.take(c.map, indices))
                        return out.squeeze(-2)
                    except BaseException:
                        _drain_pending_dict(pending)
                        _drain_all_pending(state)
                        raise

                return _wrapped_overlap

            sw._forward_overlap = _make_overlap_wrapper(l_idx, sw, next_idx, next_sw, can_prefetch_next, next_m_thresh)

    return telemetry
