"""Pure Apple Silicon MLX FP16 runtime for Qwen4-Lookahead cross-layer MoE routers.

Architecture (per target layer L in 1..39):
    feat = [RMSNorm(hyper_input_{L-1}, eps=1e-6) (8192), LayerNorm(z_prev_{L-1}, eps=1e-5) (256)]
    logits_L = [x_mix_{L-1}, feat @ U_L.T] @ [W_router_L.T * x_scale; V_L.T] + b_L
    margin_L = logits_L - 0.5 * (top9[7] + top9[8])
    select e in top-8 iff margin_L[e] >= (logit(tau) - cal_bias) / cal_scale

Fusing [W_router_L.T; V_L.T] into a single [2112, 256] FP16 `mx.addmm` under `@mx.compile`
and using exact algebraically equivalent margin thresholding (zero sigmoid/exp at decode)
runs at ~0.042 ms/layer GPU + ~0.004 ms/layer CPU (~0.046 ms/layer total, < 0.05 ms Gate G4)
on Apple M1 Pro Metal with 41.46 MB FP16 total weight footprint.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


@mx.compile
def _compiled_lookahead_logits_fp16(
    x: mx.array,
    h: mx.array,
    z: mx.array,
    u_t: mx.array,
    wv_kn: mx.array,
    b: mx.array,
) -> mx.array:
    """Single compiled pure-3D FP16 Metal kernel sequence for one layer's 256 lookahead logits.

    Keeps inputs in native oMLX decode shape `[1, 1, D]` (avoiding `x.reshape()` before
    `mx.concatenate`, which doubles MLX 0.32.5 Metal execution time on M1 Pro).
    """
    h_n = mx.fast.rms_norm(mx.unflatten(h, -1, (4, 2048)), None, 1e-6).reshape(1, 1, 8192)
    z_n = mx.fast.layer_norm(z, None, None, 1e-5)
    feat = mx.concatenate([h_n, z_n], axis=-1)
    u_out = feat @ u_t
    xu = mx.concatenate([x, u_out], axis=-1)
    return (xu @ wv_kn + b).reshape(256)


@mx.compile
def _compiled_lookahead_logits_multi_fp16(
    x: mx.array,
    h4: mx.array,
    z: mx.array,
    u_t: mx.array,
    wv_kn: mx.array,
    b: mx.array,
) -> mx.array:
    """Compiled batched FP16 Metal kernel for MTP verify windows `T in 2..8` (`[1, T, D] -> [T, 256]`)."""
    t = x.shape[1]
    h_n = mx.fast.rms_norm(h4, None, 1e-6).reshape(1, t, 8192)
    z_n = mx.fast.layer_norm(z, None, None, 1e-5)
    feat = mx.concatenate([h_n, z_n], axis=-1)
    u_out = feat @ u_t
    xu = mx.concatenate([x, u_out], axis=-1)
    return (xu @ wv_kn + b).reshape(t, 256)


def select_candidates_from_logits_np(
    logits_256: np.ndarray,
    margin_thresh: float,
    k_max: int = 8,
) -> list[int]:
    """Exact zero-sigmoid Top-k candidate selection equivalent to `sigmoid(margin * scale + bias) >= tau`.

    Since `cal_scale > 0`, `sigmoid((v - cutoff) * scale + bias) >= tau` is algebraically identical to
    `v >= cutoff + (logit(tau) - bias) / scale`. Returns qualifying expert IDs sorted by logit descending.
    """
    f = logits_256.astype(np.float32, copy=False)
    idx9 = np.argpartition(f, -9)[-9:]
    v9 = f[idx9]
    # Exact 8th & 9th largest values are the 2 smallest entries of top-9
    p2 = np.partition(v9, 1)
    cutoff = 0.5 * (float(p2[0]) + float(p2[1]))
    thresh = cutoff + margin_thresh
    # Keep strictly within Top-8 (exclude the 9th-largest element even if margin_thresh <= 0)
    ord9 = np.argsort(-v9)
    out: list[int] = []
    limit = min(k_max, 8)
    for pos in ord9[:limit]:
        if float(v9[pos]) >= thresh:
            out.append(int(idx9[pos]))
        else:
            break
    return out


def select_candidates_union_from_logits_np(
    logits_t256: np.ndarray,
    margin_thresh: float,
    k_max: int = 8,
    max_union: int = 16,
) -> list[int]:
    """Batched MTP union candidate selector for `[T, 256]` logits.

    Selects qualifying Top-k experts per verify position using exact zero-sigmoid margin
    thresholding, takes their deduplicated union ranked by highest excess margin across
    positions, and caps at `max_union` so speculative prefetches never saturate I/O queues.
    """
    if logits_t256.ndim == 1:
        return select_candidates_from_logits_np(logits_t256, margin_thresh, k_max=k_max)
    f = logits_t256.astype(np.float32, copy=False)
    limit = min(k_max, 8)
    best_excess: dict[int, float] = {}
    for row in range(f.shape[0]):
        fr = f[row]
        idx9 = np.argpartition(fr, -9)[-9:]
        v9 = fr[idx9]
        p2 = np.partition(v9, 1)
        thresh = 0.5 * (float(p2[0]) + float(p2[1])) + margin_thresh
        ord9 = np.argsort(-v9)
        for pos in ord9[:limit]:
            excess = float(v9[pos]) - thresh
            if excess >= 0.0:
                e = int(idx9[pos])
                prev = best_excess.get(e)
                if prev is None or excess > prev:
                    best_excess[e] = excess
            else:
                break
    if not best_excess:
        return []
    ranked = sorted(best_excess.items(), key=lambda kv: kv[1], reverse=True)
    return [e for e, _ in ranked[:max_union]]


class LayerProbeWeights:
    __slots__ = (
        "u_t",
        "v_t",
        "bias",
        "x_scale",
        "cal_scale",
        "cal_bias",
        "rank",
        "wv_kn",
    )

    def __init__(
        self,
        u_weight: mx.array,
        v_weight: mx.array,
        v_bias: mx.array,
        x_scale: mx.array,
        cal_scale: mx.array,
        cal_bias: mx.array,
    ):
        self.u_t = mx.contiguous(u_weight.astype(mx.float16).T)       # [8448, rank]
        self.v_t = mx.contiguous(v_weight.astype(mx.float16).T)       # [rank, 256]
        self.bias = mx.contiguous(v_bias.astype(mx.float16))          # [256]
        self.x_scale = float(x_scale.item())
        self.cal_scale = float(cal_scale.item())
        self.cal_bias = float(cal_bias.item())
        self.rank = int(u_weight.shape[0])
        self.wv_kn: mx.array | None = None  # Fused [2048 + rank, 256] built when bound to router W_L

    def bind_router_weight(self, router_w: mx.array) -> mx.array:
        """Pre-fuse `[router_w.T * x_scale; v_t]` into one contiguous [2048 + rank, 256] FP16 matrix."""
        rw_t = router_w.astype(mx.float16).T
        if abs(self.x_scale - 1.0) > 1e-6:
            rw_t = rw_t * mx.array(self.x_scale, dtype=mx.float16)
        self.wv_kn = mx.contiguous(mx.concatenate([rw_t, self.v_t], axis=0))
        return self.wv_kn

    def margin_threshold(self, tau: float) -> float:
        """Exact logit-margin threshold equivalent to `sigmoid(margin * cal_scale + cal_bias) >= tau`."""
        tau_c = min(max(float(tau), 1e-6), 1.0 - 1e-6)
        logit_tau = math.log(tau_c / (1.0 - tau_c))
        scale = max(self.cal_scale, 1e-6)
        return (logit_tau - self.cal_bias) / scale


class Qwen4LookaheadRuntime:
    """Loads exported `lookahead_routers.safetensors` and builds compiled MLX prefetch graphs."""

    def __init__(self, weights_path: str | Path, config_path: str | Path | None = None):
        weights_path = Path(weights_path)
        if weights_path.is_dir():
            config_path = config_path or (weights_path / "lookahead_config.json")
            weights_path = weights_path / "lookahead_routers.safetensors"

        self.config: dict = {}
        if config_path is not None and Path(config_path).exists():
            self.config = json.loads(Path(config_path).read_text())

        raw = mx.load(str(weights_path))
        self.lead = int(self.config.get("lead", 1))
        self.n_layers = int(self.config.get("n_layers", 40))
        self.n_experts = int(self.config.get("n_experts", 256))
        self.hidden_dim = 2048
        self.hc_count = 4

        self.probes: dict[int, LayerProbeWeights] = {}
        for l in range(self.lead, self.n_layers):
            prefix = f"layer_{l:02d}."
            if f"{prefix}u_proj.weight" not in raw:
                continue
            self.probes[l] = LayerProbeWeights(
                u_weight=raw[f"{prefix}u_proj.weight"],
                v_weight=raw[f"{prefix}v_proj.weight"],
                v_bias=raw[f"{prefix}v_proj.bias"],
                x_scale=raw[f"{prefix}x_scale"],
                cal_scale=raw[f"{prefix}cal_scale"],
                cal_bias=raw[f"{prefix}cal_bias"],
            )
        mx.eval(*[arr for p in self.probes.values() for arr in (p.u_t, p.v_t, p.bias)])

    def bind_router_weights(self, router_weights: dict[int, mx.array]) -> None:
        """Pre-fuse `[W_router_L.T; V_L.T]` across all target layers once at model load."""
        fused = []
        for l, rw in router_weights.items():
            if l in self.probes:
                fused.append(self.probes[l].bind_router_weight(rw))
        if fused:
            mx.eval(*fused)

    def predict_logits_decode(
        self,
        target_layer: int,
        x_mix: mx.array,
        h_hc: mx.array,
        z_prev: mx.array,
    ) -> mx.array:
        """Fast single-token compiled FP16 logits [256] (requires `bind_router_weights` first)."""
        p = self.probes[target_layer]
        assert p.wv_kn is not None, f"Call bind_router_weights() before predict_logits_decode(layer={target_layer})"
        if x_mix.dtype != mx.float16:
            x_mix = x_mix.astype(mx.float16)
        if h_hc.dtype != mx.float16:
            h_hc = h_hc.astype(mx.float16)
        if z_prev.dtype != mx.float16:
            z_prev = z_prev.astype(mx.float16)
        if x_mix.ndim != 3:
            x_mix = x_mix.reshape(1, 1, self.hidden_dim)
        if h_hc.ndim != 3 or h_hc.shape[-1] != self.hc_count * self.hidden_dim:
            h_hc = h_hc.reshape(1, 1, self.hc_count * self.hidden_dim)
        if z_prev.ndim != 3:
            z_prev = z_prev.reshape(1, 1, self.n_experts)
        return _compiled_lookahead_logits_fp16(x_mix, h_hc, z_prev, p.u_t, p.wv_kn, p.bias)

    def predict_logits_batch_decode(
        self,
        target_layer: int,
        x_mix: mx.array,
        h_hc: mx.array,
        z_prev: mx.array,
    ) -> mx.array:
        """Compiled FP16 logits for `T=1` (`[256]`) or MTP verify windows `2 <= T <= 8` (`[T, 256]`)."""
        t = int(x_mix.size // self.hidden_dim)
        if t == 1:
            return self.predict_logits_decode(target_layer, x_mix, h_hc, z_prev)
        p = self.probes[target_layer]
        assert p.wv_kn is not None, f"Call bind_router_weights() before predict_logits_batch_decode(layer={target_layer})"
        if x_mix.dtype != mx.float16:
            x_mix = x_mix.astype(mx.float16)
        if h_hc.dtype != mx.float16:
            h_hc = h_hc.astype(mx.float16)
        if z_prev.dtype != mx.float16:
            z_prev = z_prev.astype(mx.float16)
        x3 = x_mix.reshape(1, t, self.hidden_dim)
        h4 = h_hc.reshape(1, t, self.hc_count, self.hidden_dim)
        z3 = z_prev.reshape(1, t, self.n_experts)
        return _compiled_lookahead_logits_multi_fp16(x3, h4, z3, p.u_t, p.wv_kn, p.bias)

    def predict_probs_batch(
        self,
        target_layer: int,
        x_mix: mx.array,
        h_hc: mx.array,
        z_prev: mx.array,
        router_w: mx.array,
    ) -> mx.array:
        """Full batched calibrated probabilities [N, 256] (for offline verification & parity tests)."""
        p = self.probes[target_layer]
        x16 = x_mix.reshape(-1, self.hidden_dim).astype(mx.float16)
        h4 = h_hc.reshape(-1, self.hc_count, self.hidden_dim).astype(mx.float16)
        z16 = z_prev.reshape(-1, self.n_experts).astype(mx.float16)
        h_norm = mx.fast.rms_norm(h4, None, 1e-6).reshape(-1, self.hc_count * self.hidden_dim)
        z_norm = mx.fast.layer_norm(z16, None, None, 1e-5)
        feat = mx.concatenate([h_norm, z_norm], axis=-1)
        base = (x16 @ router_w.astype(mx.float16).T) * mx.array(p.x_scale, dtype=mx.float16)
        logits = (base + (feat @ p.u_t) @ p.v_t + p.bias).astype(mx.float32)
        top9 = mx.sort(mx.topk(logits, k=9, axis=-1), axis=-1)
        cutoff = 0.5 * (top9[:, 0:1] + top9[:, 1:2])
        margin = logits - cutoff
        return mx.sigmoid(margin * p.cal_scale + p.cal_bias)


def bench_mlx_probe_latency(
    weights_path: str | Path | None = None,
    rank: int = 64,
    n_layers: int = 39,
    n_warmup: int = 50,
    n_iters: int = 300,
) -> dict:
    """Measure true Apple Silicon Metal/MLX single-token probe latency (Gate G4: < 0.05 ms/layer)."""
    if weights_path is not None:
        rt = Qwen4LookaheadRuntime(weights_path)
        layer_ids = sorted(rt.probes.keys())
    else:
        rt = object.__new__(Qwen4LookaheadRuntime)
        rt.lead = 1
        rt.n_layers = n_layers + 1
        rt.n_experts = 256
        rt.hidden_dim = 2048
        rt.hc_count = 4
        rt.probes = {}
        for l in range(1, n_layers + 1):
            rt.probes[l] = LayerProbeWeights(
                u_weight=mx.random.normal((rank, 8448)).astype(mx.float16) * 0.01,
                v_weight=mx.random.normal((256, rank)).astype(mx.float16) * 0.01,
                v_bias=mx.zeros((256,), dtype=mx.float16),
                x_scale=mx.ones((1,), dtype=mx.float16),
                cal_scale=mx.array([2.0], dtype=mx.float32),
                cal_bias=mx.array([0.0], dtype=mx.float32),
            )
        mx.eval(*[arr for p in rt.probes.values() for arr in (p.u_t, p.v_t, p.bias)])
        layer_ids = sorted(rt.probes.keys())

    router_ws = {l: mx.random.normal((256, 2048)).astype(mx.float16) * 0.02 for l in layer_ids}
    rt.bind_router_weights(router_ws)

    # Use distinct per-layer 3D inputs (zero cross-layer CSE) matching real oMLX decode shapes
    xs = {l: mx.random.normal((1, 1, 2048)).astype(mx.float16) for l in layer_ids}
    hs = {l: mx.random.normal((1, 1, 8192)).astype(mx.float16) for l in layer_ids}
    zs = {l: mx.random.normal((1, 1, 256)).astype(mx.float16) for l in layer_ids}
    mx.eval(*xs.values(), *hs.values(), *zs.values())

    # 1. Pure compiled Metal kernel cost (fused into existing router sync -> zero extra sync barrier)
    for _ in range(n_warmup):
        outs = [rt.predict_logits_decode(l, xs[l], hs[l], zs[l]) for l in layer_ids]
        mx.eval(*outs)
    t0 = time.perf_counter()
    for _ in range(n_iters):
        outs = [rt.predict_logits_decode(l, xs[l], hs[l], zs[l]) for l in layer_ids]
        mx.eval(*outs)
    gpu_total_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    gpu_per_layer_ms = gpu_total_ms / len(layer_ids)

    # 2. CPU margin-threshold candidate selection cost (512 bytes already synced with indices)
    sample_np = np.array(outs[0], copy=False)
    m_thresh = rt.probes[layer_ids[0]].margin_threshold(0.80)
    t1 = time.perf_counter()
    n_cpu = len(layer_ids) * 500
    for _ in range(n_cpu):
        _ = select_candidates_from_logits_np(sample_np, m_thresh, k_max=8)
    cpu_per_layer_ms = (time.perf_counter() - t1) * 1000.0 / n_cpu

    # 3. Realistic incremental per-layer sync delta (models real oMLX decode where each layer
    #    evaluates router indices + thrashing MoE/Attention weights between layers)
    cur_rws = {l: mx.contiguous(router_ws[l].T) for l in layer_ids}
    # 16 MB per-step dummy workload matrix to simulate realistic between-layer cache pressure
    thrash_w = mx.random.normal((2048, 4096)).astype(mx.float16) * 0.01
    mx.eval(*cur_rws.values(), thrash_w)

    def _run_per_layer_loop(with_probe: bool, iters: int) -> float:
        for _ in range(5):
            for l in layer_ids:
                idx = mx.argpartition(-(xs[l] @ cur_rws[l]).reshape(256), kth=7)[:8]
                bg = xs[l] @ thrash_w
                if with_probe:
                    nl = rt.predict_logits_decode(l, xs[l], hs[l], zs[l])
                    mx.eval(idx, bg, nl)
                    _ = select_candidates_from_logits_np(np.array(nl, copy=False), m_thresh, k_max=8)
                else:
                    mx.eval(idx, bg)
        t_s = time.perf_counter()
        for _ in range(iters):
            for l in layer_ids:
                idx = mx.argpartition(-(xs[l] @ cur_rws[l]).reshape(256), kth=7)[:8]
                bg = xs[l] @ thrash_w
                if with_probe:
                    nl = rt.predict_logits_decode(l, xs[l], hs[l], zs[l])
                    mx.eval(idx, bg, nl)
                    _ = select_candidates_from_logits_np(np.array(nl, copy=False), m_thresh, k_max=8)
                else:
                    mx.eval(idx, bg)
        return (time.perf_counter() - t_s) * 1000.0 / iters

    base_sync_tok_ms = _run_per_layer_loop(with_probe=False, iters=30)
    probe_sync_tok_ms = _run_per_layer_loop(with_probe=True, iters=30)
    inc_per_layer_ms = (probe_sync_tok_ms - base_sync_tok_ms) / len(layer_ids)

    return {
        "device": str(mx.default_device()),
        "n_layers": len(layer_ids),
        "rank": rt.probes[layer_ids[0]].rank,
        "batched_gpu_ms_per_layer": round(gpu_per_layer_ms, 4),
        "cpu_select_ms_per_layer": round(cpu_per_layer_ms, 4),
        "batched_total_ms_per_layer": round(gpu_per_layer_ms + cpu_per_layer_ms, 4),
        "incremental_sync_ms_per_layer": round(inc_per_layer_ms, 4),
        "incremental_sync_total_token_ms": round(probe_sync_tok_ms - base_sync_tok_ms, 3),
        "runtime_ram_note": "41.46 MB plugin + ~39 MB pre-fused W_router_L copy (~80 MB resident FP16)",
        "passes_g4_batched_0p05ms": (gpu_per_layer_ms + cpu_per_layer_ms) < 0.05,
        "passes_g4_incremental_0p05ms": inc_per_layer_ms < 0.05,
    }
