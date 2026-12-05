"""CUDA-Graph-compatible 4-stream HyperConnection Lookahead Pre-copy for SGLang PR #55182.

Integrates the universal 41.46 MB FP16 `lookahead_routers.safetensors` directly into
SGLang's native `sglang.srt.layers.moe.paged_experts.precopy` pipeline for BOTH:
  - `HostExpertStore` (all experts in pinned host RAM)
  - `TieredExpertStore` (`--paged-experts-enable-disk`, host RAM + NVMe disk tier)

Key properties:
- Zero CPU synchronization during decode or CUDA graph capture/replay.
- Fixes `precopy.install()` layer discovery for Qwen4 VLM (`model.model.model.layers`).
- Captures Layer L-1's 4-stream HyperConnection residual (`h_hc: [1, 8192]`) into a
  static pre-allocated GPU buffer inside `layer._ffn_mix`.
- Computes Layer L's predicted router logits on the existing precopy side stream using
  two tiny FP16 cuBLAS GEMVs (`[1, 8448]@[8448, 64]` and `[1, 2112]@[2112, 256]`) and
  feeds them straight into SGLang's compiled `paged_experts_precopy_plan` CUDA kernel.
- For `TieredExpertStore`, masks out disk-only experts (`d_expert_row < 0 & expert_slot < 0`)
  on GPU before `paged_experts_precopy_plan` and copies host-resident experts via
  `index_select` + `paged_experts_rows_to_slots`, avoiding any disk-mailbox contention.
- Supports four strict single-variable benchmark modes via `QWEN4_SGLANG_PRECOPY_MODE`:
    * `off`             : Arm 0 — unmodified SGLang PR #55182 (0 precopies installed)
    * `native`          : Arm 1 — 1-line layer-tree fix, stock zero-order `W_router_L @ x_{L-1}`
    * `lookahead`       : Arm 2 — 4-stream HC Lookahead logits, identical `MARGIN=0.0, MAX_COPIES=3`
    * `lookahead_gated` : Arm 2b — 4-stream HC Lookahead + on-GPU calibrated `tau` margin gate
"""

from __future__ import annotations

import atexit
import json
import logging
import math
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

logger = logging.getLogger(__name__)


def find_decoder_layers(model) -> List[torch.nn.Module]:
    """Locate decoder layers across text-only (`model.layers`) and VLM (`model.model.layers`)."""
    for path in (
        ("model", "layers"),
        ("model", "model", "layers"),
        ("language_model", "model", "layers"),
    ):
        cur = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur:
            return list(cur)
    return []


def compute_margin_threshold(tau: float, cal_scale: float, cal_bias: float) -> float:
    """Convert calibrated probability threshold `tau` to raw logit margin threshold."""
    t = min(max(float(tau), 1e-4), 1.0 - 1e-4)
    logit_t = math.log(t / (1.0 - t))
    return (logit_t - float(cal_bias)) / max(float(cal_scale), 1e-6)


def mask_logits_for_precopy_plan(
    logits_1d: torch.Tensor,
    top_k: int,
    *,
    eligible_mask: Optional[torch.Tensor] = None,
    margin_thresh: Optional[float] = None,
) -> torch.Tensor:
    """On-GPU, zero-CPU-sync mask/margin filter compatible with `paged_experts_precopy_plan`.

    Clamps ineligible experts (disk-only or below `0.5*(v_k + v_{k+1}) + margin_thresh`)
    down to `min(logit, v_{k+1})`. Then:
      - Eligible experts above threshold remain strictly > v_{k+1} -> pred_margin > 0 -> COPIED.
      - Ineligible top-k experts become == v_{k+1} -> pred_margin == 0 -> SKIPPED.
      - `best_val[top_k]` remains `v_{k+1}` in all cases (including 0 eligible experts).
    """
    if eligible_mask is None and margin_thresh is None:
        return logits_1d
    vals, _ = torch.topk(logits_1d, k=top_k + 1, largest=True, sorted=True)
    v_k = vals[top_k - 1]
    v_next = vals[top_k]
    keep = torch.ones_like(logits_1d, dtype=torch.bool)
    if margin_thresh is not None:
        cutoff = 0.5 * (v_k + v_next)
        thresh = torch.maximum(cutoff + margin_thresh, v_next)
        keep = keep & (logits_1d >= thresh)
    if eligible_mask is not None:
        keep = keep & eligible_mask
    return torch.where(keep, logits_1d, torch.minimum(logits_1d, v_next))


def _is_tiered_store(store) -> bool:
    return hasattr(store, "d_expert_row") and hasattr(store, "_gather_args")


def _supports_precopy_store(precopy_mod, store) -> bool:
    return precopy_mod._copies_ahead(store) or _is_tiered_store(store)


def _gather_for_store(pre_obj) -> None:
    """Dispatch SM-friendly narrow-grid GPU-slot copy (`blocks=copy_blocks`) for both stores.

    For `TieredExpertStore`, every entry `i < count[0]` in `pre_obj.src` was already filtered
    to `d_expert_row >= 0`, so `pre_rows_out[i]` is a valid in-bounds host row index; calling
    `paged_experts_gather(..., blocks=pre_obj.blocks)` reuses the exact half-SM grid (`29`
    blocks on L4) instead of 256 blocks so copy traffic overlaps cleanly with Layer L-1 compute.
    """
    if pre_obj._is_tiered:
        from sglang.kernels.ops.moe.paged_experts import paged_experts_gather

        torch.index_select(
            pre_obj.store.d_expert_row, 0, pre_obj.src, out=pre_obj.pre_rows_out
        )
        paged_experts_gather(
            *pre_obj.store._gather_args,
            pre_obj.pre_rows_out,
            pre_obj.dst,
            pre_obj.count,
            blocks=pre_obj.blocks,
        )
    else:
        pre_obj.store.gather(
            src=pre_obj.src,
            dst=pre_obj.dst,
            count=pre_obj.count,
            blocks=pre_obj.blocks,
        )


def _register_stats_dumper(precopy_mod, stats_path: str, mode: str) -> None:
    """Dump exact on-GPU `precopy.counts()` to JSON on prefill / clean shutdown."""
    out_p = Path(stats_path)

    def _dump() -> None:
        try:
            c = precopy_mod.counts()
            per_layer = []
            for p in precopy_mod.precopies:
                vals = p.counts.tolist()
                per_layer.append(dict(zip(("planned", "used", "wasted", "skipped"), vals)))
            used = int(c.get("used", 0))
            wasted = int(c.get("wasted", 0))
            tallied = used + wasted
            hc_norm0 = None
            if precopy_mod.precopies and hasattr(precopy_mod.precopies[0], "hc_buf"):
                hc_norm0 = round(float(precopy_mod.precopies[0].hc_buf.float().norm().item()), 4)
            payload = {
                "mode": mode,
                "num_precopies": len(precopy_mod.precopies),
                "counts": c,
                "precision": round(used / tallied, 4) if tallied > 0 else None,
                "hc_buf_l2_norm_layer0": hc_norm0,
                "planned_per_layer": per_layer,
            }
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_p.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, indent=2))
            tmp.replace(out_p)
        except Exception as exc:
            logger.debug("qwen4_lookahead_precopy stats dump skipped: %s", exc)

    precopy_mod._q4la_dump_stats = _dump
    orig_maybe_log = precopy_mod.maybe_log

    def _wrapped_maybe_log() -> None:
        orig_maybe_log()
        if precopy_mod.precopies and not torch.cuda.is_current_stream_capturing():
            _dump()

    precopy_mod.maybe_log = _wrapped_maybe_log
    # Also hook Scheduler.flush_cache so benchmarks calling `engine.flush_cache()` after
    # CUDA-graph decode rounds dump exact full-run GPU `precopy.counts()` cleanly on idle!
    try:
        from sglang.srt.managers.scheduler import Scheduler

        if not getattr(Scheduler, "_q4la_flush_hooked", False):
            _orig_flush = Scheduler.flush_cache

            def _wrapped_flush_cache(self, *args, **kwargs):
                res = _orig_flush(self, *args, **kwargs)
                fn = getattr(precopy_mod, "_q4la_dump_stats", None)
                if fn is not None:
                    fn()
                return res

            Scheduler.flush_cache = _wrapped_flush_cache
            Scheduler._q4la_flush_hooked = True
    except Exception as exc:
        logger.debug("qwen4_lookahead_precopy flush_cache hook skipped: %s", exc)
    atexit.register(_dump)


def install_with_mode(model, precopy_mod) -> int:
    """Drop-in replacement for `sglang.srt.layers.moe.paged_experts.precopy.install(model)`."""
    mode = os.environ.get("QWEN4_SGLANG_PRECOPY_MODE", "").strip().lower()
    if not mode or mode == "stock":
        return precopy_mod._orig_install(model)
    if mode == "off":
        del precopy_mod.precopies[:]
        logger.info("Qwen4-Lookahead precopy: mode=off (0 precopies installed)")
        stats_path = os.environ.get("QWEN4_PRECOPY_STATS_PATH")
        if stats_path:
            _register_stats_dumper(precopy_mod, stats_path, mode)
            precopy_mod._q4la_dump_stats()
        return 0

    from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod
    from sglang.srt.utils.device import (
        create_device_stream,
        device_stream_context,
        is_device_stream_capturing,
    )

    layers = find_decoder_layers(model)
    moes = []
    for layer_idx, layer in enumerate(layers):
        m = getattr(layer, "mlp", None)
        method = getattr(getattr(m, "experts", None), "quant_method", None)
        if (
            isinstance(method, PagedExpertsMoEMethod)
            and method.device_executor is not None
            and hasattr(getattr(m, "gate", None), "weight")
        ):
            moes.append((layer_idx, layer, m, method))

    if moes and any(m.device_executor.precopy_next is not None for _, _, _, m in moes):
        return len(precopy_mod.precopies)

    del precopy_mod.precopies[:]
    if len(moes) < 2:
        logger.info("Qwen4-Lookahead precopy: fewer than 2 paged MoE layers found (%d)", len(moes))
        return 0

    max_copies = int(os.environ.get("QWEN4_SGLANG_PRECOPY_MAX_COPIES", str(precopy_mod.MAX_COPIES)))
    margin = float(os.environ.get("QWEN4_SGLANG_PRECOPY_MARGIN", str(precopy_mod.MARGIN)))

    use_lookahead = mode in ("lookahead", "lookahead_gated")
    use_gate = mode == "lookahead_gated"
    tau = float(os.environ.get("QWEN4_LOOKAHEAD_TAU", "0.80"))
    sd: Dict[str, torch.Tensor] = {}
    if use_lookahead:
        wpath = os.environ.get("QWEN4_LOOKAHEAD_WEIGHTS", "")
        if not wpath or not Path(wpath).exists():
            raise FileNotFoundError(
                f"QWEN4_SGLANG_PRECOPY_MODE={mode!r} requires valid QWEN4_LOOKAHEAD_WEIGHTS, got {wpath!r}"
            )
        sd = load_file(wpath, device="cpu")

    class TieredSafeNativePrecopy(precopy_mod.Precopy):
        """Stock zero-order SGLang `Precopy` extended cleanly to `TieredExpertStore` host rows."""

        def __init__(self, nxt_method, weight, top_k, stream, margin, max_copies):
            super().__init__(
                nxt_method, weight, top_k, stream, margin=margin, max_copies=max_copies
            )
            self._is_tiered = _is_tiered_store(self.store)
            self.pre_rows_out = (
                torch.zeros_like(self.src) if self._is_tiered else None
            )

        def launch(self, hidden_states: torch.Tensor) -> None:
            from sglang.kernels.ops.moe.paged_experts import paged_experts_precopy_plan

            r = self.residency
            dev = torch.get_device_module(self.weight.device)
            main = dev.current_stream()
            self.stream.wait_stream(main)
            with device_stream_context(self.stream):
                x = hidden_states[:1]
                if x.dtype != self.weight.dtype:
                    x = x.to(self.weight.dtype)
                torch.mm(x, self.weight.t(), out=self.router_out)
                if self._is_tiered:
                    eligible = (self.store.d_expert_row >= 0) | (r.expert_slot >= 0)
                    masked = mask_logits_for_precopy_plan(
                        self.router_out[0].float(),
                        self.top_k,
                        eligible_mask=eligible,
                    )
                    self.logits[0].copy_(masked)
                elif self.router_out is not self.logits:
                    self.logits.copy_(self.router_out)

                paged_experts_precopy_plan(
                    self.logits[0],
                    self.top_k,
                    self.margin,
                    self.max_copies,
                    r.step,
                    r.slot_expert,
                    r.expert_slot,
                    r.slot_lastuse,
                    self.src,
                    self.dst,
                    self.count,
                    self.last,
                    self.last_stamp,
                    self.counts,
                )
                if self.side_sleep:
                    dev._sleep(self.side_sleep)
                _gather_for_store(self)
                done = dev.Event()
                done.record(self.stream)
            if is_device_stream_capturing(self.weight.device):
                self.keep.append(hidden_states)
            else:
                hidden_states.record_stream(self.stream)
            r.precopy_join = done

    class LookaheadPrecopy(precopy_mod.Precopy):
        """CUDA-Graph-safe 4-stream HC Lookahead subclass of SGLang `Precopy`."""

        def __init__(
            self,
            *,
            target_layer_idx: int,
            prev_layer: torch.nn.Module,
            prev_gate_weight: torch.Tensor,
            nxt_method,
            nxt_weight: torch.Tensor,
            top_k: int,
            stream,
            weights_sd: Dict[str, torch.Tensor],
            margin: float,
            max_copies: int,
            margin_thresh: Optional[float],
        ):
            super().__init__(
                nxt_method,
                nxt_weight,
                top_k,
                stream,
                margin=margin,
                max_copies=max_copies,
            )
            device = self.weight.device
            self._is_tiered = _is_tiered_store(self.store)
            self.pre_rows_out = (
                torch.zeros_like(self.src) if self._is_tiered else None
            )
            self.target_layer_idx = target_layer_idx
            self.num_experts = int(nxt_weight.shape[0])
            self.hidden_size = int(nxt_weight.shape[1])
            self.hc_count = int(getattr(prev_layer, "hc_count", 4))
            self.hc_dim = self.hc_count * self.hidden_size
            self.margin_thresh = margin_thresh

            pfx = f"layer_{target_layer_idx:02d}"
            u_w = weights_sd[f"{pfx}.u_proj.weight"].to(device=device, dtype=torch.float16)
            v_w = weights_sd[f"{pfx}.v_proj.weight"].to(device=device, dtype=torch.float16)
            bias = weights_sd[f"{pfx}.v_proj.bias"].to(device=device, dtype=torch.float16)
            x_scale = float(weights_sd[f"{pfx}.x_scale"].float().item())

            w_router_t = nxt_weight.detach().to(device=device, dtype=torch.float16).t() * x_scale
            self.u_t = u_w.t().contiguous()
            self.w_fused = torch.cat([w_router_t, v_w.t()], dim=0).contiguous()
            self.bias = bias.view(1, self.num_experts).contiguous()
            self.prev_gate_w_t = (
                prev_gate_weight.detach().to(device=device, dtype=torch.float16).t().contiguous()
            )

            # Static pre-allocated GPU buffers (zero allocation/aliasing inside CUDA graph capture).
            self.hc_buf = torch.zeros((1, self.hc_dim), dtype=torch.bfloat16, device=device)
            self.x_f16 = torch.zeros((1, self.hidden_size), dtype=torch.float16, device=device)
            self.z_prev = torch.zeros((1, self.num_experts), dtype=torch.float16, device=device)
            self.feat = torch.zeros((1, self.hc_dim + self.num_experts), dtype=torch.float16, device=device)
            self.u_out = torch.zeros((1, self.u_t.shape[1]), dtype=torch.float16, device=device)
            self.xu = torch.zeros((1, self.hidden_size + self.u_t.shape[1]), dtype=torch.float16, device=device)
            self.logits_f16 = torch.zeros((1, self.num_experts), dtype=torch.float16, device=device)

            hc_mod = getattr(prev_layer, "mlp_hyper_connection", None)
            if hc_mod is None or not hasattr(hc_mod, "mix"):
                raise RuntimeError(
                    f"Layer {target_layer_idx - 1} ({type(prev_layer).__name__}) lacks mlp_hyper_connection.mix for 4-stream HC capture"
                )
            orig_mix = hc_mod.mix
            hc_buf = self.hc_buf

            hc_dim = self.hc_dim

            def _wrapped_mix(residual, *args, _orig=orig_mix, _buf=hc_buf, _dim=hc_dim, **kwargs):
                if residual is not None and residual.numel() >= _dim:
                    _buf.copy_(residual.reshape(-1, _dim)[:1])
                return _orig(residual, *args, **kwargs)

            hc_mod.mix = _wrapped_mix

        def _warmup_cublas(self) -> None:
            torch.mm(self.x_f16, self.prev_gate_w_t, out=self.z_prev)
            torch.mm(self.feat, self.u_t, out=self.u_out)
            torch.mm(self.xu, self.w_fused, out=self.logits_f16)

        def launch(self, hidden_states: torch.Tensor) -> None:
            from sglang.kernels.ops.moe.paged_experts import paged_experts_precopy_plan

            r = self.residency
            dev = torch.get_device_module(self.weight.device)
            main = dev.current_stream()
            # Copy 4 KB `hidden_states[:1]` on `main` BEFORE forking `self.stream` so any
            # downstream in-place MoE op on `main` can never race with `self.stream`'s read.
            self.x_f16.copy_(hidden_states[:1])
            self.stream.wait_stream(main)
            with device_stream_context(self.stream):
                torch.mm(self.x_f16, self.prev_gate_w_t, out=self.z_prev)

                h_norm = (
                    F.rms_norm(
                        self.hc_buf.view(1, self.hc_count, self.hidden_size).float(),
                        (self.hidden_size,),
                        eps=1e-6,
                    )
                    .to(torch.float16)
                    .view(1, self.hc_dim)
                )
                z_norm = F.layer_norm(
                    self.z_prev.float(), (self.num_experts,), eps=1e-5
                ).to(torch.float16)

                self.feat[:, : self.hc_dim].copy_(h_norm)
                self.feat[:, self.hc_dim :].copy_(z_norm)
                torch.mm(self.feat, self.u_t, out=self.u_out)

                self.xu[:, : self.hidden_size].copy_(self.x_f16)
                self.xu[:, self.hidden_size :].copy_(self.u_out)
                torch.mm(self.xu, self.w_fused, out=self.logits_f16)
                self.logits_f16.add_(self.bias)

                eligible = (
                    (self.store.d_expert_row >= 0) | (r.expert_slot >= 0)
                    if self._is_tiered
                    else None
                )
                if eligible is not None or self.margin_thresh is not None:
                    masked = mask_logits_for_precopy_plan(
                        self.logits_f16[0].float(),
                        self.top_k,
                        eligible_mask=eligible,
                        margin_thresh=self.margin_thresh,
                    )
                    self.logits[0].copy_(masked)
                else:
                    self.logits.copy_(self.logits_f16)

                paged_experts_precopy_plan(
                    self.logits[0],
                    self.top_k,
                    self.margin,
                    self.max_copies,
                    r.step,
                    r.slot_expert,
                    r.expert_slot,
                    r.slot_lastuse,
                    self.src,
                    self.dst,
                    self.count,
                    self.last,
                    self.last_stamp,
                    self.counts,
                )
                if self.side_sleep:
                    dev._sleep(self.side_sleep)
                _gather_for_store(self)
                done = dev.Event()
                done.record(self.stream)
            if is_device_stream_capturing(self.weight.device):
                self.keep.append(hidden_states)
            else:
                hidden_states.record_stream(self.stream)
            r.precopy_join = done

    stream = None
    skipped = {}
    for (_prev_idx, prev_layer, prev_moe, prev_method), (nxt_idx, _nxt_layer, nxt_moe, nxt_method) in zip(
        moes, moes[1:]
    ):
        why = precopy_mod._routing_ok(nxt_moe)
        if why is None and not _supports_precopy_store(precopy_mod, nxt_method.device_executor.store):
            why = "a store that plans its own copies"
        weight = nxt_moe.gate.weight
        experts = nxt_method.device_executor.residency.expert_slot.numel()
        top_k = int(nxt_moe.topk.topk_config.top_k or 0) if why is None else 0
        if why is None and weight.dtype not in (torch.bfloat16, torch.float16):
            why = f"a {weight.dtype} router"
        if why is None and weight.shape[0] != experts:
            why = "a router width other than the expert count (redundant experts)"
        if why is None and experts > 1024:
            why = f"{experts} experts (at most 1024)"
        if why is None and not 1 <= top_k <= min(32, experts - 1):
            why = f"top-{top_k} routing (1 to 32)"
        if why is None and nxt_method.num_resident <= top_k:
            why = "no slot beyond the routed ones"
        if why is None and use_lookahead and f"layer_{nxt_idx:02d}.u_proj.weight" not in sd:
            why = f"missing lookahead weights for layer {nxt_idx}"
        if why is not None:
            skipped[why] = skipped.get(why, 0) + 1
            continue
        if stream is None:
            stream = create_device_stream(weight.device)
        if use_lookahead:
            m_thresh = None
            if use_gate:
                pfx = f"layer_{nxt_idx:02d}"
                m_thresh = compute_margin_threshold(
                    tau,
                    float(sd[f"{pfx}.cal_scale"].float().item()),
                    float(sd[f"{pfx}.cal_bias"].float().item()),
                )
            pre = LookaheadPrecopy(
                target_layer_idx=nxt_idx,
                prev_layer=prev_layer,
                prev_gate_weight=prev_moe.gate.weight.data,
                nxt_method=nxt_method,
                nxt_weight=weight.data,
                top_k=top_k,
                stream=stream,
                weights_sd=sd,
                margin=margin,
                max_copies=max_copies,
                margin_thresh=m_thresh,
            )
        else:
            pre = TieredSafeNativePrecopy(
                nxt_method,
                weight.data,
                top_k,
                stream,
                margin=margin,
                max_copies=max_copies,
            )
        prev_method.device_executor.precopy_next = pre
        precopy_mod.precopies.append(pre)

    if skipped:
        logger.info(
            "Qwen4-Lookahead precopy (%s): skipped %s",
            mode,
            ", ".join(f"{n} layer(s) with {why}" for why, n in skipped.items()),
        )
    if not precopy_mod.precopies:
        return 0

    with device_stream_context(stream):
        p = precopy_mod.precopies[0]
        if isinstance(p, LookaheadPrecopy):
            p._warmup_cublas()
        else:
            x = torch.zeros((1, p.weight.shape[1]), dtype=p.weight.dtype, device=p.weight.device)
            torch.mm(x, p.weight.t(), out=p.router_out)
    stream.synchronize()

    stats_path = os.environ.get("QWEN4_PRECOPY_STATS_PATH")
    if stats_path:
        _register_stats_dumper(precopy_mod, stats_path, mode)

    tiered_cnt = sum(1 for p in precopy_mod.precopies if getattr(p, "_is_tiered", False))
    logger.info(
        "Qwen4-Lookahead precopy (%s): installed on %d of %d MoE layers (tiered=%d, max_copies=%d, margin=%.3f, gate=%s)",
        mode,
        len(precopy_mod.precopies),
        len(moes),
        tiered_cnt,
        max_copies,
        margin,
        f"tau={tau:.2f}" if use_gate else "off",
    )
    return len(precopy_mod.precopies)
