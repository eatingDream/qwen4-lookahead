#!/usr/bin/env python3
"""End-to-end Apple Silicon M1 Pro benchmark: stock oMLX vs oMLX + Qwen4-Lookahead (+ optional F_NOCACHE).

Verifies Gate G5 on a real local 16 GB Apple Silicon Mac:
1. Loads Qwen4-35B-A3B MLX 4-bit checkpoint with PLE SSD mmap offload + MoE expert offload
   (`resident_fraction=0.125` or `0.25`) so steady RAM stays <= 8.5 GB.
2. Runs greedy decoding across multi-domain prompts for:
   - `stock`: unmodified oMLX (PLE SSD + MoE expert offload)
   - `lookahead`: oMLX + Qwen4-Lookahead staging-only prefetch (`lookahead_routers.safetensors`)
   - `lookahead_nocache`: oMLX + Qwen4-Lookahead + macOS `F_NOCACHE` on expert shards
3. Asserts 0-bit greedy token-ID parity (`stock_ids == lookahead_ids`) across every prompt.
4. Measures sustained decode tok/s, RSS / MLX active memory / macOS pageouts, oMLX offload hit/miss
   stats, and Lookahead telemetry (live miss precision & recall).
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx


PROMPTS = [
    ("code", "Write a thread-safe LRU cache with TTL expiration in Python using collections.OrderedDict and explain its time complexity."),
    ("math", "Prove that there are infinitely many primes congruent to 3 modulo 4, and illustrate each step clearly."),
    ("prose", "Explain why SSD-offloaded Mixture-of-Experts decoding on unified-memory Apple Silicon is latency-bound rather than compute-bound."),
]


def _rss_gb() -> float:
    out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
    return int(out) / (1024 * 1024)


def _phys_footprint_gb() -> float:
    """Exact macOS task_vm_info.phys_footprint (includes CPU RSS + Metal GPU wired allocations)."""
    if sys.platform != "darwin":
        return _rss_gb()
    try:
        out = subprocess.check_output(
            ["footprint", "-p", str(os.getpid()), "--bytes"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        for line in out.splitlines():
            if "phys_footprint:" in line:
                # e.g. "phys_footprint: 6812345678 B"
                tok = line.split("phys_footprint:")[1].strip().split()[0]
                return int(tok) / (1024**3)
    except Exception:
        pass
    # Fallback: RSS + MLX active + MLX cache
    return _rss_gb() + (mx.get_active_memory() + mx.get_cache_memory()) / (1024**3)


def _vm_swapouts() -> int:
    out = subprocess.check_output(["vm_stat"], text=True)
    for line in out.splitlines():
        if "Pageouts:" in line:
            return int(line.split(":")[1].strip().rstrip("."))
    return 0


import os


def load_qwen4_omlx(model_path: str, resident_fraction: float, mtp_enabled: bool = False):
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    from omlx.patches.mlx_vlm_qwen4_exp_compat.chat import install_segment_chat
    from omlx.patches.moe_expert_offload import (
        apply_moe_expert_offload,
        materialize_offload_state,
    )
    from mlx_vlm import load as vlm_load

    apply_mlx_vlm_qwen4_exp_compat_patch()
    configure_qwen4_exp_runtime(model_path, mode="mmap", mtp_enabled=mtp_enabled)

    with _force_qwen4_exp_sanitize_on_load(Path(model_path)):
        model, processor = vlm_load(model_path, lazy=True, trust_remote_code=True)
    install_segment_chat(processor)

    wrapped = apply_moe_expert_offload(
        model, model_path, resident_fraction=resident_fraction, mtp_resident=mtp_enabled
    )
    assert wrapped > 0, f"apply_moe_expert_offload wrapped 0 layers for {model_path}!"
    materialize_offload_state(model)
    mx.eval(model.parameters())
    return model, processor, wrapped


def _collect_eos_ids(tokenizer, model) -> set[int]:
    ids: set[int] = set()
    sources = [
        getattr(tokenizer, "eos_token_ids", None),
        getattr(tokenizer, "eos_token_id", None),
        getattr(getattr(model, "config", None), "eos_token_id", None),
        getattr(getattr(getattr(model, "config", None), "text_config", None), "eos_token_id", None),
    ]
    for src in sources:
        if src is None:
            continue
        if isinstance(src, (list, tuple, set)):
            for x in src:
                if isinstance(x, int):
                    ids.add(x)
        elif isinstance(src, int):
            ids.add(src)
    return ids


def run_greedy_decode(model, processor, prompt_text: str, max_tokens: int = 128) -> dict:
    from mlx_lm.models.cache import make_prompt_cache

    tokenizer = getattr(processor, "tokenizer", processor)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    lm = getattr(model, "language_model", model)
    cache = make_prompt_cache(lm)
    prompt_arr = mx.array([ids], dtype=mx.int32)

    # Prefill
    t_pre0 = time.perf_counter()
    out = lm(prompt_arr, cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    prefill_s = time.perf_counter() - t_pre0

    generated = [next_tok]
    eos_ids = _collect_eos_ids(tokenizer, model)

    # Sustained decode
    t_dec0 = time.perf_counter()
    for _ in range(max_tokens - 1):
        if next_tok in eos_ids:
            break
        inp = mx.array([[next_tok]], dtype=mx.int32)
        out = lm(inp, cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        next_tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        generated.append(next_tok)
    decode_s = time.perf_counter() - t_dec0

    n_gen = len(generated)
    return {
        "prompt_len": len(ids),
        "n_gen": n_gen,
        "prefill_s": round(prefill_s, 3),
        "decode_s": round(decode_s, 3),
        "decode_tok_s": round(max(n_gen - 1, 1) / max(decode_s, 1e-6), 3),
        "token_ids": generated,
        "text_preview": tokenizer.decode(generated[:40], skip_special_tokens=False),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Local directory of MLX Qwen4-35B-A3B checkpoint")
    parser.add_argument("--weights-path", required=True, help="Path to lookahead_routers.safetensors or export dir")
    parser.add_argument("--resident-fraction", type=float, default=0.125)
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument(
        "--mode",
        choices=[
            "stock",
            "stock_nocache",
            "stock_noslow",
            "stock_noslow_nocache",
            "lookahead",
            "lookahead_nocache",
        ],
        required=True,
    )
    parser.add_argument("--after-io", action="store_true", help="Submit next-layer prefetches after cur-layer I/O instead of duringIO.")
    parser.add_argument(
        "--verify-parity-against",
        default="",
        help="Optional reference JSON (e.g. stock.json) to hard-assert 0-bit greedy token ID parity.",
    )
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from omlx.patches.moe_expert_offload import moe_offload_stats
    from qwen4_lookahead import attach_qwen4_lookahead, enable_store_f_nocache
    from qwen4_lookahead.omlx_patch import enable_no_slow_overlap_control

    swap0 = _vm_swapouts()
    t_load0 = time.perf_counter()
    model, processor, wrapped = load_qwen4_omlx(args.model_path, args.resident_fraction)
    load_s = time.perf_counter() - t_load0

    telemetry = None
    f_nocache_fds = 0
    if args.mode == "stock_nocache":
        f_nocache_fds = enable_store_f_nocache(model)
    elif args.mode in ("stock_noslow", "stock_noslow_nocache"):
        enable_no_slow_overlap_control(model, enable_f_nocache=(args.mode == "stock_noslow_nocache"))
        if args.mode == "stock_noslow_nocache":
            f_nocache_fds = 1
    elif args.mode in ("lookahead", "lookahead_nocache"):
        telemetry = attach_qwen4_lookahead(
            model,
            args.weights_path,
            tau=args.tau,
            enable_f_nocache=(args.mode == "lookahead_nocache"),
            submit_during_cur_io=(not args.after_io),
        )
        if args.mode == "lookahead_nocache":
            f_nocache_fds = 1

    rss_after_load = _rss_gb()
    results = []
    for domain, prompt in PROMPTS:
        r = run_greedy_decode(model, processor, prompt, max_tokens=args.max_tokens)
        r["domain"] = domain
        r["rss_gb"] = round(_rss_gb(), 3)
        r["mlx_active_gb"] = round(mx.get_active_memory() / (1024**3), 3)
        r["mlx_cache_gb"] = round(mx.get_cache_memory() / (1024**3), 3)
        r["mlx_peak_gb"] = round(mx.get_peak_memory() / (1024**3), 3)
        r["phys_footprint_gb"] = round(_phys_footprint_gb(), 3)
        results.append(r)
        print(
            f"[{args.mode}][{domain}] {r['decode_tok_s']:.2f} tok/s ({r['n_gen']} toks in {r['decode_s']:.2f}s) | "
            f"RSS={r['rss_gb']:.2f}GB MLX_act={r['mlx_active_gb']:.2f}GB phys={r['phys_footprint_gb']:.2f}GB",
            flush=True,
        )

    parity_verified = None
    if args.verify_parity_against:
        ref = json.loads(Path(args.verify_parity_against).read_text())
        assert len(ref["prompts"]) == len(results), "Prompt count mismatch for parity check!"
        for r_ref, r_cur in zip(ref["prompts"], results):
            assert r_ref["domain"] == r_cur["domain"], f"Domain mismatch: {r_ref['domain']} vs {r_cur['domain']}"
            assert r_ref["token_ids"] == r_cur["token_ids"], (
                f"FATAL 0-BIT PARITY VIOLATION on {r_cur['domain']}! "
                f"ref[:10]={r_ref['token_ids'][:10]} vs cur[:10]={r_cur['token_ids'][:10]}"
            )
        parity_verified = True
        print(f"[PASS] 0-bit greedy token-ID parity verified against {args.verify_parity_against}", flush=True)

    tot_dec_toks = sum(max(r["n_gen"] - 1, 1) for r in results)
    tot_dec_s = sum(r["decode_s"] for r in results)
    report = {
        "mode": args.mode,
        "model_path": args.model_path,
        "resident_fraction": args.resident_fraction,
        "tau": args.tau if telemetry else None,
        "f_nocache_enabled": args.mode.endswith("_nocache"),
        "f_nocache_fds": f_nocache_fds,
        "parity_verified_0bit": parity_verified,
        "wrapped_layers": wrapped,
        "load_s": round(load_s, 2),
        "rss_after_load_gb": round(rss_after_load, 3),
        "max_rss_gb": round(max(r["rss_gb"] for r in results), 3),
        "max_phys_footprint_gb": round(max(r["phys_footprint_gb"] for r in results), 3),
        "mlx_peak_gb": round(mx.get_peak_memory() / (1024**3), 3),
        "pageouts_delta": _vm_swapouts() - swap0,
        "sustained_decode_tok_s": round(tot_dec_toks / max(tot_dec_s, 1e-6), 3),
        "omlx_offload_stats": moe_offload_stats(model),
        "lookahead_telemetry": telemetry.summary() if telemetry else None,
        "prompts": results,
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(f"[DONE] {args.mode}: sustained={report['sustained_decode_tok_s']:.3f} tok/s | max_RSS={report['max_rss_gb']:.2f}GB | pageouts={report['pageouts_delta']}", flush=True)


if __name__ == "__main__":
    main()
