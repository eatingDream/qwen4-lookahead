#!/usr/bin/env python3
"""MTP M1 Pro 16GB benchmark suite:
1. Fused-eval single-sync Lookahead (`T=1`) at 12.5% and 25.0% residency (clean 64-step CB).
2. Qwen4 native Lightning MTP (`depth=3`) + Batched Multi-Step Lookahead (`1 <= T <= 7`)
   + Lossless Cache Eviction (`mtp_pos_decay`, `score_decay=0.80`) ablation.
3. Strict programmatic 0-bit greedy token-ID parity assertions on every run.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qwen4_lookahead.omlx_patch import (
    attach_qwen4_lookahead,
    enable_no_slow_overlap_control,
    enable_store_f_nocache,
)
from scripts.bench_m1_omlx_e2e import (
    PROMPTS,
    _collect_eos_ids,
    _phys_footprint_gb,
    _rss_gb,
    _vm_swapouts,
    load_qwen4_omlx,
    run_greedy_decode,
)


def run_batchgen_greedy(model, processor, prompt_text: str, max_tokens: int = 128) -> dict:
    """Run greedy decoding via oMLX's VLMModelAdapter + mlx_lm.generate.BatchGenerator (supports Lightning MTP)."""
    from mlx_lm.generate import BatchGenerator
    from omlx.models.vlm import VLMModelAdapter

    tokenizer = getattr(processor, "tokenizer", processor)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    adapter = VLMModelAdapter(model)
    stop_tokens = _collect_eos_ids(tokenizer, model)
    gen = BatchGenerator(
        adapter,
        stop_tokens=stop_tokens,
        sampler=lambda x: mx.argmax(x, axis=-1),
        prefill_step_size=2048,
    )
    gen.insert([ids], [max_tokens])

    generated: list[int] = []
    t_start = time.perf_counter()
    t_first = None
    while True:
        p_resps, g_resps = gen.next()
        if not p_resps and not g_resps:
            break
        for r in g_resps:
            generated.append(int(r.token))
            if t_first is None:
                t_first = time.perf_counter()
    t_end = time.perf_counter()
    try:
        gen.close()
    except Exception:
        pass

    prefill_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = (t_end - t_first) if t_first is not None else 0.0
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
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN4_MLX_MODEL_PATH", ""),
        required=not bool(os.environ.get("QWEN4_MLX_MODEL_PATH")),
        help="Path to local Qwen4-35B-A3B MLX 4-bit checkpoint (or set QWEN4_MLX_MODEL_PATH)",
    )
    parser.add_argument("--weights-path", default=str(REPO_ROOT / "runs/lookahead_49k"))
    parser.add_argument("--resident-fraction", type=float, default=0.125)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--mode", required=True, choices=["stock_default", "stock_noslow", "lookahead"])
    parser.add_argument("--mtp", action="store_true", help="Enable Qwen4 native Lightning MTP (BatchGenerator)")
    parser.add_argument("--use-batchgen", action="store_true", help="Use BatchGenerator even with MTP=False (for MTP parity CTRL)")
    parser.add_argument("--mtp-depth", type=int, default=3)
    parser.add_argument("--mtp-fixed", action="store_true")
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--max-union", type=int, default=16)
    parser.add_argument("--fused-eval", action="store_true", default=False)
    parser.add_argument("--no-fused-eval", dest="fused_eval", action="store_false")
    parser.add_argument("--skip-probe-on-zero-miss", action="store_true", default=False)
    parser.add_argument("--nocache", action="store_true", default=True)
    parser.add_argument("--no-nocache", dest="nocache", action="store_false")
    parser.add_argument("--cache-policy", default="stock", choices=["stock", "mtp_pos_decay"])
    parser.add_argument("--score-decay", type=float, default=None)
    parser.add_argument("--disable-cb", action="store_true")
    parser.add_argument("--verify-parity-against", default=None)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s:%(name)s:%(message)s")
    if args.mtp:
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active, set_mtp_depth

        logging.getLogger("omlx.patches.mlx_lm_mtp.batch_generator").setLevel(logging.INFO)
        set_mtp_active(True)
        set_mtp_depth(args.mtp_depth, fixed=args.mtp_fixed)
        assert apply_mlx_lm_mtp_patch(), "apply_mlx_lm_mtp_patch() failed"

    from omlx.patches.moe_expert_offload import moe_offload_stats

    t0 = time.perf_counter()
    model, processor, wrapped = load_qwen4_omlx(
        args.model_path, resident_fraction=args.resident_fraction, mtp_enabled=args.mtp
    )
    load_s = time.perf_counter() - t0

    telemetry = None
    if args.mode == "stock_default":
        if args.nocache:
            enable_store_f_nocache(model)
    elif args.mode == "stock_noslow":
        enable_no_slow_overlap_control(model, enable_f_nocache=args.nocache)
    elif args.mode == "lookahead":
        telemetry = attach_qwen4_lookahead(
            model,
            args.weights_path,
            tau=args.tau,
            enable_f_nocache=args.nocache,
            fused_eval=args.fused_eval,
            skip_probe_on_zero_miss=args.skip_probe_on_zero_miss,
            max_union=args.max_union,
            enable_circuit_breaker=not args.disable_cb,
            cache_policy=args.cache_policy,
            score_decay=args.score_decay,
        )

    use_bg = args.mtp or args.use_batchgen
    runner = run_batchgen_greedy if use_bg else run_greedy_decode

    swap0 = _vm_swapouts()
    results = []
    tot_gen = 0
    tot_dec_s = 0.0
    max_phys = _phys_footprint_gb()
    max_mlx = mx.get_active_memory() / (1024**3)

    for dom, p_txt in PROMPTS:
        r = runner(model, processor, p_txt, max_tokens=args.max_tokens)
        r["domain"] = dom
        r["rss_gb"] = round(_rss_gb(), 3)
        r["phys_footprint_gb"] = round(_phys_footprint_gb(), 3)
        r["mlx_active_gb"] = round(mx.get_active_memory() / (1024**3), 3)
        max_phys = max(max_phys, r["phys_footprint_gb"])
        max_mlx = max(max_mlx, r["mlx_active_gb"])
        results.append(r)
        tot_gen += max(r["n_gen"] - 1, 0)
        tot_dec_s += r["decode_s"]
        print(
            f"[{args.mode}|mtp={int(args.mtp)}|res={args.resident_fraction}][{dom:5s}] "
            f"{r['decode_tok_s']:6.3f} tok/s ({r['n_gen']}t in {r['decode_s']:.2f}s) | "
            f"MLX={r['mlx_active_gb']:.2f}GB phys={r['phys_footprint_gb']:.2f}GB",
            flush=True,
        )

    if telemetry is not None:
        telemetry.drain_pending()
    swap1 = _vm_swapouts()

    sustained_tps = round(tot_gen / max(tot_dec_s, 1e-6), 3)
    offload = moe_offload_stats(model)

    parity_ok = None
    parity_details = []
    if args.verify_parity_against:
        ref = json.loads(Path(args.verify_parity_against).read_text())
        ref_map = {r["domain"]: r["token_ids"] for r in ref["prompts"]}
        parity_ok = True
        for r in results:
            rt = ref_map[r["domain"]]
            n_cmp = min(len(r["token_ids"]), len(rt))
            diffs = sum(1 for a, b in zip(r["token_ids"][:n_cmp], rt[:n_cmp]) if a != b)
            same = (len(r["token_ids"]) == len(rt)) and (diffs == 0)
            parity_details.append({"domain": r["domain"], "exact_0bit": same, "diffs": diffs, "n_cmp": n_cmp})
            if not same:
                parity_ok = False

    out = {
        "mode": args.mode,
        "mtp": args.mtp,
        "use_batchgen": use_bg,
        "mtp_depth": args.mtp_depth if args.mtp else 0,
        "mtp_fixed": args.mtp_fixed if args.mtp else False,
        "resident_fraction": args.resident_fraction,
        "tau": args.tau if args.mode == "lookahead" else None,
        "fused_eval": args.fused_eval if args.mode == "lookahead" else None,
        "max_union": args.max_union if args.mode == "lookahead" else None,
        "cache_policy": args.cache_policy,
        "score_decay": args.score_decay,
        "nocache": args.nocache,
        "load_s": round(load_s, 3),
        "sustained_decode_tok_s": sustained_tps,
        "max_phys_footprint_gb": round(max_phys, 3),
        "max_mlx_active_gb": round(max_mlx, 3),
        "pageouts_delta": swap1 - swap0,
        "offload_stats": offload,
        "lookahead_telemetry": telemetry.summary() if telemetry is not None else None,
        "parity_ref": args.verify_parity_against,
        "parity_0bit_all_pass": parity_ok,
        "parity_details": parity_details,
        "prompts": results,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"DONE {out_p.name}: sustained={sustained_tps:.3f} tok/s | max_phys={max_phys:.2f}GB | "
        f"hit_rate={offload['hit_rate']:.4f} misses={offload['misses']} | parity={parity_ok} | "
        f"tel={telemetry.summary() if telemetry else None}",
        flush=True,
    )
    if args.verify_parity_against and not parity_ok:
        print(f"FATAL: 0-bit parity FAILED against {args.verify_parity_against}: {parity_details}", flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
