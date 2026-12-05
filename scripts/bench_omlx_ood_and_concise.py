#!/usr/bin/env python3
"""Local Apple Silicon M1 Pro 16GB verification for:
1. OOD PrecisionCircuitBreaker live runtime safety (unseen Japanese/JSON OOD prompts + adversarial tau=0.35).
2. Mode C (`concise-think`) live E2E time-to-final-answer speedup (`Stock` vs `Mode A` vs `Mode A + Mode C`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import mlx.core as mx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qwen4_lookahead.concise_think import ConciseThinkConfig, ConciseThinkController
from qwen4_lookahead.omlx_patch import attach_qwen4_lookahead, enable_no_slow_overlap_control
from scripts.bench_m1_omlx_e2e import _collect_eos_ids, _phys_footprint_gb, load_qwen4_omlx

OOD_PROMPTS = [
    ("ja_ood", "量子コンピュータにおける表面符号（Surface Code）の誤り訂正しきい値と物理量子ビット数のトレードオフを日本語で詳しく説明してください。"),
    ("json_ood", 'Generate a strictly valid minified JSON array of 12 synthetic microservice telemetry records containing keys "trace_id", "service", "p99_ms", "error_rate", "region", and "retry_budget" with realistic numeric values.'),
]

REASONING_PROMPTS = [
    ("gsm_logic", "A store sells notebooks for $3 each and pens for $1.50 each. Maya buys 4 more pens than notebooks and spends exactly $28.50 in total. How many notebooks and how many pens did she buy? Give the exact final answer clearly."),
    ("num_theory", "Find the remainder when 7^100 is divided by 13. Show a concise proof and state the final remainder."),
]


def _run_one(model, processor, prompt: str, max_tokens: int, concise_cfg: ConciseThinkConfig | None = None) -> dict:
    from mlx_lm.models.cache import make_prompt_cache

    tokenizer = getattr(processor, "tokenizer", processor)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=True,
        reasoning_effort="high",
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    ctrl = ConciseThinkController(tokenizer, concise_cfg) if concise_cfg is not None else None
    if ctrl is not None:
        ctrl.observe_prompt(ids)

    lm = getattr(model, "language_model", model)
    cache = make_prompt_cache(lm)
    eos_ids = _collect_eos_ids(tokenizer, model)

    t0 = time.perf_counter()
    out = lm(mx.array([ids], dtype=mx.int32), cache=cache)
    logits = out.logits if hasattr(out, "logits") else out
    tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
    if ctrl is not None:
        tok = ctrl.override_next_token(tok)
    gen = [tok]
    t_dec0 = time.perf_counter()

    for _ in range(max_tokens - 1):
        if tok in eos_ids:
            break
        out = lm(mx.array([[tok]], dtype=mx.int32), cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        if ctrl is not None:
            tok = ctrl.override_next_token(tok)
        gen.append(tok)
    t_end = time.perf_counter()

    text = tokenizer.decode(gen, skip_special_tokens=False)
    think_close_pos = text.find("</think>")
    final_answer = text[think_close_pos + len("</think>") :].strip() if think_close_pos != -1 else text[-240:].strip()
    return {
        "n_tokens": len(gen),
        "prefill_s": round(t_dec0 - t0, 3),
        "decode_s": round(t_end - t_dec0, 3),
        "e2e_s": round(t_end - t0, 3),
        "decode_tok_s": round(max(len(gen) - 1, 1) / max(t_end - t_dec0, 1e-6), 3),
        "has_think_close": think_close_pos != -1,
        "think_info": ctrl.summary() if ctrl is not None else None,
        "final_answer_preview": final_answer[:220],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=["ood_cb", "concise_e2e"])
    parser.add_argument(
        "--model-path",
        default=os.environ.get("QWEN4_MLX_MODEL_PATH", ""),
        required=not bool(os.environ.get("QWEN4_MLX_MODEL_PATH")),
        help="Path to local Qwen4-35B-A3B MLX 4-bit checkpoint (or set QWEN4_MLX_MODEL_PATH)",
    )
    parser.add_argument("--weights-path", default=str(REPO_ROOT / "runs/lookahead_49k"))
    parser.add_argument("--mode", required=True, choices=["stock_noslow", "lookahead", "lookahead_cb_off", "lookahead_concise"])
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--max-think-tokens", type=int, default=192)
    parser.add_argument("--soft-think-tokens", type=int, default=96)
    parser.add_argument("--out-json", required=True)
    args = parser.parse_args()

    model, processor, _ = load_qwen4_omlx(args.model_path, resident_fraction=0.125, mtp_enabled=False)
    tel = None
    if args.mode == "stock_noslow":
        enable_no_slow_overlap_control(model, enable_f_nocache=True)
    else:
        tel = attach_qwen4_lookahead(
            model,
            args.weights_path,
            tau=args.tau,
            enable_f_nocache=True,
            enable_circuit_breaker=(args.mode != "lookahead_cb_off"),
        )

    concise_cfg = (
        ConciseThinkConfig(max_think_tokens=args.max_think_tokens, soft_think_tokens=args.soft_think_tokens)
        if args.mode == "lookahead_concise"
        else None
    )
    prompts = OOD_PROMPTS if args.task == "ood_cb" else REASONING_PROMPTS

    rows = []
    tot_e2e = 0.0
    tot_dec = 0.0
    tot_tok = 0
    for dom, p in prompts:
        r = _run_one(model, processor, p, max_tokens=args.max_tokens, concise_cfg=concise_cfg)
        r["domain"] = dom
        r["phys_gb"] = round(_phys_footprint_gb(), 2)
        rows.append(r)
        tot_e2e += r["e2e_s"]
        tot_dec += r["decode_s"]
        tot_tok += max(r["n_tokens"] - 1, 0)
        print(
            f"[{args.task}|{args.mode}][{dom}] {r['decode_tok_s']:.3f} tok/s | "
            f"{r['n_tokens']}t | e2e={r['e2e_s']:.2f}s | think={r['think_info']} | ans={r['final_answer_preview'][:90]!r}",
            flush=True,
        )
    if tel is not None:
        tel.drain_pending()

    out = {
        "task": args.task,
        "mode": args.mode,
        "tau": args.tau,
        "total_e2e_s": round(tot_e2e, 3),
        "sustained_decode_tok_s": round(tot_tok / max(tot_dec, 1e-6), 3),
        "telemetry": tel.summary() if tel is not None else None,
        "prompts": rows,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"DONE {args.out_json}: e2e={tot_e2e:.2f}s tok/s={out['sustained_decode_tok_s']} tel={out['telemetry']}", flush=True)


if __name__ == "__main__":
    main()
