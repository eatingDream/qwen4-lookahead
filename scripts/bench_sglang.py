#!/usr/bin/env python3
"""Official SGLang PR #55182 (CUDA Graph ON) 4-Arm Single-Variable Benchmark for Qwen4-Lookahead.

Strict Iron-Rule Protocol:
  - Fresh Python process per arm (clean GPU/Host caches, clean CUDA graph capture).
  - Official defaults (`disable_cuda_graph=False`, `enable_paged_experts=True`,
    `paged_experts_enable_disk=True`, `paged_experts_host_memory_gb=20.0`,
    `ple_offload_embedding=True`, `ple_offload_backend="pinned"`).
  - 4 arms with identical `K`, `MAX_COPIES`, `MARGIN`, prompts, warmup, greedy seed:
      * Arm 0 (`off`)             : Unmodified SGLang PR #55182 (0 precopies)
      * Arm 1 (`native`)          : 1-line layer-tree fix, stock zero-order `W_router_L @ x_{L-1}`
      * Arm 2 (`lookahead`)       : 41.46 MB FP16 4-stream HC Lookahead (`MARGIN=0.0, MAX_COPIES=3`)
      * Arm 2b (`lookahead_gated`): 4-stream HC Lookahead + on-GPU calibrated margin gate (`tau=0.80`)
  - 1 warmup generation (discarded) + 3 measured rounds x 3 prompts x 256 greedy tokens (2,304 tok/arm).
  - Programmatic 0-bit greedy token-ID parity + hardware `precopy.counts()` + `hc_buf_l2_norm > 0`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = [
    (
        "code",
        "Write a clean Python implementation of a thread-safe LRU cache with O(1) get and put using a doubly linked list and hash map, and explain each edge case.",
    ),
    (
        "math",
        "Prove that there are infinitely many prime numbers congruent to 3 modulo 4, explain why the proof fails for 1 modulo 4, and verify the first six primes of the form 4k + 3.",
    ),
    (
        "prose",
        "Explain from first principles how modern out-of-order CPUs combine branch prediction, speculative execution, and reorder buffers to hide memory latency.",
    ),
]


def _mem_snapshot() -> dict:
    ram_line = subprocess.check_output(["free", "-m"], text=True).splitlines()[1].split()
    gpu_line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    g_used, g_tot = [int(x.strip()) for x in gpu_line.split(",")]
    return {
        "ram_total_mb": int(ram_line[1]),
        "ram_used_mb": int(ram_line[2]),
        "ram_avail_mb": int(ram_line[6]),
        "vram_used_mb": g_used,
        "vram_total_mb": g_tot,
    }


def run_single_arm(args) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["QWEN4_SGLANG_PRECOPY_MODE"] = args.mode
    if args.weights:
        os.environ["QWEN4_LOOKAHEAD_WEIGHTS"] = args.weights
    os.environ["QWEN4_LOOKAHEAD_TAU"] = str(args.tau)
    os.environ["QWEN4_SGLANG_PRECOPY_MAX_COPIES"] = str(args.max_copies)
    stats_path = str(Path(args.out_json).with_suffix(".precopy_stats.json"))
    os.environ["QWEN4_PRECOPY_STATS_PATH"] = stats_path

    import sglang as sgl
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    mem_before = _mem_snapshot()

    num_res = None if args.num_resident in ("auto", "none", "None", "") else int(args.num_resident)
    t0 = time.perf_counter()
    engine_kwargs = dict(
        model_path=args.model_path,
        enable_paged_experts=True,
        paged_experts_num_resident=num_res,
        paged_experts_enable_disk=not args.no_disk,
        ple_offload_embedding=True,
        ple_offload_backend="pinned",
        disable_cuda_graph=False,
        disable_radix_cache=True,
        context_length=4096,
        mem_fraction_static=0.82,
        trust_remote_code=True,
        log_level="info",
    )
    if not args.no_disk:
        engine_kwargs["paged_experts_host_memory_gb"] = args.host_memory_gb
    if args.moe_runner_backend:
        engine_kwargs["moe_runner_backend"] = args.moe_runner_backend
    engine = sgl.Engine(**engine_kwargs)
    boot_s = time.perf_counter() - t0
    mem_boot = _mem_snapshot()
    print(
        f"[ARM {args.mode} K={args.num_resident}] BOOT OK in {boot_s:.1f}s | VRAM={mem_boot['vram_used_mb']} MiB | RAM_used={mem_boot['ram_used_mb']} MiB",
        flush=True,
    )

    # Warmup (discarded — warms kernels, host/GPU caches, Triton JIT)
    _ = engine.generate(
        "Briefly summarize the difference between TCP and UDP in two sentences.",
        {"temperature": 0.0, "max_new_tokens": 64},
    )
    mem_warm = _mem_snapshot()

    sp = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens}
    rounds = []
    for r_idx in range(1, args.rounds + 1):
        prompt_rows = []
        r_tok = 0
        r_wall = 0.0
        r_e2e = 0.0
        for name, prompt in PROMPTS:
            ts = time.perf_counter()
            out = engine.generate(prompt, sp)
            wall_s = time.perf_counter() - ts
            meta = out.get("meta_info", {})
            text = out["text"]
            ctok = int(meta.get("completion_tokens", 0))
            ptok = int(meta.get("prompt_tokens", 0))
            e2e_s = float(meta.get("e2e_latency", wall_s))
            out_ids = meta.get("output_ids") or tok.encode(text, add_special_tokens=False)
            sha = hashlib.sha256(json.dumps(out_ids).encode()).hexdigest()
            r_tok += ctok
            r_wall += wall_s
            r_e2e += e2e_s
            prompt_rows.append(
                {
                    "name": name,
                    "prompt_tokens": ptok,
                    "completion_tokens": ctok,
                    "wall_s": round(wall_s, 4),
                    "e2e_s": round(e2e_s, 4),
                    "wall_tok_s": round(ctok / max(wall_s, 1e-6), 3),
                    "e2e_tok_s": round(ctok / max(e2e_s, 1e-6), 3),
                    "output_ids_sha256": sha,
                    "output_ids": out_ids,
                    "text_preview": text[:120],
                }
            )
            print(
                f"  [R{r_idx} {name}] tok={ctok} wall={wall_s:.3f}s ({ctok/max(wall_s,1e-6):.2f} tok/s) e2e={e2e_s:.3f}s ({ctok/max(e2e_s,1e-6):.2f} tok/s) sha={sha[:12]}",
                flush=True,
            )
        round_agg_wall = r_tok / max(r_wall, 1e-6)
        round_agg_e2e = r_tok / max(r_e2e, 1e-6)
        rounds.append(
            {
                "round": r_idx,
                "total_tokens": r_tok,
                "total_wall_s": round(r_wall, 4),
                "total_e2e_s": round(r_e2e, 4),
                "agg_wall_tok_s": round(round_agg_wall, 3),
                "agg_e2e_tok_s": round(round_agg_e2e, 3),
                "prompts": prompt_rows,
            }
        )
        print(
            f"[R{r_idx} SUMMARY] tok={r_tok} wall_tok_s={round_agg_wall:.3f} e2e_tok_s={round_agg_e2e:.3f}",
            flush=True,
        )

    # Flush scheduler cache while idle so `Scheduler.flush_cache` hook dumps exact full-run GPU `precopy.counts()`
    try:
        engine.flush_cache()
    except Exception:
        pass
    _ = engine.generate("Done.", {"temperature": 0.0, "max_new_tokens": 1})
    try:
        engine.flush_cache()
    except Exception:
        pass
    mem_end = _mem_snapshot()
    engine.shutdown()
    time.sleep(2.0)

    precopy_stats = {}
    if Path(stats_path).exists():
        precopy_stats = json.loads(Path(stats_path).read_text())

    wall_tps_list = [r["agg_wall_tok_s"] for r in rounds]
    e2e_tps_list = [r["agg_e2e_tok_s"] for r in rounds]
    summary = {
        "engine": "sglang_pr55182",
        "model_path": args.model_path,
        "paged_experts_enable_disk": not args.no_disk,
        "cuda_graph": True,
        "mode": args.mode,
        "num_resident_arg": args.num_resident,
        "host_memory_gb": args.host_memory_gb,
        "max_copies": args.max_copies,
        "tau": args.tau if args.mode == "lookahead_gated" else None,
        "max_new_tokens": args.max_new_tokens,
        "rounds_count": args.rounds,
        "boot_s": round(boot_s, 2),
        "mem_before": mem_before,
        "mem_boot": mem_boot,
        "mem_warm": mem_warm,
        "mem_end": mem_end,
        "wall_tok_s_median": round(statistics.median(wall_tps_list), 3),
        "wall_tok_s_mean": round(statistics.mean(wall_tps_list), 3),
        "wall_tok_s_min": round(min(wall_tps_list), 3),
        "wall_tok_s_max": round(max(wall_tps_list), 3),
        "e2e_tok_s_median": round(statistics.median(e2e_tps_list), 3),
        "e2e_tok_s_mean": round(statistics.mean(e2e_tps_list), 3),
        "e2e_tok_s_min": round(min(e2e_tps_list), 3),
        "e2e_tok_s_max": round(max(e2e_tps_list), 3),
        "precopy_stats": precopy_stats,
        "rounds": rounds,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    print(
        f"[DONE ARM {args.mode} K={args.num_resident}] e2e_median={summary['e2e_tok_s_median']:.3f} tok/s "
        f"[{summary['e2e_tok_s_min']:.3f}, {summary['e2e_tok_s_max']:.3f}] | "
        f"precopy={precopy_stats.get('counts')} prec={precopy_stats.get('precision')} hc_norm={precopy_stats.get('hc_buf_l2_norm_layer0')}",
        flush=True,
    )


def run_suite(args) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    all_summaries = {}

    for tier in tiers:
        tier_results = {}
        ref_arm_data = None
        for arm in arms:
            out_json = out_dir / f"sglang_K{tier}_{arm}.json"
            cmd = [
                sys.executable,
                "-u",
                __file__,
                "--single-arm",
                "--mode",
                arm,
                "--num-resident",
                tier,
                "--model-path",
                args.model_path,
                "--weights",
                args.weights,
                "--host-memory-gb",
                str(args.host_memory_gb),
                "--max-copies",
                str(args.max_copies),
                "--tau",
                str(args.tau),
                "--max-new-tokens",
                str(args.max_new_tokens),
                "--rounds",
                str(args.rounds),
                "--out-json",
                str(out_json),
            ]
            if args.no_disk:
                cmd.append("--no-disk")
            if args.moe_runner_backend:
                cmd += ["--moe-runner-backend", args.moe_runner_backend]
            print(f"\n================ TIER K={tier} | ARM={arm} ================", flush=True)
            subprocess.run(cmd, check=True)
            # Ensure clean GPU/RAM release between fresh processes
            subprocess.run(["bash", "-lc", "pkill -9 -f 'sglang::' 2>/dev/null || true; sleep 2"], check=False)
            data = json.loads(out_json.read_text())

            # Hard assertions: hc_buf_l2_norm > 0 for lookahead arms, 0-bit greedy token-ID parity vs Arm 0
            if arm in ("lookahead", "lookahead_gated"):
                hc_n = data.get("precopy_stats", {}).get("hc_buf_l2_norm_layer0")
                assert hc_n is not None and hc_n > 0.0, f"FATAL: {arm} hc_buf_l2_norm_layer0={hc_n} (expected > 0)"

            if ref_arm_data is None:
                ref_arm_data = data
                data["parity_vs_arm0"] = "REF"
            else:
                mismatches = 0
                total_toks = 0
                for r0, ra in zip(ref_arm_data["rounds"], data["rounds"]):
                    for p0, pa in zip(r0["prompts"], ra["prompts"]):
                        ids0, idsa = p0["output_ids"], pa["output_ids"]
                        total_toks += len(ids0)
                        if ids0 != idsa:
                            mismatches += 1
                            print(
                                f"  [PARITY MISMATCH] K={tier} {arm} R{r0['round']} {p0['name']}: len {len(ids0)} vs {len(idsa)}",
                                flush=True,
                            )
                data["parity_vs_arm0"] = {
                    "exact_0bit_pass": mismatches == 0,
                    "prompt_round_mismatches": mismatches,
                    "total_tokens_checked": total_toks,
                }
                out_json.write_text(json.dumps(data, indent=2))
                print(f"[PARITY K={tier} {arm}] {data['parity_vs_arm0']}", flush=True)

            tier_results[arm] = {
                "e2e_tok_s_median": data["e2e_tok_s_median"],
                "e2e_tok_s_range": [data["e2e_tok_s_min"], data["e2e_tok_s_max"]],
                "wall_tok_s_median": data["wall_tok_s_median"],
                "vram_mb": data["mem_end"]["vram_used_mb"],
                "ram_used_mb": data["mem_end"]["ram_used_mb"],
                "precopy_counts": data.get("precopy_stats", {}).get("counts"),
                "precopy_precision": data.get("precopy_stats", {}).get("precision"),
                "hc_buf_l2_norm_layer0": data.get("precopy_stats", {}).get("hc_buf_l2_norm_layer0"),
                "parity_vs_arm0": data["parity_vs_arm0"],
            }
        all_summaries[f"K={tier}"] = tier_results

    summary_path = out_dir / "sglang_pr55182_summary.json"
    summary_path.write_text(json.dumps(all_summaries, indent=2))
    print("\n=== ALL SGLANG PR #55182 TIERS COMPLETE ===")
    print(json.dumps(all_summaries, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-arm", action="store_true")
    ap.add_argument("--mode", default="off")
    ap.add_argument("--num-resident", default="32")
    ap.add_argument("--model-path", default="<MODEL_FP8_PATH>")
    ap.add_argument("--weights", default="<WEIGHTS_49K_PATH>")
    ap.add_argument("--host-memory-gb", type=float, default=20.0)
    ap.add_argument("--max-copies", type=int, default=3)
    ap.add_argument("--tau", type=float, default=0.80)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out-json", default="/content/sglang_arm.json")
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--tiers", default="32,auto")
    ap.add_argument("--arms", default="off,native,lookahead,lookahead_gated")
    ap.add_argument("--no-disk", action="store_true", help="Pure pinned-RAM HostExpertStore (zero disk reads)")
    ap.add_argument("--moe-runner-backend", default="", help="Optional SGLang moe_runner_backend (e.g. marlin)")
    args = ap.parse_args()
    if args.single_arm:
        run_single_arm(args)
    else:
        run_suite(args)


if __name__ == "__main__":
    main()
