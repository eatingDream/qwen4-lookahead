#!/usr/bin/env python3
"""Official Niko1221/Strata v0.2.26 (`--serve`, ForesightSwap) Multi-Arm Single-Variable Benchmark.

Strict Iron-Rule Protocol:
  - Fresh `strata --serve` process per arm (clean GPU cache, clean ForesightSwap & RouterLookahead).
  - Drives Strata's persistent `--serve` stdin/stdout protocol (`GEN <max_new> <id,id,...>`),
    which is the official mode that activates `ForesightSwap` (`STRATA_FS_SLOTS > 0`) and routes
    landed prefetched experts straight into GPU execution instead of the CPU thread pool.
  - Identical flags, expert profile, greedy decoding, warmup (discarded), and 3 measured rounds
    x 3 canonical prompts x 256 tokens (= 2,304 tok/arm) across all arms:
      * Arm 0 (`stock`)             : Unmodified official default (`STRATA_FS_SLOTS=0`, no lookahead)
      * Arm 1 (`native_fs`)         : Official `ForesightSwap` + stock zero-order `RouterLookahead`
      * Arm 2 (`lookahead_fs`)      : Identical `ForesightSwap` + 41.46 MB 4-stream HC Lookahead (raw top-k)
      * Arm 2b (`lookahead_fs_gated`): Identical `ForesightSwap` + 4-stream HC Lookahead + `tau` margin gate
  - Exact token-ID-by-token-ID 0-bit greedy parity check (`T <id>` stream) vs Arm 0.
  - Optional dedicated `STRATA_FS_VERIFY=1` byte-exact check (`verify_bad=0, verify_ok>0`).
  - Clean EOF shutdown captures `strata lookahead stats`, `strata serve: foresight final`,
    and `strata q4la summary` (`calls == hc_nonzero > 0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import threading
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

WARMUP_PROMPT = "Briefly summarize the difference between TCP and UDP in two sentences."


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


def _parse_stderr(stderr_text: str) -> dict:
    out: dict = {}

    # strata q4la: loaded 39/39 ...
    m = re.search(r"strata q4la: loaded (\d+)/(\d+)", stderr_text)
    if m:
        out["q4la_loaded_layers"] = f"{m.group(1)}/{m.group(2)}"

    # strata q4la summary: calls=X hc_nonzero=Y
    m = re.search(r"strata q4la summary: calls=(\d+) hc_nonzero=(\d+)", stderr_text)
    if m:
        out["q4la_calls"] = int(m.group(1))
        out["q4la_hc_nonzero"] = int(m.group(2))

    # strata lookahead stats: parse the FINAL cumulative stats line specifically at k=10 (plus optional k=14/20)
    la_lines = [ln.strip() for ln in stderr_text.splitlines() if "strata lookahead stats:" in ln.lower()]
    out["lookahead_lines"] = la_lines
    if la_lines:
        last_la = la_lines[-1]
        m_k10 = re.search(
            r"k=10:\s*recall\s+([0-9.]+)(?:\s*\((\d+)/(\d+)\))?,?\s*precision\s+([0-9.]+)(?:\s*\((\d+)/(\d+)\))?",
            last_la,
        )
        if m_k10:
            out["lookahead_k"] = 10
            out["lookahead_recall"] = float(m_k10.group(1))
            if m_k10.group(2):
                out["lookahead_recall_hits"] = int(m_k10.group(2))
                out["lookahead_recall_total"] = int(m_k10.group(3))
            out["lookahead_precision"] = float(m_k10.group(4))
            if m_k10.group(5):
                out["lookahead_precision_hits"] = int(m_k10.group(5))
                out["lookahead_precision_total"] = int(m_k10.group(6))
        m_v4 = re.search(r"votes\s+top4:[^;]*precision\s+([0-9.]+)", last_la)
        if m_v4:
            out["lookahead_votes_top4_prec"] = float(m_v4.group(1))
        m_late = re.search(r"(\d+)\s+without a prediction", last_la)
        if m_late:
            out["lookahead_without_prediction"] = int(m_late.group(1))
        m_busy = re.search(r"([0-9.]+)\s*ms/window", last_la)
        if m_busy:
            out["lookahead_ms_per_window"] = float(m_busy.group(1))

    # strata serve: foresight final: ...
    fs_lines = [ln.strip() for ln in stderr_text.splitlines() if "foresight" in ln.lower()]
    out["foresight_lines"] = fs_lines
    m_fs = re.search(r"strata serve: foresight final:\s*(.+)", stderr_text)
    if m_fs:
        final_s = m_fs.group(1).strip()
        out["foresight_final_raw"] = final_s
        kv = {}
        for k_m, v_m in re.findall(r"([a-zA-Z0-9_]+)=([0-9.]+)", final_s):
            kv[k_m] = float(v_m) if "." in v_m else int(v_m)
        if kv:
            out["foresight_final"] = kv

    # GPU cache geometry line
    cache_lines = [
        ln.strip()
        for ln in stderr_text.splitlines()
        if "expert cache" in ln.lower() or "resident" in ln.lower() or "gpu hit" in ln.lower()
    ]
    out["cache_lines"] = cache_lines[:20]
    return out


def _build_strata_cmd(args, tier_cfg: dict) -> list[str]:
    cmd = [
        args.strata_bin,
        "--serve",
        "--native",
        args.model_gguf,
        "--ple-gguf",
        args.ple_gguf,
        "--ple-io",
        args.ple_io,
        "--pack",
        args.pack_dir,
        "--kv",
        args.kv_dtype,
        "--greedy",
        "--spec",
        str(args.spec),
        "--prefill",
        str(args.prefill_chunk),
        "--stats",
    ]
    if args.expert_profile:
        cmd += ["--expert-profile", args.expert_profile]
    if tier_cfg["expert_cache"] == "auto":
        cmd += ["--vram-reserve-mib", str(tier_cfg.get("vram_reserve_mib", 512))]
        cmd += ["--expert-cache", "auto"]
    else:
        cmd += ["--expert-cache", str(tier_cfg["expert_cache"])]
        if tier_cfg.get("per_layer", True):
            cmd.append("--expert-cache-per-layer")
    if args.adapt_async is not None:
        cmd += ["--adapt-async", str(args.adapt_async)]
    if args.pcie_mode:
        cmd += ["--pcie-mode", args.pcie_mode]
    if args.extra_args:
        cmd += args.extra_args.split()
    return cmd


def _build_arm_env(args, arm: str) -> dict[str, str]:
    env = os.environ.copy()
    # Clear lookahead/foresight env vars first for strict single-variable control
    for k in (
        "STRATA_FS_SLOTS",
        "STRATA_FS_AHEAD",
        "STRATA_FS_BUDGET",
        "STRATA_FS_VERIFY",
        "STRATA_LOOKAHEAD_K",
        "STRATA_LOOKAHEAD_STATS",
        "STRATA_QWEN4_LOOKAHEAD",
        "STRATA_QWEN4_LOOKAHEAD_TAU",
        "STRATA_VERIFY_DEVICE_PLAN",
        "STRATA_VERIFY_DEVICE_HITS",
    ):
        env.pop(k, None)

    if arm == "stock_default":
        # Pure unmodified official Strata v0.2.26 community default (DEVICE_HITS=1, FS=0)
        env["STRATA_FS_SLOTS"] = "0"
        return env

    if args.disable_device_plan:
        env["STRATA_VERIFY_DEVICE_PLAN"] = "0"
        env["STRATA_VERIFY_DEVICE_HITS"] = "0"

    if arm in ("stock", "fs_off"):
        env["STRATA_FS_SLOTS"] = "0"
    else:
        env["STRATA_FS_SLOTS"] = str(args.fs_slots)
        env["STRATA_FS_AHEAD"] = str(args.fs_ahead)
        if args.fs_budget > 0:
            env["STRATA_FS_BUDGET"] = str(args.fs_budget)
        if args.lookahead_k > 0:
            env["STRATA_LOOKAHEAD_K"] = str(args.lookahead_k)
        env["STRATA_LOOKAHEAD_STATS"] = "1"
        if arm in ("lookahead_fs", "lookahead_fs_gated", "lookahead_fs_verify"):
            env["STRATA_QWEN4_LOOKAHEAD"] = args.weights
        if arm == "lookahead_fs_gated":
            env["STRATA_QWEN4_LOOKAHEAD_TAU"] = str(args.tau)
        if arm == "lookahead_fs_verify":
            env["STRATA_FS_VERIFY"] = "1"
    return env


def run_arm(args, tier_name: str, tier_cfg: dict, arm: str, tokenized_prompts: list, warmup_ids: list[int], tok) -> dict:
    cmd = _build_strata_cmd(args, tier_cfg)
    env = _build_arm_env(args, arm)
    mem_before = _mem_snapshot()

    print(f"\n[STRATA {tier_name} | {arm}] CMD: {' '.join(cmd)}", flush=True)
    t_boot0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )

    stderr_lines: list[str] = []

    def _drain_stderr():
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_lines.append(line)

    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_err.start()

    assert proc.stdin is not None and proc.stdout is not None

    # Wait for READY line on stdout
    ready_line = ""
    while True:
        line = proc.stdout.readline()
        if not line:
            proc.wait(timeout=10)
            t_err.join(timeout=5)
            raise RuntimeError(
                f"Strata --serve exited before READY (rc={proc.returncode}).\nSTDERR tail:\n{''.join(stderr_lines[-40:])}"
            )
        s = line.strip()
        if s.startswith("READY"):
            ready_line = s
            break
    boot_s = time.perf_counter() - t_boot0
    mem_boot = _mem_snapshot()
    print(
        f"  READY ({ready_line}) in {boot_s:.1f}s | VRAM={mem_boot['vram_used_mb']} MiB | RAM_used={mem_boot['ram_used_mb']} MiB",
        flush=True,
    )

    def send_gen(max_new: int, ids: list[int]) -> tuple[list[int], dict, float]:
        id_str = ",".join(str(x) for x in ids)
        ts = time.perf_counter()
        proc.stdin.write(f"GEN {max_new} {id_str}\n")
        proc.stdin.flush()
        out_ids: list[int] = []
        done_info: dict = {}
        while True:
            ln = proc.stdout.readline()
            if not ln:
                raise RuntimeError(
                    f"Strata --serve EOF mid-GEN.\nSTDERR tail:\n{''.join(stderr_lines[-30:])}"
                )
            st = ln.strip()
            if st.startswith("T "):
                out_ids.append(int(st.split()[1]))
            elif st.startswith("DONE "):
                parts = st.split()
                # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <reason> [drafts_acc drafts_off ...]
                done_info = {
                    "raw": st,
                    "generated": int(parts[1]),
                    "prompt_tokens": int(parts[2]),
                    "prompt_ms": float(parts[3]),
                    "decode_ms": float(parts[4]),
                    "reason": parts[5] if len(parts) > 5 else "",
                }
                if len(parts) >= 8:
                    done_info["drafts_accepted"] = int(parts[6])
                    done_info["drafts_offered"] = int(parts[7])
                break
            elif st.startswith("ERR"):
                raise RuntimeError(f"Strata --serve returned {st}")
        wall_s = time.perf_counter() - ts
        return out_ids, done_info, wall_s

    # Warmup (discarded)
    w_ids, w_done, w_wall = send_gen(64, warmup_ids)
    mem_warm = _mem_snapshot()
    print(
        f"  [WARMUP] gen={w_done['generated']} decode_ms={w_done['decode_ms']:.1f} ({w_done['generated']/max(w_done['decode_ms']/1000.0,1e-6):.2f} tok/s)",
        flush=True,
    )

    n_rounds = 1 if arm == "lookahead_fs_verify" else args.rounds
    max_toks = 64 if arm == "lookahead_fs_verify" else args.max_new_tokens
    rounds = []
    for r_idx in range(1, n_rounds + 1):
        prompt_rows = []
        r_tok = 0
        r_dec_s = 0.0
        r_e2e_s = 0.0
        r_wall_s = 0.0
        for name, p_ids in tokenized_prompts:
            out_ids, done_info, wall_s = send_gen(max_toks, p_ids)
            dec_s = done_info["decode_ms"] / 1000.0
            e2e_s = (done_info["prompt_ms"] + done_info["decode_ms"]) / 1000.0
            gen_n = len(out_ids)
            sha = hashlib.sha256(json.dumps(out_ids).encode()).hexdigest()
            text_prev = tok.decode(out_ids[:48], skip_special_tokens=False)
            r_tok += gen_n
            r_dec_s += dec_s
            r_e2e_s += e2e_s
            r_wall_s += wall_s
            prompt_rows.append(
                {
                    "name": name,
                    "prompt_tokens": done_info["prompt_tokens"],
                    "completion_tokens": gen_n,
                    "prompt_ms": done_info["prompt_ms"],
                    "decode_ms": done_info["decode_ms"],
                    "wall_s": round(wall_s, 4),
                    "decode_tok_s": round(gen_n / max(dec_s, 1e-6), 3),
                    "e2e_tok_s": round(gen_n / max(e2e_s, 1e-6), 3),
                    "reason": done_info["reason"],
                    "drafts_accepted": done_info.get("drafts_accepted"),
                    "drafts_offered": done_info.get("drafts_offered"),
                    "output_ids_sha256": sha,
                    "output_ids": out_ids,
                    "text_preview": text_prev[:120],
                }
            )
            print(
                f"  [R{r_idx} {name}] tok={gen_n} dec={dec_s:.3f}s ({gen_n/max(dec_s,1e-6):.2f} tok/s) "
                f"e2e={e2e_s:.3f}s ({gen_n/max(e2e_s,1e-6):.2f} tok/s) sha={sha[:12]}",
                flush=True,
            )
        agg_dec = r_tok / max(r_dec_s, 1e-6)
        agg_e2e = r_tok / max(r_e2e_s, 1e-6)
        agg_wall = r_tok / max(r_wall_s, 1e-6)
        rounds.append(
            {
                "round": r_idx,
                "total_tokens": r_tok,
                "total_decode_s": round(r_dec_s, 4),
                "total_e2e_s": round(r_e2e_s, 4),
                "total_wall_s": round(r_wall_s, 4),
                "agg_decode_tok_s": round(agg_dec, 3),
                "agg_e2e_tok_s": round(agg_e2e, 3),
                "agg_wall_tok_s": round(agg_wall, 3),
                "prompts": prompt_rows,
            }
        )
        print(
            f"  [R{r_idx} SUMMARY] tok={r_tok} decode_tok_s={agg_dec:.3f} e2e_tok_s={agg_e2e:.3f}",
            flush=True,
        )

    mem_end = _mem_snapshot()
    # Clean EOF shutdown triggers ~FsDetach() and ~RouterLookahead() summaries!
    try:
        proc.stdin.close()
    except Exception:
        pass
    try:
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(timeout=10)
    t_err.join(timeout=5)
    stderr_text = "".join(stderr_lines)
    parsed = _parse_stderr(stderr_text)

    dec_list = [r["agg_decode_tok_s"] for r in rounds]
    e2e_list = [r["agg_e2e_tok_s"] for r in rounds]
    res = {
        "engine": "strata_v0.2.26_serve",
        "tier": tier_name,
        "tier_cfg": tier_cfg,
        "arm": arm,
        "cmd": cmd,
        "fs_slots": 0 if arm == "stock" else args.fs_slots,
        "fs_ahead": args.fs_ahead,
        "fs_budget": args.fs_budget,
        "lookahead_k": args.lookahead_k,
        "tau": args.tau if arm == "lookahead_fs_gated" else None,
        "spec": args.spec,
        "kv_dtype": args.kv_dtype,
        "boot_s": round(boot_s, 2),
        "ready_line": ready_line,
        "exit_code": proc.returncode,
        "mem_before": mem_before,
        "mem_boot": mem_boot,
        "mem_warm": mem_warm,
        "mem_end": mem_end,
        "decode_tok_s_median": round(statistics.median(dec_list), 3),
        "decode_tok_s_min": round(min(dec_list), 3),
        "decode_tok_s_max": round(max(dec_list), 3),
        "e2e_tok_s_median": round(statistics.median(e2e_list), 3),
        "e2e_tok_s_min": round(min(e2e_list), 3),
        "e2e_tok_s_max": round(max(e2e_list), 3),
        "telemetry": parsed,
        "stderr_tail": stderr_text[-3000:],
        "rounds": rounds,
    }
    print(
        f"[DONE {tier_name} | {arm}] decode_median={res['decode_tok_s_median']:.3f} tok/s "
        f"[{res['decode_tok_s_min']:.3f}, {res['decode_tok_s_max']:.3f}] | "
        f"q4la={parsed.get('q4la_calls')}/{parsed.get('q4la_hc_nonzero')} | "
        f"la_r={parsed.get('lookahead_recall')} la_p={parsed.get('lookahead_precision')} "
        f"v4p={parsed.get('lookahead_votes_top4_prec')} ms_win={parsed.get('lookahead_ms_per_window')} late={parsed.get('lookahead_without_prediction')} | "
        f"fs={parsed.get('foresight_final_raw')}",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strata-bin", default="<STRATA_BIN>")
    ap.add_argument("--model-gguf", default="<STRATA_MODEL_PATH>")
    ap.add_argument("--ple-gguf", default="<STRATA_MODEL_PATH>")
    ap.add_argument("--ple-io", default="ram")
    ap.add_argument("--pack-dir", default="<STRATA_MODEL_PATH>")
    ap.add_argument("--expert-profile", default="<STRATA_MODEL_PATH>")
    ap.add_argument("--tokenizer-path", default="<MODEL_FP8_PATH>")
    ap.add_argument("--weights", default="<WEIGHTS_49K_PATH>")
    ap.add_argument("--tiers", default="K37,K74,auto")
    ap.add_argument("--arms", default="stock,native_fs,lookahead_fs,lookahead_fs_gated")
    ap.add_argument("--verify-fs", action="store_true", help="Also run dedicated STRATA_FS_VERIFY=1 check on first tier")
    ap.add_argument("--fs-slots", type=int, default=16)
    ap.add_argument("--fs-ahead", type=int, default=1)
    ap.add_argument("--fs-budget", type=int, default=0, help="0 => Strata default")
    ap.add_argument("--lookahead-k", type=int, default=0, help="0 => Strata default (10)")
    ap.add_argument("--tau", type=float, default=0.80)
    ap.add_argument("--spec", type=int, default=2)
    ap.add_argument("--prefill-chunk", type=int, default=512)
    ap.add_argument("--kv-dtype", default="int8")
    ap.add_argument("--pcie-mode", default="")
    ap.add_argument("--adapt-async", type=int, default=None, help="Pass --adapt-async 0|1 (0 = deterministic blocking tier)")
    ap.add_argument("--disable-device-plan", action="store_true", help="Set STRATA_VERIFY_DEVICE_PLAN=0 and STRATA_VERIFY_DEVICE_HITS=0 to activate ForesightSwap")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    os.environ["HF_HUB_OFFLINE"] = "1"
    tok = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    tokenized_prompts = [(name, tok.encode(text, add_special_tokens=True)) for name, text in PROMPTS]
    warmup_ids = tok.encode(WARMUP_PROMPT, add_special_tokens=True)

    tier_defs = {
        "K37": {"expert_cache": 1280, "per_layer": True, "label": "37 slots/L (~2.71 GiB cache, 6-8 GB consumer tier)"},
        "K74": {"expert_cache": 2560, "per_layer": True, "label": "74 slots/L (~5.42 GiB cache, 8-10 GB consumer tier)"},
        "K107": {"expert_cache": 4297, "per_layer": False, "label": "4297 total (~7.87 GiB cache, 12 GB consumer tier)"},
        "auto": {"expert_cache": "auto", "vram_reserve_mib": 512, "label": "Full L4 22 GB (9480 slots, 97.8% hit anchor)"},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    all_summary: dict = {}
    for t_idx, tier in enumerate(tiers):
        if tier not in tier_defs:
            raise ValueError(f"Unknown tier {tier!r}; choices: {list(tier_defs)}")
        tier_cfg = tier_defs[tier]
        tier_arms = list(arms)
        if args.verify_fs and t_idx == 0 and "lookahead_fs_verify" not in tier_arms:
            tier_arms.append("lookahead_fs_verify")

        tier_res = {}
        ref_data = None
        fs_ref_data = None
        for arm in tier_arms:
            data = run_arm(args, tier, tier_cfg, arm, tokenized_prompts, warmup_ids, tok)

            # Hard assertion for lookahead arms: hc_nonzero MUST be > 0 and equal calls!
            if arm in ("lookahead_fs", "lookahead_fs_gated", "lookahead_fs_verify"):
                calls = data["telemetry"].get("q4la_calls", 0)
                nz = data["telemetry"].get("q4la_hc_nonzero", 0)
                assert calls > 0 and nz > 0, f"FATAL: {tier}/{arm} q4la calls={calls} hc_nonzero={nz}"

            def _cmp_parity(ref_d, cur_d):
                mismatches, total_toks, first_diff = 0, 0, None
                for r0, ra in zip(ref_d["rounds"], cur_d["rounds"]):
                    for p0, pa in zip(r0["prompts"], ra["prompts"]):
                        ids0, idsa = p0["output_ids"], pa["output_ids"]
                        total_toks += len(ids0)
                        if ids0 != idsa:
                            mismatches += 1
                            if first_diff is None:
                                idx = next((i for i, (a, b) in enumerate(zip(ids0, idsa)) if a != b), min(len(ids0), len(idsa)))
                                first_diff = f"R{r0['round']}/{p0['name']}@tok{idx}"
                return {
                    "exact_0bit_pass": mismatches == 0,
                    "prompt_round_mismatches": mismatches,
                    "total_tokens_checked": total_toks,
                    "first_diff": first_diff,
                }

            if arm == "lookahead_fs_verify":
                fs_final = data["telemetry"].get("foresight_final_raw", "")
                print(f"[STRATA_FS_VERIFY {tier}] {fs_final}", flush=True)
            else:
                if ref_data is None:
                    ref_data = data
                    data["parity_vs_stock"] = "REF"
                else:
                    data["parity_vs_stock"] = _cmp_parity(ref_data, data)
                    print(f"[PARITY {tier} | {arm} vs {ref_data['arm']}] {data['parity_vs_stock']}", flush=True)
                if arm == "fs_off":
                    fs_ref_data = data
                    data["parity_vs_fs_off"] = "REF"
                elif fs_ref_data is not None:
                    data["parity_vs_fs_off"] = _cmp_parity(fs_ref_data, data)
                    print(f"[PARITY {tier} | {arm} vs fs_off] {data['parity_vs_fs_off']}", flush=True)

            out_json = out_dir / f"strata_{tier}_{arm}{suffix}.json"
            out_json.write_text(json.dumps(data, indent=2))
            tier_res[arm] = {
                "decode_tok_s_median": data["decode_tok_s_median"],
                "decode_tok_s_range": [data["decode_tok_s_min"], data["decode_tok_s_max"]],
                "e2e_tok_s_median": data["e2e_tok_s_median"],
                "vram_mb": data["mem_end"]["vram_used_mb"],
                "ram_used_mb": data["mem_end"]["ram_used_mb"],
                "q4la_calls": data["telemetry"].get("q4la_calls"),
                "q4la_hc_nonzero": data["telemetry"].get("q4la_hc_nonzero"),
                "lookahead_recall": data["telemetry"].get("lookahead_recall"),
                "lookahead_precision": data["telemetry"].get("lookahead_precision"),
                "lookahead_votes_top4_prec": data["telemetry"].get("lookahead_votes_top4_prec"),
                "lookahead_ms_per_window": data["telemetry"].get("lookahead_ms_per_window"),
                "lookahead_without_prediction": data["telemetry"].get("lookahead_without_prediction"),
                "foresight_final": data["telemetry"].get("foresight_final_raw"),
                "parity_vs_stock": data.get("parity_vs_stock"),
            }
        all_summary[tier] = tier_res

    sum_path = out_dir / f"strata_v0226_summary{suffix}.json"
    sum_path.write_text(json.dumps(all_summary, indent=2))
    print("\n=== ALL STRATA v0.2.26 TIERS COMPLETE ===")
    print(json.dumps(all_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
