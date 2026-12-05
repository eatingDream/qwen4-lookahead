#!/usr/bin/env python3
"""CUDA NVIDIA CUDA Dual-Stream Benchmark: Stock Pinned-Host Offload vs Qwen4-Lookahead Mode A.

Works on:
  - 24 GB L4 / RTX 4090 (CC 8.9 native FP8): proves physical low-VRAM necessity (`<= 18 GB` peak VRAM!)
  - 96 GB G4 / 80 GB H100 (native FP8): runs full `12.5% / 25% / 50%` residency sweep + PCIe hiding telemetry.

Enforces programmatic 0-bit greedy token-ID parity between Stock Offload and Lookahead Mode A!
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qwen4_lookahead.cuda_engine import (
    attach_cuda_offload_engine,
    defer_fp8_embedding_allocation,
    install_mmap_ple_embedding,
    prepare_mmap_ple_model_dir,
)

BENCH_PROMPTS = [
    ("code", "Write a thread-safe LRU cache with TTL expiration in Python using collections.OrderedDict and explain its time complexity."),
    ("math", "Prove that there are infinitely many primes congruent to 3 modulo 4, and illustrate each step clearly."),
    ("prose", "Explain why PCIe-offloaded Mixture-of-Experts decoding on 24GB NVIDIA GPUs is transfer-latency-bound rather than compute-bound."),
]


def load_qwen4_for_cuda_offload(model_id: str, device: str = "cuda:0", mmap_ple: bool = True):
    """Load official Qwen4-35B-A3B-FP8 keeping visual on disk, 20.5B PLE mmap'd (0 MB RAM),
    and non-expert backbone on GPU.

    During load, experts initially land on CPU so even a 24 GB L4 + 52 GiB RAM VM NEVER OOMs
    during model loading; `attach_cuda_offload_engine()` then pins experts in host RAM and
    allocates only the `K`-slot GPU cache!
    """
    import os
    from transformers import AutoModelForMultimodalLM, AutoTokenizer, FineGrainedFP8Config

    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    vram_gb = props.total_memory / (1024**3)
    print(f"[CUDA] {props.name} | VRAM={vram_gb:.1f} GiB | CC={cc[0]}.{cc[1]}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    orig_dir = Path(model_id)
    use_mmap = mmap_ple and orig_dir.is_dir() and (orig_dir / "model.safetensors.index.json").exists()
    use_direct_experts = use_mmap and cc >= (8, 9)
    load_src = (
        str(prepare_mmap_ple_model_dir(orig_dir, omit_experts=use_direct_experts))
        if use_mmap
        else model_id
    )
    if use_mmap:
        print(
            f"[CUDA] Using zero-RAM MmapShardedFP8Embedding (direct_experts={use_direct_experts}) via {load_src}",
            flush=True,
        )

    # Build surgical device_map: non-expert backbone on GPU (~4.5 GB!), visual on disk, experts on CPU!
    # NOTE: Use string "cuda:0" (not int 0), since transformers' `kernelize()` checks `device or model.device`.
    device_map = {
        "model.visual": "disk",
        "model.language_model.embed_tokens": "cuda:0",
        "model.language_model.hyper_connection_mixer": "cuda:0",
        "model.language_model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }
    for i in range(40):
        device_map[f"model.language_model.layers.{i}"] = "cuda:0"
        # Load full 256-expert banks directly on CPU so 24 GB L4 never OOMs during load!
        device_map[f"model.language_model.layers.{i}.mlp.experts"] = "cpu"
    device_map["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = "cpu"

    offload_dir = "./offload_cache_visual" if os.path.isdir("/content") else "/tmp/q4la_offload_visual"
    os.makedirs(offload_dir, exist_ok=True)
    load_kwargs = dict(
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map=device_map,
        offload_folder=offload_dir,
    )
    if cc < (8, 9):
        print("[CUDA] CC < 8.9 -> FineGrainedFP8Config(dequantize=True)", flush=True)
        load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)

    t0 = time.perf_counter()
    if use_mmap:
        with defer_fp8_embedding_allocation(defer_experts=use_direct_experts):
            model = AutoModelForMultimodalLM.from_pretrained(
                load_src, ignore_mismatched_sizes=True, **load_kwargs
            )
        mmap_emb = install_mmap_ple_embedding(model, orig_dir)
        print(
            f"[CUDA] Installed MmapShardedFP8Embedding ({mmap_emb.num_embeddings:,} x {mmap_emb.embedding_dim}, "
            f"scale={float(mmap_emb.weight_scale.item()):.6f})",
            flush=True,
        )
    else:
        model = AutoModelForMultimodalLM.from_pretrained(load_src, **load_kwargs)
    model._q4la_direct_safetensors_dir = str(orig_dir) if use_direct_experts else None
    gc.collect()
    model.eval()
    print(
        f"[CUDA] Loaded {model_id} in {time.perf_counter()-t0:.1f}s | "
        f"backbone GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return model, tokenizer, props.name, vram_gb, cc


@torch.no_grad()
def run_greedy_cuda(model, tokenizer, prompt_text: str, max_new_tokens: int = 128, device: str = "cuda:0") -> dict:
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    eos_raw = getattr(model.config.text_config, "eos_token_id", tokenizer.eos_token_id)
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [int(eos_raw)])

    inp = torch.tensor([ids], dtype=torch.long, device=device)
    torch.cuda.synchronize()
    t_pre0 = time.perf_counter()
    out = model(input_ids=inp, use_cache=True)
    past = out.past_key_values
    next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
    torch.cuda.synchronize()
    prefill_s = time.perf_counter() - t_pre0

    generated = [next_tok]
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if next_tok in eos_ids:
            break
        cur = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        generated.append(next_tok)
    torch.cuda.synchronize()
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


def _eval_one_config(
    model,
    tokenizer,
    tel,
    gpu_name: str,
    vram_gb: float,
    cc: tuple[int, int],
    resident_fraction: float,
    mode: str,
    tau: float,
    max_tokens: int,
    out_json: str | Path,
    parity_ref_map: dict[str, list[int]] | None = None,
    parity_ref_label: str | None = None,
) -> dict:
    enable_la = mode in ("lookahead", "fast-cache", "turbo")
    engine_mode = "fast-cache" if mode == "fast-cache" else ("turbo" if mode == "turbo" else "lossless")
    tel.reconfigure(
        resident_fraction=resident_fraction,
        mode=engine_mode,
        enable_lookahead=enable_la,
        tau=tau,
        enable_circuit_breaker=True,
    )
    torch.cuda.synchronize()
    steady_vram_gb = torch.cuda.memory_allocated() / (1024**3)
    print(
        f"[CUDA] Config ({mode}, res={resident_fraction}, tau={tau if enable_la else None}) | "
        f"pinned={getattr(tel, 'pinned_layers', None)}/40 | steady VRAM={steady_vram_gb:.2f} GiB",
        flush=True,
    )

    # Warmup 8 tokens so CUDA kernels / Triton JIT are compiled before timed benchmark
    _ = run_greedy_cuda(model, tokenizer, "Hello", max_new_tokens=8)
    # Reset caches identically after warmup so Stock and Lookahead start every timed run from the exact same cache!
    tel.reconfigure(
        resident_fraction=resident_fraction,
        mode=engine_mode,
        enable_lookahead=enable_la,
        tau=tau,
        enable_circuit_breaker=True,
    )
    torch.cuda.reset_peak_memory_stats()

    results = []
    tot_gen = 0
    tot_dec_s = 0.0
    for dom, p_txt in BENCH_PROMPTS:
        r = run_greedy_cuda(model, tokenizer, p_txt, max_new_tokens=max_tokens)
        r["domain"] = dom
        results.append(r)
        tot_gen += max(r["n_gen"] - 1, 0)
        tot_dec_s += r["decode_s"]
        print(
            f"[{mode}|res={resident_fraction}][{dom:5s}] {r['decode_tok_s']:6.3f} tok/s "
            f"({r['n_gen']}t in {r['decode_s']:.2f}s)",
            flush=True,
        )

    peak_vram_gb = torch.cuda.max_memory_allocated() / (1024**3)
    sustained_tps = round(tot_gen / max(tot_dec_s, 1e-6), 3)

    parity_ok = None
    parity_details = []
    if parity_ref_map is not None:
        parity_ok = True
        for r in results:
            rt = parity_ref_map[r["domain"]]
            n_cmp = min(len(r["token_ids"]), len(rt))
            diffs = sum(1 for a, b in zip(r["token_ids"][:n_cmp], rt[:n_cmp]) if a != b)
            same = (len(r["token_ids"]) == len(rt)) and (diffs == 0)
            parity_details.append({"domain": r["domain"], "exact_0bit": same, "diffs": diffs, "n_cmp": n_cmp})
            if not same:
                parity_ok = False

    out = {
        "gpu_name": gpu_name,
        "vram_total_gib": round(vram_gb, 2),
        "compute_capability": f"{cc[0]}.{cc[1]}",
        "mode": mode,
        "resident_fraction": resident_fraction,
        "tau": tau if enable_la else None,
        "pinned_layers": getattr(tel, "pinned_layers", None),
        "sustained_decode_tok_s": sustained_tps,
        "steady_vram_gib": round(steady_vram_gb, 3),
        "peak_vram_gib": round(peak_vram_gb, 3),
        "telemetry": tel.summary(),
        "parity_ref": parity_ref_label,
        "parity_0bit_all_pass": parity_ok,
        "parity_details": parity_details,
        "prompts": results,
    }
    out_p = Path(out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2))
    print(
        f"DONE {out_p.name}: sustained={sustained_tps:.3f} tok/s | peak_vram={peak_vram_gb:.2f} GiB | "
        f"parity={parity_ok} | tel={tel.summary()}",
        flush=True,
    )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", required=True, help="Local path or HF ID of Qwen4-35B-A3B-FP8")
    parser.add_argument("--weights-path", required=True, help="Path to 41.46 MB lookahead_routers.safetensors / dir")
    parser.add_argument("--resident-fraction", type=float, default=0.25)
    parser.add_argument("--mode", default="lookahead", choices=["stock_offload", "lookahead", "fast-cache", "turbo"])
    parser.add_argument("--tau", type=float, default=0.80)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--verify-parity-against", default=None)
    parser.add_argument("--out-json", default=None)
    parser.add_argument(
        "--sweep-out-dir",
        default=None,
        help="Single-load multi-residency sweep output directory (avoids reloading 35GB model per config)",
    )
    parser.add_argument(
        "--sweep-res",
        default="0.125,0.25",
        help="Comma-separated resident fractions for --sweep-out-dir",
    )
    parser.add_argument(
        "--sweep-taus",
        default="0.80,0.75",
        help="Comma-separated lookahead tau values for --sweep-out-dir",
    )
    parser.add_argument(
        "--sweep-include-fast-cache",
        action="store_true",
        help="Also run Mode B (fast-cache) timing in sweep",
    )
    args = parser.parse_args()

    model, tokenizer, gpu_name, vram_gb, cc = load_qwen4_for_cuda_offload(args.model_id)
    torch.cuda.reset_peak_memory_stats()

    if args.sweep_out_dir:
        res_list = [float(x) for x in args.sweep_res.split(",") if x.strip()]
        tau_list = [float(x) for x in args.sweep_taus.split(",") if x.strip()]
        tel = attach_cuda_offload_engine(
            model,
            resident_fraction=res_list[0],
            weights_path=args.weights_path,
            mode="lossless",
            tau=tau_list[0],
            enable_lookahead=False,
            enable_circuit_breaker=True,
            direct_safetensors_dir=getattr(model, "_q4la_direct_safetensors_dir", None),
        )
        out_dir = Path(args.sweep_out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        any_parity_fail = False
        for res in res_list:
            tag = str(res).replace(".", "")
            stock_p = out_dir / f"cuda_res{tag}_stock.json"
            stock_out = _eval_one_config(
                model, tokenizer, tel, gpu_name, vram_gb, cc,
                resident_fraction=res, mode="stock_offload", tau=tau_list[0],
                max_tokens=args.max_tokens, out_json=stock_p,
            )
            ref_map = {r["domain"]: r["token_ids"] for r in stock_out["prompts"]}
            for t_val in tau_list:
                t_tag = int(round(t_val * 100))
                la_p = out_dir / f"cuda_res{tag}_lookahead_t{t_tag}.json"
                la_out = _eval_one_config(
                    model, tokenizer, tel, gpu_name, vram_gb, cc,
                    resident_fraction=res, mode="lookahead", tau=t_val,
                    max_tokens=args.max_tokens, out_json=la_p,
                    parity_ref_map=ref_map, parity_ref_label=str(stock_p),
                )
                if not la_out["parity_0bit_all_pass"]:
                    any_parity_fail = True
            if args.sweep_include_fast_cache:
                fc_p = out_dir / f"cuda_res{tag}_fast_cache_t{int(round(tau_list[0]*100))}.json"
                _eval_one_config(
                    model, tokenizer, tel, gpu_name, vram_gb, cc,
                    resident_fraction=res, mode="fast-cache", tau=tau_list[0],
                    max_tokens=args.max_tokens, out_json=fc_p,
                    parity_ref_map=ref_map, parity_ref_label=str(stock_p),
                )
        if any_parity_fail:
            print("FATAL: 0-bit parity failed on a lossless lookahead config!", flush=True)
            sys.exit(2)
        print("SWEEP_ALL_DONE_0BIT_PASS", flush=True)
        return

    assert args.out_json, "--out-json is required when --sweep-out-dir is not set"
    enable_la = args.mode in ("lookahead", "fast-cache", "turbo")
    engine_mode = "fast-cache" if args.mode == "fast-cache" else ("turbo" if args.mode == "turbo" else "lossless")
    tel = attach_cuda_offload_engine(
        model,
        resident_fraction=args.resident_fraction,
        weights_path=args.weights_path if enable_la else None,
        mode=engine_mode,
        tau=args.tau,
        enable_lookahead=enable_la,
        enable_circuit_breaker=True,
        direct_safetensors_dir=getattr(model, "_q4la_direct_safetensors_dir", None),
    )
    ref_map = None
    if args.verify_parity_against:
        ref = json.loads(Path(args.verify_parity_against).read_text())
        ref_map = {r["domain"]: r["token_ids"] for r in ref["prompts"]}
    out = _eval_one_config(
        model, tokenizer, tel, gpu_name, vram_gb, cc,
        resident_fraction=args.resident_fraction, mode=args.mode, tau=args.tau,
        max_tokens=args.max_tokens, out_json=args.out_json,
        parity_ref_map=ref_map, parity_ref_label=args.verify_parity_against,
    )
    if args.verify_parity_against and args.mode == "lookahead" and not out["parity_0bit_all_pass"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
