"""Unified CLI for Qwen4-Lookahead across Apple Silicon (MLX/oMLX) and NVIDIA CUDA backends.

Switchable runtime modes (default: `lossless` — 0-bit identical outputs):
  - `lossless`      (Mode A): Staging-only cross-layer MoE prefetch + 64-step OOD circuit breaker.
  - `fast-cache`    (Mode B): Cache-aware low-weight cold-expert skip (renormalized top-k).
  - `concise-think` (Mode C): Configurable `<think>...</think>` token budget + adaptive loop early-stop.
  - `turbo`         (A+B+C):  Combined Mode A + Mode B + Mode C for maximum E2E time-to-answer speedup.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

from .concise_think import ConciseThinkConfig, ConciseThinkController

WEIGHTS_SHA256_V1 = "259b1908850438febe2de1f8d247674cb6c7773fcabc9733a9ced3776ce373b6"
WEIGHTS_SHA256_49K_ABLATION = "1821690c281a5e140d915896370801d303219bed652238f32131d9c4b22c48bc"


def _resolve_weights_path(weights_arg: str) -> str:
    """Resolve local path or download from a GitHub Release HTTPS URL into ~/.cache/qwen4-lookahead."""
    if not weights_arg.startswith(("http://", "https://")):
        return weights_arg
    cache_dir = Path.home() / ".cache" / "qwen4-lookahead"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dst = cache_dir / "lookahead_routers.safetensors"
    if not dst.exists():
        print(f"[qwen4-lookahead] Downloading weights from {weights_arg} -> {dst}", file=sys.stderr)
        tmp = dst.with_suffix(".tmp")
        urllib.request.urlretrieve(weights_arg, tmp)
        tmp.replace(dst)
    digest = hashlib.sha256(dst.read_bytes()).hexdigest()
    print(f"[qwen4-lookahead] Weights ready: {dst} (SHA-256: {digest[:16]}...)", file=sys.stderr)
    return str(dst)


def _run_mlx(args: argparse.Namespace) -> None:
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from omlx.engine.vlm import _force_qwen4_exp_sanitize_on_load
    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    from omlx.patches.mlx_vlm_qwen4_exp_compat.chat import install_segment_chat
    from omlx.patches.moe_expert_offload import (
        apply_moe_expert_offload,
        materialize_offload_state,
        moe_offload_stats,
    )
    from mlx_vlm import load as vlm_load

    from .omlx_patch import attach_qwen4_lookahead, enable_no_slow_overlap_control

    if args.mtp:
        from omlx.patches.mlx_lm_mtp import apply_mlx_lm_mtp_patch, set_mtp_active, set_mtp_depth

        set_mtp_active(True)
        set_mtp_depth(args.mtp_depth, fixed=args.mtp_fixed)
        assert apply_mlx_lm_mtp_patch(), "Failed to apply oMLX Lightning MTP patch"

    apply_mlx_vlm_qwen4_exp_compat_patch()
    configure_qwen4_exp_runtime(args.model, mode="mmap", mtp_enabled=args.mtp)
    with _force_qwen4_exp_sanitize_on_load(Path(args.model)):
        model, processor = vlm_load(args.model, lazy=True, trust_remote_code=True)
    install_segment_chat(processor)
    apply_moe_expert_offload(model, args.model, resident_fraction=args.resident_fraction, mtp_resident=args.mtp)
    materialize_offload_state(model)
    mx.eval(model.parameters())

    tel = None
    if args.mode == "fast-cache":
        print(
            "[qwen4-lookahead] Note: Mode B (`fast-cache`) cold-expert skipping is implemented on the CUDA backend; "
            "falling back to Mode A (`lossless`) on MLX.",
            file=sys.stderr,
        )
    if args.mode in ("lossless", "fast-cache", "turbo"):
        tel = attach_qwen4_lookahead(
            model,
            args.weights,
            tau=args.tau,
            enable_f_nocache=args.f_nocache,
            enable_circuit_breaker=not args.disable_cb,
        )
    else:
        enable_no_slow_overlap_control(model, enable_f_nocache=args.f_nocache)

    tokenizer = getattr(processor, "tokenizer", processor)
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    ctrl = None
    if args.mode in ("concise-think", "turbo"):
        ctrl = ConciseThinkController(
            tokenizer,
            ConciseThinkConfig(
                max_think_tokens=args.max_think_tokens,
                soft_think_tokens=args.soft_think_tokens,
            ),
        )
        ctrl.observe_prompt(ids)

    eos_raw = getattr(tokenizer, "eos_token_ids", None) or getattr(tokenizer, "eos_token_id", None)
    eos_ids = set(eos_raw if isinstance(eos_raw, (list, tuple, set)) else ([int(eos_raw)] if eos_raw is not None else []))

    if args.mtp and ctrl is None:
        from mlx_lm.generate import BatchGenerator
        from omlx.models.vlm import VLMModelAdapter

        adapter = VLMModelAdapter(model)
        bg = BatchGenerator(adapter, stop_tokens=eos_ids, sampler=lambda x: mx.argmax(x, axis=-1), prefill_step_size=2048)
        bg.insert([ids], [args.max_tokens])
        gen = []
        t0 = time.perf_counter()
        t_dec0 = None
        while True:
            p_r, g_r = bg.next()
            if not p_r and not g_r:
                break
            for r in g_r:
                gen.append(int(r.token))
                if t_dec0 is None:
                    t_dec0 = time.perf_counter()
        try:
            bg.close()
        except Exception:
            pass
        t_dec0 = t_dec0 or t0
    else:
        lm = getattr(model, "language_model", model)
        cache = make_prompt_cache(lm)
        t0 = time.perf_counter()
        out = lm(mx.array([ids], dtype=mx.int32), cache=cache)
        logits = out.logits if hasattr(out, "logits") else out
        tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
        if ctrl is not None:
            tok = ctrl.override_next_token(tok)
        gen = [tok]
        t_dec0 = time.perf_counter()

        for _ in range(args.max_tokens - 1):
            if tok in eos_ids:
                break
            out = lm(mx.array([[tok]], dtype=mx.int32), cache=cache)
            logits = out.logits if hasattr(out, "logits") else out
            tok = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            if ctrl is not None:
                tok = ctrl.override_next_token(tok)
            gen.append(tok)

    if tel is not None:
        tel.drain_pending()
    t_end = time.perf_counter()

    text = tokenizer.decode(gen, skip_special_tokens=False)
    print(text)
    print(
        json.dumps(
            {
                "backend": "mlx",
                "mode": args.mode,
                "tokens": len(gen),
                "prefill_s": round(t_dec0 - t0, 3),
                "decode_s": round(t_end - t_dec0, 3),
                "decode_tok_s": round(max(len(gen) - 1, 1) / max(t_end - t_dec0, 1e-6), 3),
                "offload_stats": moe_offload_stats(model),
                "lookahead": tel.summary() if tel is not None else None,
                "concise_think": ctrl.summary() if ctrl is not None else None,
            },
            indent=2,
        ),
        file=sys.stderr,
    )


def _run_cuda(args: argparse.Namespace) -> None:
    import torch
    from .cuda_engine import (
        attach_cuda_offload_engine,
        defer_fp8_embedding_allocation,
        install_mmap_ple_embedding,
        prepare_mmap_ple_model_dir,
    )

    from transformers import AutoModelForMultimodalLM, AutoTokenizer, FineGrainedFP8Config

    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    orig_dir = Path(args.model)
    use_mmap = orig_dir.is_dir() and (orig_dir / "model.safetensors.index.json").exists()
    use_direct_experts = use_mmap and cc >= (8, 9)
    load_src = (
        str(prepare_mmap_ple_model_dir(orig_dir, omit_experts=use_direct_experts))
        if use_mmap
        else args.model
    )
    offload_dir = str(Path.home() / ".cache" / "qwen4-lookahead" / "offload_visual")
    os.makedirs(offload_dir, exist_ok=True)
    device_map = {
        "model.visual": "disk",
        "model.language_model.embed_tokens": "cuda:0",
        "model.language_model.hyper_connection_mixer": "cuda:0",
        "model.language_model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }
    for i in range(40):
        device_map[f"model.language_model.layers.{i}"] = "cuda:0"
        device_map[f"model.language_model.layers.{i}.mlp.experts"] = "cpu"
    device_map["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = "cpu"
    load_kwargs = dict(
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map=device_map,
        offload_folder=offload_dir,
    )
    if cc < (8, 9):
        load_kwargs["quantization_config"] = FineGrainedFP8Config(dequantize=True)
    if use_mmap:
        with defer_fp8_embedding_allocation(defer_experts=use_direct_experts):
            model = AutoModelForMultimodalLM.from_pretrained(
                load_src, ignore_mismatched_sizes=True, **load_kwargs
            ).eval()
        install_mmap_ple_embedding(model, orig_dir)
    else:
        model = AutoModelForMultimodalLM.from_pretrained(load_src, **load_kwargs).eval()

    enable_la = args.mode in ("lossless", "turbo")
    engine_mode = "fast-cache" if args.mode == "fast-cache" else ("turbo" if args.mode == "turbo" else "lossless")
    tel = attach_cuda_offload_engine(
        model,
        resident_fraction=args.resident_fraction,
        weights_path=args.weights if enable_la else None,
        mode=engine_mode,
        tau=args.tau,
        enable_lookahead=enable_la,
        enable_circuit_breaker=not args.disable_cb,
        cold_skip_thresh=args.cold_skip_thresh,
        direct_safetensors_dir=str(orig_dir) if use_direct_experts else None,
    )

    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        add_generation_prompt=True,
        tokenize=True,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)

    ctrl = None
    if args.mode in ("concise-think", "turbo"):
        ctrl = ConciseThinkController(
            tokenizer,
            ConciseThinkConfig(
                max_think_tokens=args.max_think_tokens,
                soft_think_tokens=args.soft_think_tokens,
            ),
        )
        ctrl.observe_prompt(ids)

    eos_raw = getattr(model.config.text_config, "eos_token_id", tokenizer.eos_token_id)
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [int(eos_raw)])

    with torch.no_grad():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model(input_ids=torch.tensor([ids], dtype=torch.long, device="cuda:0"), use_cache=True)
        past = out.past_key_values
        tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
        if ctrl is not None:
            tok = ctrl.override_next_token(tok)
        gen = [tok]
        torch.cuda.synchronize()
        t_dec0 = time.perf_counter()
        for _ in range(args.max_tokens - 1):
            if tok in eos_ids:
                break
            out = model(
                input_ids=torch.tensor([[tok]], dtype=torch.long, device="cuda:0"),
                past_key_values=past,
                use_cache=True,
            )
            past = out.past_key_values
            tok = int(torch.argmax(out.logits[:, -1, :], dim=-1).item())
            if ctrl is not None:
                tok = ctrl.override_next_token(tok)
            gen.append(tok)
        torch.cuda.synchronize()
        t_end = time.perf_counter()

    print(tokenizer.decode(gen, skip_special_tokens=False))
    print(
        json.dumps(
            {
                "backend": "cuda",
                "gpu": props.name,
                "mode": args.mode,
                "tokens": len(gen),
                "prefill_s": round(t_dec0 - t0, 3),
                "decode_s": round(t_end - t_dec0, 3),
                "decode_tok_s": round(max(len(gen) - 1, 1) / max(t_end - t_dec0, 1e-6), 3),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                "telemetry": tel.summary(),
                "concise_think": ctrl.summary() if ctrl is not None else None,
            },
            indent=2,
        ),
        file=sys.stderr,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="qwen4-lookahead",
        description="Qwen4-Lookahead: Cross-layer MoE expert lookahead prefetch & offloading suite.",
    )
    parser.add_argument("--backend", choices=["mlx", "cuda"], default="mlx" if sys.platform == "darwin" else "cuda")
    parser.add_argument("--model", required=True, help="Local path or HF repo ID for Qwen4-35B-A3B")
    parser.add_argument(
        "--weights",
        required=True,
        help="Local path or GitHub Release HTTPS URL to lookahead_routers.safetensors (41.46 MB)",
    )
    parser.add_argument(
        "--mode",
        choices=["lossless", "fast-cache", "concise-think", "turbo"],
        default="lossless",
        help="Runtime mode (default: lossless = 0-bit identical Mode A; fast-cache/concise-think/turbo are Experimental)",
    )
    parser.add_argument("--resident-fraction", type=float, default=0.125)
    parser.add_argument("--tau", type=float, default=0.75)
    parser.add_argument("--mtp", action="store_true", help="Enable Qwen4 native Lightning MTP + Batched Union Lookahead (MLX)")
    parser.add_argument("--mtp-depth", type=int, default=2)
    parser.add_argument("--mtp-fixed", action="store_true", default=True)
    parser.add_argument("--f-nocache", action="store_true", default=True)
    parser.add_argument("--no-f-nocache", dest="f_nocache", action="store_false")
    parser.add_argument("--disable-cb", action="store_true")
    parser.add_argument("--cold-skip-thresh", type=float, default=0.045)
    parser.add_argument("--max-think-tokens", type=int, default=384)
    parser.add_argument("--soft-think-tokens", type=int, default=160)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args(argv)
    args.weights = _resolve_weights_path(args.weights)

    if args.backend == "mlx":
        _run_mlx(args)
    else:
        _run_cuda(args)


if __name__ == "__main__":
    main()
