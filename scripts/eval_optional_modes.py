#!/usr/bin/env python3
"""Single-load Batched Fast Quality Evaluation for Optional Modes (Fast-Cache Mode B & Concise-Think Mode C).

Loads Qwen4-35B-A3B-FP8 ONCE (native FP8 on Hopper/Blackwell CC>=8.9, or exact 28L-GPU/12L-CPU
BF16 with pure-CPU PLE on A100-80G CC 8.0), calibrates Mode B's 25% LFU resident mask strictly on
WikiText-2 `validation` (zero test leakage), evaluates WikiText-2 `test` PPL for BOTH `stock` and
`mode_b` up front (~2 min), and then runs left-padded batched greedy decoding (`B=16`, ~12x faster
than B=1 on CPU-offloaded BF16 layers!) across GSM8K, MATH-500, and HumanEval for:
  - `stock`:  Unmodified model (exact reference quality; Mode A is 0-bit identical to stock!)
  - `mode_b`: Exact low-weight cold-expert skipping under 25% LFU resident mask
              (`rw_norm < cold_skip_thresh`, `min_keep=6`, renormalized — matches `cuda_engine.py:902`)
  - `mode_c`: Independent per-sample `ConciseThinkController` (`max_think_tokens`, `soft_think_tokens`,
              adaptive loop stop + closing cue)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from qwen4_lookahead.concise_think import ConciseThinkConfig, ConciseThinkController
def _extract_gsm8k_number(text: str) -> str | None:
    # Strip <think>...</think> to evaluate ONLY the final user-visible answer!
    if "</think>" in text:
        text = text.split("</think>")[-1]
    boxed = re.findall(r"\\boxed\{([^}]+)\}", text)
    if boxed:
        text = boxed[-1]
    nums = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    if not nums:
        return None
    val = nums[-1].replace(",", "").strip()
    try:
        f = float(val)
        return str(int(f)) if abs(f - round(f)) < 1e-6 else f"{f:.4f}".rstrip("0").rstrip(".")
    except Exception:
        return val


def _extract_boxed(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + 7
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return re.sub(r"\s+", "", text[start:i])
                depth -= 1
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return re.sub(r"\s+", "", lines[-1]) if lines else ""


def _extract_python_code(text: str, entry_point: str) -> str:
    if "</think>" in text:
        text = text.split("</think>")[-1]
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    for blk in reversed(blocks):
        if f"def {entry_point}" in blk:
            return blk
    if blocks:
        return blocks[-1]
    return text


def _check_humaneval_solution(prompt_code: str, completion: str, test_code: str, entry_point: str) -> bool:
    code = _extract_python_code(completion, entry_point)
    # If completion already defines entry_point standalone, prepend imports from prompt_code; else append
    if f"def {entry_point}" in code:
        full_src = f"{prompt_code}\n{code}\n{test_code}\ncheck({entry_point})\n"
    else:
        full_src = f"{prompt_code}{code}\n{test_code}\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
        tf.write(full_src)
        tf.flush()
        try:
            r = subprocess.run([sys.executable, tf.name], capture_output=True, timeout=6)
            return r.returncode == 0
        except Exception:
            return False


@torch.no_grad()
def eval_ppl_wikitext(model, tokenizer, n_chunks: int = 8, seq_len: int = 512, device: str = "cuda:0") -> dict:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
    ids = tokenizer.encode(text, add_special_tokens=False)
    tot_nll = 0.0
    tot_tok = 0
    for c in range(n_chunks):
        chunk = ids[c * seq_len : (c + 1) * seq_len]
        if len(chunk) < 64:
            break
        inp = torch.tensor([chunk], dtype=torch.long, device=device)
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = inp[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
        tot_nll += float(loss.item())
        tot_tok += int(targets.numel())
    ppl = math.exp(tot_nll / max(tot_tok, 1))
    return {"ppl": round(ppl, 4), "tokens": tot_tok}
from scripts.extract_traces import load_qwen4_model, require_cuda


def _dequant_fp8_blockwise(weight: torch.Tensor, scale_inv: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Bit-exact block-wise FP8 -> BF16/FP16 dequantization matching transformers Fp8Dequantize._dequantize_one."""
    w_f32 = weight.to(torch.float32)
    rows, cols = w_f32.shape[-2:]
    sr, sc = scale_inv.shape[-2:]
    bm, bn = rows // sr, cols // sc
    s_f32 = (scale_inv.to(torch.float32) - 127.0).exp2() if scale_inv.dtype == torch.uint8 else scale_inv.to(torch.float32)
    q = w_f32.reshape(sr, bm, sc, bn)
    s = s_f32.reshape(sr, 1, sc, 1)
    return (q * s).to(out_dtype).reshape(rows, cols)


def _dequant_fp8_3d(weight: torch.Tensor, scale_inv: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Vectorized bit-exact block-wise FP8 -> BF16 dequantization for [M, R, C] batched experts."""
    M, rows, cols = weight.shape
    sr, sc = scale_inv.shape[-2:]
    bm, bn = rows // sr, cols // sc
    s_f32 = (scale_inv.to(torch.float32) - 127.0).exp2() if scale_inv.dtype == torch.uint8 else scale_inv.to(torch.float32)
    q = weight.to(torch.float32).reshape(M, sr, bm, sc, bn)
    s = s_f32.reshape(M, sr, 1, sc, 1)
    return (q * s).to(out_dtype).reshape(M, rows, cols)


def _experts_vectorized_bmm_forward(
    self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    """Zero-sync vectorized GPU batched-MM FP8->BF16 MoE forward (eliminates ~180 torch.where CUDA syncs/layer)."""
    N, H = hidden_states.shape
    K = top_k_index.shape[1]
    out_buf = torch.empty_like(hidden_states)
    w_gu_all = self.gate_up_proj if self.has_gate else self.up_proj
    s_gu_all = self.gate_up_proj_scale_inv if self.has_gate else self.up_proj_scale_inv
    w_dn_all = self.down_proj
    s_dn_all = self.down_proj_scale_inv
    chunk_n = 16  # M <= 128 -> peak FP32 dequant temp ~1.07 GB
    for i0 in range(0, N, chunk_n):
        i1 = min(i0 + chunk_n, N)
        nc = i1 - i0
        M = nc * K
        idx = top_k_index[i0:i1].reshape(-1)
        x = hidden_states[i0:i1, None, :].expand(nc, K, H).reshape(M, 1, H)
        w_gu = _dequant_fp8_3d(w_gu_all[idx], s_gu_all[idx], hidden_states.dtype)
        gu = torch.bmm(x, w_gu.transpose(1, 2)).squeeze(1)
        del w_gu
        act = self._apply_gate(gu) if self.has_gate else self.act_fn(gu)
        del gu
        w_dn = _dequant_fp8_3d(w_dn_all[idx], s_dn_all[idx], hidden_states.dtype)
        dn = torch.bmm(act.unsqueeze(1), w_dn.transpose(1, 2)).squeeze(1)
        del w_dn, act
        rw = top_k_weights[i0:i1].unsqueeze(-1).to(torch.float32)
        out_buf[i0:i1] = (dn.view(nc, K, H).to(torch.float32) * rw).sum(dim=1).to(hidden_states.dtype)
    return out_buf


def load_qwen4_a100_gpu_fp8(model_id: str):
    """Load ALL 40 layers of Qwen4-35B-A3B-FP8 directly onto A100-80G VRAM (~37 GiB) with on-the-fly GPU FP8->BF16 dequant.

    Avoids spilling 12 BF16 layers to CPU (which drops B=16 decode to ~2.8 tok/s), delivering ~50x speedup while
    preserving exact FineGrainedFP8 block-128 dequantization numerics. Only visual + second-block (0-indexed Layer 1) 20B PLE stay on CPU.
    """
    from accelerate.hooks import remove_hook_from_module
    from transformers import AutoModelForMultimodalLM, AutoTokenizer
    from transformers.integrations import finegrained_fp8 as ffp8
    from transformers.quantizers import quantizer_finegrained_fp8 as qfp8

    # Bypass sm_89 gate so weights remain FP8 on A100-80G (sm_80) and run bit-exact GPU dequant + BF16 GEMM.
    def _validate_allow_a100(self, *args, **kwargs):
        return

    def _experts_linear_dequant(self, input, weight, weight_scale_inv, activation_scale=None):
        if weight.element_size() > 1:
            return F.linear(input, weight, None)
        w_deq = _dequant_fp8_blockwise(weight, weight_scale_inv, input.dtype)
        return F.linear(input, w_deq, None)

    def _fp8_linear_dequant(self, input):
        if self.weight.element_size() > 1:
            return F.linear(input, self.weight, self.bias)
        w_deq = _dequant_fp8_blockwise(self.weight, self.weight_scale_inv, input.dtype)
        return F.linear(input, w_deq, self.bias)

    qfp8.FineGrainedFP8HfQuantizer.validate_environment = _validate_allow_a100
    ffp8.FP8Experts._deepgemm_disabled = True
    ffp8.FP8Experts.forward = _experts_vectorized_bmm_forward
    ffp8.FP8Experts.linear = _experts_linear_dequant
    ffp8.FP8Linear.forward = _fp8_linear_dequant
    # Force all FP8 expert dispatch modes (grouped_mm / batched_mm / deepgemm) to use zero-sync vectorized bmm forward
    for _k in list(ffp8.FP8ExpertsInterface._global_mapping.keys()):
        ffp8.FP8ExpertsInterface._global_mapping[_k] = _experts_vectorized_bmm_forward

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    device_map = {
        "model.visual": "cpu",
        "model.language_model.embed_tokens": "cuda:0",
        "model.language_model.hyper_connection_mixer": "cuda:0",
        "model.language_model.norm": "cuda:0",
        "lm_head": "cuda:0",
    }
    for i in range(40):
        device_map[f"model.language_model.layers.{i}"] = "cuda:0"
    device_map["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"] = "cpu"

    t0 = time.perf_counter()
    print(f"[LOAD-A100-FP8] Loading ALL 40 layers of {model_id} as GPU-resident FP8 (~57 GiB VRAM)...", flush=True)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        device_map=device_map,
        experts_implementation="eager",
    )
    model.eval()
    try:
        ple_emb = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        remove_hook_from_module(ple_emb, recurse=True)
        print("[LOAD-A100-FP8] Stripped accelerate hook from Layer-1 (ple_layer_ids=[2]) ngram_embedding (CPU-only lookup)", flush=True)
    except Exception:
        pass
    print(
        f"[LOAD-A100-FP8] Loaded in {time.perf_counter() - t0:.1f}s | GPU alloc={torch.cuda.memory_allocated()/1e9:.2f} GB "
        f"| reserved={torch.cuda.memory_reserved()/1e9:.2f} GB",
        flush=True,
    )
    return model, tokenizer


class ModeBSimulatedController:
    """Toggleable mathematically exact Mode B (Fast-Cache low-weight cold-expert skip) hook."""

    def __init__(
        self,
        model,
        resident_fraction: float = 0.25,
        cold_skip_thresh: float = 0.045,
        min_keep: int = 6,
    ):
        self.resident_fraction = resident_fraction
        self.cold_skip_thresh = cold_skip_thresh
        self.min_keep = min_keep
        self.enabled = False
        self.collect_lfu = True
        self.skipped_cold = 0
        self.total_routed = 0

        layers = model.model.language_model.layers
        self.num_layers = len(layers)
        self.num_experts = int(getattr(model.config.text_config, "num_experts", 256))
        self.k_res = max(8, int(round(self.resident_fraction * self.num_experts)))
        self.lfu_counts = [torch.zeros(self.num_experts, dtype=torch.long) for _ in range(self.num_layers)]
        self.resident_masks: list[torch.Tensor | None] = [None] * self.num_layers
        self._orig_forwards = []

        for l_idx, layer in enumerate(layers):
            mlp = getattr(layer, "mlp", None)
            gate = getattr(mlp, "gate", None) if mlp is not None else None
            if gate is None:
                continue
            orig_fwd = gate.forward
            self._orig_forwards.append((gate, orig_fwd))

            def _make_fwd(layer_i: int, _orig):
                def _wrapped(hidden_states):
                    out = _orig(hidden_states)
                    if not isinstance(out, tuple) or len(out) < 2:
                        return out
                    if len(out) == 3:
                        router_logits, rw, se = out
                    else:
                        router_logits = None
                        rw, se = out[0], out[1]

                    if self.collect_lfu:
                        flat_ids = se.detach().reshape(-1).to("cpu")
                        self.lfu_counts[layer_i].index_add_(
                            0, flat_ids, torch.ones_like(flat_ids, dtype=torch.long)
                        )

                    if self.enabled:
                        rmask = self.resident_masks[layer_i]
                        if rmask is None:
                            top_res = torch.topk(self.lfu_counts[layer_i], k=self.k_res).indices
                            rmask = torch.zeros(self.num_experts, dtype=torch.bool)
                            rmask[top_res] = True
                            self.resident_masks[layer_i] = rmask
                        rmask_dev = rmask.to(se.device)
                        is_resident = rmask_dev[se]  # [N, K]
                        rw_f = rw.float()
                        rw_norm = rw_f / rw_f.sum(dim=-1, keepdim=True).clamp_min(1e-8)
                        n_tok, k_top = rw_f.shape
                        self.total_routed += int(n_tok * k_top)
                        drop_cand = (~is_resident) & (rw_norm < self.cold_skip_thresh)
                        if drop_cand.any():
                            max_drop = max(0, k_top - self.min_keep)
                            if max_drop > 0:
                                score = torch.where(drop_cand, rw_norm, torch.full_like(rw_norm, 1e9))
                                order = torch.argsort(score, dim=-1)
                                keep = torch.ones_like(drop_cand)
                                row_idx = torch.arange(n_tok, device=rw.device)
                                for slot in range(max_drop):
                                    col = order[:, slot]
                                    valid = drop_cand[row_idx, col]
                                    keep[row_idx, col] = ~valid
                                skipped = int((~keep).sum().item())
                                if skipped > 0:
                                    self.skipped_cold += skipped
                                    rw_new = torch.where(keep, rw_f, torch.zeros_like(rw_f))
                                    denom = rw_new.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                                    orig_sum = rw_f.sum(dim=-1, keepdim=True)
                                    rw = (rw_new * (orig_sum / denom)).to(rw.dtype)
                    if len(out) == 3:
                        return (router_logits, rw, se)
                    return (rw, se)

                return _wrapped

            gate.forward = _make_fwd(l_idx, orig_fwd)

    def freeze_lfu_mask(self) -> None:
        self.collect_lfu = False
        for i in range(self.num_layers):
            top_res = torch.topk(self.lfu_counts[i], k=self.k_res).indices
            rmask = torch.zeros(self.num_experts, dtype=torch.bool)
            rmask[top_res] = True
            self.resident_masks[i] = rmask

    def reset_stats(self) -> None:
        self.skipped_cold = 0
        self.total_routed = 0


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    user_prompts: list[str],
    max_new_tokens: int = 640,
    concise_cfg: ConciseThinkConfig | None = None,
    device: str = "cuda:0",
    log_tag: str = "",
) -> list[dict]:
    """Left-padded batched greedy decoding with independent per-sample ConciseThinkController."""
    B = len(user_prompts)
    if B == 0:
        return []

    eos_raw = getattr(model.config.text_config, "eos_token_id", tokenizer.eos_token_id)
    eos_ids = set(eos_raw if isinstance(eos_raw, list) else [int(eos_raw)])
    pad_id = int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw)

    prompt_id_lists: list[list[int]] = []
    ctrls: list[ConciseThinkController | None] = []
    for p in user_prompts:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            add_generation_prompt=True,
            tokenize=True,
            reasoning_effort="high",
        )
        if not isinstance(ids, list):
            ids = ids["input_ids"] if isinstance(ids, dict) else list(ids)
        prompt_id_lists.append(ids)
        if concise_cfg is not None:
            c = ConciseThinkController(tokenizer, concise_cfg)
            c.observe_prompt(ids)
            ctrls.append(c)
        else:
            ctrls.append(None)

    max_p = max(len(x) for x in prompt_id_lists)
    inp = torch.full((B, max_p), pad_id, dtype=torch.long, device=device)
    amask = torch.zeros((B, max_p), dtype=torch.long, device=device)
    for b, ids in enumerate(prompt_id_lists):
        inp[b, max_p - len(ids) :] = torch.tensor(ids, dtype=torch.long, device=device)
        amask[b, max_p - len(ids) :] = 1

    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Prefill step
    out = model(input_ids=inp, attention_mask=amask, use_cache=True)
    past = out.past_key_values
    next_toks = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
    print(f"  [{log_tag}] prefill B={B} L={max_p} done in {time.perf_counter()-t0:.1f}s", flush=True)

    gen_ids: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    finish_time = [0.0] * B
    cur_toks = [pad_id] * B

    for b in range(B):
        tk = int(next_toks[b])
        if ctrls[b] is not None:
            tk = ctrls[b].override_next_token(tk)
        gen_ids[b].append(tk)
        cur_toks[b] = tk
        if tk in eos_ids:
            finished[b] = True
            finish_time[b] = time.perf_counter() - t0

    for step in range(1, max_new_tokens):
        if all(finished):
            break
        cur = torch.tensor(cur_toks, dtype=torch.long, device=device).unsqueeze(1)
        new_col = torch.tensor([0 if finished[b] else 1 for b in range(B)], dtype=torch.long, device=device).unsqueeze(1)
        amask = torch.cat([amask, new_col], dim=1)
        out = model(input_ids=cur, attention_mask=amask, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_toks = torch.argmax(out.logits[:, -1, :], dim=-1).tolist()
        now_dt = time.perf_counter() - t0
        for b in range(B):
            if finished[b]:
                cur_toks[b] = pad_id
                continue
            tk = int(next_toks[b])
            if ctrls[b] is not None:
                tk = ctrls[b].override_next_token(tk)
            gen_ids[b].append(tk)
            cur_toks[b] = tk
            if tk in eos_ids:
                finished[b] = True
                finish_time[b] = now_dt
        if (step + 1) % 32 == 0 or all(finished):
            n_done = sum(finished)
            tot_g = sum(len(x) for x in gen_ids)
            print(
                f"  [{log_tag}] step={step+1}/{max_new_tokens} done={n_done}/{B} tot_toks={tot_g} elapsed={now_dt:.1f}s ({tot_g/max(now_dt,1e-6):.2f} agg tok/s)",
                flush=True,
            )

    torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    results = []
    for b in range(B):
        e2e_s = finish_time[b] if finished[b] else total_s
        txt = tokenizer.decode(gen_ids[b], skip_special_tokens=False)
        results.append(
            {
                "text": txt,
                "n_tokens": len(gen_ids[b]),
                "e2e_s": round(e2e_s, 3),
                "batch_wall_s": round(total_s, 3),
                "finished_eos": finished[b],
                "think_info": ctrls[b].summary() if ctrls[b] is not None else None,
            }
        )
    del past, out
    torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="<MODEL_FP8_PATH>")
    ap.add_argument("--modes", default="stock,mode_b,mode_c")
    ap.add_argument("--resident-fraction", type=float, default=0.25)
    ap.add_argument("--cold-skip-thresh", type=float, default=0.045)
    ap.add_argument("--mode-b-min-keep", type=int, default=6)
    ap.add_argument("--max-think-tokens", type=int, default=256)
    ap.add_argument("--soft-think-tokens", type=int, default=128)
    ap.add_argument("--ppl-chunks", type=int, default=8)
    ap.add_argument("--ppl-seq-len", type=int, default=256)
    ap.add_argument("--n-gsm8k", type=int, default=16)
    ap.add_argument("--n-math", type=int, default=8)
    ap.add_argument("--n-humaneval", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=640)
    ap.add_argument("--out-dir", default="./out")
    args = ap.parse_args()

    from datasets import load_dataset

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    t_load0 = time.perf_counter()
    gpu_name, vram_gb, cc = require_cuda()
    if cc < (8, 9) and vram_gb >= 75:
        model, tokenizer = load_qwen4_a100_gpu_fp8(args.model_id)
    else:
        model, tokenizer = load_qwen4_model(args.model_id, vram_gb, cc)
    load_s = time.perf_counter() - t_load0
    print(f"[EVAL] Loaded {args.model_id} on {gpu_name} in {load_s:.1f}s", flush=True)

    gsm = load_dataset("openai/gsm8k", "main", split="test") if args.n_gsm8k > 0 else []
    math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test") if args.n_math > 0 else []
    he_ds = load_dataset("openai/openai_humaneval", split="test") if args.n_humaneval > 0 else []

    ctrl_b = ModeBSimulatedController(
        model,
        resident_fraction=args.resident_fraction,
        cold_skip_thresh=args.cold_skip_thresh,
        min_keep=args.mode_b_min_keep,
    )

    # 1. Calibrate Mode B 25% LFU resident masks strictly on WikiText-2 VALIDATION split (ZERO test leakage!)
    if "mode_b" in modes:
        wt_val = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
        val_text = "\n\n".join(x["text"] for x in wt_val if x["text"].strip())
        val_ids = tokenizer.encode(val_text, add_special_tokens=False)
        ctrl_b.enabled = False
        ctrl_b.collect_lfu = True
        with torch.no_grad():
            for c in range(8):
                chunk = val_ids[c * 256 : (c + 1) * 256]
                if len(chunk) < 64:
                    break
                inp = torch.tensor([chunk], dtype=torch.long, device="cuda:0")
                _ = model(input_ids=inp, use_cache=False)
        ctrl_b.freeze_lfu_mask()
        print("[EVAL] Calibrated & froze Mode B 25% LFU masks on WikiText-2 validation (2,048 toks, zero test overlap).", flush=True)

    # 2. Evaluate WikiText-2 TEST PPL for BOTH stock and mode_b UP FRONT (~2 min!) and sync immediately!
    ppl_results: dict = {}
    for pm in ("stock", "mode_b"):
        if pm not in modes:
            continue
        ctrl_b.reset_stats()
        ctrl_b.collect_lfu = False
        ctrl_b.enabled = pm == "mode_b"
        pr = eval_ppl_wikitext(model, tokenizer, n_chunks=args.ppl_chunks, seq_len=args.ppl_seq_len)
        pr["mode_b_skipped_cold"] = ctrl_b.skipped_cold
        pr["mode_b_total_routed"] = ctrl_b.total_routed
        if pm == "mode_b":
            assert ctrl_b.skipped_cold > 0, "FATAL: Mode B skipped 0 cold experts during PPL!"
            pr["skip_fraction"] = round(ctrl_b.skipped_cold / max(ctrl_b.total_routed, 1), 4)
        ppl_results[pm] = pr
        print(f"[PPL {pm}] {pr}", flush=True)

    if "stock" in ppl_results and "mode_b" in ppl_results:
        delta_pct = 100.0 * (ppl_results["mode_b"]["ppl"] - ppl_results["stock"]["ppl"]) / ppl_results["stock"]["ppl"]
        ppl_results["mode_b_ppl_delta_pct"] = round(delta_pct, 4)
        print(f"[PPL DELTA] mode_b vs stock: {delta_pct:+.3f}%", flush=True)

    ppl_path = out_dir / "optional_modes_ppl.json"
    ppl_path.write_text(json.dumps(ppl_results, indent=2))
    # Prepare unified benchmark tasks so we pack into clean B=args.batch_size batches!
    tasks: list[dict] = []
    for i in range(min(args.n_gsm8k, len(gsm))):
        row = gsm[i]
        tasks.append({
            "bench": "gsm8k",
            "idx": i,
            "prompt": f"Solve this math problem step by step and put your final numerical answer in \\boxed{{}}.\n\n{row['question']}",
            "gold": _extract_gsm8k_number(row["answer"].split("####")[-1]),
        })
    for i in range(min(args.n_math, len(math_ds))):
        row = math_ds[i]
        tasks.append({
            "bench": "math500",
            "idx": i,
            "prompt": f"Solve the following math problem and enclose your final answer in \\boxed{{}}.\n\n{row['problem']}",
            "gold": re.sub(r"\s+", "", str(row["answer"])),
        })
    for i in range(min(args.n_humaneval, len(he_ds))):
        row = he_ds[i]
        tasks.append({
            "bench": "humaneval",
            "idx": i,
            "prompt": f"Complete the following Python function. Return only valid Python code in a ```python``` block.\n\n```python\n{row['prompt']}\n```",
            "raw_prompt": row["prompt"],
            "test": row["test"],
            "entry_point": row["entry_point"],
        })

    all_reports: dict = {}
    for mode in modes:
        print(f"\n================ OPTIONAL MODE EVAL: {mode} (N={len(tasks)}, B={args.batch_size}) ================", flush=True)
        ctrl_b.reset_stats()
        ctrl_b.collect_lfu = False
        ctrl_b.enabled = mode == "mode_b"
        concise_cfg = (
            ConciseThinkConfig(
                max_think_tokens=args.max_think_tokens,
                soft_think_tokens=args.soft_think_tokens,
                enable_adaptive_loop_stop=True,
            )
            if mode == "mode_c"
            else None
        )

        gens: list[dict] = []
        for s_idx in range(0, len(tasks), args.batch_size):
            chunk = tasks[s_idx : s_idx + args.batch_size]
            b_gens = generate_batch(
                model,
                tokenizer,
                [t["prompt"] for t in chunk],
                max_new_tokens=args.max_new_tokens,
                concise_cfg=concise_cfg,
                log_tag=f"{mode} b{s_idx//args.batch_size + 1}",
            )
            gens.extend(b_gens)

        rep: dict = {
            "gpu_name": gpu_name,
            "mode": mode,
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "resident_fraction": args.resident_fraction,
            "cold_skip_thresh": args.cold_skip_thresh if mode == "mode_b" else None,
            "mode_b_min_keep": args.mode_b_min_keep if mode == "mode_b" else None,
            "max_think_tokens": args.max_think_tokens if mode == "mode_c" else None,
            "soft_think_tokens": args.soft_think_tokens if mode == "mode_c" else None,
            "wikitext2_ppl": ppl_results.get(mode),
            "mode_b_skipped_cold_gen": ctrl_b.skipped_cold,
            "mode_b_total_routed_gen": ctrl_b.total_routed,
        }

        for bname in ("gsm8k", "math500", "humaneval"):
            rows = [(t, g) for t, g in zip(tasks, gens) if t["bench"] == bname]
            if not rows:
                continue
            ok_cnt, tot_tok, tot_s, eos_cnt = 0, 0, 0.0, 0
            for t, g in rows:
                if bname == "gsm8k":
                    pred = _extract_gsm8k_number(g["text"])
                    ok = (pred == t["gold"]) and (t["gold"] is not None)
                elif bname == "math500":
                    pred = _extract_boxed(g["text"])
                    ok = pred == t["gold"]
                else:
                    ok = _check_humaneval_solution(t["raw_prompt"], g["text"], t["test"], t["entry_point"])
                ok_cnt += int(ok)
                tot_tok += g["n_tokens"]
                tot_s += g["e2e_s"]
                eos_cnt += int(g["finished_eos"])
            n = len(rows)
            rep[bname] = {
                "n": n,
                "correct": ok_cnt,
                "score": round(ok_cnt / max(n, 1), 4),
                "finished_eos": eos_cnt,
                "avg_tokens": round(tot_tok / max(n, 1), 1),
                "avg_e2e_s": round(tot_s / max(n, 1), 2),
            }
            print(f"[{mode}] {bname}: {rep[bname]}", flush=True)

        out_p = out_dir / f"optional_modes_{mode}.json"
        out_p.write_text(json.dumps(rep, indent=2))
        all_reports[mode] = rep
    sum_p = out_dir / "optional_modes_summary.json"
    sum_p.write_text(json.dumps({"ppl": ppl_results, "modes": all_reports}, indent=2))
    print("\n=== OPTIONAL MODES QUALITY EVAL COMPLETE ===")
    print(json.dumps({"ppl": ppl_results, "modes": all_reports}, indent=2), flush=True)


if __name__ == "__main__":
    main()
