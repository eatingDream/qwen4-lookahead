# Why Zero-Order MoE Prefetch Fails on Qwen4-35B-A3B, and a 41.46 MB Predictor That Fixes It

> Published X Article (live canonical source, synced 2026-12-05): https://x.com/eating_dream/status/2129039358066135070

## 1. The Offloading I/O Wall on Qwen4-35B-A3B

Qwen/Qwen4-35B-A3B packs 40 MoE layers (256 routed experts per layer, Top-8 active), a second-block (0-indexed Layer 1) 20.48B n-gram Per-Layer Embedding (PLE) table, and a native Multi-Token Prediction (MTP) head. On consumer hardware—a 16 GB Apple Silicon laptop (~7.1 GB physical memory, cold experts on NVMe) or an 8–24 GB NVIDIA GPU (cold experts in pinned host RAM)—offloading runtimes typically keep only 12.5% of experts resident on-device.

At 12.5% residency (32 of 256 experts per layer), each decoded token triggers roughly 2.3–2.7 cold expert misses per layer (~92–110 NVMe/PCIe transfers per token; 2.30 decode / 2.73 overall in oMLX 12.5%). To hide that latency behind compute, existing engines rely on zero-order cross-layer lookahead: multiplying Layer L-1's collapsed hidden state by Layer L's frozen router weights (W(router, L) · x(L−1)) to guess the next layer's experts.

On Qwen4-35B-A3B, that assumption breaks down:

- **SGLang Day-0 PR #55182** (L4, K=32, pure pinned-RAM NVFP4 Marlin, CUDA Graph on): once Qwen4's nested layer lookup is restored, native zero-order precopy drops throughput from 24.42 to 22.17 tok/s (-9.2%), with 44.01% precision and 106,096 wasted PCIe transfers (vs. 83,379 used).
- **Strata v0.2.26/27** (L4, K37, 6.6–8.5 GiB VRAM): zero-order top-10 precision sits at 32.3%, yielding a 50.4% hit-to-copy ratio and 34,779 staging-slot stalls.
- **Offline locked greedy decode** (3,072 tokens): zero-order Top-8 recall drops to 17.8% at Layer 1 and 42.0% at Layer 2, with zero-order precision at 31.3% in offline 12.5% simulation, 32.3% on Strata K37, and 44.0% on SGLang K=32.

## 2. Likely Architectural Root Cause: 4-Stream HyperConnections and Second-Block (Layer 1) PLE

In standard single-stream MoE Transformers, residual activations change gradually across adjacent layers, so zero-order projection retains usable signal. Qwen4-35B-A3B alters this in two places:

1. **4-Stream HyperConnections (hc = 4, width 8192).** Each decoder layer maintains four parallel residual streams (4 × 2048). Before each attention and MoE block, dynamic mixing weights collapse those four streams into a 2048-d branch input while separately carrying forward the full 8192-d multi-stream state. Because Layer L's router input is synthesized from all four streams using Layer L's own mixing weights, projecting only Layer L-1's collapsed 2048-d vector omits the remaining cross-stream routing state.
2. **Second-Block (0-Indexed Layer 1) 20.48B Hashed N-Gram PLE.** At the second decoder block (0-indexed Layer 1; ple_layer_ids=[2] 1-based), lexical embeddings are gated and convolved across all four HyperConnection streams. Zero-order lookahead from Layer 0 misses this multi-stream injection entirely and continues to dip to 33.7–44.7% recall across periodic mid-network layers (0-indexed Layers 6, 14–15, 18–19, 22, 24, and 26–27).

## 3. Method: Frozen Router Prior, Rank-64 Residual, and Bit-Exact Isolation

Right after Layer L-1's router finishes—while Layer L-1's cold experts are still transferring—I assemble an 8,448-d normalized feature vector: per-stream RMSNorm over all four HyperConnection streams (8192-d) concatenated with LayerNorm over Layer L-1's router logits (256-d). Rather than re-learning Layer L's 256-way router from scratch, I anchor on the frozen ground-truth router weight W(router, L) scaled by a learned scalar α(L) and model only the cross-layer residual through a rank-64 bottleneck:

Across all 39 predicted layers (L = 1..39), the predictor totals 21.74M parameters—41.46 MB in FP16. No backpropagation through the base model is required: 4-fold document-disjoint closed-form Ridge regression followed by exact rank-64 truncated SVD fits all 39 layers in under 90 seconds on a single GPU.

Because borderline rank-7/8 guesses drive most wasted transfers, each Top-8 candidate is scored by its margin above the Top-8/9 midpoint and mapped via an out-of-fold 2-parameter Platt calibrator. At inference time, sigmoid evaluation is eliminated through exact threshold inversion, prefetching only missing experts whose margin clears the calibrated threshold τ.

Default execution (Mode A) enforces two runtime invariants:

- **Staging-only isolation (0-bit exactness).** Speculative fetches land exclusively in separate staging buffers. They never evict resident cache slots, alter LFU counters, or touch native router logits. Unused prefetches are cancelled or discarded, keeping greedy token outputs bit-for-bit identical to unmodified runs.
- **Rolling 64-step OOD circuit breaker.** The runtime tracks live prefetch precision over the preceding 64 decode steps (after a warm-up of 8 steps and 128 issued prefetches). If precision drops below 65%, τ escalates by +0.08; persistent degradation triggers a 64-step bypass before probing cautiously for recovery (≥75%).

## 4. Scaling from 49K to 244K Tokens and Held-Out Generalization

Holding the 41.46 MB architecture fixed, I scaled document-disjoint training data from 49K teacher-forced tokens to 244K tokens across code, tool-calling, math, EN/ZH prose, DE/FR multilingual text, 4K long-context code, and 6,144 authentic live greedy-decode tokens:

- Adding 6,144 autoregressive decode tokens shrinks the teacher-forced vs. live-decode gap from 2.80 pt (49K) to **0.12 pt** (244K: 77.03% vs. 76.91%).
- One-shot sealed live-decode Recall@8 rises from 59.49% (zero-order) to **76.91%** (+17.42 pt vs. zero-order, +3.40 pt vs. 49K), reaching **91.28%** cold-miss precision at τ = 0.80 under 12.5% residency.
- Across three small held-out OOD diagnostic splits (unseen JA/RU Wikipedia, 4 docs; repo-disjoint 4K code, 2 docs / 8,192 tokens; synthetic structured JSON, 4 docs), 244K improves Recall@8 by **+2.13 to +2.61 pt** over 49K with **zero** circuit-breaker false trips at τ = 0.70. The 244K training mix already includes German/French text and 4K code, so I read these as held-out documents, not true distribution shift.
- Transferring the FP8-trained 244K weights directly to 4-bit Apple Silicon hardware incurs less than 0.5 pt precision drift (**91.64%** live precision at τ = 0.80).

## 5. Evaluation Across Four Production Offloading Runtimes

The same 41.46 MB FP16 predictor architecture (identical 234-tensor format; shipping the 244K checkpoint as default alongside the 49K ablation archive used in initial M1 Pro throughput runs) was integrated into four backends. All CUDA runs were measured on a single cloud NVIDIA L4 (22.5 GiB VRAM, 300 GB/s GDDR6, PCIe Gen4) without an MTP draft head; absolute speeds reflect L4's 300 GB/s bandwidth ceiling, with hardware, weights, and prompts held strictly identical across arms.

- **SGLang PR #55182 (L4, K=32, pure pinned-RAM NVFP4 Marlin, CUDA Graph on):** Fixing Qwen4's nested layer-tree discovery exposes native zero-order precopy's -9.2% regression (24.42 → 22.17 tok/s, 44.01% precision). Capturing the 4-stream tensor into a static CUDA-Graph-safe GPU buffer and adding the 244K residual reaches **26.67 tok/s** (ungated, +9.2% vs. off, +20.3% vs. native, non-overlapping 3-round ranges) while cutting wasted PCIe transfers by **40.4%**.
- **Strata v0.2.26/27 (L4, K37, 6.6–8.5 GiB VRAM, pure-RAM UD-Q4_K_M):** Strata's asynchronous lookahead thread runs on an ~8.2 ms per-window budget. Evaluating the 64×8448 projection on CPU AVX-2 took 78.89 ms/window (74.4% late); running it on the primary CUDA stream serialized doorbell publication (~3.8 tok/s penalty). Quantizing U(L) per-row to INT8 alongside BF16 V(L) (21.33 MiB total VRAM) and launching on an async CUDA side-stream forked *after* doorbell publication brings windows back to 8.00–8.19 ms (<0.1% late, 0 µs doorbell delay). On K37, gated lookahead reaches **51.46 tok/s** (+5.5% vs. unmodified stock 48.79, +3.4% vs. native 49.77, both with non-overlapping 3-round ranges; +1.6% vs. ForesightSwap off at 50.65), lifting swap hit-to-copy from 50.4% to **88.1%** with **30.0% fewer PCIe copies** and **306/306** byte-exact swap verification.
- **Apple Silicon M1 Pro 16 GB (oMLX 4-bit, 12.5% + F_NOCACHE, ~7.1 GB physical RAM):** With F_NOCACHE enabled across all arms, disabling oMLX's default overlap lifts stock 4.98 to 5.85 tok/s (+17.5% control), and pre-fusing the Metal probe (0.049–0.050 ms/layer) lifts T=1 decode further to **6.43 tok/s** (+10.0% vs. single-variable control 5.85, +29.3% vs. stock 4.98) and native Lightning MTP K=2 to **6.91 tok/s** (+12.6% vs. MTP control 6.14, +14.5% vs. stock MTP 6.03, +38.8% vs. stock T=1; τ = 0.75) with the 49K checkpoint, passing 384/384 bit-exact checks. In a separate paired 49K-vs-244K session on the same M1 Pro (5.20 tok/s in-session control), the default 244K checkpoint at τ = 0.70 reaches **5.49 tok/s** (+5.6% vs. control, **+4.2%** vs. 49K at τ = 0.80, 5.27 tok/s); at τ = 0.80 it trades throughput (5.16 tok/s) for precision. Live precision/recall for 244K is **91.6% P / 35.8% R** (τ = 0.80) or **88.1% P / 40.9% R** (τ = 0.70) at T=1, and **88.9% P / 42.0% R** (τ = 0.70) under MTP K=2.
- **Standalone PyTorch/CUDA (L4, 12.5% residency):** Double-buffered async H2D improves decode from 2.84 to **3.02 tok/s (+6.1%)** with 384/384 bit-exact parity.

One practical takeaway: optimal gating tracks transfer cost directly. When experts are tiny (~0.6 MB NVFP4 over PCIe Gen4 in SGLang K=32), ungated top-3 maximizes throughput; on slower NVMe (oMLX) or slot-constrained Q4_K_M staging (Strata K37), calibrated margin gating (τ = 0.70–0.80) wins.

## 6. Operating Boundaries: When Not to Enable Lookahead

Speculative prefetching only pays off when cold-miss I/O wait outweighs predictor and staging overhead. Across all 13 evaluated regimes, three should leave prefetching **off**:

1. **High GPU cache residency (~80%+ hit rate):** Strata K74 (~83% decode hit; off 57.79 vs. gated 54.80 tok/s), Strata auto (99.8% hit; 67.01 tok/s), SGLang K=auto (~98% hit; off 37.06 vs. gated 35.95 tok/s), and standalone CUDA 25%. Too few misses occur per layer to amortize staging overhead—even though gating still cuts PCIe copies or wasted transfers by 49–94%.
2. **16 GB Mac without F_NOCACHE or at 25% cache:** Default macOS UBC without F_NOCACHE causes ~3x pageouts and makes lookahead slower than in-session control. At 25% cache (79.8% hit rate, >9.0 GB physical memory), lookahead trails control by 25.9% (5.99 vs. 8.09 tok/s). Use 12.5% + F_NOCACHE + lookahead to stay near ~7.1 GB, or 25% control without lookahead if >9 GB memory is acceptable.
3. **Disk-spilled offloading on slow storage:** Running ~62 GiB of FP8 experts on a 52.96 GiB RAM host forces cold experts onto virtual disk (SGLang disk tier), where serialized disk stalls negate speculative overlap (-9.4%). Cold experts need to fit in pinned host RAM.

After mapping all 13 regimes, cross-layer prefetching looks less like an always-on optimization and more like a regime-aware switch that runtimes should gate automatically by cache residency and storage tier.

## 7. Optional Experimental Modes and Live OOD Safety

Alongside default lossless Mode A, the repository includes two opt-in experimental modes evaluated on an NVIDIA A100-80G across WikiText-2 PPL and 32 tasks (16 GSM8K, 8 MATH-500, 8 HumanEval):

- **Mode B (Fast-Cache, skipping cold tail experts with normalized routing weight < 0.045):** WikiText-2 PPL moves from 9.9884 to 10.0127 (+0.243%), with 29/32 task accuracy (vs. 28/32 stock).
- **Mode C (Concise-Think, thinking budget + adaptive loop early-stop):** Matches stock accuracy exactly (28/32, zero false truncations on HumanEval). On a longer multi-step reasoning prompt on M1 Pro (7¹⁰⁰ mod 13, 160-token thinking budget), it cut generated tokens by 35.1% (613 → 398) and end-to-end latency by 1.49x (94.93 s → 63.75 s; 1.27x across both tested M1 Pro prompts, where the shorter prompt finished naturally at 340 tokens).
- **64-step OOD circuit breaker stress test (M1 Pro, adversarial τ = 0.35, unseen Japanese + minified JSON):** Automatically triggers 1 threshold escalation and 2 bypass intervals, cutting wasted SSD reads by **67.6%** (6,807 → 2,206) and recovering **+5.7%** sustained throughput (+15.7% on the Japanese prompt).

## 8. Limitations and Release

The trained weights are specific to Qwen4-35B-A3B's 4-stream HyperConnection and router geometry; adapting to another MoE architecture requires re-fitting the closed-form Ridge projection (under two minutes on a single GPU once routing traces are collected). In addition, SGLang's Marlin W4A16 kernel uses non-deterministic split-K atomic reductions even with precopy off, so exact bit-for-bit parity is established on deterministic oMLX, standalone CUDA, and Strata byte-exact swap verification. I have not yet run an ablation that trains a predictor on only the collapsed 2048-d vector, or one that removes the Layer 1 PLE, so the root cause in §2 is my best reading of the architecture, not a proven decomposition.

All code, C++20/CUDA and SGLang integrations, the full technical report, sanitized benchmark logs, and both the default 244K and optional 49K ablation weights are released under the MITNC-1.0 license:

- Repository: [https://github.com/eatingDream/qwen4-lookahead](https://github.com/eatingDream/qwen4-lookahead)
- Release v1.0.0 Weights: [https://github.com/eatingDream/qwen4-lookahead/releases/tag/v1.0.0](https://github.com/eatingDream/qwen4-lookahead/releases/tag/v1.0.0)
