# Cross-Layer 4-Stream HyperConnection Lookahead for MoE Expert Offloading in Qwen4-35B-A3B

## Abstract

Running `Qwen/Qwen4-35B-A3B` on memory-constrained consumer hardware—such as a 16 GB Apple Silicon laptop or an 8–24 GB NVIDIA GPU—relies on caching a fraction of Mixture-of-Experts (MoE) weights in fast memory while streaming cold experts from NVMe storage or pinned host RAM. Because existing offloading runtimes discover missing experts only after each layer's router completes, decoding becomes I/O latency-bound. Conventional zero-order lookahead predictors project the collapsed residual activation of Layer $L-1$ through Layer $L$'s frozen router matrix, but fail on Qwen4-35B-A3B, where cross-layer state flows through four parallel HyperConnection streams ($8192$-d) coupled with a second-block (0-indexed Layer 1) 20.48B hashed n-gram embedding table. Consequently, zero-order precopy achieves only 31.3% precision in offline 12.5% simulation, 32.3% on Strata K37, and 44.0% on SGLang K=32, degrading live decoding throughput by 9.2% in SGLang relative to precopy-off (`HostExpertStore`).

We present Qwen4-Lookahead, a compact 41.46 MB FP16 cross-layer predictor architecture shared across four production offloading runtimes: oMLX (Apple Silicon Metal), Strata (CUDA ForesightSwap), SGLang (Paged Experts with CUDA Graphs), and a standalone PyTorch/CUDA reference engine. Combining the frozen Layer-$L$ router prior with a rank-64 residual over all four HyperConnection streams and previous-layer router logits lifts one-shot sealed live-decode Recall@8 from 59.49% to 76.91% (+17.42 pt) and cold-miss precision at 12.5% cache residency to 91.28% at $\tau=0.80$ (91.64% live on 4-bit Apple Silicon). Under our default staging-only lossless mode (Mode A), Qwen4-Lookahead delivers +10.0% pure speedup (+29.3% over stock $T=1$ when combined with disabling oMLX's default overlap) on M1 Pro oMLX (rising to +12.6% pure / +14.5% over stock MTP $K=2$ / +38.8% over stock $T=1$ under native MTP $K=2$, 49K checkpoint, $\tau=0.75$), +5.5% over unmodified default (+3.4% over native lookahead, +1.6% over `fs_off`) on Strata K37 with 30.0% fewer PCIe copies, and +9.2% over unmodified off (+20.3% over native precopy) on SGLang NVFP4 K=32 (244K, ungated). We also document exact operating boundaries where speculative prefetching should remain disabled, evaluate two optional experimental modes on A100-80G without accuracy regression, and demonstrate a rolling 64-step out-of-distribution circuit breaker that reduces wasted SSD reads by 67.6% under adversarial shift.

---

## 1. Introduction

Sparse MoE language models decouple total parameter capacity from active per-token compute, making 35B-parameter models computationally tractable on consumer accelerators. `Qwen/Qwen4-35B-A3B` combines 40 MoE decoder blocks (256 routed experts per layer, Top-8 active), a second-block (0-indexed Layer 1; `ple_layer_ids=[2]` 1-based) 20.48B-parameter n-gram Per-Layer Embedding (PLE) table, and a native Multi-Token Prediction (MTP) head. When total model weights exceed device memory—such as 35 GB of 4-bit weights on a 16 GB unified-memory Mac, or 47 GB of NVFP4 weights on a 24 GB GPU—offloading runtimes retain only 12.5–25% of experts resident on-device and page remaining experts on demand.

At 12.5% residency (32 of 256 experts per layer), each decoded token incurs approximately 2.3–2.7 cold misses per layer (~92–110 NVMe or PCIe transfers per token; 2.30 decode / 2.73 overall in oMLX 12.5%). Overlapping cold-expert transfers with preceding compute requires predicting Layer $L$'s active experts during Layer $L-1$. Prior work and built-in runtime heuristics rely on zero-order projection, reusing Layer $L$'s router matrix on Layer $L-1$'s collapsed hidden state. Our evaluation reveals that this assumption breaks down on Qwen4-35B-A3B, causing high-waste speculative transfers that saturate staging slots and degrade end-to-end speed below demand-only baselines.

![Throughput Across Four Offloading Runtimes](../assets/fig1_hero_multi_engine_bar.png)
*Figure 1: Sustained decode throughput across four offloading runtimes under constrained memory residency. Error bars denote 3-round [min, max] ranges (2,304 tokens/arm) on Strata and SGLang. Deltas compare against CTRL on oMLX and unmodified baselines on Strata, SGLang, and PyTorch; Strata and SGLang y-axes are zoomed to highlight 3-round [min, max] ranges.*

![Measured Decode Throughput Comparison](../assets/demo_before_after_speed.gif)
*Figure 2: Proportional real-time decode race at measured throughput rates across SGLang (L4, K=32), Strata (L4, K37), and oMLX (M1 Pro 16 GB).*

---

## 2. Likely Architectural Root Cause: Why Zero-Order Lookahead Fails on Qwen4-35B-A3B

In standard pre-norm MoE Transformers, a single residual stream of width $d_{\text{model}}$ evolves incrementally across layers, so Layer $L-1$'s activation preserves sufficient cosine alignment with Layer $L$'s router input for zero-order projection $\hat{\mathbf{z}}_L^{(0)} = W_{\text{router},L}\mathbf{x}_{L-1}$ to remain moderately useful. Qwen4-35B-A3B departs from this structure in two ways:

1. **Four-Stream HyperConnections ($hc=4$, width $8192$).** Each decoder layer maintains four parallel residual streams $\mathbf{R} \in \mathbb{R}^{4 \times 2048}$. Prior to each attention and MoE block, Qwen4's `GatedResidual` applies per-stream GemmaRMSNorm to obtain $\tilde{\mathbf{h}} \in \mathbb{R}^{4 \times 2048}$ and computes a per-channel sigmoid read-gate $\mathbf{m} = \sigma(W_{\text{up}}\,\mathrm{SiLU}(\frac{1}{4}W_{\text{down}}\tilde{\mathbf{h}}))$ to collapse the four streams into a 2048-d branch input $\mathbf{x}^{\text{mix}}_{L-1} = \frac{1}{4}\sum_{s=1}^{4} \mathbf{m}_s \odot \tilde{\mathbf{h}}_s$. Residual updates are identity-propagated with learned per-stream scalar injections ($\mathbf{R}_s \leftarrow \mathbf{R}_s + g_s \cdot \mathbf{o}$, where $\mathbf{g} = 2\sigma(\frac{1}{4}W_{\text{inject}}\tilde{\mathbf{h}}) \in \mathbb{R}^{4}$; there is no $4 \times 4$ cross-stream mixing matrix). Because Layer $L$'s router input is synthesized from all four streams $\mathbf{h}^{\text{hc}}_{L-1} \in \mathbb{R}^{8192}$ through Layer $L$'s own per-channel read-gate, projecting only Layer $L-1$'s collapsed $\mathbf{x}^{\text{mix}}_{L-1}$ omits the remaining multi-stream routing state.
2. **Second-Block (0-Indexed Layer 1) Hashed N-Gram PLE Injection.** At the second decoder block (0-indexed Layer 1; `ple_layer_ids=[2]` 1-based), lexical features retrieved from a 20.48B n-gram table are gated and convolved across all four HyperConnection streams. Zero-order lookahead from Layer 0 captures none of this multi-stream injection, dropping to 17.8% Top-8 recall at Layer 1 and 42.0% at Layer 2, with recurring drops to 33.7–44.7% across periodic mid-network layers (0-indexed Layers 6, 14–15, 18–19, 22, 24, and 26–27, spanning both linear-attention and sparse full-attention blocks).

![Per-Layer Top-8 Expert Recall](../assets/fig2_per_layer_recall_line.png)
*Figure 3: Per-layer Top-8 expert Recall@8 across all 39 predicted layers on locked live greedy decode (3,072 tokens). Zero-order projection suffers severe early-layer and periodic mid-network troughs, whereas the 4-stream HyperConnection predictor raises macro Recall@8 from 59.49% to 76.91% (+17.42 pt).*

Across live deployments, this accuracy deficit makes zero-order prefetching net harmful: in SGLang K=32, zero-order precision is 44.01% (106,096 wasted PCIe transfers vs. 83,379 used), reducing decode throughput from 24.42 to 22.17 tok/s (-9.2%); in Strata K37, zero-order top-10 precision is 32.3%, generating 34,779 staging-slot stalls and only a 50.4% hit-to-copy ratio.

### 2.1 Empirical Causal Decomposition: Zero-Training `HC-Exact` Prior vs. Trained Residual

To isolate how much of the zero-order failure stems from omitting Layer $L$'s 4-stream `GatedResidual` read-gate versus cross-layer activation drift and Layer 1 PLE injection, we evaluate a zero-training **`HC-Exact` prior** that applies Layer $L$'s frozen `GatedResidual` directly to Layer $L-1$'s 4-stream tensor $\mathbf{h}^{\text{hc}}_{L-1}$ before multiplying by $W_{\text{router},L}$ (0 trained parameters). On 288 live greedy-decode tokens × 39 layers (11,232 layer-tokens on 4-bit M1 Pro; exact-input sanity check = 100.00% Recall@8):

| Predictor | Extra Weights | Offline Macro R@8 | L1 (PLE) R@8 | L2–39 Mean R@8 | Live M1 Pro $T=1$ E2E (2 Rotated Rounds, 381 tok) | Live Cold-Miss P / R |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| Single-variable `CTRL` | — | — | — | — | `5.284 tok/s` (baseline) | — |
| Zero-order `B0` | 0 MB | 59.90% | 19.75% | 60.96% | — | — |
| Zero-training `HC-Exact` (skip-L1, $m=0.25$) | 0 MB | 75.67% (+15.77 pt) | 37.54% | 76.67% | `5.258 tok/s` (**-0.48%**, 0-bit exact) | 91.42% / 29.05% |
| **Trained 244K Residual ($\tau=0.70$)** | **41.46 MB** | **77.44% (+17.54 pt)** | **61.46%** | **77.86%** | **`5.566 tok/s` (+5.34%, wins both rounds)** | **87.77% / 40.54%** |

Two findings follow directly: (1) feeding $\mathbf{h}^{\text{hc}}_{L-1}$ through Layer $L$'s native 4-stream read-gate explains `+15.77 pt` of the `+17.54 pt` macro Recall@8 jump with zero trained parameters, while the largest single-layer residual gap occurs at **0-indexed Layer 1 PLE** (`23.92 pt`: 37.54% → 61.46%, followed by L37 `20.01 pt`, L6 `15.45 pt`, and L2 `14.93 pt`), confirming both structural mechanisms above; (2) in paired interleaved M1 Pro wall-clock benchmarks (`F_NOCACHE=True`, 3 strictly held-out prompts, 100% 0-bit greedy parity across all 9 runs), `HC-Exact` fails to beat `CTRL` (`-0.48%`) because its cold-miss recall at ~91% precision (`29.05%`) trails the trained 41.46 MB residual (`40.54%`) by `11.5 pt` under the same `~24.5 ms/tok` Metal sync budget. We therefore retain `HC-Exact` as a diagnostic ablation rather than a runtime mode.

---

## 3. Method

### 3.1 Frozen-Prior Low-Rank Residual Formulation

For each target layer $L \in \{1, \dots, 39\}$ (lead distance 1), right after Layer $L-1$'s HyperConnection mixing and native MoE router execute—and before Layer $L-1$'s cold experts finish transferring—we construct an 8,448-d normalized feature vector from all four HyperConnection streams and Layer $L-1$'s router logits:

$$\mathbf{f}_{L-1} = \Big[\;\mathrm{RMSNorm}\big(\mathbf{h}^{\text{hc}}_{L-1},\;\epsilon=10^{-6}\big)\in\mathbb{R}^{8192},\quad \mathrm{LayerNorm}\big(\mathbf{z}_{L-1},\;\epsilon=10^{-5}\big)\in\mathbb{R}^{256}\;\Big]$$

Rather than re-learning Layer $L$'s 256-way router from scratch, we anchor predictions on the frozen ground-truth router weight $W_{\text{router},L} \in \mathbb{R}^{256 \times 2048}$ scaled by a learned scalar $\alpha_L$, and predict only the cross-layer residual through a rank-64 bottleneck:

$$\hat{\mathbf{z}}_L = \alpha_L \big(\mathbf{x}^{\text{mix}}_{L-1} W_{\text{router},L}^{\top}\big) + \big(\mathbf{f}_{L-1} U_L^{\top}\big) V_L^{\top} + \mathbf{b}_L$$

where $U_L \in \mathbb{R}^{64 \times 8448}$, $V_L \in \mathbb{R}^{256 \times 64}$, and $\mathbf{b}_L \in \mathbb{R}^{256}$. Across all 39 target layers, the checkpoint contains 21.74M parameters occupying 41.46 MB in FP16. Because every inference runtime already holds $W_{\text{router},L}$ in device memory, backends either pre-fuse $[\alpha_L W_{\text{router},L}^{\top}; V_L^{\top}] \in \mathbb{R}^{2112 \times 256}$ once at initialization or add the 256-float residual directly onto native zero-order logits.

### 3.2 Closed-Form Reduced-Rank Ridge and Zero-Sigmoid Margin Gating

Each layer's residual target $\mathbf{Y}_L = \mathbf{Z}_L - \alpha_L(\mathbf{X}^{\text{mix}}_{L-1} W_{\text{router},L}^{\top})$ is fit in closed form using 4-fold document-disjoint cross-validated Ridge regression over $\lambda \in \{10^3, 3{\times}10^3, 10^4, 3{\times}10^4, 10^5, 3{\times}10^5\}$, followed by exact rank-64 truncated SVD. Training all 39 layers completes in under 90 seconds on a single GPU.

Because borderline rank-7/8 predictions account for most wasted transfers, we score each Top-8 candidate by its margin above the Top-8/9 decision boundary:

$$m_L(e) = \hat{z}_L(e) - \tfrac{1}{2}\Big(\hat{z}_L^{(8)} + \hat{z}_L^{(9)}\Big)$$

and fit an out-of-fold 2-parameter Platt calibrator $(a_L, c_L)$ mapping margin to hit probability $\sigma(a_L m_L(e) + c_L)$. At runtime, sigmoid evaluation is omitted via exact threshold inversion:

$$\text{prefetch}(e) \iff e \in \text{Top8}(\hat{\mathbf{z}}_L) \;\land\; e \notin \text{Resident}_L \;\land\; m_L(e) \ge \frac{\operatorname{logit}(\tau) - c_L}{a_L}$$

### 3.3 Lossless Staging Isolation and Rolling OOD Circuit Breaker

![Cross-Layer MoE Prefetch Pipeline](../assets/demo_pipeline_overlap.gif)
*Figure 4: Execution timeline contrasting serial demand offloading / low-precision zero-order prefetching (top) against overlapped 4-stream HC staging prefetching (bottom).*

Default inference (Mode A) enforces two safety invariants:

1. **Staging-Only Isolation (0-Bit Exactness).** Speculative transfers land exclusively in separate staging slots and never evict resident experts, mutate LFU cache statistics, or alter Qwen4's native router logits. Unused speculative reads are cancelled or discarded, guaranteeing bit-exact greedy token parity against unmodified inference.
2. **Rolling 64-Step OOD Circuit Breaker.** The runtime monitors live prefetch precision over the preceding 64 decode steps (activated after at least 8 steps and 128 issued prefetches). If rolling precision drops below 65%, the threshold escalates ($\tau \leftarrow \tau + 0.08$); persistent degradation triggers a 64-step bypass followed by cautious probing until precision recovers to at least 75%.

---

## 4. Data Scaling Ablation and Held-Out Generalization

All offline evaluations use a single frozen evaluation harness on strictly document- and cluster-disjoint splits. We ablate training corpus scale inside the identical 41.46 MB architecture: a 49K-token baseline (49,152 teacher-forced tokens across code, tool-calling, math reasoning, and EN/ZH prose) versus the full 244K-token checkpoint (243,712 tokens adding DE/FR multilingual corpora, 4K long-context code windows, and 6,144 live greedy-decode tokens).

![Precision–Recall Frontier and OOD Generalization](../assets/fig3_precision_recall_ood.png)
*Figure 5: (a) Cold-miss precision–recall frontier at 12.5% residency comparing 49K and 244K checkpoints alongside one-shot sealed decode, live 4-bit M1 Pro transfer, and the zero-order B0 collapse point. (b) Macro Recall@8 on three held-out OOD diagnostic splits.*

| Evaluation Split | Tokens | Zero-Order B0 | 49K Ablation | 244K Full | 244K 12.5%@0.80 (P / R) | 244K 12.5%@0.70 (P / R) |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| Sealed teacher-forced (4 domains) | 4,096 | 60.69% | 76.31% | **77.03%** | 91.28% / 31.19% | 87.16% / 36.81% |
| Sealed live greedy decode | 3,072 | 59.49% | 73.51% | **76.91%** | 91.28% / 36.32% | 87.21% / 41.87% |
| Held-out OOD multilingual (JA/RU, 4 docs) | 4,096 | — | 74.79% | **77.40%** | — | 77.32% prec (0 CB trips) |
| Held-out OOD long context (repo-disjoint 4K code, 2 docs) | 8,192 | — | 69.48% | **71.73%** | — | 83.38% prec (0 CB trips) |
| Held-out OOD synthetic structured JSON (4 docs) | 4,096 | — | 63.11% | **65.24%** | — | 75.17% prec (0 CB trips) |

Including 6,144 live-decode tokens closes the teacher-forcing versus autoregressive distribution gap from 2.80 pt (49K) to 0.12 pt (244K), yielding +3.40 pt Recall@8 on sealed live decode and +2.13 to +2.61 pt across all three small held-out diagnostic splits (4/2/4 documents) with zero circuit-breaker false trips at $\tau=0.70$. Because the 244K training mix already includes German/French text and 4K code windows, these splits should be read as held-out documents rather than true distribution shift. On 4-bit Apple Silicon hardware, the FP8-trained 244K checkpoint transfers with less than 0.5 pt precision drift (91.64% live precision at $\tau=0.80$).

---

## 5. Production Runtime Integrations and System Ablations

### 5.1 Apple Silicon oMLX (M1 Pro 16 GB, 4-bit)

On 16 GB unified-memory Macs running 4-bit Qwen4-35B-A3B (~7.1 GB physical footprint at 12.5% expert residency), all arms below hold `F_NOCACHE` enabled on expert shard descriptors to prevent macOS Unified Buffer Cache (UBC) pageout storms (~3x pageouts without it). Under this fixed `F_NOCACHE` baseline, disabling stock oMLX's default `_overlap` split-gather accounts for the +17.5% jump from stock (4.98) to single-variable control `CTRL` (5.85 tok/s), while Lookahead adds +10.0% pure speedup on top (5.85 → 6.43 tok/s).

The Metal runtime pre-fuses the Layer-$L$ router prior with $V_L$ once at load time (0.0488–0.0501 ms/layer batched) and submits Layer $L$ staging reads while Layer $L-1$'s demand misses are in flight. For native Lightning MTP ($K=2$ fixed, verification width $T=3$), batched union lookahead aggregates candidate misses across all three verification positions, leveraging the wider 7–9 ms NVMe window.

| Configuration (M1 Pro 16 GB, 12.5% + F_NOCACHE, 384 tok) | Code | Math | Prose | Sustained | Pure / vs. Stock | Peak Phys | Live P / R | 0-Bit Parity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Stock oMLX ($T=1$, Run A) | 4.84 | 5.23 | 4.87 | 4.98 tok/s | baseline | 7.18 GB | — | ref |
| Single-variable CTRL ($T=1$, Run A) | 5.73 | 6.28 | 5.58 | 5.85 tok/s | +17.5% | 7.76 GB | — | 384/384 |
| Lookahead 49K ($T=1$, $\tau=0.80$, Run A) | 6.24 | 6.91 | 6.19 | **6.43 tok/s** | **+10.0% / +29.3%** | 7.10 GB | 87.9% / 33.8% | 384/384 |
| Paired CTRL ($T=1$, Run B) | 4.81 | 5.59 | 5.25 | 5.20 tok/s | Run B ref | 6.78 GB | — | 384/384 |
| Lookahead 49K ($T=1$, $\tau=0.80$, Run B, paired) | 4.98 | 5.61 | 5.25 | 5.27 tok/s | +1.3% (Run B) | 6.89 GB | 87.9% / 33.8% | 384/384 |
| Lookahead 244K ($T=1$, $\tau=0.80$, Run B, paired) | 4.95 | 5.63 | 4.95 | 5.16 tok/s | -30.0% waste | 6.84 GB | **91.6% / 35.8%** | 384/384 |
| Lookahead 244K ($T=1$, $\tau=0.70$, Run B, paired) | 5.22 | 5.77 | 5.50 | **5.49 tok/s** | **+5.6% / +4.2% vs 49K** | 6.86 GB | **88.1% / 40.9%** | 384/384 |
| Stock MTP $K=2$ (Run A) | 5.79 | 7.01 | 5.49 | 6.03 tok/s | +21.2% vs $T=1$ | 9.47 GB | — | ref |
| MTP $K=2$ CTRL (Run A) | 5.70 | 7.54 | 5.53 | 6.14 tok/s | MTP ref | 8.94 GB | — | 384/384 |
| MTP $K=2$ + Lookahead 49K ($\tau=0.75$, Run A) | 6.46 | 8.06 | 6.44 | **6.91 tok/s** | **+12.6% / +14.5% vs stock MTP** (+38.8% vs $T=1$) | 9.75 GB | 87.2% / 36.8% | 384/384 |
| MTP $K=2$ + Lookahead 244K ($\tau=0.70$, Run B, paired) | 6.57 | 7.56 | 6.20 | 6.73 tok/s | +5.2 pt R vs 49K | 9.09 GB | **88.9% / 42.0%** | 384/384 |

Run A and Run B were executed in separate sessions under different background host load; each arm is compared strictly against its own in-session control. For 49K MTP $K=2$ in Run A, sweeping $\tau \in \{0.80, 0.75, 0.70\}$ yielded 6.58 / 6.91 / 6.74 tok/s (`benchmarks/omlx/m1_mtp_k2_lookahead_49k_*.json`).

Ablating slower LFU decay factors (0.80–0.98) and position-weighted MTP eviction yielded only +0.27 pt cache hit rate (6.87 vs. 6.91 tok/s) while perturbing prefill chunk boundaries; Mode A therefore preserves exact stock eviction order.

### 5.2 Strata v0.2.26 / v0.2.27 (NVIDIA L4, Pure Pinned RAM)

All CUDA evaluations run on a single cloud NVIDIA L4 (22.5 GiB VRAM, 300 GB/s GDDR6 bandwidth, PCIe Gen4) without an MTP draft head. For Strata (Unsloth UD-Q4_K_M, INT8 KV cache, pure pinned-RAM PLE and cold experts, adaptive async disabled for controlled comparison), the K37 tier caps expert cache to 2.71 GiB (6.6–8.5 GiB total VRAM) to represent an 8–10 GB consumer GPU; absolute throughputs (48–67 tok/s) reflect L4's 300 GB/s ceiling rather than desktop 4070 Ti / 4090 / 5090 + MTP hardware (504–1,792 GB/s, 90–400 tok/s). Strata v0.2.27 retains the exact same inference engine as v0.2.26.

**Predictor Placement Ablation.** Strata's asynchronous lookahead worker operates within an ~8.2 ms per-window budget. Evaluating the $64 \times 8448$ 4-stream projection on host CPU AVX-2 took 78.89 ms/window (74.4% missed windows). Moving the projection to the primary CUDA compute stream prior to host doorbell publication cut window time to 8.75 ms (0.1% late) but serialized the doorbell by ~3.8 tok/s. Our final design quantizes $U_L$ per-row symmetrically to INT8 alongside BF16 $V_L$ (21.33 MiB total VRAM across 39 layers) and launches the predictor on a dedicated non-blocking CUDA side-stream forked *after* doorbell publication (0 µs doorbell delay), writing the 256-float residual directly into mapped pinned host memory with a system memory fence and joining before MoE combine. This keeps the host lookahead thread at 8.00–8.19 ms/window (<0.1% late), matching stock native timing (8.24–8.49 ms/window).

| Strata K37 Arm (3 rounds × 3 prompts × 256 tok; 24 swap slots, budget 96) | Decode Median [min, max] | E2E Median | k=10 R / P | Swap Served / Copies (Hit/Copy) | No Free Slot | Over Budget |
| --- | ---: | ---: | :---: | ---: | ---: | ---: |
| Stock default (unmodified) | 48.79 [48.36, 49.37] | 44.33 | — | — | — | — |
| ForesightSwap off (`fs_off`) | 50.65 [49.10, 50.87] | 46.32 | — | — | — | — |
| Native zero-order ForesightSwap | 49.77 [49.06, 50.05] | 45.51 | 0.542 / 0.323 | 102,127 / 202,682 (50.4%) | 34,779 | 268,967 |
| Lookahead ForesightSwap (ungated) | 49.76 [48.88, 50.24] | 45.62 | 0.693 / 0.447 | 110,781 / 200,775 (55.2%) | 25,254 | 246,366 |
| **Lookahead ForesightSwap (gated, $\tau=0.80$)** | **51.46 [50.87, 51.71]** | **47.05** | **0.694 / 0.447** | **124,997 / 141,952 (88.1%)** | **6,874 (-80.2%)** | **95,219 (-64.6%)** |

Gated 4-stream lookahead achieves a non-overlapping 3-round win over stock default (+5.5%) and native ForesightSwap (+3.4%), and a +1.6% median edge over `fs_off` (51.46 vs. 50.65 tok/s, whose 3-round bounds meet at 50.87 tok/s), serving 22.4% more GPU swap hits with 30.0% fewer PCIe transfers. Byte-exact swap verification confirmed 306 of 306 verified transfers with zero mismatches.

### 5.3 SGLang Paged Experts (NVIDIA L4, CUDA Graph ON)

We evaluate official SGLang Qwen4 Day-0 Paged Experts support (PR #55182) with CUDA Graphs enabled across two storage tiers on the 52.96 GiB host RAM L4 node:

- **Disk-Tiered FP8 Ablation.** Full FP8 experts (~62 GiB) exceed 52.96 GiB host RAM, forcing cold experts onto virtual disk (5.85 tok/s `off` vs. 5.22 `native` vs. 5.30 `lookahead_gated` despite 89.42% live precision). Disk stalls serialize speculative reads, confirming that cold experts must reside in pinned host RAM for PCIe lookahead to yield net gains.
- **Pure Pinned-RAM NVFP4 (`HostExpertStore`, Marlin W4A16).** With NVFP4 experts fitting entirely in 45.5 GiB pinned host RAM (zero disk reads), `Qwen4ExpForConditionalGeneration` exposes `model.layers` directly, so stock zero-order precopy (`native`) activates on `HostExpertStore` and degrades decode throughput by -9.2% relative to precopy-off (`off`, 24.42 vs. 22.17 tok/s at K=32, 44.01% precision). Capturing the 4-stream HyperConnection tensor into a static CUDA-Graph-safe GPU buffer and adding our 41.46 MB residual restores and surpasses precopy-off speed:

| SGLang NVFP4 Tier & Arm (3 rounds × 3 prompts × 256 tok, max 3 copies/L) | E2E Median [min, max] | vs. off | vs. native | Live Precision | Used / Wasted Copies |
| --- | ---: | ---: | ---: | ---: | ---: |
| K=32 precopy disabled (`off`) | 24.42 [24.34, 24.46] | baseline | +10.1% | — | — |
| K=32 native zero-order | 22.17 [22.12, 22.21] | -9.2% | baseline | 44.01% | 83,379 / 106,096 |
| K=32 Lookahead (49K, ungated) | 25.68 [25.66, 26.49] | +5.2% | +15.8% | 62.33% | 113,623 / 68,672 |
| **K=32 Lookahead (244K, ungated)** | **26.67 [26.56, 26.91]** | **+9.2%** | **+20.3%** | **64.70%** | **115,847 / 63,193 (-40.4% waste)** |
| K=32 Lookahead (49K, gated $\tau=0.80$) | 24.05 [24.00, 24.07] | -1.5% | +8.5% | **89.26%** | 68,514 / 8,243 (-92.2% waste) |
| K=auto full L4 (~98% hit, `off`) | **37.06 [37.02, 37.19]** | baseline | +5.3% | — | — |
| K=auto native vs. Lookahead gated | 35.20 vs. 35.95 (+2.1%) | -5.0% / -3.0% | — | 28.22% vs. **79.00%** | 15,907 vs. **923 (-94.2% waste)** |

Threshold sensitivity follows transfer cost directly: for small ~0.6 MB NVFP4 experts over PCIe Gen4, ungated top-3 selection maximizes throughput (+9.2% vs. off, +20.3% vs. native), whereas on slower NVMe storage (oMLX) or slot-constrained Q4_K_M staging (Strata), calibrated margin gating ($\tau=0.70\text{–}0.80$) yields the highest sustained speed.

### 5.4 Standalone PyTorch/CUDA Dual-Stream Reference

To validate race-free asynchronous prefetching in eager PyTorch without external serving frameworks, we implement a pinned-host expert cache with double-buffered GPU staging pools and per-slot release events. At 12.5% GPU residency on NVIDIA L4, lookahead improves sustained decode from 2.84 to 3.02 tok/s (+6.1%) with 384/384 exact greedy token parity.

---

## 6. Transfer Efficiency and Operating Boundaries

Speculative expert prefetching is beneficial only when cold-miss I/O latency exceeds predictor and staging overhead. Figure 6 summarizes PCIe efficiency alongside all 13 evaluated operating regimes, explicitly delineating positive and negative boundaries.

![PCIe Transfer Efficiency and Operating Envelope](../assets/fig4_pcie_and_envelope.png)
*Figure 6: (a) Useful precopy hits versus wasted PCIe transfers across Strata K37 and SGLang K=32. (b) Relative throughput change across all 13 evaluated configurations, showing where lookahead improves performance versus where demand-only execution remains faster.*

Lookahead should **not** be enabled under three regimes:
1. **High GPU Cache Residency ($\sim 80\%+$ hit rate; transition observed between ~73% and 80%).** At Strata K74 (~83% decode hit, `fs_off` 57.79 vs. gated lookahead 54.80 tok/s, though still +1.3% over native FS with -49.3% copies), Strata auto (99.8% hit, stock 67.01 tok/s), SGLang K=auto (~98% hit, `off` 37.06 vs. gated 35.95 tok/s with -94.2% waste), and standalone CUDA 25% (85.1% hit, 3.33 vs. 3.06 tok/s), too few misses occur per layer to amortize staging overhead.
2. **16 GB Mac with Default UBC or 25% Residency.** Without `F_NOCACHE`, macOS UBC page-cache thrashing causes ~3x pageouts and makes lookahead slower than in-session control. At 25% cache residency (79.8% hit rate, >9.0 GB physical memory), lookahead trails control by 25.9% in the tracked logs (5.99 vs. 8.09 tok/s); keep lookahead for 12.5% + `F_NOCACHE` (~7.1 GB footprint), and use 25% control without lookahead when >9 GB memory is acceptable.
3. **Disk-Spilled Offloading on Slow Storage.** When cold experts spill to virtual disk (SGLang FP8 TieredExpertStore on 52.96 GiB RAM), serialized disk stalls negate speculative overlap (-9.4%).

---

## 7. Quality Evaluation of Optional Modes and Runtime OOD Safety

Beyond lossless Mode A, the package includes two opt-in experimental modes: **Mode B (Fast-Cache)**, which skips cold tail experts with normalized router weight below 0.045 (retaining at least 6 of 8 experts, renormalized), and **Mode C (Concise-Think)**, which bounds reasoning traces and closes self-verification loops early.

We evaluated stock (= Mode A), Mode B, and Mode C on an NVIDIA A100-SXM4-80GB using all 40 layers on GPU via vectorized block-128 FP8-to-BF16 batched matrix multiplication (batch size 32, max 640 generated tokens). Mode B's 25% LFU resident masks were calibrated exclusively on the WikiText-2 validation split to prevent test leakage.

![Optional Modes Quality and OOD Circuit Breaker](../assets/fig5_quality_and_cb.png)
*Figure 7: (a) Accuracy across GSM8K, MATH-500, and HumanEval on A100-80G comparing unmodified stock (Mode A), Mode B (Fast-Cache), and Mode C (Concise-Think). (b, c) Live M1 Pro adversarial OOD stress test ($\tau=0.35$ on unseen Japanese and minified JSON) showing wasted SSD read reduction (-67.6%) and throughput recovery (+5.7%) when the 64-step circuit breaker is active.*

| Mode (A100-80G, Qwen4-35B-A3B-FP8) | WikiText-2 Test PPL | Cold Tail Skipped | GSM8K (N=16) | MATH-500 (N=8) | HumanEval (N=8) | Overall (N=32) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock / Mode A (0-bit exact) | 9.9884 | 0 | 15/16 (93.8%, 294.0 tok) | 5/8 (62.5%, 374.5 tok) | 8/8 (100%, 199.6 tok) | 28/32 (87.5%) |
| Mode B (Fast-Cache, 25% val-LFU) | 10.0127 (+0.243%) | 2,412 PPL / 81,362 gen (0.76%) | 15/16 (93.8%, 295.9 tok) | 6/8 (75.0%, 401.8 tok) | 8/8 (100%, 208.9 tok) | 29/32 (90.6%) |
| Mode C (Concise-Think, max 256 / soft 128) | — | — | 15/16 (93.8%, 285.1 tok) | 5/8 (62.5%, 374.5 tok) | 8/8 (100%, 199.6 tok) | 28/32 (87.5%) |

Neither experimental mode degraded task accuracy: Mode B stayed well within a 1.0% perplexity bound (+0.243%), and Mode C preserved identical accuracy while incurring zero false truncations on MATH-500 and HumanEval (where the 256/128 budget did not trigger). On a longer multi-step reasoning prompt on M1 Pro ($7^{100} \bmod 13$ with a 160-token thinking budget), Mode C's adaptive loop termination reduced total generated tokens from 613 to 398 (-35.1%) and end-to-end latency from 94.93 s to 63.75 s (1.49x speedup; 1.27x across both tested M1 Pro prompts, where the shorter prompt finished naturally at 340 tokens) while retaining the exact derivation.

Under adversarial OOD stress on M1 Pro ($\tau=0.35$ on unseen Japanese text and minified JSON), the rolling 64-step circuit breaker triggered 1 escalation and 2 bypass intervals (118 of 190 steps), cutting wasted SSD reads from 6,807 to 2,206 (-67.6%) and recovering sustained throughput from 5.52 to 5.84 tok/s (+5.7%; +15.7% on the Japanese prompt).

---

## 8. Limitations and Conclusion

Several boundaries govern deployment. First, cross-layer weights are model-specific to `Qwen/Qwen4-35B-A3B`'s 4-stream HyperConnection and router geometry; other MoE architectures require re-fitting the closed-form Ridge projection (under two minutes per model once routing traces are extracted). Second, because SGLang's Marlin W4A16 kernel uses non-deterministic split-K atomic reductions, greedy outputs vary slightly across repeated runs even with precopy disabled; exact bit-for-bit parity of the shared checkpoint is therefore established on deterministic oMLX, standalone CUDA, and Strata byte-exact swap verification. Third, Mode B's conservative 0.045 threshold skips only 0.76% of generation routings, offering safe tail-skipping rather than standalone throughput acceleration. Fourth, while Section 2.1 empirically isolates the zero-training 4-stream `GatedResidual` contribution (`+15.77 pt` Recall@8) from the remaining Layer 1 PLE and cross-layer drift residual (`+1.77 pt` macro, `+23.92 pt` on Layer 1, `+11.5 pt` live cold-miss recall), we have not separately trained a reduced-capacity 2048-d collapsed-input Ridge baseline.

By explicitly modeling Qwen4-35B-A3B's 4-stream HyperConnection state and calibrating decision-boundary margins out of fold, a shared 41.46 MB FP16 predictor architecture converts cross-layer MoE lookahead from a net slowdown into consistent, lossless acceleration across Apple Silicon and NVIDIA CUDA offloading runtimes. The trained weights, runtime integrations, sanitized benchmark logs, and evaluation suite are released in this repository.
