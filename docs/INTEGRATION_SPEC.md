# Qwen4-Lookahead Integration Specification (`v1.0.0`)

This document specifies the **engine-agnostic weight format, forward math, zero-sigmoid margin gate, and 64-step OOD circuit breaker** for `lookahead_routers.safetensors` (`41.46 MB` FP16) trained on `Qwen/Qwen4-35B-A3B`.

It is designed so any MoE offloading runtime — **`oMLX`**, **`SGLang` (`--enable-paged-experts`)**, **`Strata`** (`Foresight` / `MEP`), **`llama.cpp`**, or custom PyTorch/CUDA/MLX/Metal engines — can integrate **0-bit lossless** cross-layer expert prefetching in ~50 lines of code.

---

## 1. Why Qwen4 Needs a HyperConnection-Aware Lookahead Router

Unlike standard pre-norm MoE transformers (where $x_L \approx x_{L-1}$ across adjacent layers), **`Qwen/Qwen4-35B-A3B`** routes residual activations through **4-stream HyperConnections** (`hc_count = 4`, hidden dim `2048`, widened residual dim `8192`) plus a second-block (0-indexed Layer 1; `ple_layer_ids=[2]` 1-based) `20.48B` hashed n-gram PLE table.

Consequently, the zero-order naïve predictor ($\hat{z}_L = W_{\text{router},L} x_{L-1}$) achieves only **`0.5949` Top-8 Recall** on live autoregressive decode — meaning **~40.5% of prefetches miss** and waste SSD / PCIe bandwidth. Conditioning a rank-64 closed-form Ridge residual on the 4-stream HyperConnection state $h^{\text{hc}}_{L-1} \in \mathbb{R}^{4 \times 2048}$ and Layer $L-1$'s router logits $z_{L-1} \in \mathbb{R}^{256}$ lifts sealed live-decode Top-8 Recall to **`0.7691` (`+17.42 pt`)** and yields **`91.28%` sealed cold-miss precision** (`91.64%` live on 4-bit M1 Pro) at `tau = 0.80`.

---

## 2. Artifact Contract (`lookahead_routers.safetensors`)

| Field | Value |
|---|---|
| Target base model | `Qwen/Qwen4-35B-A3B` (`40` layers, `256` routed experts/layer, `Top-8`, `hidden_size = 2048`, `hc_count = 4`) |
| Artifact filename | `lookahead_routers.safetensors` + `lookahead_config.json` |
| Format & Precision | `safetensors`, `F16` (`float16`), **234 tensors** (`39` target layers `L = 1..39` × `6` tensors/layer) |
| Size | **`41.46 MB`** (`43,490,882` bytes) |
| SHA-256 (`v1.0.0`, default 244K) | `259b1908850438febe2de1f8d247674cb6c7773fcabc9733a9ced3776ce373b6` |
| SHA-256 (optional 49K ablation) | `1821690c281a5e140d915896370801d303219bed652238f32131d9c4b22c48bc` (`lookahead_routers_49k_ablation.safetensors`) |
| Lead distance | `lead = 1` (invoked at Layer $L-1$ to prefetch Layer $L$, for $L \in \{1, \dots, 39\}$) |

### Per-Layer Tensor Schema (`L = 01..39`, zero-padded 2 digits)

| Tensor Name | Shape | Dtype | Description |
|---|---:|---|---|
| `layer_{L:02d}.u_proj.weight` | `[64, 8448]` | `F16` | Reduced-rank input projection $U_L$ mapping `[RMSNorm(h_hc); LayerNorm(z_prev)]` ($\mathbb{R}^{8192 + 256}$) to $\mathbb{R}^{64}$ |
| `layer_{L:02d}.v_proj.weight` | `[256, 64]` | `F16` | Output projection $V_L$ mapping rank-64 bottleneck to 256 expert logits |
| `layer_{L:02d}.v_proj.bias` | `[256]` | `F16` | Per-expert additive bias $b_L$ |
| `layer_{L:02d}.x_scale` | `[1]` | `F16` | Scalar anchor multiplier $\alpha_L$ applied to Layer $L$'s native router weight $W_{\text{router},L}$ |
| `layer_{L:02d}.cal_scale` | `[1]` | `F16` | OOF-calibrated Platt slope $a_L > 0$ for margin-to-probability gating |
| `layer_{L:02d}.cal_bias` | `[1]` | `F16` | OOF-calibrated Platt intercept $c_L$ for margin-to-probability gating |

---

## 3. Exact Inference Math (3-Line Fused FP16 GEMV)

### Load-Time Weight Fusion (Once per Layer $L \in \{1..39\}$)

Read Layer $L$'s existing native router weight $W_{\text{router},L} \in \mathbb{R}^{256 \times 2048}$ (cast/dequantized to FP16) from the base model and pre-fuse it with $V_L$:

$$
W^{\text{fused}}_L = \begin{bmatrix} \alpha_L \, W_{\text{router},L}^\top \\ V_L^\top \end{bmatrix} \in \mathbb{R}^{2112 \times 256}, \qquad U^\top_L \in \mathbb{R}^{8448 \times 64}
$$

### Decode-Time Probe (Invoked at Layer $L-1$ for $T$ Decode Tokens)

Capture three tensors already produced at Layer $L-1$'s MLP boundary (zero extra backbone compute):
1. $x_{L-1} \in \mathbb{R}^{T \times 2048}$ — mixed MLP input (`mixed` returned by `layer[L-1].mlp_hyper_connection`)
2. $h^{\text{hc}}_{L-1} \in \mathbb{R}^{T \times 4 \times 2048}$ — 4-stream HyperConnection residual (`hyper_input` returned by `layer[L-1].mlp_hyper_connection`)
3. $z_{L-1} \in \mathbb{R}^{T \times 256}$ — pre-softmax router logits from `layer[L-1].mlp.gate` (if a fast verify path bypasses `mlp.gate.__call__`, compute $z_{L-1} = x_{L-1} W_{\text{router},L-1}^\top$ directly)

Then compute Layer $L$'s predicted router logits $\hat{z}_L \in \mathbb{R}^{T \times 256}$ in **two tiny FP16 GEMVs** (`~0.049 ms/layer` batched on Apple M1 Pro):

```python
# 1. Per-stream RMSNorm (eps=1e-6) + router-logit LayerNorm (eps=1e-5)
h_norm = rms_norm(h_hc.reshape(T, 4, 2048), dim=-1, eps=1e-6).reshape(T, 8192)
z_norm = layer_norm(z_prev.reshape(T, 256), dim=-1, eps=1e-5)

# 2. Rank-64 bottleneck + fused router-anchor projection
u_out = concat([h_norm, z_norm], dim=-1) @ U_T[L]          # [T, 64]
z_hat = concat([x_mix, u_out], dim=-1) @ W_fused[L] + b[L] # [T, 256]
```

> **Cross-backend parity**: The MLX and PyTorch/CUDA implementations match exact Top-8 expert sets on `38/39` layers (the sole difference being an FP16 tie at the 8th/9th rank boundary).

---

## 4. Zero-Sigmoid Margin Gating & Multi-Token (MTP) Union Selection

At load time (or whenever the OOD circuit breaker updates $\tau$), precompute the scalar margin threshold per target layer $L$:

$$
m_{\text{thresh}}(L, \tau) = \frac{\operatorname{logit}(\tau) - c_L}{a_L}, \qquad \operatorname{logit}(\tau) = \ln\!\left(\frac{\tau}{1 - \tau}\right)
$$

At decode time, for each token $t \in \{0, \dots, T-1\}$ (where $T = 1$ for standard decode, or $T = K + 1$ for MTP speculative verification):
1. Extract the top-9 logits $v_{(1)} \ge \dots \ge v_{(9)}$ and expert indices $e_{(1)}, \dots, e_{(9)}$ of $\hat{z}_L[t]$.
2. Compute the rank-8/9 boundary midpoint: $\text{cutoff}_t = \tfrac{1}{2}(v_{(8)} + v_{(9)})$.
3. Select candidate expert $e_{(i)}$ ($i \in \{1..8\}$) if and only if:
   $$
   v_{(i)} \ge \text{cutoff}_t + m_{\text{thresh}}(L, \tau)
   $$
4. **MTP / Batched Union**: For $T > 1$ (e.g. Qwen4 Lightning MTP `K=2`, $T=3$), take the confidence-sorted union across all $T$ positions, capped at `min(k_max, capacity // 8)` experts, and filter out experts already resident in Layer $L$'s cache (`e not in resident_L`).

### Recommended Default Thresholds ($\tau$, 244K Default Weights)

| Regime | Default $\tau$ | Expected Cold-Miss Precision | Expected Cold-Miss Recall / Efficiency |
|---|---:|---:|---:|
| `oMLX` standard `T=1` (`12.5%` cache, balanced) | `0.70` | `87.2%` sealed (`88.1%` M1) | `41.9%` sealed (`40.9%` M1) |
| `oMLX` standard `T=1` (`12.5%` cache, high-precision) | `0.80` | `91.3%` sealed (`91.6%` M1) | `36.3%` sealed (`35.8%` M1) |
| `oMLX` native `MTP K=2` (`T=3` verify, `12.5%` cache) | `0.70` | `88.9%` (live M1) | `42.0%` (live M1) |
| `Strata K37` (`UD-Q4_K_M`, pure pinned RAM) | `0.80` | `88.1%` hit/copy | `-30.0%` PCIe copies vs. native |
| `SGLang K=32` (`NVFP4` Marlin, pure pinned RAM) | ungated (`M = 0`) | `64.7%` live | `+9.2%` vs. off / `-40.4%` waste vs. native |

---

## 5. Mandatory 0-Bit Lossless Invariants (Mode A)

To guarantee **bit-for-bit identical greedy token IDs** vs. the unmodified engine:

1. **Staging-Buffer Isolation (Zero Premature Eviction)**: Speculative prefetches for Layer $L$ MUST load into a temporary staging buffer (host RAM or dedicated GPU double-buffer), **never** evicting a resident cache slot before Layer $L$'s true router confirms the expert. Unconfirmed (wasted) prefetches are simply discarded.
2. **Demand-First I/O Priority**: Always submit Layer $L-1$'s confirmed cache misses to NVMe / PCIe **before** launching Layer $L$'s speculative prefetch probe or DMA.
3. **Preserve Native Cache Eviction Order**: Commit confirmed prefetched experts into Layer $L$'s cache using the exact same eviction policy and tie-breaking order as stock demand misses so floating-point accumulation order remains identical.
4. **Prefill Drain Guard**: Whenever sequence length exceeds decode/verify bounds (`T > max_lookahead_t` or unique experts `> cache.capacity`), drain/cancel any pending staging futures cleanly before running prefill.

---

## 6. Rolling 64-Step OOD Precision Circuit Breaker

To prevent negative-return I/O waste on out-of-distribution inputs (unseen scripts, dense minified JSON, adversarial noise), run a lightweight per-decode-step state machine (`qwen4_lookahead/circuit_breaker.py`):

- **Window**: Rolling FIFO of the last **`window_steps = 64` decode steps** (one `(step_hits, step_wasted)` entry per generated token across all 39 layers; **never** per individual prefetch).
- **Warmup guard**: Evaluated only once `window_steps_filled >= 8` (`min_steps`) AND `issued >= 128` (`min_prefetches`). Let $p_{64} = \text{hits}_{64} / \text{issued}_{64}$.
- **Escalation & Bypass**:
  - **Hard bypass**: If $p_{64} < 0.50$ (`hard_bypass_precision`), enter immediate bypass (`0` prefetches) for `cooldown_steps = 64` decode steps.
  - **Level-1 escalation**: If $p_{64} < 0.65$ (`min_precision`) and not yet escalated, raise $\tau_{\text{active}} \leftarrow \min(0.95, \tau_{\text{active}} + 0.08)$ (`tau_step = 0.08`, `max_tau = 0.95`) and reset the window.
  - **Level-2 bypass**: If precision remains $< 0.65$ after escalation, enter full bypass for `cooldown_steps = 64` decode steps.
- **Recovery**: After cooldown, resume cautiously at $\tau_{\text{active}} = \min(\tau_{\text{base}} + 0.08, 0.95)$; once rolling precision stays $\ge 0.75$ (`recover_precision`), step back to $\tau_{\text{base}}$.

On adversarial OOD inputs (`ja_ood + json_ood` at $\tau = 0.35$ on M1 Pro 16GB), this circuit breaker cuts wasted SSD reads by **`-67.6%`** (`6,807 -> 2,206`) and recovers **`+5.7%`** end-to-end speed (`+15.7%` on Japanese OOD).

---

## 7. Engine-Specific Hook Points

| Engine | Capture Hook (`x_mix`, `h_hc`, `z_prev`) | Async Prefetch Dispatch | Resident Set Query |
|---|---|---|---|
| **`oMLX` (Apple Silicon MLX)** | `layer.mlp_hyper_connection.__call__` + `layer.mlp.gate.__call__` (with `x @ router_wt` fallback for MTP `_VERIFIER._feed_forward`) | Submit Layer `L` expert slab reads on `moe_expert_offload._io_pool()` into `pending_ahead[L]` dict (draining after `OffloadSwitchGLU._forward` demand reads) | `layer.mlp.switch_mlp.cache.slot_of` |
| **`SGLang 1.0+` (`--enable-paged-experts`)** | `Qwen4ExpLayerExtensionMixin._ffn_mix` (`mlp_hyper_connection.mix`) + `mlp.gate` | Stage Layer `L` cold experts from `PagedExpertsMoEMethod.store.host` onto dedicated `prefetch_h2d_stream` (double-buffered 16-slot GPU pool) or `TieredExpertStore` `read_ahead()` | `policy.resident` (Eager) / `device_residency.expert_slot >= 0` (CUDA Graph) |
| **`Strata` (`Foresight` / `MEP`)** | Layer `L-1` post-HC mixed state + 4-stream HC buffer + router logits | Feed `z_hat` candidates + `m_thresh(L, tau)` directly into Strata's lookahead prefetch queue | Layer `L` resident expert bitmap |
| **`llama.cpp` / Custom C++** | `ggml` graph callback after `mlp_hc_mix` and `ffn_moe_gate` | Push `(L, expert_id)` to async `pread` / `cudaMemcpyAsync` worker ring | Layer `L` LRU slot table |
