# Qwen4-Lookahead

**Universal 41.46 MB FP16 cross-layer 4-stream HyperConnection MoE expert lookahead router and multi-backend offloading accelerator for `Qwen/Qwen4-35B-A3B` across Apple Silicon `oMLX` (T=1 and native MTP), `Niko1221/Strata`, `SGLang` Paged Experts, and standalone PyTorch/CUDA.**

[![CI](https://github.com/eatingDream/qwen4-lookahead/actions/workflows/ci.yml/badge.svg)](https://github.com/eatingDream/qwen4-lookahead/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/eatingDream/qwen4-lookahead?color=2563EB)](https://github.com/eatingDream/qwen4-lookahead/releases/latest)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-2563EB.svg)](LICENSE)
[![Weights: 41.46 MB FP16](https://img.shields.io/badge/Weights-41.46%20MB%20FP16-475569.svg)](SHA256SUMS.weights.txt)
[![Mode A: 0-Bit Lossless](https://img.shields.io/badge/Mode%20A-0--Bit%20Lossless-2A9D8F.svg)](docs/TECHNICAL_REPORT.md)

> **[Read the Technical Report (`docs/TECHNICAL_REPORT.md`)](docs/TECHNICAL_REPORT.md)** for full architectural analysis, mathematical formulation, data scaling and OOD generalization ablations, runtime integration design, and operating boundaries.

---

## Summary of Results

A shared 41.46 MB FP16 predictor architecture (`lookahead_routers.safetensors`, 234 tensors; shipped as the default 244K checkpoint alongside the 49K ablation archive) accelerates all four offloading runtimes under constrained memory residency while preserving bit-exact greedy parity in default Mode A:

![Throughput Across Four Offloading Runtimes](assets/fig1_hero_multi_engine_bar.png)

| Runtime & Hardware | Residency / Quantization | Baseline | Zero-Order Lookahead | **Qwen4-Lookahead (Mode A)** | Gain | Verification |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| **`oMLX` (M1 Pro 16 GB, `T=1`)** | 12.5% + `F_NOCACHE` (`oQ4e-mtp`, 7.1 GB phys) | 4.98 tok/s (CTRL 5.85) | — | **6.43 tok/s** (49K); 244K live **91.6% P / 35.8% R** (`tau=0.80`), **88.1% P / 40.9% R** (`tau=0.70`) | **+10.0% pure / +29.3% vs stock** | 384/384 0-bit |
| **`oMLX` + MTP `K=2` (M1 Pro 16 GB)** | 12.5% + `F_NOCACHE` (`oQ4e-mtp`) | 6.03 tok/s (CTRL 6.14) | — | **6.91 tok/s** (49K, `tau=0.75`); 244K live **88.9% P / 42.0% R** (`tau=0.70`) | **+12.6% pure / +14.5% vs stock MTP** (+38.8% vs T=1) | 384/384 0-bit |
| **`Strata v0.2.26/27` (L4, Pure RAM)** | `K37` (6.6–8.5 GiB VRAM, `UD-Q4_K_M`) | 48.79 [48.36, 49.37] | 49.77 [49.06, 50.05] (50.4% hit/copy) | **51.46 [50.87, 51.71]** (88.1% hit/copy, -30% copies) | **+5.5% vs stock / +3.4% vs native** | 306/306 byte-exact |
| **`SGLang` PR `#55182` (L4, Pure RAM)** | `K=32` (12.5% GPU, `NVFP4` Marlin, CUDA Graph) | 24.42 [24.34, 24.46] | 22.17 [22.12, 22.21] (-9.2%, 44.0% prec) | **26.67 [26.56, 26.91]** (244K, ungated, 64.7% prec, -40.4% waste) | **+9.2% vs off / +20.3% vs native** | Staging-only |
| **PyTorch/CUDA (L4)** | 12.5% GPU, dual-stream H2D | 2.84 tok/s | — | **3.02 tok/s** | **+6.1% pure** | 384/384 0-bit |

![Measured Decode Throughput Comparison](assets/demo_before_after_speed.gif)

---

## Architecture Overview

`Qwen/Qwen4-35B-A3B` routes residual state through 4-stream HyperConnections (`hc = 4`, width 8192) and a second-block (0-indexed Layer 1) 20.48B hashed n-gram PLE table. Conventional zero-order predictors project only the collapsed 2048-d activation (`W_router_L @ x_{L-1}`), omitting the remaining cross-stream routing state and degrading SGLang throughput by -9.2%.

Qwen4-Lookahead combines the frozen Layer-L router prior with a rank-64 residual over all four HyperConnection streams plus previous-layer router logits, paired with out-of-fold Platt margin calibration, staging-only isolation, and a rolling 64-step OOD circuit breaker:

![Cross-Layer MoE Prefetch Pipeline](assets/demo_pipeline_overlap.gif)

---

## Operating Boundaries

We report all 13 evaluated regimes transparently—including where speculative prefetching should remain disabled:

![PCIe Transfer Efficiency and Operating Envelope](assets/fig4_pcie_and_envelope.png)

- **Enable Lookahead** on low/mid residency offloading backed by pinned host RAM or `F_NOCACHE` NVMe (`oMLX 12.5% + F_NOCACHE`, `Strata K37`, `SGLang K=32 NVFP4`, `PyTorch CUDA 12.5%`).
- **Leave Precopy Off** at high GPU residency (`~80%+` hit: `Strata K74/auto`, `SGLang K=auto`, `CUDA 25%`), on 16 GB Macs without `F_NOCACHE` or at 25% cache (`79.8%` hit rate, where CTRL without lookahead is faster at 8.09 vs. 5.99 tok/s), and whenever cold experts spill to slow virtual disk (`SGLang` disk-tiered FP8 on 53 GiB RAM).

---

## Installation & Quickstart

Download the pre-trained weights from **[GitHub Releases (`v1.0.0`)](https://github.com/eatingDream/qwen4-lookahead/releases/tag/v1.0.0)**:
- `lookahead_routers.safetensors` + `lookahead_config.json` — default **244K** checkpoint (41.46 MB FP16, recommended)
- `lookahead_routers_49k_ablation.safetensors` + `lookahead_config_49k_ablation.json` — optional **49K** ablation archive (41.46 MB FP16, for reproducing `49K vs 244K` ablations and M1 Pro 49K comparisons)

```bash
# Apple Silicon (MLX / oMLX)
pip install -e ".[mlx]"

# NVIDIA CUDA (PyTorch / Transformers / SGLang)
pip install -e ".[cuda]"

# Run lossless Mode A on a 16 GB Mac (~6.9-7.1 GB RAM)
qwen4-lookahead \
  --backend mlx \
  --model /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --weights ./lookahead_routers.safetensors \
  --mode lossless \
  --resident-fraction 0.125 \
  --tau 0.70 \
  --prompt "Write a thread-safe LRU cache in Python."
```

Switchable CLI modes:
- `--mode lossless` (default, production): Staging-only cross-layer lookahead + 64-step OOD circuit breaker.
- `--mode fast-cache` (experimental): Skips cold tail experts below normalized weight `0.045` (`+0.243%` WikiText-2 PPL, 29/32 vs. 28/32 on A100 quality gate).
- `--mode concise-think` (experimental): Thinking budget + adaptive early-stop (28/32 on A100 quality gate; 1.49x E2E on M1 Pro multi-step reasoning).
- `--mode turbo` (experimental): Combines all three modes.

---

## Documentation & Repository Layout

- **[`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md)** — Full technical report with all figures, animations, and ablations
- **[`docs/X_ARTICLE.md`](docs/X_ARTICLE.md)** — Published X Article canonical source ([live article](https://x.com/eating_dream/status/2129039358066135070))
- **[`docs/REPRODUCING.md`](docs/REPRODUCING.md)** — End-to-end training, multi-engine benchmarking, and checksum verification commands
- **[`docs/BENCHMARK_REPORT.md`](docs/BENCHMARK_REPORT.md)** — Auto-generated tables from sanitized logs in `benchmarks/`
- **[`docs/INTEGRATION_SPEC.md`](docs/INTEGRATION_SPEC.md)** — Safetensors format and runtime integration specification
- **`qwen4_lookahead/`** — MLX/oMLX and PyTorch/CUDA runtime, circuit breaker, concise-think controller, and CLI
- **`integrations/strata/`** — C++20 safetensors loader (`qwen4_lookahead_strata.hpp`) and async CUDA side-stream patch (`strata_v0226_qwen4_lookahead.patch`)
- **`integrations/sglang/`** — CUDA-Graph-safe `precopy_experts` plugin (`qwen4_lookahead_precopy.py`) and Paged Experts adapter
- **`scripts/`** — Training (`train_lookahead.py`), multi-engine benchmarks (`bench_omlx.py`, `bench_omlx_mtp.py`, `bench_strata.py`, `bench_sglang.py`, `bench_cuda.py`), optional modes evaluation (`eval_optional_modes.py`), and summary generator (`summarize_benchmarks.py`)
- **`autoresearch/prepare_and_judge.py`** — Frozen evaluation ruler (`SHA256SUMS.txt`)
- **`benchmarks/`** — Sanitized JSON benchmark records across all evaluated runtimes
- **`SHA256SUMS.txt` / `SHA256SUMS.weights.txt`** — Checksums for tracked artifacts and GitHub Releases weight assets (`lookahead_routers.safetensors` default 244K + optional `lookahead_routers_49k_ablation.safetensors` 49K ablation)
- **[`SECURITY.md`](SECURITY.md)** / **[`AGENTS.md`](AGENTS.md)** — Security disclosure policy and agent/contributor verification guide

## License

MITNC-1.0 — see [LICENSE](LICENSE).
