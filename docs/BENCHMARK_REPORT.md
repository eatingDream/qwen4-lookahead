# Qwen4-Lookahead Benchmark Report

Generated directly from sanitized JSON logs in `benchmarks/`.

## 1. Offline Sealed Evaluation and Blind OOD Suite (49K vs. 244K)

| Sealed Split | 244K Macro R@8 | 12.5%@0.80 P / R | 12.5%@0.70 P / R |
| --- | ---: | :---: | :---: |
| `sealed_test_tf` | **77.03%** | 91.28% / 31.19% | 87.16% / 36.81% |
| `sealed_test_decode` | **76.91%** | 91.28% / 36.32% | 87.21% / 41.87% |

| Blind OOD Split | 49K Macro R@8 | 244K Macro R@8 | Gain | 244K 12.5%@0.70 Prec | CB Trips (tau=0.70) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `ood_multi` | 74.79% | **77.40%** | +2.61 pt | 77.32% | 0 |
| `ood_long` | 69.48% | **71.73%** | +2.25 pt | 83.38% | 0 |
| `ood_json` | 63.11% | **65.24%** | +2.13 pt | 75.17% | 0 |

## 2. Apple Silicon M1 Pro 16 GB (`oMLX`, 4-bit, 12.5% + `F_NOCACHE`)

| Config | Code | Math | Prose | Sustained | Peak Phys | Live P / R | 0-bit Parity |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Stock oMLX (T=1, Run A) | 4.84 | 5.23 | 4.87 | **4.975 tok/s** | 7.18 GB | — | ref |
| Single-var CTRL (T=1, Run A) | 5.73 | 6.28 | 5.58 | **5.848 tok/s** | 7.76 GB | — | PASS |
| Mode A 49K (T=1, tau=0.80, Run A) | 6.24 | 6.91 | 6.19 | **6.432 tok/s** | 7.10 GB | 87.91% / 33.84% | PASS |
| Paired CTRL (T=1, Run B) | 4.81 | 5.59 | 5.25 | **5.199 tok/s** | 6.78 GB | — | PASS |
| Mode A 49K (T=1, tau=0.80, Run B, paired) | 4.98 | 5.61 | 5.25 | **5.268 tok/s** | 6.89 GB | 87.91% / 33.84% | PASS |
| Mode A 244K (T=1, tau=0.80, Run B, paired) | 4.95 | 5.63 | 4.95 | **5.156 tok/s** | 6.84 GB | 91.64% / 35.76% | PASS |
| Mode A 244K (T=1, tau=0.70, Run B, paired) | 5.22 | 5.77 | 5.50 | **5.489 tok/s** | 6.86 GB | 88.06% / 40.90% | PASS |
| MTP K=2 Stock Default (Run A) | 5.79 | 7.01 | 5.49 | **6.031 tok/s** | 9.47 GB | — | ref |
| MTP K=2 CTRL (Run A) | 5.70 | 7.54 | 5.53 | **6.137 tok/s** | 8.94 GB | — | PASS |
| MTP K=2 + 49K (tau=0.80, Run A) | 6.42 | 7.41 | 6.06 | **6.582 tok/s** | 9.68 GB | 88.96% / 34.25% | PASS |
| MTP K=2 + 49K (tau=0.75, Run A) | 6.46 | 8.06 | 6.44 | **6.907 tok/s** | 9.75 GB | 87.19% / 36.78% | PASS |
| MTP K=2 + 49K (tau=0.70, Run A) | 6.46 | 7.62 | 6.28 | **6.739 tok/s** | 9.40 GB | 84.31% / 40.53% | PASS |
| MTP K=2 + 244K (tau=0.70, Run B, paired) | 6.57 | 7.56 | 6.20 | **6.729 tok/s** | 9.09 GB | 88.86% / 42.01% | PASS |

## 3. `Niko1221/Strata v0.2.26/v0.2.27` (NVIDIA L4, Pure Pinned RAM, UD-Q4_K_M)

| Tier | Arm | Decode Med [min, max] | E2E Med | k=10 R / P | FS Served / Copies |
| --- | --- | ---: | ---: | :---: | ---: |
| `K37` | `stock_default` | **48.790** [48.359, 49.374] | 44.332 | — | — |
| `K37` | `fs_off` | **50.646** [49.102, 50.867] | 46.318 | — | — |
| `K37` | `native_fs` | **49.771** [49.059, 50.045] | 45.506 | 0.542 / 0.323 | 102,127 / 202,682 (50.4%) |
| `K37` | `lookahead_fs` | **49.762** [48.879, 50.241] | 45.620 | 0.693 / 0.447 | 110,781 / 200,775 (55.2%) |
| `K37` | `lookahead_fs_gated (tau=0.80)` | **51.456** [50.873, 51.714] | 47.052 | 0.694 / 0.447 | 124,997 / 141,952 (88.1%) |
| `K74` | `stock_default` | **57.077** [56.992, 57.760] | 52.120 | — | — |
| `K74` | `fs_off` | **57.790** [57.322, 58.142] | 52.807 | — | — |
| `K74` | `native_fs` | **54.107** [53.899, 54.689] | 50.097 | 0.500 / 0.241 | 61,848 / 169,197 (36.6%) |
| `K74` | `lookahead_fs_gated (tau=0.80)` | **54.797** [54.088, 55.232] | 50.752 | 0.637 / 0.341 | 66,191 / 85,794 (77.2%) |
| `auto` | `stock_default` | **67.012** [63.801, 69.270] | 63.745 | — | — |
| `auto` | `native_fs` | **62.139** [62.059, 63.153] | 59.324 | 0.301 / 0.047 | — |
| `auto` | `lookahead_fs_gated (tau=0.80)` | **61.789** [61.033, 62.591] | 59.040 | 0.366 / 0.064 | — |

## 4. `SGLang` Paged Experts (NVIDIA L4, Pure Pinned-RAM NVFP4 Marlin)

| Tier | Arm | E2E Med [min, max] | Precision | Used / Wasted |
| --- | --- | ---: | ---: | ---: |
| `K=32` | off (unmodified PR #55182) | **24.420** [24.338, 24.458] | — | — |
| `K=32` | native (zero-order) | **22.174** [22.117, 22.208] | 44.01% | 83,379 / 106,096 |
| `K=32` | lookahead (49K, ungated) | **25.684** [25.657, 26.486] | 62.33% | 113,623 / 68,672 |
| `K=32` | lookahead (244K, ungated) | **26.673** [26.564, 26.909] | 64.70% | 115,847 / 63,193 |
| `K=32` | lookahead_gated (49K, tau=0.80) | **24.050** [23.999, 24.067] | 89.26% | 68,514 / 8,243 |
| `K=auto` | off (Full L4 22 GB) | **37.061** [37.015, 37.193] | — | — |
| `K=auto` | native (zero-order) | **35.203** [34.932, 36.015] | 28.22% | 6,253 / 15,907 |
| `K=auto` | lookahead_gated (tau=0.80) | **35.945** [35.760, 36.113] | 79.00% | 3,472 / 923 |
| `K=32 disk` | FP8 disk-spilled off | **5.849** [5.563, 5.891] | — | — |
| `K=32 disk` | FP8 disk-spilled native | **5.221** [5.141, 5.282] | 54.43% | 166 / 139 |
| `K=32 disk` | FP8 disk-spilled lookahead_gated | **5.299** [5.100, 5.323] | 89.42% | 64,771 / 7,664 |

## 5. Standalone PyTorch/CUDA Dual-Stream Reference (NVIDIA L4)

- `cuda_l4_125_stock.json`: sustained=2.842 tok/s | peak_vram=9.24 GiB | 0-bit parity=ref
- `cuda_l4_125_lookahead_t80.json`: sustained=3.015 tok/s | peak_vram=9.25 GiB | 0-bit parity=PASS (384/384)
- `cuda_l4_250_stock.json`: sustained=3.326 tok/s | peak_vram=13.00 GiB | 0-bit parity=ref
- `cuda_l4_250_lookahead_t80.json`: sustained=3.061 tok/s | peak_vram=13.00 GiB | 0-bit parity=PASS (384/384)

## 6. Optional Modes Quality Evaluation (A100-80G)

| Mode | WikiText-2 PPL | GSM8K (N=16) | MATH-500 (N=8) | HumanEval (N=8) | Overall (N=32) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `stock` | 9.9884 | 15/16 (93.8%) | 5/8 (62.5%) | 8/8 (100.0%) | **28/32 (87.5%)** |
| `mode_b` | 10.0127 | 15/16 (93.8%) | 6/8 (75.0%) | 8/8 (100.0%) | **29/32 (90.6%)** |
| `mode_c` | — | 15/16 (93.8%) | 5/8 (62.5%) | 8/8 (100.0%) | **28/32 (87.5%)** |
