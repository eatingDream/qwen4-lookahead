# Reproducing Qwen4-Lookahead Benchmarks & Artifacts

This guide collects all artifact checksums, training commands, and multi-runtime benchmark commands referenced in the [Technical Report](TECHNICAL_REPORT.md).

## 1. Download Weights & Verify Checksums

Pre-trained weights are distributed via **GitHub Releases** as flat files:
- **Default checkpoint (244K, recommended)**: `lookahead_routers.safetensors` (41.46 MB) and `lookahead_config.json`
- **Optional ablation archive (49K)**: `lookahead_routers_49k_ablation.safetensors` (41.46 MB) and `lookahead_config_49k_ablation.json` (for reproducing `49K vs 244K` scaling ablations and M1 Pro AC 49K comparisons)

Place all downloaded Release weight files in one directory (for example `release_assets/`) and verify checksums:

```bash
# Verify in-repository integration artifacts and frozen evaluation harness
shasum -a 256 -c SHA256SUMS.txt

# Verify downloaded GitHub Releases weight assets (4/4 files)
(cd release_assets && shasum -a 256 -c ../SHA256SUMS.weights.txt)
```

## 2. Regenerate Summary Tables from Sanitized JSON Logs

```bash
python3 scripts/summarize_benchmarks.py
```

## 3. Apple Silicon 16 GB Mac (`oMLX`, 4-bit `oQ4e-mtp`)

```bash
# Standard single-token decode (T=1, 12.5% residency + F_NOCACHE, 0-bit parity check)
python3 scripts/bench_omlx.py \
  --model-path /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --weights-path ./lookahead_routers.safetensors \
  --resident-fraction 0.125 --max-tokens 128 \
  --mode stock_nocache --out-json ./out/omlx_stock.json

python3 scripts/bench_omlx.py \
  --model-path /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --weights-path ./lookahead_routers.safetensors \
  --resident-fraction 0.125 --tau 0.70 --max-tokens 128 \
  --mode lookahead_nocache \
  --verify-parity-against ./out/omlx_stock.json \
  --out-json ./out/omlx_lookahead.json

# Native Qwen4 Lightning MTP (K=2 fixed) + batched union lookahead
python3 scripts/bench_omlx_mtp.py \
  --model-path /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --weights-path ./lookahead_routers.safetensors \
  --resident-fraction 0.125 --max-tokens 128 \
  --mode lookahead --mtp --mtp-depth 2 --mtp-fixed --tau 0.70 \
  --out-json ./out/omlx_mtp_k2_lookahead.json

# Live 64-step OOD circuit breaker stress test & Mode C concise-think evaluation
python3 scripts/bench_omlx_ood_and_concise.py \
  --model-path /path/to/Qwen4-35B-A3B-oQ4e-mtp \
  --weights-path ./lookahead_routers.safetensors \
  --out-dir ./out/omlx_ood_concise
```

## 4. `Niko1221/Strata v0.2.26 / v0.2.27` (`ForesightSwap`, CUDA)

```bash
# 1. Copy zero-dependency header and apply the opt-in patch to Strata v0.2.26/v0.2.27
cp integrations/strata/qwen4_lookahead_strata.hpp /path/to/Strata/engine/include/strata/core/
git -C /path/to/Strata apply /path/to/qwen4-lookahead/integrations/strata/strata_v0226_qwen4_lookahead.patch

# 2. Rebuild Strata and run 3-round controlled evaluation across K37, K74, and auto tiers
python3 scripts/bench_strata.py \
  --strata-bin /path/to/Strata/build-q4lite/strata \
  --native-gguf /path/to/qwen4-35b-a3b-trunk40.gguf \
  --ple-gguf /path/to/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
  --pack-dir /path/to/pack-trunk40 \
  --expert-profile /path/to/expert-profile.bin \
  --weights ./lookahead_routers.safetensors \
  --tiers K37,K74,auto \
  --arms stock_default,fs_off,native_fs,lookahead_fs,lookahead_fs_gated \
  --rounds 3 --max-tokens 256 --out-dir ./out/strata
```

## 5. `SGLang` Paged Experts (PR `#55182`, Pure Pinned-RAM NVFP4 Marlin)

```bash
python3 scripts/bench_sglang.py \
  --model-path RadixArk/Qwen4-35B-A3B-NVFP4 \
  --weights ./lookahead_routers.safetensors \
  --no-disk --moe-runner-backend marlin \
  --tiers 32,auto \
  --arms off,native,lookahead,lookahead_gated \
  --max-copies 3 --tau 0.80 --rounds 3 --max-new-tokens 256 \
  --out-dir ./out/sglang_nvfp4
```

## 6. Standalone PyTorch/CUDA Reference & Optional Modes Quality Gate

```bash
# Standalone dual-stream CUDA offloading reference
python3 scripts/bench_cuda.py \
  --model-id Qwen/Qwen4-35B-A3B-FP8 \
  --weights-path ./lookahead_routers.safetensors \
  --resident-fraction 0.125 --tau 0.80 \
  --mode lookahead --out-json ./out/cuda_lookahead.json

# Optional modes quality gate (WikiText-2 PPL + GSM8K + MATH-500 + HumanEval on 80 GB GPU)
python3 scripts/eval_optional_modes.py \
  --model-id Qwen/Qwen4-35B-A3B-FP8 \
  --modes stock,mode_b,mode_c \
  --resident-fraction 0.25 --cold-skip-thresh 0.045 --mode-b-min-keep 6 \
  --max-think-tokens 256 --soft-think-tokens 128 \
  --n-gsm8k 16 --n-math 8 --n-humaneval 8 --batch-size 32 --max-new-tokens 640 \
  --out-dir ./out/optional_modes
```

## 7. Training from Scratch & Locked Evaluation

```bash
# Extract routing traces (requires Qwen4-35B-A3B-FP8)
python3 scripts/extract_traces.py --model-id Qwen/Qwen4-35B-A3B-FP8 --out-dir ./traces

# Fit 244K-token 4-fold OOF Reduced-Rank Ridge + Platt margin calibration
python3 scripts/train_lookahead.py --model-id Qwen/Qwen4-35B-A3B-FP8 --v1-dir ./traces --out-dir ./out/train_244k

# Run unit tests
pytest -q tests/
```
