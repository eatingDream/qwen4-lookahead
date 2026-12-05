# Repository Guide (`qwen4-lookahead`)

Cross-layer 4-stream HyperConnection MoE expert lookahead router and multi-backend offloading accelerator for `Qwen/Qwen4-35B-A3B` (`oMLX`, `Strata`, `SGLang`, PyTorch/CUDA).

## Verification

```bash
sha256sum -c SHA256SUMS.txt   # macOS: shasum -a 256 -c SHA256SUMS.txt
scripts/check_sanitized.sh
pytest -q tests/test_integrations.py -k "not safetensors_cpp_header_contract"
```

## Boundaries

- **Immutable ruler**: Never modify `autoresearch/prepare_and_judge.py` or weaken evaluation/parity assertions.
- **0-bit lossless default**: Mode A (`--mode lossless`) stages prefetches exclusively in staging buffers and must never mutate resident LFU slots or native router logits.
- **Public hygiene**: Zero personal emails, tokens, local home paths, or internal notes; large `.safetensors` weights stay in GitHub Releases (`SHA256SUMS.weights.txt`), not git history.
- **Canonical docs**: Keep `README.md`, `docs/TECHNICAL_REPORT.md`, and `docs/X_ARTICLE.md` aligned with sanitized JSON logs in `benchmarks/`.
