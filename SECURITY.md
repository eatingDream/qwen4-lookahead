# Security Policy

## Supported versions

Security fixes apply to the latest release (`v1.0.0+`) and `main`.

## Reporting a vulnerability

Please **do not open a public issue**. Report vulnerabilities privately via GitHub:
**Security → Report a vulnerability** (<https://github.com/eatingDream/qwen4-lookahead/security/advisories/new>).

Include reproduction steps, affected files, and impact. Verified fixes are released together with an advisory.

## Scope

In scope: safetensors parsing and host/device memory handling (`integrations/strata/qwen4_lookahead_strata.hpp`, `integrations/strata/strata_v0226_qwen4_lookahead.patch`), runtime adapters (`qwen4_lookahead/`, `integrations/sglang/`), benchmark/evaluation scripts (`scripts/`, `autoresearch/`), CI workflows, and any secret/path leakage.

Out of scope: issues requiring an already-compromised local host or untrusted third-party model weights loaded explicitly by the user.
