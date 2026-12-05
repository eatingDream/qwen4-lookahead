#!/usr/bin/env python3
"""Generate verified Markdown benchmark tables directly from sanitized JSON artifacts in benchmarks/."""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
B = REPO / "benchmarks"


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def _parse_fs_str(fs: str | dict | None) -> str:
    if not fs:
        return "—"
    if isinstance(fs, dict):
        return f"{fs.get('hits', 0):,} / {fs.get('copies', 0):,}"
    m = re.search(r"(\d+)\s+experts served.*?,\s*(\d+)\s+copies", str(fs))
    if m:
        h, c = int(m.group(1)), int(m.group(2))
        pct = 100.0 * h / max(c, 1)
        return f"{h:,} / {c:,} ({pct:.1f}%)"
    return str(fs)[:48]


def main() -> None:
    print("# Qwen4-Lookahead Benchmark Report\n")
    print("Generated directly from sanitized JSON logs in `benchmarks/`.\n")

    print("## 1. Offline Sealed Evaluation and Blind OOD Suite (49K vs. 244K)\n")
    s244 = _load(B / "sealed/sealed_244k_eval.json")
    p2 = _load(B / "sealed/dev_and_ood_244k_report.json")
    if s244:
        print("| Sealed Split | 244K Macro R@8 | 12.5%@0.80 P / R | 12.5%@0.70 P / R |")
        print("| --- | ---: | :---: | :---: |")
        for sp in ("sealed_test_tf", "sealed_test_decode"):
            r = s244.get(sp) or {}
            if not r:
                continue
            r8 = r.get("macro_recall_at_8", 0.0) * 100
            c125 = (r.get("cache_sim") or {}).get("res_125permil") or {}
            m80 = c125.get("0.80") or {}
            m70 = c125.get("0.70") or {}
            print(
                f"| `{sp}` | **{r8:.2f}%** | "
                f"{m80.get('miss_precision',0)*100:.2f}% / {m80.get('miss_recall',0)*100:.2f}% | "
                f"{m70.get('miss_precision',0)*100:.2f}% / {m70.get('miss_recall',0)*100:.2f}% |"
            )
    if p2 and "ood_244k" in p2 and "ood_49k" in p2:
        print("\n| Blind OOD Split | 49K Macro R@8 | 244K Macro R@8 | Gain | 244K 12.5%@0.70 Prec | CB Trips (tau=0.70) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for sp in ("ood_multi", "ood_long", "ood_json"):
            v1 = p2["ood_49k"].get(sp) or {}
            v2 = p2["ood_244k"].get(sp) or {}
            cb_d = (p2.get("ood_circuit_breaker_sim") or {}).get(sp, {}).get("at_dev_tau") or {}
            if v1 and v2:
                r1, r2 = v1.get("macro_recall_at_8", 0) * 100, v2.get("macro_recall_at_8", 0) * 100
                p70 = cb_d.get("miss_precision", 0) * 100
                cb = (cb_d.get("cb_aggregated") or {}).get("bypass_trips", 0)
                print(f"| `{sp}` | {r1:.2f}% | **{r2:.2f}%** | +{r2-r1:.2f} pt | {p70:.2f}% | {cb} |")

    print("\n## 2. Apple Silicon M1 Pro 16 GB (`oMLX`, 4-bit, 12.5% + `F_NOCACHE`)\n")
    rows1 = [
        ("Stock oMLX (T=1, Run A)", B / "omlx/m1_t1_125_stock_default.json"),
        ("Single-var CTRL (T=1, Run A)", B / "omlx/m1_t1_125_ctrl_noslow.json"),
        ("Mode A 49K (T=1, tau=0.80, Run A)", B / "omlx/m1_t1_125_lookahead_49k_t80.json"),
        ("Paired CTRL (T=1, Run B)", B / "omlx/m1_t1_125_batt_ctrl.json"),
        ("Mode A 49K (T=1, tau=0.80, Run B, paired)", B / "omlx/m1_t1_125_batt_49k_t80.json"),
        ("Mode A 244K (T=1, tau=0.80, Run B, paired)", B / "omlx/m1_t1_125_batt_244k_t80.json"),
        ("Mode A 244K (T=1, tau=0.70, Run B, paired)", B / "omlx/m1_t1_125_batt_244k_t70.json"),
        ("MTP K=2 Stock Default (Run A)", B / "omlx/m1_mtp_k2_stock_default.json"),
        ("MTP K=2 CTRL (Run A)", B / "omlx/m1_mtp_k2_ctrl_noslow.json"),
        ("MTP K=2 + 49K (tau=0.80, Run A)", B / "omlx/m1_mtp_k2_lookahead_49k_t80.json"),
        ("MTP K=2 + 49K (tau=0.75, Run A)", B / "omlx/m1_mtp_k2_lookahead_49k_t75.json"),
        ("MTP K=2 + 49K (tau=0.70, Run A)", B / "omlx/m1_mtp_k2_lookahead_49k_t70.json"),
        ("MTP K=2 + 244K (tau=0.70, Run B, paired)", B / "omlx/m1_mtp_k2_batt_244k_t70.json"),
    ]
    print("| Config | Code | Math | Prose | Sustained | Peak Phys | Live P / R | 0-bit Parity |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |")
    for lbl, path in rows1:
        d = _load(path)
        if not d:
            continue
        per = {r["domain"]: r["decode_tok_s"] for r in d["prompts"]}
        tel = d.get("lookahead_telemetry") or {}
        pr = f"{tel['miss_precision']*100:.2f}% / {tel['miss_recall']*100:.2f}%" if "miss_precision" in tel else "—"
        par = d.get("parity_0bit_all_pass")
        if par is None:
            par = d.get("parity_verified_0bit")
        par_s = "ref" if par is None else ("PASS" if par else "FAIL")
        print(f"| {lbl} | {per['code']:.2f} | {per['math']:.2f} | {per['prose']:.2f} | **{d['sustained_decode_tok_s']:.3f} tok/s** | {d['max_phys_footprint_gb']:.2f} GB | {pr} | {par_s} |")

    print("\n## 3. `Niko1221/Strata v0.2.26/v0.2.27` (NVIDIA L4, Pure Pinned RAM, UD-Q4_K_M)\n")
    st_rows = [
        ("K37", "stock_default", B / "strata/strata_K37_stock_default.json"),
        ("K37", "fs_off", B / "strata/strata_K37_fs_off.json"),
        ("K37", "native_fs", B / "strata/strata_K37_native_fs.json"),
        ("K37", "lookahead_fs", B / "strata/strata_K37_lookahead_fs.json"),
        ("K37", "lookahead_fs_gated (tau=0.80)", B / "strata/strata_K37_lookahead_fs_gated.json"),
        ("K74", "stock_default", B / "strata/strata_K74_stock_default.json"),
        ("K74", "fs_off", B / "strata/strata_K74_fs_off.json"),
        ("K74", "native_fs", B / "strata/strata_K74_native_fs.json"),
        ("K74", "lookahead_fs_gated (tau=0.80)", B / "strata/strata_K74_lookahead_fs_gated.json"),
        ("auto", "stock_default", B / "strata/strata_auto_stock_default.json"),
        ("auto", "native_fs", B / "strata/strata_auto_native_fs.json"),
        ("auto", "lookahead_fs_gated (tau=0.80)", B / "strata/strata_auto_lookahead_fs_gated.json"),
    ]
    print("| Tier | Arm | Decode Med [min, max] | E2E Med | k=10 R / P | FS Served / Copies |")
    print("| --- | --- | ---: | ---: | :---: | ---: |")
    for tier, lbl, path in st_rows:
        d = _load(path)
        if not d:
            continue
        tel = d.get("telemetry") or {}
        rp = f"{tel['lookahead_recall']:.3f} / {tel['lookahead_precision']:.3f}" if tel.get("lookahead_recall") is not None else "—"
        fs_s = _parse_fs_str(tel.get("foresight_final") or tel.get("foresight_final_raw"))
        print(f"| `{tier}` | `{lbl}` | **{d['decode_tok_s_median']:.3f}** [{d['decode_tok_s_min']:.3f}, {d['decode_tok_s_max']:.3f}] | {d['e2e_tok_s_median']:.3f} | {rp} | {fs_s} |")

    print("\n## 4. `SGLang` Paged Experts (NVIDIA L4, Pure Pinned-RAM NVFP4 Marlin)\n")
    srows = [
        ("K=32", "off (unmodified PR #55182)", B / "sglang/sglang_nvfp4_K32_off.json"),
        ("K=32", "native (zero-order)", B / "sglang/sglang_nvfp4_K32_native.json"),
        ("K=32", "lookahead (49K, ungated)", B / "sglang/sglang_nvfp4_K32_lookahead_49k.json"),
        ("K=32", "lookahead (244K, ungated)", B / "sglang/sglang_nvfp4_K32_lookahead_244k.json"),
        ("K=32", "lookahead_gated (49K, tau=0.80)", B / "sglang/sglang_nvfp4_K32_lookahead_gated.json"),
        ("K=auto", "off (Full L4 22 GB)", B / "sglang/sglang_nvfp4_Kauto_off.json"),
        ("K=auto", "native (zero-order)", B / "sglang/sglang_nvfp4_Kauto_native.json"),
        ("K=auto", "lookahead_gated (tau=0.80)", B / "sglang/sglang_nvfp4_Kauto_lookahead_gated.json"),
        ("K=32 disk", "FP8 disk-spilled off", B / "sglang/sglang_fp8_disk_K32_off.json"),
        ("K=32 disk", "FP8 disk-spilled native", B / "sglang/sglang_fp8_disk_K32_native.json"),
        ("K=32 disk", "FP8 disk-spilled lookahead_gated", B / "sglang/sglang_fp8_disk_K32_lookahead_gated.json"),
    ]
    print("| Tier | Arm | E2E Med [min, max] | Precision | Used / Wasted |")
    print("| --- | --- | ---: | ---: | ---: |")
    for tier, lbl, path in srows:
        d = _load(path)
        if not d:
            continue
        ps = d.get("precopy_stats") or {}
        cnt = ps.get("counts") or {}
        pr = f"{ps['precision']*100:.2f}%" if ps.get("precision") is not None else "—"
        uw = f"{cnt.get('used',0):,} / {cnt.get('wasted',0):,}" if cnt else "—"
        print(f"| `{tier}` | {lbl} | **{d['e2e_tok_s_median']:.3f}** [{d['e2e_tok_s_min']:.3f}, {d['e2e_tok_s_max']:.3f}] | {pr} | {uw} |")

    print("\n## 5. Standalone PyTorch/CUDA Dual-Stream Reference (NVIDIA L4)\n")
    for fn in ("cuda_l4_125_stock.json", "cuda_l4_125_lookahead_t80.json", "cuda_l4_250_stock.json", "cuda_l4_250_lookahead_t80.json"):
        d = _load(B / "cuda" / fn)
        if d:
            par = d.get("parity_0bit_all_pass")
            par_s = "ref" if par is None else ("PASS (384/384)" if par else "FAIL")
            print(f"- `{fn}`: sustained={d['sustained_decode_tok_s']:.3f} tok/s | peak_vram={d.get('peak_vram_gib', 0):.2f} GiB | 0-bit parity={par_s}")

    p5 = _load(B / "optional_modes/a100_quality_summary.json")
    if p5:
        print("\n## 6. Optional Modes Quality Evaluation (A100-80G)\n")
        print("| Mode | WikiText-2 PPL | GSM8K (N=16) | MATH-500 (N=8) | HumanEval (N=8) | Overall (N=32) |")
        print("| --- | ---: | ---: | ---: | ---: | ---: |")
        for m in ("stock", "mode_b", "mode_c"):
            md = p5["modes"][m]
            ppl = f"{md['wikitext2_ppl']['ppl']:.4f}" if md.get("wikitext2_ppl") else "—"
            g, ma, he = md["gsm8k"], md["math500"], md["humaneval"]
            tot = g["correct"] + ma["correct"] + he["correct"]
            print(f"| `{m}` | {ppl} | {g['correct']}/{g['n']} ({g['score']*100:.1f}%) | {ma['correct']}/{ma['n']} ({ma['score']*100:.1f}%) | {he['correct']}/{he['n']} ({he['score']*100:.1f}%) | **{tot}/32 ({tot/32*100:.1f}%)** |")


if __name__ == "__main__":
    main()
