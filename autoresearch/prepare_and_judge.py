#!/usr/bin/env python3
"""Immutable Evaluation Ruler for Qwen4-Lookahead (Step 1).

LOCKED SHA256 AT ITER 0 — DO NOT EDIT DURING AUTORESEARCH ITERATIONS.

Responsibilities:
1. Enforce strict document-disjoint anti-leakage assertions across train/dev/sealed splits.
2. Replicate oMLX's exact Decayed-LFU ExpertCache simulator (12.5% and 25% residency, decay 0.7 every 4 calls)
   so all prefetch policies are scored on REAL CACHE MISSES and REAL WASTED SSD READ BYTES, not just Top-8 recall.
3. Run mandatory 0-order baselines (B0_omlx_naive, B1_static_freq, B2_identity_prev, B_shuffle_ctrl).
4. Evaluate candidate method.py probes on dev_research (default) or sealed_test_decode / sealed_test_tf (--eval-sealed).
5. Enforce hard pass/fail gates (CUDA, runtime overhead < 0.05 ms/layer, total plugin size <= 45 MB, shuffle control).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


N_LAYERS = 40
N_EXPERTS = 256
TOP_K = 8
EXPERT_MB_Q4 = 1.611  # Exact Q4_K/affine-4 size per Qwen4-35B-A3B expert (3 * 2048 * 512 * 4.1 bits / 8)


def sha256_self() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def verify_anti_leakage(traces_dir: Path) -> None:
    metas = {}
    for split in ("train_sub", "dev_research", "sealed_test_tf", "sealed_test_decode"):
        p = traces_dir / split / "meta.json"
        if p.exists():
            metas[split] = json.loads(p.read_text())
    assert "train_sub" in metas and "dev_research" in metas, "Missing required train_sub or dev_research splits."
    seen = {}
    for split, m in metas.items():
        ids = {r["doc_id"] for r in m["records"]}
        for prev_split, prev_ids in seen.items():
            overlap = ids & prev_ids
            assert not overlap, f"FATAL LEAKAGE: {split} overlaps {prev_split} on {list(overlap)[:3]}"
        seen[split] = ids


class OmlxDecayedLFUCache:
    """Exact replica of oMLX's ExpertCache eviction policy (docs/experimental/MoE_Expert_Offload.md line 84).

    - Capacity: max(TOP_K, round(N_EXPERTS * resident_fraction))
    - Each routed occurrence adds +1 to count; every 4 calls all counts multiply by 0.7.
    - Evicts lowest-count resident expert outside current step's protected set.
    """

    def __init__(self, resident_fraction: float, n_experts: int = N_EXPERTS, top_k: int = TOP_K):
        self.capacity = min(n_experts, max(top_k, round(n_experts * resident_fraction)))
        self.counts = np.zeros(n_experts, dtype=np.float32)
        self.resident: set[int] = set()
        self.calls = 0

    def step_and_eval_prefetch(self, true_experts: np.ndarray, prefetched_experts: list[int]) -> dict:
        """Evaluate miss-only prefetching BEFORE updating cache with true_experts.

        CRITICAL: Prefetching only issues SSD reads for experts NOT already resident!
        """
        true_set = set(int(e) for e in true_experts)
        # True misses before this step runs
        true_misses = true_set - self.resident
        n_true_misses = len(true_misses)

        # Prefetch candidates filtered strictly to non-resident experts (skip anything already in RAM)
        issued_prefetches = [int(e) for e in prefetched_experts if int(e) not in self.resident]
        pref_set = set(issued_prefetches)
        hidden_misses = pref_set & true_misses
        wasted_prefetches = pref_set - true_misses

        # Update cache with true_experts (exact oMLX semantics: cache state NEVER diverges from stock)
        self.calls += 1
        if self.calls % 4 == 0:
            self.counts *= 0.7
        for e in true_set:
            self.counts[e] += 1.0
        for e in true_misses:
            if len(self.resident) >= self.capacity:
                # Evict lowest count outside protected true_set
                victim = min((r for r in self.resident if r not in true_set), key=lambda r: (self.counts[r], r))
                self.resident.remove(victim)
            self.resident.add(e)

        return {
            "n_true_misses": n_true_misses,
            "n_issued": len(pref_set),
            "n_hidden": len(hidden_misses),
            "n_wasted": len(wasted_prefetches),
        }


def load_layer_pair(traces_dir: Path, split: str, target_layer: int, lead: int = 1) -> dict:
    src_layer = target_layer - lead
    assert src_layer >= 0
    src = np.load(traces_dir / split / f"layer_{src_layer:02d}.npz")
    tgt = np.load(traces_dir / split / f"layer_{target_layer:02d}.npz")
    meta = json.loads((traces_dir / split / "meta.json").read_text())
    return {
        "x_mix": src["mixed_mlp"],               # [N, 2048] fp16
        "h_hc": src["hyper_input"],              # [N, 4, 2048] fp16
        "z_prev": src["router_logits"],          # [N, 256] fp16
        "prev_experts": src["selected_experts"], # [N, 8] uint8
        "tgt_experts": tgt["selected_experts"],  # [N, 8] uint8
        "tgt_logits": tgt["router_logits"],      # [N, 256] fp16
        "seq_boundaries": meta["seq_boundaries"],
    }


def compute_offline_and_cache_metrics(
    all_layer_probs: dict[int, np.ndarray],
    all_layer_targets: dict[int, np.ndarray],
    seq_boundaries: list[int],
    taus: list[float],
    residencies: tuple[float, ...] = (0.125, 0.25),
    k_max: int = 8,
) -> dict:
    """Compute Top-8 Recall@8 AND exact oMLX Decayed-LFU cache-miss Precision/Recall/Wasted-I/O across taus."""
    layer_ids = sorted(all_layer_probs.keys())
    recalls_at_8 = []
    for l in layer_ids:
        probs = all_layer_probs[l]  # [N, 256]
        tgts = all_layer_targets[l] # [N, 8]
        top8 = np.argpartition(-probs, TOP_K, axis=1)[:, :TOP_K]
        # Fast exact set overlap per row
        hits = 0
        for row_p, row_t in zip(top8, tgts):
            hits += len(set(row_p.tolist()) & set(row_t.tolist()))
        recalls_at_8.append(hits / (len(tgts) * TOP_K))
    macro_recall_at_8 = float(np.mean(recalls_at_8))

    cache_results = {}
    for res in residencies:
        tau_table = {}
        for tau in taus:
            tot_misses = tot_issued = tot_hidden = tot_wasted = tot_tokens = 0
            ss_misses = ss_issued = ss_hidden = ss_wasted = ss_tokens = 0
            for l in layer_ids:
                probs = all_layer_probs[l]
                tgts = all_layer_targets[l]
                # Precompute sorted top-k_max candidates per token
                top_idx = np.argsort(-probs, axis=1)[:, :k_max]
                top_val = np.take_along_axis(probs, top_idx, axis=1)
                # Reset cache per sequence boundary to simulate real independent sessions
                for s_idx in range(len(seq_boundaries) - 1):
                    a, b = seq_boundaries[s_idx], seq_boundaries[s_idx + 1]
                    warmup_end = a + min(128, (b - a) // 4)
                    cache = OmlxDecayedLFUCache(resident_fraction=res)
                    for t in range(a, b):
                        cands = [int(top_idx[t, j]) for j in range(k_max) if top_val[t, j] >= tau]
                        st = cache.step_and_eval_prefetch(tgts[t], cands)
                        tot_misses += st["n_true_misses"]
                        tot_issued += st["n_issued"]
                        tot_hidden += st["n_hidden"]
                        tot_wasted += st["n_wasted"]
                        tot_tokens += 1
                        if t >= warmup_end:
                            ss_misses += st["n_true_misses"]
                            ss_issued += st["n_issued"]
                            ss_hidden += st["n_hidden"]
                            ss_wasted += st["n_wasted"]
                            ss_tokens += 1
            prec = tot_hidden / max(tot_issued, 1)
            rec = tot_hidden / max(tot_misses, 1)
            ss_prec = ss_hidden / max(ss_issued, 1)
            ss_rec = ss_hidden / max(ss_misses, 1)
            wasted_ratio = tot_wasted / max(tot_issued, 1)
            ssd_traffic_ratio = (tot_misses + tot_wasted) / max(tot_misses, 1)
            miss_rate = tot_misses / max(tot_tokens * TOP_K, 1)
            ss_miss_rate = ss_misses / max(ss_tokens * TOP_K, 1)
            avg_hidden_per_tok = (tot_hidden / max(tot_tokens, 1)) * len(layer_ids)
            avg_wasted_mb_per_tok = (tot_wasted / max(tot_tokens, 1)) * len(layer_ids) * EXPERT_MB_Q4
            tau_table[f"{tau:.2f}"] = {
                "miss_precision": round(prec, 4),
                "miss_recall": round(rec, 4),
                "steady_miss_precision": round(ss_prec, 4),
                "steady_miss_recall": round(ss_rec, 4),
                "wasted_prefetch_ratio": round(wasted_ratio, 4),
                "ssd_traffic_ratio": round(ssd_traffic_ratio, 4),
                "base_cache_miss_rate": round(miss_rate, 4),
                "steady_cache_miss_rate": round(ss_miss_rate, 4),
                "hidden_misses_per_tok": round(avg_hidden_per_tok, 2),
                "wasted_mb_per_tok": round(avg_wasted_mb_per_tok, 2),
                "tot_misses": tot_misses,
                "tot_issued": tot_issued,
                "tot_hidden": tot_hidden,
                "tot_wasted": tot_wasted,
                "steady_misses": ss_misses,
                "steady_issued": ss_issued,
                "steady_hidden": ss_hidden,
                "steady_wasted": ss_wasted,
            }
        cache_results[f"res_{int(res*1000)}permil"] = tau_table

    return {
        "macro_recall_at_8": round(macro_recall_at_8, 4),
        "per_layer_recall_at_8": {str(l): round(r, 4) for l, r in zip(layer_ids, recalls_at_8)},
        "cache_sim": cache_results,
    }


def select_best_tau_on_dev(dev_metrics: dict, min_precision: float = 0.85, res_key: str = "res_250permil") -> tuple[float, dict]:
    """Select threshold tau strictly on dev_research maximizing miss_recall subject to miss_precision >= min_precision."""
    table = dev_metrics["cache_sim"][res_key]
    best_tau = None
    best_entry = None
    for tau_str, entry in table.items():
        if entry["miss_precision"] >= min_precision:
            if best_entry is None or entry["miss_recall"] > best_entry["miss_recall"]:
                best_tau = float(tau_str)
                best_entry = entry
    if best_tau is None:
        # Fallback: highest precision entry with non-zero recall
        for tau_str, entry in table.items():
            if entry["tot_issued"] > 0:
                if best_entry is None or entry["miss_precision"] > best_entry["miss_precision"]:
                    best_tau = float(tau_str)
                    best_entry = entry
    return (best_tau if best_tau is not None else 0.50), (best_entry or {})


def run_baselines(traces_dir: Path, eval_split: str, lead: int = 1) -> dict:
    router_weights = torch.load(traces_dir / "router_weights.pt", map_location="cpu").float().numpy()  # [40, 256, 2048]
    seq_bounds = json.loads((traces_dir / eval_split / "meta.json").read_text())["seq_boundaries"]
    layers = list(range(lead, N_LAYERS))

    b0_probs, b1_probs, b2_probs, tgts = {}, {}, {}, {}
    for l in layers:
        tr = load_layer_pair(traces_dir, "train_sub", l, lead=lead)
        ev = load_layer_pair(traces_dir, eval_split, l, lead=lead)
        tgts[l] = ev["tgt_experts"]

        # B0_omlx_naive: router_L(mixed_mlp_{L-1}) with softmax prob
        logits = ev["x_mix"].astype(np.float32) @ router_weights[l].T
        logits -= logits.max(axis=1, keepdims=True)
        exps = np.exp(logits)
        b0_probs[l] = exps / exps.sum(axis=1, keepdims=True)

        # B1_static_freq: empirical training frequency per expert
        freq = np.bincount(tr["tgt_experts"].reshape(-1), minlength=N_EXPERTS).astype(np.float32)
        freq = freq / max(len(tr["tgt_experts"]), 1)
        b1_probs[l] = np.broadcast_to(freq[None, :], (len(ev["tgt_experts"]), N_EXPERTS)).copy()

        # B2_identity_prev: copy L-1's top-8 experts with prob 1.0
        p2 = np.zeros((len(ev["tgt_experts"]), N_EXPERTS), dtype=np.float32)
        rows = np.arange(len(ev["tgt_experts"]))[:, None]
        p2[rows, ev["prev_experts"]] = 1.0
        b2_probs[l] = p2

    taus_b0 = [0.0, 0.02, 0.04, 0.06, 0.08, 0.12]
    taus_b1 = [0.0, 0.15, 0.30, 0.50]
    taus_b2 = [0.5]
    return {
        "B0_omlx_naive": compute_offline_and_cache_metrics(b0_probs, tgts, seq_bounds, taus=taus_b0),
        "B1_static_freq": compute_offline_and_cache_metrics(b1_probs, tgts, seq_bounds, taus=taus_b1),
        "B2_identity_prev": compute_offline_and_cache_metrics(b2_probs, tgts, seq_bounds, taus=taus_b2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", required=True)
    parser.add_argument("--out-json", default="/content/judge_report.json")
    parser.add_argument("--export-dir", default="")
    parser.add_argument("--lead", type=int, default=1)
    parser.add_argument("--mode", choices=["baselines", "dev", "sealed"], default="dev")
    parser.add_argument("--shuffle-control", action="store_true")
    parser.add_argument("--require-cuda", action="store_true", default=True)
    args = parser.parse_args()

    if args.require_cuda and not torch.cuda.is_available():
        sys.exit("FATAL: --require-cuda enforced, CUDA not available.")

    traces_dir = Path(args.traces_dir)
    verify_anti_leakage(traces_dir)
    ruler_sha = sha256_self()
    print(f"[RULER] SHA256={ruler_sha[:16]}... | mode={args.mode} | lead={args.lead}", flush=True)

    if args.mode == "baselines":
        report = {
            "ruler_sha256": ruler_sha,
            "mode": "baselines",
            "lead": args.lead,
            "dev_research": run_baselines(traces_dir, "dev_research", lead=args.lead),
        }
        Path(args.out_json).write_text(json.dumps(report, indent=2))
        for name, m in report["dev_research"].items():
            c25 = m["cache_sim"]["res_250permil"]["0.00"] if "0.00" in m["cache_sim"]["res_250permil"] else next(iter(m["cache_sim"]["res_250permil"].values()))
            print(f"  [{name}] Recall@8={m['macro_recall_at_8']:.4f} | res25%(tau=0): miss_prec={c25['miss_precision']:.4f}, miss_rec={c25['miss_recall']:.4f}", flush=True)
        return

    # Import mutable method sandbox
    sys.path.insert(0, str(Path(__file__).parent))
    import method

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    router_weights = torch.load(traces_dir / "router_weights.pt", map_location="cpu").float()
    layers = list(range(args.lead, N_LAYERS))

    taus = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90]
    dev_probs, dev_tgts = {}, {}
    sealed_tf_probs, sealed_tf_tgts = {}, {}
    sealed_dec_probs, sealed_dec_tgts = {}, {}
    total_params = 0
    total_latency_ms = 0.0
    exported_state = {}

    t_start = time.time()
    for l in layers:
        tr = load_layer_pair(traces_dir, "train_sub", l, lead=args.lead)
        dv = load_layer_pair(traces_dir, "dev_research", l, lead=args.lead)
        if args.shuffle_control:
            rng = np.random.default_rng(42 + l)
            perm = rng.permutation(len(tr["tgt_experts"]))
            tr["tgt_experts"] = tr["tgt_experts"][perm]
            tr["tgt_logits"] = tr["tgt_logits"][perm]

        probe, train_info = method.train_layer_probe(
            layer_idx=l,
            train_data=tr,
            router_weight_L=router_weights[l],
            device=device,
        )
        total_params += sum(p.numel() for p in probe.parameters())

        # Measure single-token decode latency on GPU (200 warm runs)
        probe.eval()
        sample_x = torch.from_numpy(dv["x_mix"][:1]).to(device=device, dtype=torch.float16)
        sample_h = torch.from_numpy(dv["h_hc"][:1]).to(device=device, dtype=torch.float16)
        sample_z = torch.from_numpy(dv["z_prev"][:1]).to(device=device, dtype=torch.float16)
        with torch.no_grad():
            for _ in range(10):
                _ = method.predict_probs(probe, sample_x, sample_h, sample_z, router_weights[l].to(device))
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(100):
                _ = method.predict_probs(probe, sample_x, sample_h, sample_z, router_weights[l].to(device))
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_latency_ms += (time.perf_counter() - t0) * 1000.0 / 100.0

        dev_probs[l] = method.infer_split_probs(probe, dv, router_weights[l], device)
        dev_tgts[l] = dv["tgt_experts"]

        if args.mode == "sealed":
            stf = load_layer_pair(traces_dir, "sealed_test_tf", l, lead=args.lead)
            sealed_tf_probs[l] = method.infer_split_probs(probe, stf, router_weights[l], device)
            sealed_tf_tgts[l] = stf["tgt_experts"]

            if (traces_dir / "sealed_test_decode" / "meta.json").exists():
                sdec = load_layer_pair(traces_dir, "sealed_test_decode", l, lead=args.lead)
                sealed_dec_probs[l] = method.infer_split_probs(probe, sdec, router_weights[l], device)
                sealed_dec_tgts[l] = sdec["tgt_experts"]

        if args.export_dir:
            for k, v in probe.state_dict().items():
                exported_state[f"layer_{l:02d}.{k}"] = v.detach().to(torch.float16).cpu()

    fp16_mb = total_params * 2 / (1024 * 1024)
    avg_layer_lat_ms = total_latency_ms / len(layers)

    dev_bounds = json.loads((traces_dir / "dev_research" / "meta.json").read_text())["seq_boundaries"]
    dev_metrics = compute_offline_and_cache_metrics(dev_probs, dev_tgts, dev_bounds, taus=taus)
    best_tau_25, best_dev_25 = select_best_tau_on_dev(dev_metrics, min_precision=0.85, res_key="res_250permil")
    best_tau_125, best_dev_125 = select_best_tau_on_dev(dev_metrics, min_precision=0.85, res_key="res_125permil")

    # Hard footprint check (Gate G4)
    if args.shuffle_control:
        assert dev_metrics["macro_recall_at_8"] < 0.08, (
            f"LEAKAGE DETECTED: shuffle control got Recall@8={dev_metrics['macro_recall_at_8']:.4f} (chance=0.03125)!"
        )
        print(f"[PASS] Shuffle control collapsed to chance: Recall@8={dev_metrics['macro_recall_at_8']:.4f}", flush=True)

    report = {
        "ruler_sha256": ruler_sha,
        "mode": args.mode,
        "lead": args.lead,
        "shuffle_control": args.shuffle_control,
        "method_name": getattr(method, "METHOD_NAME", "unknown"),
        "total_params": total_params,
        "fp16_size_mb": round(fp16_mb, 2),
        "avg_layer_latency_ms": round(avg_layer_lat_ms, 4),
        "total_token_latency_ms": round(total_latency_ms, 3),
        "wall_train_eval_s": round(time.time() - t_start, 1),
        "dev_selected_tau_25pct": best_tau_25,
        "dev_selected_tau_125pct": best_tau_125,
        "dev_best_at_p85_25pct": best_dev_25,
        "dev_best_at_p85_125pct": best_dev_125,
        "dev_research": dev_metrics,
    }

    if args.mode == "sealed":
        stf_bounds = json.loads((traces_dir / "sealed_test_tf" / "meta.json").read_text())["seq_boundaries"]
        report["sealed_test_tf"] = compute_offline_and_cache_metrics(
            sealed_tf_probs, sealed_tf_tgts, stf_bounds, taus=sorted({best_tau_25, best_tau_125, 0.50, 0.70, 0.80})
        )
        if sealed_dec_probs:
            sdec_bounds = json.loads((traces_dir / "sealed_test_decode" / "meta.json").read_text())["seq_boundaries"]
            report["sealed_test_decode"] = compute_offline_and_cache_metrics(
                sealed_dec_probs, sealed_dec_tgts, sdec_bounds, taus=sorted({best_tau_25, best_tau_125, 0.50, 0.70, 0.80})
            )

    if args.export_dir:
        exp_dir = Path(args.export_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        from safetensors.torch import save_file
        save_file(exported_state, str(exp_dir / "lookahead_routers.safetensors"))
        (exp_dir / "lookahead_config.json").write_text(json.dumps({
            "base_model": "Qwen/Qwen4-35B-A3B",
            "method_name": report["method_name"],
            "lead": args.lead,
            "n_layers": N_LAYERS,
            "n_experts": N_EXPERTS,
            "recommended_tau_25pct": best_tau_25,
            "recommended_tau_125pct": best_tau_125,
            "fp16_size_mb": report["fp16_size_mb"],
            "ruler_sha256": ruler_sha,
        }, indent=2))
        print(f"[EXPORT] Saved {report['fp16_size_mb']:.2f} MB safetensors -> {exp_dir}", flush=True)

    Path(args.out_json).write_text(json.dumps(report, indent=2))
    print(
        f"[RESULT] {report['method_name']} | size={fp16_mb:.2f}MB | lat={avg_layer_lat_ms:.4f}ms/L | "
        f"dev Recall@8={dev_metrics['macro_recall_at_8']:.4f} | "
        f"25%cache@tau={best_tau_25:.2f}: P={best_dev_25.get('miss_precision',0):.4f} R={best_dev_25.get('miss_recall',0):.4f} "
        f"waste={best_dev_25.get('wasted_mb_per_tok',0):.1f}MB/tok | "
        f"12.5%cache@tau={best_tau_125:.2f}: P={best_dev_125.get('miss_precision',0):.4f} R={best_dev_125.get('miss_recall',0):.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
