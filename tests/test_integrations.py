"""Lightweight unit tests for Strata v0.2.26 telemetry parsing & safetensors weight contract."""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))


def test_strata_stderr_parser():
    from scripts.bench_strata import _parse_stderr

    sample = """
strata q4la: loaded 39/39 4-stream HC lookahead layers from /tmp/w.safetensors (tau=0.800)
strata generate: expert cache 1480 slots, 2.71 GiB of VRAM; policy is
strata serve: foresight final: hits=1420 copies=2100 busy=12 over_budget=4 pending=9 verify_ok=2100 verify_bad=0
strata lookahead stats: 200 windows / 7800 layers, k=10: recall 0.742 (23456/31612), precision 0.618 (23456/37955)
strata q4la summary: calls=7800 hc_nonzero=7800
"""
    p = _parse_stderr(sample)
    assert p["q4la_loaded_layers"] == "39/39"
    assert p["q4la_calls"] == 7800
    assert p["q4la_hc_nonzero"] == 7800
    assert p["lookahead_k"] == 10
    assert abs(p["lookahead_recall"] - 0.742) < 1e-6
    assert abs(p["lookahead_precision"] - 0.618) < 1e-6
    assert p["foresight_final"]["hits"] == 1420
    assert p["foresight_final"]["verify_bad"] == 0


    sample2 = """
strata lookahead stats: 100 windows, 3443 layers scored, 10012 without a prediction (74.4%); 9.11 actual non-resident experts/layer; predictor thread 78.89 ms/window; k=10: recall 0.738 precision 0.556 (12.09 predicted/layer); votes top4: 3.94/layer, covers 0.329 of the misses (precision 0.760)
"""
    p2 = _parse_stderr(sample2)
    assert abs(p2["lookahead_recall"] - 0.738) < 1e-6
    assert abs(p2["lookahead_precision"] - 0.556) < 1e-6
    assert abs(p2["lookahead_votes_top4_prec"] - 0.760) < 1e-6
    assert p2["lookahead_without_prediction"] == 10012
    assert abs(p2["lookahead_ms_per_window"] - 78.89) < 1e-6


def test_safetensors_cpp_header_contract():
    """Verify lookahead_routers.safetensors match qwen4_lookahead_strata.hpp byte sizes."""
    candidates = [
        REPO_ROOT / "release_assets" / "lookahead_routers.safetensors",
    ]
    checked = 0
    for wpath in candidates:
        if not wpath.exists():
            continue
        checked += 1
        with wpath.open("rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen).decode("utf-8"))
        expected = {
            "u_proj.weight": 64 * 8448 * 2,
            "v_proj.weight": 256 * 64 * 2,
            "v_proj.bias": 256 * 2,
            "x_scale": 2,
            "cal_scale": 2,
            "cal_bias": 2,
        }
        for l in range(1, 40):
            pfx = f"layer_{l:02d}"
            for suf, nbytes in expected.items():
                key = f"{pfx}.{suf}"
                assert key in hdr, f"missing tensor {key} in {wpath}"
                a, b = hdr[key]["data_offsets"]
                assert (b - a) == nbytes, f"{key} bytes {b - a} != {nbytes} in {wpath}"
                assert hdr[key]["dtype"] == "F16", f"{key} dtype {hdr[key]['dtype']} != F16 in {wpath}"
    assert checked >= 1, "At least one lookahead_routers.safetensors artifact should exist"
