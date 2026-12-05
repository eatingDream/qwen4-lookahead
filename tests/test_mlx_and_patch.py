"""Unit & parity tests for Qwen4-Lookahead MLX runtime and oMLX hook adapter."""

from __future__ import annotations

import tempfile
from concurrent.futures import Future
from pathlib import Path

import mlx.core as mx
import numpy as np
from safetensors.numpy import save_file

from qwen4_lookahead.mlx_probe import (
    Qwen4LookaheadRuntime,
    bench_mlx_probe_latency,
    select_candidates_from_logits_np,
)
from qwen4_lookahead.omlx_patch import attach_qwen4_lookahead


def _make_dummy_checkpoint(path: Path, n_layers: int = 4, rank: int = 16) -> dict[int, mx.array]:
    rng = np.random.default_rng(7)
    tensors = {}
    router_ws = {}
    for l in range(n_layers):
        router_ws[l] = mx.array(rng.normal(0, 0.05, (256, 2048)).astype(np.float16))
        if l >= 1:
            tensors[f"layer_{l:02d}.u_proj.weight"] = rng.normal(0, 0.02, (rank, 8448)).astype(np.float16)
            tensors[f"layer_{l:02d}.v_proj.weight"] = rng.normal(0, 0.02, (256, rank)).astype(np.float16)
            tensors[f"layer_{l:02d}.v_proj.bias"] = rng.normal(0, 0.5, (256,)).astype(np.float16)
            tensors[f"layer_{l:02d}.x_scale"] = np.array([1.0], dtype=np.float16)
            tensors[f"layer_{l:02d}.cal_scale"] = np.array([2.5], dtype=np.float16)
            tensors[f"layer_{l:02d}.cal_bias"] = np.array([0.2], dtype=np.float16)
    save_file(tensors, str(path / "lookahead_routers.safetensors"))
    (path / "lookahead_config.json").write_text(
        f'{{"lead": 1, "n_layers": {n_layers}, "n_experts": 256, "recommended_tau_25pct": 0.55}}'
    )
    return router_ws


def test_decode_vs_batch_and_zero_sigmoid_parity():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        router_ws = _make_dummy_checkpoint(tmp, n_layers=4, rank=16)
        rt = Qwen4LookaheadRuntime(tmp)
        rt.bind_router_weights(router_ws)

        rng = np.random.default_rng(123)
        x = mx.array(rng.normal(0, 1.0, (1, 1, 2048)).astype(np.float16))
        h = mx.array(rng.normal(0, 1.0, (1, 1, 8192)).astype(np.float16))
        z = mx.array(rng.normal(0, 1.0, (1, 1, 256)).astype(np.float16))

        for l in (1, 2, 3):
            probs_ref = np.array(rt.predict_probs_batch(l, x, h, z, router_ws[l]))[0]
            logits_fast = np.array(rt.predict_logits_decode(l, x, h, z))
            for tau in (0.30, 0.55, 0.75, 0.85):
                # Reference: top-8 experts with prob >= tau
                top8 = np.argsort(-probs_ref)[:8]
                ref_cands = [int(e) for e in top8 if probs_ref[e] >= tau]
                fast_cands = select_candidates_from_logits_np(
                    logits_fast, rt.probes[l].margin_threshold(tau), k_max=8
                )
                assert set(ref_cands) == set(fast_cands), f"Set mismatch at L={l} tau={tau}: ref={ref_cands} vs fast={fast_cands}"
    print("[PASS] test_decode_vs_batch_and_zero_sigmoid_parity")


def test_omlx_class_hook_prefetches_and_zero_leak():
    """Verify class-level hooks fire on `mod(...)`, issue real prefetches, keep 0-bit output parity, and drain on prefill."""

    class FakeHC:
        def __call__(self, h):
            # Returns (mixed [B,T,2048], hyper_input [B,T,8192], weights)
            return h[:, :, :2048], h, mx.ones((1, 1, 4), dtype=mx.float16)

    class FakeGate:
        def __init__(self, w):
            self.weight = w

        def __call__(self, x):
            return x @ self.weight.T

    class FakeCache:
        def __init__(self):
            self.warm = False
            self.slot_of = {i: i for i in range(32)}  # 32 resident experts
            self.map = mx.array([i if i < 32 else -1 for i in range(256)], dtype=mx.int32)
            self.active_futures = []
            self.drained_count = 0

        def _read_ahead(self, ids, limit):
            out = {}
            for e in ids[:limit]:
                if e not in self.slot_of:
                    fut = Future()
                    fut.set_result(f"bytes_{e}")
                    self.active_futures.append(fut)
                    out[e] = [("up_proj", "weight", None, fut)]
            return out

        def _ensure_ids(self, ids, on_slow_read=None, pending=None):
            if pending:
                self.drained_count += len(pending)
                pending.clear()
            for e in ids:
                if e not in self.slot_of:
                    slot = len(self.slot_of) % 32
                    self.slot_of[e] = slot
            return False

    class FakeSwitchGLU:
        def __init__(self):
            self.cache = FakeCache()

        def _glu(self, x, slots):
            return x * 1.0  # identity for exact parity test

        def _glu_routes(self, flat_x, flat, pos, k):
            return flat_x

        def _forward_overlap(self, x, indices):
            flat = indices.reshape(-1).tolist()
            self.cache._ensure_ids(flat)
            return self._glu(mx.expand_dims(x, (-2, -3)), mx.take(self.cache.map, indices)).squeeze(-2)

    class FakeMLP:
        def __init__(self, w):
            self.gate = FakeGate(w)
            self.switch_mlp = FakeSwitchGLU()

        def __call__(self, x):
            logits = self.gate(x)
            t = x.shape[1]
            idx = mx.argpartition(-logits, kth=7, axis=-1)[..., :8].reshape(1, t, 8).astype(mx.int32)
            return self.switch_mlp._forward_overlap(x, idx)

    class FakeLayer:
        def __init__(self, w):
            self.mlp_hyper_connection = FakeHC()
            self.mlp = FakeMLP(w)

        def __call__(self, h):
            mixed, hyper_in, _ = self.mlp_hyper_connection(h)
            return self.mlp(mixed)

    class FakeModel:
        def __init__(self, router_ws):
            self.layers = [FakeLayer(router_ws[l]) for l in range(len(router_ws))]

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        router_ws = _make_dummy_checkpoint(tmp, n_layers=4, rank=16)
        m_stock = FakeModel(router_ws)
        m_patched = FakeModel(router_ws)

        # Low tau=0.10 guarantees high-confidence non-resident candidates are prefetched
        tel = attach_qwen4_lookahead(m_patched, tmp, tau=0.10, enable_f_nocache=False)

        rng = np.random.default_rng(99)
        h_dec = mx.array(rng.normal(0, 1.0, (1, 1, 8192)).astype(np.float16))
        for _ in range(3):
            out_s = [layer(h_dec) for layer in m_stock.layers]
            out_p = [layer(h_dec) for layer in m_patched.layers]
            for a, b in zip(out_s, out_p):
                assert mx.array_equal(a, b), "Output diverged from stock!"

        assert tel.prefetches_issued > 0, f"FATAL: 0 prefetches issued! {tel.summary()}"
        # Verify unpatched FakeGate class was NEVER mutated globally (zero overhead on other nn.Linear layers!)
        unpatched_gate = FakeGate(router_ws[0])
        assert type(unpatched_gate) is FakeGate and not hasattr(type(unpatched_gate), "_q4la_is_hooked")
        assert isinstance(m_patched.layers[0].mlp.gate, FakeGate)

        # Verify batched MTP verify window (T=4) issues union prefetches with 0-bit parity!
        h_mtp = mx.array(rng.normal(0, 1.0, (1, 4, 8192)).astype(np.float16))
        prev_issued = tel.prefetches_issued
        out_s_mtp = [layer(h_mtp) for layer in m_stock.layers]
        out_p_mtp = [layer(h_mtp) for layer in m_patched.layers]
        for a, b in zip(out_s_mtp, out_p_mtp):
            assert mx.array_equal(a, b), "MTP T=4 output diverged from stock!"
        assert tel.prefetches_issued > prev_issued, "MTP T=4 did not issue batched union prefetches!"

        # Verify real prefill transition (T=8 >= max_lookahead_t) drains any stale pending staging futures cleanly
        h_prefill = mx.array(rng.normal(0, 1.0, (1, 8, 8192)).astype(np.float16))
        _ = m_patched.layers[0].mlp_hyper_connection(h_prefill)
        assert all(p is None for p in tel._state_ref["pending_ahead"]), "Leaked pending_ahead after prefill!"
        print(f"[PASS] test_omlx_class_hook_prefetches_and_zero_leak: {tel.summary()}")


def test_batched_mtp_probe_and_union_selector():
    """Verify predict_logits_batch_decode (T=2,3,4) matches predict_probs_batch and union selector is exact."""
    from qwen4_lookahead.mlx_probe import select_candidates_union_from_logits_np

    rng = np.random.default_rng(7)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        router_ws = _make_dummy_checkpoint(td_p, n_layers=3, rank=16)
        rt = Qwen4LookaheadRuntime(td_p)
        rt.bind_router_weights(router_ws)
        probe = rt.probes[1]
        tau = 0.72
        m_thresh = probe.margin_threshold(tau)

        for t in (1, 2, 3, 4):
            x = mx.array(rng.normal(0, 1.0, (1, t, 2048)).astype(np.float16))
            h = mx.array(rng.normal(0, 1.0, (1, t, 8192)).astype(np.float16))
            z = mx.array(rng.normal(0, 1.0, (1, t, 256)).astype(np.float16))
            logits_b = rt.predict_logits_batch_decode(1, x, h, z)
            probs_ref = rt.predict_probs_batch(1, x, h, z, router_ws[1])
            mx.eval(logits_b, probs_ref)
            lg_np = np.array(logits_b)
            pr_np = np.array(probs_ref)
            if t == 1:
                assert lg_np.shape == (256,)
            else:
                assert lg_np.shape == (t, 256)
            got = set(select_candidates_union_from_logits_np(lg_np, m_thresh, k_max=8, max_union=32))
            expected = set()
            for r in range(t):
                row_p = pr_np[r]
                top8 = np.argpartition(row_p, -8)[-8:]
                for e in top8:
                    if row_p[e] >= tau:
                        expected.add(int(e))
            assert got == expected, f"T={t} union mismatch: got={got}, expected={expected}"
    print("[PASS] test_batched_mtp_probe_and_union_selector")


def test_real_mlx_nn_linear_dict_and_tree_clean():
    """Verify real mlx.nn.Linear patching never pollutes module keys, tree_flatten, or sibling nn.Linear instances."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from qwen4_lookahead.omlx_patch import _get_hooked_gate_subclass

    lin = nn.Linear(2048, 256, bias=False)
    sibling = nn.Linear(2048, 256, bias=False)
    state = {"h_hc": [mx.zeros((1, 1, 8192), dtype=mx.float16)], "t_len": [1], "z_prev": [None]}

    object.__setattr__(lin, "_q4la_gate_hook", (0, state, 256))
    sub = _get_hooked_gate_subclass(type(lin))
    sub._q4la_is_hooked = True
    lin.__class__ = sub

    # Module dict & tree_flatten must remain 100% clean (only 'weight')
    assert list(lin.keys()) == ["weight"], f"Polluted nn.Linear keys: {list(lin.keys())}"
    assert [k for k, _ in tree_flatten(lin.parameters())] == ["weight"]
    assert isinstance(lin, nn.Linear)
    assert type(sibling) is nn.Linear and not hasattr(type(sibling), "_q4la_is_hooked")

    # Forward pass must capture z_prev cleanly
    x = mx.ones((1, 1, 2048), dtype=mx.float16)
    out = lin(x)
    assert state["z_prev"][0] is not None and mx.array_equal(out, state["z_prev"][0])
    print("[PASS] test_real_mlx_nn_linear_dict_and_tree_clean")


def test_ood_circuit_breaker_lifecycle():
    """Verify true decode-step rolling 64-step circuit breaker: zero false trips on ID or 1-token noise, escalate+bypass on OOD, auto-recover."""
    from qwen4_lookahead.circuit_breaker import PrecisionCircuitBreaker

    cb = PrecisionCircuitBreaker(
        base_tau=0.80, window_steps=64, min_steps=8, min_prefetches=128, min_precision=0.65, cooldown_steps=16
    )

    # 1. In-distribution 87.5% precision across 30 decode steps + 1 isolated hard token (21/35=60%) -> ZERO trips!
    for step in range(30):
        if step == 15:
            cb.record_outcomes(n_hits=21, n_wasted=14)  # single noisy token
        else:
            cb.record_outcomes(n_hits=30, n_wasted=5)
        changed = cb.on_decode_step()
        assert not changed and cb.allow_prefetch() and cb.active_tau == 0.80
    assert cb.escalations == 0 and cb.bypass_trips == 0

    # 2. Persistent moderate OOD drop (57% precision across 8 decode steps) -> Level 1 escalation (0.80 -> 0.88)
    cb.reset()
    escalated = False
    for _ in range(10):
        cb.record_outcomes(n_hits=20, n_wasted=15)
        if cb.on_decode_step():
            escalated = True
            break
    assert escalated and cb.escalations == 1 and abs(cb.active_tau - 0.88) < 1e-6 and cb.allow_prefetch()

    # 3. Persistent OOD drop after escalation -> Level 2 bypass
    for _ in range(8):
        cb.record_outcomes(n_hits=20, n_wasted=15)
        cb.on_decode_step()
    assert not cb.allow_prefetch() and cb.bypass_trips == 1

    # 4. Cooldown expires after 16 decode steps -> cautious probe at 0.88 -> recovers cleanly to 0.80 on ID stream
    for _ in range(15):
        cb.on_decode_step()
        assert not cb.allow_prefetch()
    cb.on_decode_step()
    assert cb.allow_prefetch() and abs(cb.active_tau - 0.88) < 1e-6
    for _ in range(8):
        cb.record_outcomes(n_hits=30, n_wasted=5)
        cb.on_decode_step()
    assert abs(cb.active_tau - 0.80) < 1e-6 and cb.recoveries == 1
    print(f"[PASS] test_ood_circuit_breaker_lifecycle: {cb.summary()}")


def test_m1_metal_latency_gate_g4():
    res = bench_mlx_probe_latency(rank=64, n_layers=39, n_warmup=40, n_iters=200)
    print(f"[BENCH] M1 Pro Metal G4: {res}")
    assert res["batched_total_ms_per_layer"] < 0.05, f"Exceeded Gate G4 batched 0.05 ms/layer: {res}"
    print("[PASS] test_m1_metal_latency_gate_g4")


if __name__ == "__main__":
    test_decode_vs_batch_and_zero_sigmoid_parity()
    test_batched_mtp_probe_and_union_selector()
    test_omlx_class_hook_prefetches_and_zero_leak()
    test_real_mlx_nn_linear_dict_and_tree_clean()
    test_ood_circuit_breaker_lifecycle()
    test_m1_metal_latency_gate_g4()
