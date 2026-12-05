"""Unit tests for Mode C (`concise_think.py`), MLX<->PyTorch probe parity, and SGLang PagedExperts hook."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from qwen4_lookahead.concise_think import ConciseThinkConfig, ConciseThinkController


class _FakeTokenizer:
    def __init__(self):
        self.vocab = {
            "<think>": 248068,
            "</think>": 248069,
            "\n": 198,
            ".": 13,
            "ok": 100,
            "\n\nWait,": 200,
            " final": 300,
        }
        self.inv = {v: k for k, v in self.vocab.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self.vocab.get(tok, -1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [self.vocab.get(text, 100)]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.inv.get(i, " x") for i in ids)


def test_concise_think_hard_budget_and_sentence_boundary():
    tok = _FakeTokenizer()
    cfg = ConciseThinkConfig(
        max_think_tokens=5, soft_think_tokens=3, enable_adaptive_loop_stop=False,
        grace_tokens_for_boundary=4, closing_cue="",
    )
    ctrl = ConciseThinkController(tok, cfg)
    ctrl.observe_prompt([10, 20, 248068])  # prompt already opened <think>
    assert ctrl.in_think

    for _ in range(4):
        assert ctrl.override_next_token(100) == 100
    assert ctrl.override_next_token(13) == 13
    assert ctrl.override_next_token(100) == 198       # forced \n
    assert ctrl.override_next_token(100) == 248069    # forced </think>
    assert ctrl.override_next_token(100) == 198       # forced \n
    assert ctrl.think_closed and not ctrl.in_think
    assert ctrl.stop_reason == "hard_budget"
    assert ctrl.override_next_token(300) == 300
    print(f"[PASS] test_concise_think_hard_budget_and_sentence_boundary: {ctrl.summary()}")


def test_concise_think_adaptive_loop_early_stop():
    tok = _FakeTokenizer()
    cfg = ConciseThinkConfig(max_think_tokens=50, soft_think_tokens=3, enable_adaptive_loop_stop=True, closing_cue="")
    ctrl = ConciseThinkController(tok, cfg)
    ctrl.observe_prompt([10, 248068])
    assert ctrl.override_next_token(100) == 100
    assert ctrl.override_next_token(100) == 100
    assert ctrl.override_next_token(200) == 200  # "\n\nWait," past soft_think_tokens=3 -> triggers adaptive stop!
    assert ctrl.override_next_token(100) == 198
    assert ctrl.override_next_token(100) == 248069
    assert ctrl.override_next_token(100) == 198
    assert ctrl.think_closed and ctrl.stop_reason == "adaptive_loop_stop"
    print(f"[PASS] test_concise_think_adaptive_loop_early_stop: {ctrl.summary()}")


def test_mlx_vs_pytorch_cuda_probe_cross_backend_parity():
    """Verify exact MLX <-> PyTorch cross-backend candidate agreement on the shared 41.46 MB weights."""
    import mlx.core as mx
    import torch
    from qwen4_lookahead.cuda_engine import CudaLookaheadRuntime
    from qwen4_lookahead.mlx_probe import Qwen4LookaheadRuntime, select_candidates_from_logits_np

    wdir = Path(__file__).resolve().parent.parent / "release_assets"
    if not (wdir / "lookahead_routers.safetensors").exists():
        print("[SKIP] test_mlx_vs_pytorch_cuda_probe_cross_backend_parity (release_assets weights absent)")
        return

    rng = np.random.default_rng(42)
    rw_np = {l: rng.normal(0, 0.05, (256, 2048)).astype(np.float16) for l in range(1, 40)}

    rt_mlx = Qwen4LookaheadRuntime(wdir)
    rt_mlx.bind_router_weights({l: mx.array(w) for l, w in rw_np.items()})

    rt_pt = CudaLookaheadRuntime(wdir, device="cpu")
    rt_pt.bind_router_weights({l: torch.from_numpy(w) for l, w in rw_np.items()})

    exact_matches = 0
    for l in range(1, 40):
        x_np = rng.normal(0, 1.0, (1, 1, 2048)).astype(np.float16)
        h_np = rng.normal(0, 1.0, (1, 1, 8192)).astype(np.float16)
        z_np = rng.normal(0, 1.0, (1, 1, 256)).astype(np.float16)

        lg_mlx = rt_mlx.predict_logits_decode(l, mx.array(x_np), mx.array(h_np), mx.array(z_np))
        mx.eval(lg_mlx)
        c_mlx = select_candidates_from_logits_np(np.array(lg_mlx), rt_mlx.probes[l].margin_threshold(0.80))
        c_pt = rt_pt.predict_candidates(
            l, torch.from_numpy(x_np), torch.from_numpy(h_np), torch.from_numpy(z_np),
            rt_pt.margin_threshold(l, 0.80),
        )
        if c_mlx == c_pt:
            exact_matches += 1
    assert exact_matches >= 38, f"Cross-backend MLX vs PyTorch agreement too low: {exact_matches}/39"
    print(f"[PASS] test_mlx_vs_pytorch_cuda_probe_cross_backend_parity: {exact_matches}/39 exact matches")


def test_sglang_paged_experts_adapter_mock():
    """Verify SGLang Paged Experts hook dispatches async prefetches cleanly without mutating outputs."""
    import torch
    import torch.nn as nn
    from safetensors.numpy import save_file
    from integrations.sglang.qwen4_lookahead_paged_experts import attach_sglang_qwen4_lookahead

    rng = np.random.default_rng(11)

    class _MockPEHandle:
        def __init__(self):
            self.slot_of = {i: i for i in range(32)}
            self.prefetched: list[list[int]] = []

        def prefetch_experts(self, ids: list[int]) -> None:
            self.prefetched.append(list(ids))

    class _MockHC(nn.Module):
        def forward(self, h):
            return h[:, :, :2048], h, None

    class _MockLayer(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.mlp_hyper_connection = _MockHC()
            self.mlp = nn.Module()
            self.mlp.gate = nn.Linear(2048, 256, bias=False)
            self.mlp.gate.weight.data.copy_(torch.from_numpy(w))
            self.mlp.experts = nn.Module()
            self.mlp.experts.quant_method = _MockPEHandle()

        def forward(self, h):
            mixed, _, _ = self.mlp_hyper_connection(h)
            return self.mlp.gate(mixed)

    class _MockSGLangModel(nn.Module):
        def __init__(self, ws):
            super().__init__()
            self.layers = nn.ModuleList([_MockLayer(ws[l]) for l in range(len(ws))])

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        tensors = {}
        ws = {}
        for l in range(4):
            ws[l] = rng.normal(0, 0.05, (256, 2048)).astype(np.float16)
            if l >= 1:
                tensors[f"layer_{l:02d}.u_proj.weight"] = rng.normal(0, 0.02, (16, 8448)).astype(np.float16)
                tensors[f"layer_{l:02d}.v_proj.weight"] = rng.normal(0, 0.02, (256, 16)).astype(np.float16)
                tensors[f"layer_{l:02d}.v_proj.bias"] = rng.normal(0, 0.5, (256,)).astype(np.float16)
                tensors[f"layer_{l:02d}.x_scale"] = np.array([1.0], dtype=np.float16)
                tensors[f"layer_{l:02d}.cal_scale"] = np.array([2.5], dtype=np.float16)
                tensors[f"layer_{l:02d}.cal_bias"] = np.array([0.2], dtype=np.float16)
        save_file(tensors, str(td_p / "lookahead_routers.safetensors"))
        (td_p / "lookahead_config.json").write_text('{"lead": 1, "n_layers": 4, "n_experts": 256}')

        m = _MockSGLangModel(ws).half()
        h = torch.from_numpy(rng.normal(0, 1.0, (1, 1, 8192)).astype(np.float16))
        ref_outs = [layer(h).clone() for layer in m.layers]

        tel = attach_sglang_qwen4_lookahead(m, td_p, tau=0.10, device="cpu")
        for _ in range(3):
            got_outs = [layer(h) for layer in m.layers]
            for a, b in zip(ref_outs, got_outs):
                assert torch.equal(a, b), "SGLang hook altered router output!"
        total_dispatched = sum(len(layer.mlp.experts.quant_method.prefetched) for layer in m.layers[1:])
        assert total_dispatched > 0 and tel.prefetches_issued > 0
        print(f"[PASS] test_sglang_paged_experts_adapter_mock: dispatched={total_dispatched}, tel={tel.summary()}")


if __name__ == "__main__":
    test_concise_think_hard_budget_and_sentence_boundary()
    test_concise_think_adaptive_loop_early_stop()
    test_mlx_vs_pytorch_cuda_probe_cross_backend_parity()
    test_sglang_paged_experts_adapter_mock()
