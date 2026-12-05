"""Qwen4-Lookahead: 41.46 MB cross-layer MoE expert lookahead router & multi-backend offloading suite."""

from .circuit_breaker import PrecisionCircuitBreaker
from .concise_think import ConciseThinkConfig, ConciseThinkController

__all__ = [
    "PrecisionCircuitBreaker",
    "ConciseThinkConfig",
    "ConciseThinkController",
]

try:
    from .mlx_probe import Qwen4LookaheadRuntime, bench_mlx_probe_latency
    from .omlx_patch import (
        LookaheadTelemetry,
        attach_qwen4_lookahead,
        enable_fast_bundled_io_control,
        enable_no_slow_overlap_control,
        enable_store_f_nocache,
    )

    __all__ += [
        "Qwen4LookaheadRuntime",
        "LookaheadTelemetry",
        "attach_qwen4_lookahead",
        "enable_no_slow_overlap_control",
        "enable_fast_bundled_io_control",
        "enable_store_f_nocache",
        "bench_mlx_probe_latency",
    ]
except ImportError:
    pass

try:
    from .cuda_engine import (
        CudaLookaheadRuntime,
        CudaLookaheadTelemetry,
        MmapShardedFP8Embedding,
        attach_cuda_offload_engine,
    )

    __all__ += [
        "CudaLookaheadRuntime",
        "CudaLookaheadTelemetry",
        "MmapShardedFP8Embedding",
        "attach_cuda_offload_engine",
    ]
except ImportError:
    pass
