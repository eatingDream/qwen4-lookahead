"""Rolling 64-decode-step OOD precision circuit breaker for Qwen4-Lookahead (MLX & CUDA shared logic).

Tracks prefetch precision across a true rolling window of the last `window_steps=64` DECODE TOKENS
(each storing `(step_hits, step_wasted)` across all 39 layers, NOT 64 individual expert reads which
would span <2 tokens and false-trip on single-token variance!):
- Warmup: requires BOTH `>= min_steps` (default 8 decode steps) AND `>= min_prefetches` (default 128
  issued prefetches) before evaluating trip rules -> 0 false trips on normal in-distribution prompts.
- Degradation (`rolling_prec < min_precision`, default 0.65):
  1. Level 1 (Escalation): Raises `active_tau` by `+tau_step` (`+0.08`, capped at `max_tau=0.95`)
     and resets the step window to measure cleanly at the stricter threshold.
  2. Level 2 (Bypass): If precision remains `< 0.65` after escalation (or collapses `< 0.50`
     immediately), enters full bypass (0 prefetches issued -> 0% wasted SSD/PCIe I/O) for
     `cooldown_steps=64` decode steps.
  3. Recovery: After cooldown, probes cautiously at `min(base_tau + tau_step, max_tau)` and returns
     to `base_tau` once rolling precision stays `>= recover_precision` (0.75).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class PrecisionCircuitBreaker:
    base_tau: float = 0.80
    window_steps: int = 64
    min_steps: int = 8
    min_prefetches: int = 128
    min_precision: float = 0.65
    hard_bypass_precision: float = 0.50
    recover_precision: float = 0.75
    tau_step: float = 0.08
    max_tau: float = 0.95
    cooldown_steps: int = 64

    active_tau: float = field(init=False)
    bypassed: bool = field(default=False, init=False)
    _cooldown_left: int = field(default=0, init=False)
    _step_window: deque[tuple[int, int]] = field(init=False)
    _cur_hits: int = field(default=0, init=False)
    _cur_wasted: int = field(default=0, init=False)
    _escalated: bool = field(default=False, init=False)

    # Telemetry
    escalations: int = field(default=0, init=False)
    bypass_trips: int = field(default=0, init=False)
    bypassed_decode_steps: int = field(default=0, init=False)
    recoveries: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.active_tau = float(self.base_tau)
        self._step_window = deque(maxlen=self.window_steps)

    def reset(self) -> None:
        self.active_tau = float(self.base_tau)
        self.bypassed = False
        self._cooldown_left = 0
        self._step_window.clear()
        self._cur_hits = 0
        self._cur_wasted = 0
        self._escalated = False
        self.escalations = 0
        self.bypass_trips = 0
        self.bypassed_decode_steps = 0
        self.recoveries = 0

    @property
    def rolling_precision(self) -> float | None:
        tot_h = sum(h for h, _ in self._step_window) + self._cur_hits
        tot_w = sum(w for _, w in self._step_window) + self._cur_wasted
        tot = tot_h + tot_w
        return (tot_h / tot) if tot > 0 else None

    def allow_prefetch(self) -> bool:
        """Return True if speculative prefetching is permitted."""
        return not self.bypassed

    def record_outcomes(self, n_hits: int, n_wasted: int) -> bool:
        """Accumulate per-layer prefetch outcomes for the current decode step (evaluated at step boundary)."""
        if n_hits > 0:
            self._cur_hits += int(n_hits)
        if n_wasted > 0:
            self._cur_wasted += int(n_wasted)
        return False

    def on_decode_step(self) -> bool:
        """Commit the finished decode step's outcomes and evaluate trip/recovery rules.

        Call once per decode token (e.g. at Layer 1). Returns True if `active_tau` changed.
        """
        if self.bypassed:
            self._cur_hits = 0
            self._cur_wasted = 0
            self.bypassed_decode_steps += 1
            self._cooldown_left -= 1
            if self._cooldown_left <= 0:
                self.bypassed = False
                self._step_window.clear()
                new_tau = min(self.base_tau + self.tau_step, self.max_tau)
                changed = abs(new_tau - self.active_tau) > 1e-6
                self.active_tau = new_tau
                self._escalated = True
                return changed
            return False

        # Commit previous token's accumulated outcomes (skip empty initial call before any outcomes)
        if self._cur_hits > 0 or self._cur_wasted > 0:
            self._step_window.append((self._cur_hits, self._cur_wasted))
            self._cur_hits = 0
            self._cur_wasted = 0

        if len(self._step_window) < self.min_steps:
            return False

        tot_h = sum(h for h, _ in self._step_window)
        tot_w = sum(w for _, w in self._step_window)
        tot = tot_h + tot_w
        if tot < self.min_prefetches:
            return False

        prec = tot_h / tot
        old_tau = self.active_tau

        if prec < self.hard_bypass_precision:
            self.bypassed = True
            self._cooldown_left = self.cooldown_steps
            self.bypass_trips += 1
            self._step_window.clear()
            return False

        if prec < self.min_precision:
            if not self._escalated and self.active_tau < self.max_tau - 1e-6:
                self.active_tau = min(self.active_tau + self.tau_step, self.max_tau)
                self._escalated = True
                self.escalations += 1
                self._step_window.clear()
                return abs(self.active_tau - old_tau) > 1e-6
            else:
                self.bypassed = True
                self._cooldown_left = self.cooldown_steps
                self.bypass_trips += 1
                self._step_window.clear()
                return False

        if self._escalated and prec >= self.recover_precision:
            self.active_tau = max(self.base_tau, self.active_tau - self.tau_step)
            if abs(self.active_tau - self.base_tau) <= 1e-6:
                self._escalated = False
                self.recoveries += 1
            return abs(self.active_tau - old_tau) > 1e-6

        return False

    def summary(self) -> dict:
        rp = self.rolling_precision
        return {
            "base_tau": round(self.base_tau, 3),
            "active_tau": round(self.active_tau, 3),
            "bypassed": self.bypassed,
            "window_steps_filled": len(self._step_window),
            "rolling_precision_64steps": round(rp, 4) if rp is not None else None,
            "escalations": self.escalations,
            "bypass_trips": self.bypass_trips,
            "bypassed_decode_steps": self.bypassed_decode_steps,
            "recoveries": self.recoveries,
        }
