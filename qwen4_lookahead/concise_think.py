"""Mode C (`concise-think`): backend-agnostic thinking-budget & adaptive early-stop controller for Qwen4.

Addresses Qwen4-35B-A3B's widely reported overthinking behavior (excessive self-verification
loops inside `<think>...</think>`), reducing total end-to-end time-to-final-answer without
altering model weights. Works identically on:
  - Apple Silicon MLX / oMLX decode loops (`controller.override_next_token(...)`)
  - PyTorch / HuggingFace CUDA `model.generate(..., logits_processor=[controller.hf_logits_processor()])`
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DEFAULT_LOOP_TRIGGERS = (
    "\n\nWait,",
    "\n\nWait ",
    "\n\nLet me double",
    "\n\nLet me verify",
    "\n\nLet me check",
    "\n\nActually, wait",
    "\n\nAlternatively,",
    "\n\nHold on",
    "\n\n等等",
    "\n\n让我再检查",
    "\n\n不过再确认",
)


@dataclass
class ConciseThinkConfig:
    """Configuration for Mode C (`concise-think`)."""

    max_think_tokens: int = 512
    soft_think_tokens: int = 192
    enable_adaptive_loop_stop: bool = True
    loop_triggers: tuple[str, ...] = DEFAULT_LOOP_TRIGGERS
    grace_tokens_for_boundary: int = 24
    # Transition cue injected inside `<think>` right before `</think>` so Qwen4 immediately writes a
    # clean final answer instead of continuing scratchpad verification outside `</think>`!
    closing_cue: str = "\nI have the solution. Let me now give a clear, concise final answer.\n"


@dataclass
class ConciseThinkController:
    """Stateful per-sequence controller tracking `<think>...</think>` budget and redundancy loops."""

    tokenizer: Any
    config: ConciseThinkConfig = field(default_factory=ConciseThinkConfig)

    # Resolved token IDs
    think_open_id: int = field(init=False)
    think_close_id: int = field(init=False)
    newline_id: int = field(init=False)
    close_seq: list[int] = field(init=False)

    # Per-sequence mutable state
    in_think: bool = field(default=False, init=False)
    think_closed: bool = field(default=False, init=False)
    think_tokens: int = field(default=0, init=False)
    pending_forced: list[int] = field(default_factory=list, init=False)
    recent_ids: list[int] = field(default_factory=list, init=False)
    stop_reason: str = field(default="natural", init=False)
    waiting_boundary: bool = field(default=False, init=False)
    boundary_wait_steps: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.think_open_id = self._resolve_single_token("<think>", fallback=248068)
        self.think_close_id = self._resolve_single_token("</think>", fallback=248069)
        self.newline_id = self._resolve_single_token("\n", fallback=198)
        cue_ids: list[int] = []
        if self.config.closing_cue:
            try:
                enc = self.tokenizer.encode(self.config.closing_cue, add_special_tokens=False)
                cue_ids = [int(t) for t in enc]
            except Exception:
                cue_ids = [self.newline_id]
        else:
            cue_ids = [self.newline_id]
        self.close_seq = cue_ids + [self.think_close_id, self.newline_id]
        self.reset()

    def _resolve_single_token(self, text: str, fallback: int) -> int:
        try:
            vocab_id = self.tokenizer.convert_tokens_to_ids(text)
            if isinstance(vocab_id, int) and vocab_id >= 0:
                return vocab_id
        except Exception:
            pass
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1:
                return int(ids[0])
        except Exception:
            pass
        return fallback

    def reset(self, prompt_ends_in_think: bool = False) -> None:
        self.in_think = bool(prompt_ends_in_think)
        self.think_closed = False
        self.think_tokens = 0
        self.pending_forced.clear()
        self.recent_ids.clear()
        self.stop_reason = "natural"
        self.waiting_boundary = False
        self.boundary_wait_steps = 0

    def observe_prompt(self, prompt_ids: list[int]) -> None:
        """Detect whether the chat template already opened `<think>` at the end of the prompt."""
        opened = False
        for tid in prompt_ids[-32:]:
            if tid == self.think_open_id:
                opened = True
            elif tid == self.think_close_id:
                opened = False
        self.reset(prompt_ends_in_think=opened)

    def _trigger_close(self, reason: str) -> None:
        if self.think_closed or self.pending_forced:
            return
        self.stop_reason = reason
        self.pending_forced = list(self.close_seq)

    def _is_sentence_boundary(self, token_id: int) -> bool:
        try:
            s = self.tokenizer.decode([token_id], skip_special_tokens=False)
        except Exception:
            return False
        return any(ch in s for ch in (".", "\n", "。", "!", "?"))

    def next_forced_token(self) -> int | None:
        """Return the forced token ID to emit at this step, or None to sample normally."""
        if self.pending_forced:
            return self.pending_forced[0]
        return None

    def observe_generated(self, token_id: int) -> None:
        """Update state after `token_id` has been emitted."""
        if self.pending_forced and token_id == self.pending_forced[0]:
            self.pending_forced.pop(0)

        if token_id == self.think_open_id and not self.think_closed:
            self.in_think = True
            return

        if token_id == self.think_close_id:
            self.in_think = False
            self.think_closed = True
            self.waiting_boundary = False
            return

        if not self.in_think or self.think_closed:
            return

        self.think_tokens += 1
        self.recent_ids.append(token_id)
        if len(self.recent_ids) > 24:
            self.recent_ids = self.recent_ids[-24:]

        # 1. Hard budget (with short grace window to finish the current sentence cleanly)
        if self.think_tokens >= self.config.max_think_tokens:
            if not self.waiting_boundary:
                self.waiting_boundary = True
                self.boundary_wait_steps = 0
            self.boundary_wait_steps += 1
            if (
                self._is_sentence_boundary(token_id)
                or self.boundary_wait_steps >= self.config.grace_tokens_for_boundary
            ):
                self._trigger_close("hard_budget")
            return

        # 2. Adaptive self-verification loop early stop (once past soft budget)
        if (
            self.config.enable_adaptive_loop_stop
            and self.think_tokens >= self.config.soft_think_tokens
            and len(self.recent_ids) >= 3
        ):
            try:
                tail = self.tokenizer.decode(self.recent_ids[-12:], skip_special_tokens=False)
            except Exception:
                tail = ""
            if any(trig in tail for trig in self.config.loop_triggers):
                self._trigger_close("adaptive_loop_stop")

    def override_next_token(self, sampled_token_id: int) -> int:
        """Drop-in helper for MLX / custom greedy loops."""
        forced = self.next_forced_token()
        chosen = forced if forced is not None else int(sampled_token_id)
        self.observe_generated(chosen)
        return chosen

    def summary(self) -> dict:
        return {
            "think_tokens": self.think_tokens,
            "think_closed": self.think_closed,
            "stop_reason": self.stop_reason,
            "max_think_tokens": self.config.max_think_tokens,
            "soft_think_tokens": self.config.soft_think_tokens,
        }

    def hf_logits_processor(self):
        """Return a HuggingFace `LogitsProcessor` enforcing this controller for batch=1 generate()."""
        import torch

        controller = self

        class _ConciseThinkHFProcessor:
            def __init__(self):
                self._seen_len = 0

            def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
                seq = input_ids[0].tolist()
                if self._seen_len == 0:
                    controller.observe_prompt(seq)
                    self._seen_len = len(seq)
                elif len(seq) > self._seen_len:
                    for tid in seq[self._seen_len :]:
                        controller.observe_generated(int(tid))
                    self._seen_len = len(seq)

                forced = controller.next_forced_token()
                if forced is not None:
                    scores.fill_(float("-inf"))
                    scores[0, forced] = 0.0
                return scores

        return _ConciseThinkHFProcessor()
