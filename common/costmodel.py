"""The step-time model both labs share.

The constants are illustrative. They turn the real scheduler's decisions into a timeline a person
can read. The scheduler outcomes are real: which requests each step runs, in what order, how many
steps a decode waits, and where admission and the KV pool bind. The times, throughputs and
latencies computed from these constants are not measurements, and not predictions for any model or
instance. The constants come from one hardware fit (below) so that the timelines have a realistic
shape. Step choices depend on them only where a timed arrival falls between two steps.

Fitted to the vllm hardware run in bench/ (Llama-3.1-8B, bf16, TP 4 on one trn2.3xlarge,
vllm-neuron 0.32.0.1.4.0): 36,580 decode steps and 1,911 prefill steps. bench/scripts/fit_cost.py
refits it from any run in that format. Step times move with the model, the SDK, the kernels and the
instance, so the lab compares configurations and stacks; it does not predict latency.

* Decode: a fixed cost (weights and launch) plus a cost per row-token of context the decode graph reads:
  padded batch x context. Fits the hardware decode steps to a median error of 1.8%. The hardware showed
  that vllm-neuron's decode graph reads max_model_len for every padded row, whatever the real
  contexts are. sglang-neuron's runtime doc says its decode graph reads its context bucket; that
  stack has not been timed, so the sglang lab applies the same rate to its context bucket.
* Prefill: a fixed cost plus a cost per real token, plus attention over the prior context. The real
  tokens, not the padded bucket: an 8192-token bucket holding a ~400-token prompt took 37 ms on the
  hardware. Fits to a median error of 16%. Padding is free in this model.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    decode_fixed_ms: float = 12.58          # per decode step
    decode_ms_per_row_token: float = 6.304e-5   # per padded row x context read
    prefill_fixed_ms: float = 27.6          # per prefill step
    prefill_ms_per_token: float = 0.0426    # per real token
    prefill_ms_per_token_ctx: float = 2.83e-6   # per real token x prior context token
    idle_ms: float = 1.0                    # a step that runs nothing
    source: str = "bench 2026-12-08: Llama-3.1-8B, TP 4, trn2.3xlarge, vllm-neuron 0.32.0.1.4.0"

    @property
    def step_overhead_ms(self) -> float:    # kept for bench/scripts/hw_run.py
        return self.idle_ms

    def prefill_ms(self, real_tokens: int, ctx_before: int) -> float:
        return (self.prefill_fixed_ms + self.prefill_ms_per_token * real_tokens
                + self.prefill_ms_per_token_ctx * real_tokens * ctx_before)

    def mixed_ms(self, real_tokens: int, ctx_before: int, padded_batch: int, ctx_read: int) -> float:
        """A mixed step (vllm-neuron branch mixed-fused-attn): one prefill chunk plus every running
        decode in one forward pass. The weights are read once, so the step pays the prefill cost plus
        the decode rows' attention reads only. Not fitted: an illustrative composition of the two
        fitted terms."""
        return self.prefill_ms(real_tokens, ctx_before) + self.decode_ms_per_row_token * padded_batch * ctx_read

    def decode_ms(self, padded_batch: int, ctx_read: int) -> float:
        """ctx_read: the context each row of the decode graph reads (vllm-neuron: max_model_len;
        sglang-neuron: the row's context bucket)."""
        return self.decode_fixed_ms + self.decode_ms_per_row_token * padded_batch * ctx_read
