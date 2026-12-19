# Lean proofs for the vllm-neuron mixed scheduler and runner buckets

This directory has a Lean 4 model of the mixed-batching scheduler step, with proofs, and a check of the model against the real scheduler. The source is `jlonge4/vllm-neuron` `mixed-fused-attn` at `498e5f1`:

- the scheduler: `NeuronScheduler.schedule`, `_mixed_chunk_cap`, `can_schedule`, and the vLLM 0.32 base `Scheduler.schedule`;
- the runner: `_prepare_mixed_model_input`;
- the worker: `_mixed_compile_targets`.

It uses core Lean only and needs no Mathlib. Every theorem uses only the standard axioms (`propext`, `Classical.choice`, `Quot.sound`). There is no `sorry`.

## What is modelled

The model covers the README bench configuration:

- mixed batching and segmented variants on;
- `mixed_pack_prompts = 1`;
- synchronous scheduling and no prefix caching;
- no speculative decoding, structured output, LoRA, KV connector or preemption.

KV allocation is assumed to succeed. The KV admission cap is folded into the running cap.

## Theorems

Each step theorem holds in every reachable state, given `Valid`.

| Theorem | Statement |
|---|---|
| `budget_ok` | A step schedules at most `max_num_batched_tokens`. This one holds in any state. |
| `reach_good` | The invariant holds: at most one prefill running, the running list within the cap, every request within `max_model_len`, and a running prefill starts on a KV block whenever decodes run. |
| `decodes_served` | With decodes running, every running decode gets exactly one token, in any queue order. |
| `one_prefill_row` | A step schedules at most one prefill row. |
| `mixed_chunk` | In a mixed step, the prefill chunk has at most the largest chunk bucket of tokens and starts on a KV block. A prefill-only chunk may end inside a block, but no decode can join until that prompt finishes, so this never reaches a mixed step. |
| `total` | For every mixed step, the runner's (chunk, decode rows, context, prior) graph exists and is in the worker's compile set. |
| `defaultPriors_cover` | The default prior bucket list always holds `max_model_len - 1`. |

## Preconditions that the code does not check

The proofs need these three conditions, and nothing at startup checks them.

1. **`Valid.room`: `max running + lcm(128, block_size) ≤ max_num_batched_tokens`.**
   - Without it, `_mixed_chunk_cap` returns None while decodes run. The prefill then gets whatever the decodes leave.
   - `ce_unaligned` is a reachable trace where this gives a 127-token chunk.
   - The real scheduler raises on that same step: `Mixed step: prefill chunk ... covers tokens [0, 127)`. All 10 random seeds of `--cfg room` hit it.
   - Real configs (8192 budget, 64 seqs) are far from this limit. A one-line check at startup would close it.
2. **`RunnerOk.prior_cover`: a configured `prefix_prior_buckets` must reach `max_model_len - 1`.**
   - Without it, `prefix_prior_bucket` raises on the first chunk after a longer prefix (`ce_prior`).
   - The default list always reaches it.
3. **`RunnerOk.dec_cover`: the largest mixed decode bucket must hold the running cap.**
   - At LNC2, an odd `max_num_seqs` is dropped from the mixed decode buckets.
   - Reading the code, the runner's `_select_bucket` would then raise once that many decodes run. This one was not run against the real code.

## Check against the real scheduler

`replay_real.py` drives the real `NeuronScheduler` on random traces. Only the model runner is fake: it returns one token per finished prefill or decode step. The Lean executable `replay` runs each trace through the model and compares every step's (request, start, tokens). This covers 26 traces: about 55k steps, of which about 46k are mixed.

| Config | Settings | Result |
|---|---|---|
| bench | 8192 budget, chunk bucket 4096, block 32, KV cap 32 | all steps match |
| small | two chunk buckets, threshold above the largest | all steps match |
| odd | unaligned budget and threshold | all steps match |
| room | breaks `Valid.room` | the model matches until the real scheduler raises, at the step the counterexample predicts |

The first replay found a gap in the model. vLLM 0.32 turns the threshold off when the base call sees only one request, so a lone prompt takes the whole budget. The model (`thrOf`) now includes this rule.

## Run

```bash
# Lean 4.37.1 (lean-toolchain)
lake build                      # checks all proofs and builds the replay executable
PYTHONPATH=<vllm-neuron mixed-fused-attn worktree>:<neuron-sched-lab/vllm> \
  python replay_real.py --cfg bench --seeds 6 --steps 2500 --out /tmp/bench
.lake/build/bin/replay /tmp/bench.0.txt   # OK 2500 steps match (...)
```
