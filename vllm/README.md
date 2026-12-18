# vllm-neuron scheduler lab

Drives the real `NeuronScheduler` from vllm-neuron (vLLM 0.32, vllm-neuron
commit 77f7d03) on a plain CPU box, with synthetic workloads and no model or
Neuron hardware. Admission, holdback, chunked prefill, bucket padding, KV block
allocation and prefix caching are the shipped code; only the model runner is
fake. Step times come from the shared cost model in `../common/costmodel.py`.
Its constants are illustrative: they turn the scheduler's real decisions into a
readable timeline, and the ms and tok/s built from them are not measurements or
predictions. Stall lengths are also given in steps, which come from the scheduler.

## Layout

| Path | What it is |
|---|---|
| `simlab/harness.py` | Builds `VllmConfig` + `KVCacheConfig`, instantiates the scheduler, loops `add_request` → `schedule()` → fake `ModelRunnerOutput` → `update_from_output()`. Step times come from `common/costmodel.py`. |
| `simlab/workloads.py` | Burst, Poisson, chat-with-long-documents, shared-prefix workloads. |
| `simlab/scenarios.py` | Scenario suite: each scenario runs config variants on one workload and prints a summary line. |
| `simlab/metrics.py` | TTFT, ITL, worst token gap, longest decode stall, padding waste, concurrency, KV use. |
| `tla/` | TLA+ model of the shipped step policy, its model-checking config, and trace validation against logged runs. |
| `simlab/trace_export.py` | Logs runs of the real scheduler as TLA+ traces. |
| `../common/models.py` | Fetches the model's `config.json` from Hugging Face by id and checks that vllm-neuron serves its architecture (see Models). |

## Models

`EngineCfg.model` (default `Qwen/Qwen3-8B`, or `SIMLAB_MODEL`) is a Hugging Face id. Only its
`config.json` is fetched, and `ModelConfig` is built from it. The model must be one vllm-neuron
serves: an architecture in `get_models()` (`vllm_neuron/model/registry.py`) or one of the
`contrib/models/*` models, read from the clone on `PYTHONPATH`. List them with
`python ../common/models.py vllm vllm-neuron`. Gated models need `HF_TOKEN`; after the first fetch,
`HF_HUB_OFFLINE=1` works. The model sets the context limit `ModelConfig` checks `max_model_len`
against; the scheduler's decisions do not otherwise depend on it.

## Setup (CPU only)

```bash
git clone https://github.com/vllm-project/vllm-neuron.git
python3.13 -m venv venv && . venv/bin/activate
pip install torch==2.13.0
# vLLM 0.32 without its GPU extras (flashinfer, cutlass, torchvision/audio):
pip download vllm==0.32.0 --no-deps -d wheels
pip install wheels/vllm-0.32.0-*.whl --no-deps
# then vLLM's remaining runtime deps from its METADATA (see requirements note below)
pip install prometheus_client ml_dtypes pydantic
export PYTHONPATH=$PWD/vllm-neuron:$PWD CUDA_VISIBLE_DEVICES=-1
python -m simlab.scenarios results            # all scenarios
python -m simlab.scenarios results burst      # one scenario
```

The Neuron compiler packages (`neuronx-cc`, `nki`, `libtorch-neuronx-lite`) are not
needed: the scheduler import path never touches them. Install vLLM's own
dependencies by reading `Requires-Dist` from its wheel METADATA and skipping the
`torch*`, `flashinfer`, `nvidia-*` and `opencv` entries.

## Charts

Drawn by `charts.py` at the repo root from `python -m simlab.scenarios results`. Times come from the shared cost model, whose constants are illustrative (see `../common/costmodel.py`).

![Findings](charts/findings.png)

![Burst of 48 requests](charts/burst_timeline.png)

Top: the default. Every waiting request is admitted before any running decode gets its second token. Bottom: `max_num_seqs=8` shortens the stall but runs fewer requests at once.

![Long documents among chat traffic](charts/long_prompt_timeline.png)

Each 24k document freezes every running decode for its whole prefill. Bigger chunks shorten the freeze (16 steps → 7) but do not remove it.

## Findings

Stalls are given in steps first: a step count comes from the scheduler. Times use the shared cost
model, whose constants are illustrative.

1. **Strict prefill priority starves decodes under bursts.** 48 simultaneous
   requests: running decodes wait **31 prefill steps** (1.9 s) for their next
   token. `max_num_seqs=8` cuts that to 7 steps (0.5 s) but drops throughput
   from 628 to 375 tok/s. No shipped knob bounds consecutive prefill steps.
2. **Chunked prefill does not protect decode latency.** `has_prefill_in_running`
   hides every decode for every chunk. A 24k prompt stalls decodes for 16 steps
   (2.3 s) at 2048-token chunks and 7 steps (1.8 s) at 8192. Bigger chunks
   shorten the stall because each step pays a fixed cost; the hardware runs
   show the same.
3. **`max_model_len` caps concurrency at KV tokens / `max_model_len`**
   (`_max_kv_concurrent`), regardless of actual lengths. Same pool, 8k → 32k:
   cap 16 → 4, peak KV use 7%, throughput 573 → 181 tok/s. Decode also reads
   `max_model_len` of context every step, so a larger value costs twice.
4. **Default prefill buckets collapse to one size** (mechanism only). With
   segmented prefill on, the default `num_batched_tokens_buckets` is
   `[max_num_batched_tokens]` (`bucket_utils.get_default_kv_segment_size_buckets`
   → `resolve_num_batched_tokens_buckets`), so short prompts are padded to the
   full chunk (95% padding in `bucket_padding`). On hardware, prefill time
   follows real tokens, not padded ones, so this costs nothing: throughput is
   302 tok/s with or without explicit buckets. The collapse is deliberate: the
   `get_default_kv_segment_size_buckets` docstring says more default buckets
   multiply the compile matrix. The same holds for prefix-cache
   hits padded to 4096: caching lifts throughput 339 → 429 tok/s with either
   bucket set.

## TLA+

`tla/NeuronSched.tla` models the step policy of `NeuronScheduler.schedule()`:
- FCFS arrivals and admission through `can_schedule()`: the running cap, `_max_kv_concurrent`, and one prefill in running
- strict prefill priority: decodes are hidden whenever a prefill can run
- per-request chunk counts
- KV refusal and preemption (to the front of the waiting queue), behind `KvRefusal`

Token budgets are abstracted: each request's chunk count is an input.

The model is checked against the code by trace validation. `simlab/trace_export.py` logs every
event of a real run as the spec's variables, read from the scheduler's own queues and requests,
and `NeuronSchedTrace.tla` makes TLC replay the log. TLC fails at the first step the code took
that the spec does not allow.

`tla/traces.tar.xz` holds 6 traces, each a small run aimed at one code path, so TLC replays each
in seconds:
- a burst, staggered arrivals, and a long chunked prompt
- `_max_kv_concurrent` binding before `max_num_seqs`
- prefix caching
- one-token outputs

None of these runs, nor the larger scenario runs, needed a KV refusal or a preemption. The
`_max_kv_concurrent` cap keeps worst-case demand inside the pool, even with a 300-block pool. So
the trace configs set `KvRefusal = FALSE`, and those two actions are modelled from the source
but not validated by a trace.

| Check | Expected |
|---|---|
| `MC_NeuronSched.cfg` (4 requests, any arrival order) | `BoundedDecodeStall` violated |
| every trace | no error |

Run both from the repo root with `TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh`.

## Not covered

Async scheduling (`NeuronAsyncScheduler`), disaggregated inference connectors,
LoRA slots, structured-output grammar waiters, multimodal encoder budgets,
speculative decoding and jump-forward are not exercised. Step times are modeled;
`../bench/` holds the hardware runs the model was fitted to.

## Mixed batching (branch `vllm-neuron-mixed`)

Runs the scheduler from vllm-neuron fork branch `mixed-fused-attn`
(github.com/jlonge4/vllm-neuron), where one prefill chunk shares a step with every running
decode. Put that branch on `PYTHONPATH` in place of upstream vllm-neuron. With
`mixed_batching` off it schedules like the stock code.

### Tied to measured runs (`simlab/reality.py`)

The configs are the ones served in the fork's benchmark: Hermes-3-Llama-3.1-8B, trn2, TP 4,
LNC 2, 8192-token prompts, 1024 output tokens, closed loop at concurrency C with 8 x C
prompts (`run(..., concurrency=C)`, as `vllm bench serve --max-concurrency`). Step times come
from those runs, not from the shared cost model (`MeasuredCost`). Decode uses each arm's median
ITL per batch. Prefill is 27.6 ms per step plus 0.0445 ms per token, from the concurrency-1
TTFT. A mixed step costs the chunk's prefill time plus the decode rows' cost. Everything else
is a check against the measured p90s in `../bench/vllm-mixed/measured.json`:

| Arm | Concurrency | TTFT p90 sim / measured (ms) | TPOT p90 sim / measured (ms) | ITL p99 sim / measured (ms) | Output tok/s sim / measured |
|---|---|---|---|---|---|
| vanilla | 4 | 1679 / 1589 | 14.8 / 14.7 | 13.6 / 15.9 | 263 / 265 |
| vanilla | 8 | 3358 / 3162 | 22.6 / 22.5 | 19.8 / 21.8 | 348 / 350 |
| vanilla, 64 seqs | 16 | 5882 / 5991 | 25.4 / 25.5 | 20.0 / 22.0 | 612 / 609 |
| vanilla, 64 seqs | 32 | 11372 / 11691 | 40.7 / 41.2 | 30.0 / 31.1 | 758 / 752 |
| ragged | 4 | 427 / 1525 | 13.9 / 14.1 | 12.7 / 15.3 | 280 / 273 |
| ragged | 8 | 699 / 1310 | 20.1 / 20.6 | 218 / 221 | 390 / 378 |
| ragged, 64 seqs | 16 | 1362 / 1570 | 24.6 / 25.2 | 219 / 287 | 638 / 609 |
| ragged, 64 seqs | 32 | 2741 / 3210 | 41.1 / 42.4 | 230 / 293 | 769 / 736 |
| ragged, 64 seqs | 64 | 42938 / 45179 | 41.1 / 42.6 | 230 / 291 | 770 / 738 |

Ragged TTFT p90 is the one metric that does not match. In the measured runs, requests stay in
waves that start within 0.8 s of each other, so a new prompt waits behind the others' chunks.
In the sim the arrivals spread out after the first wave.

From concurrency 16 up the sim's ragged ITL p99 is 220 to 230 ms against a measured 287 to 293 ms,
and its throughput is 4 to 5% high. The cost model prices a mixed step as the chunk's prefill plus
the decode rows' plain-decode cost. On device each decode row adds more than that to a mixed step,
so the gap is the extra per-row cost of the ragged kernel's decode tiles.

![vanilla vs ragged at concurrency 8](charts/reality_c8_dark.png)

Drawn by `python charts_dark.py 8` from `results_reality`.

Vanilla runs each wave's 8 prefills (16 steps of 4096 tokens) while every running decode
waits, about 3 s. Ragged runs a lone prompt in one 8192-token step and every later prompt as
two 4096-token chunks next to the decodes, so no decode waits.

### TLA+

`tla/NeuronSchedMixed.tla` extends `NeuronSched` with the mixed step policy: a chunk next to
running decodes gives each of them a token in the same step, and a prefill runs alone only
when no decode runs. `MC_NeuronSchedMixed.cfg` (5 requests, any arrival order) checks
`BoundedDecodeStall` at `StallBound = 0`, `OnePrefill`, `WithinCaps`, `NoDecodeLeftOut` and
`AllDone`: no error, 4,152 distinct states. The same check on the stock spec fails
`BoundedDecodeStall`. The traces `Trace_mixed_*` log the real fork scheduler with mixed
batching on, and replay against `NeuronSchedMixedTrace.tla`. Three of the four fail when
replayed against the stock spec. The fourth (one-token outputs) never has a decode next to a
prefill, so it fits both specs.
