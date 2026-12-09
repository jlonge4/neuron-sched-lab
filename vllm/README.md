# vllm-neuron scheduler lab

Drives the real `NeuronScheduler` from vllm-neuron (vLLM 0.32, vllm-neuron
commit 77f7d03) on a plain CPU box, with synthetic workloads and no model or
Neuron hardware. Admission, holdback, chunked prefill, bucket padding, KV block
allocation and prefix caching are the shipped code; only the model runner is
fake. Step times come from the shared cost model in `../common/costmodel.py`,
fitted to this scheduler on real hardware (see `../bench/`). Use the times to
compare configs, not to predict another model's latency. Stall lengths are
also given in steps, which do not depend on the cost model.

## Layout

| Path | What it is |
|---|---|
| `simlab/harness.py` | Builds `VllmConfig` + `KVCacheConfig`, instantiates the scheduler, loops `add_request` → `schedule()` → fake `ModelRunnerOutput` → `update_from_output()`. Step times come from `common/costmodel.py`. |
| `simlab/workloads.py` | Burst, Poisson, chat-with-long-documents, shared-prefix workloads. |
| `simlab/scenarios.py` | Scenario suite: each scenario runs config variants on one workload and prints a summary line. |
| `simlab/metrics.py` | TTFT, ITL, worst token gap, longest decode stall, padding waste, concurrency, KV use. |
| `simlab/build_site_data.py` | Re-runs everything and writes compact JSON for the explorer page. |
| `site/` | The explorer page (index.html + data/). |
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
python -m simlab.build_site_data site         # regenerate the page data
```

The Neuron compiler packages (`neuronx-cc`, `nki`, `libtorch-neuronx-lite`) are not
needed: the scheduler import path never touches them. Install vLLM's own
dependencies by reading `Requires-Dist` from its wheel METADATA and skipping the
`torch*`, `flashinfer`, `nvidia-*` and `opencv` entries.

## Charts

Drawn from `site/data` by `charts.py` at the repo root. Times come from the shared cost model.

![Findings](charts/findings.png)

![Burst of 48 requests](charts/burst_timeline.png)

Top: the default. Every waiting request is admitted before any running decode gets its second token. Bottom: `max_num_seqs=8` shortens the stall but runs fewer requests at once.

![Long documents among chat traffic](charts/long_prompt_timeline.png)

Each 24k document freezes every running decode for its whole prefill. Bigger chunks shorten the freeze (16 steps → 7) but do not remove it.

## Findings

Stalls are given in steps first: a step count comes from the scheduler alone.
Times use the shared cost model (Llama-3.1-8B, TP 4, one trn2 chip).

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
