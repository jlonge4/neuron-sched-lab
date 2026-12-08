# vllm-neuron scheduler lab

Drives the real `NeuronScheduler` from vllm-neuron (vLLM 0.32, vllm-neuron
commit 77f7d03) on a plain CPU box, with synthetic workloads and no model or
Neuron hardware. Admission, holdback, chunked prefill, bucket padding, KV block
allocation and prefix caching are the shipped code; only the model runner is
fake and step times come from a cost model.

## Layout

| Path | What it is |
|---|---|
| `simlab/harness.py` | Builds `VllmConfig` + `KVCacheConfig`, instantiates the scheduler, loops `add_request` → `schedule()` → fake `ModelRunnerOutput` → `update_from_output()`. `CostModel` turns steps into ms. |
| `simlab/workloads.py` | Burst, Poisson, chat-with-long-documents, shared-prefix workloads. |
| `simlab/scenarios.py` | Scenario suite: each scenario runs config variants on one workload and prints a summary line. |
| `simlab/metrics.py` | TTFT, ITL, worst token gap, longest decode stall, padding waste, concurrency, KV use. |
| `simlab/build_site_data.py` | Re-runs everything and writes compact JSON for the explorer page. |
| `site/` | The explorer page (index.html + data/). |
| `tla/` | TLA+ model of the shipped step policy, its model-checking config, and trace validation against logged runs. |
| `simlab/trace_export.py` | Logs runs of the real scheduler as TLA+ traces. |
| `model_cfg/config.json` | Llama-3-8B-shaped HF config so `ModelConfig` builds offline. |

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

Drawn from `site/data` by `charts.py` at the repo root. All times come from the cost model.

![Findings](charts/findings.png)

![Burst of 48 requests](charts/burst_timeline.png)

Top: the default. Every waiting request is admitted before any running decode gets its second token. Bottom: `max_num_seqs=8` shortens the stall but runs fewer requests at once.

![Long documents among chat traffic](charts/long_prompt_timeline.png)

Each 24k document freezes every running decode for its whole prefill, whether it runs as 12 chunks or 3.

## Findings (cost model: 8B params, one Trn2 chip; compare variants, not absolutes)

1. **Default prefill buckets collapse to one size.** With segmented prefill on
   (`max_num_batched_tokens` in {512…8192} and `< max_model_len`), the default
   `num_batched_tokens_buckets` is `[max_num_batched_tokens]`
   (`bucket_utils.get_default_kv_segment_size_buckets` → `resolve_num_batched_tokens_buckets`).
   Short prompts are computed at full chunk size: 95% padding and 340 vs 1,097
   tok/s against explicit buckets in `bucket_padding`. The design doc
   (`docs/design/vllm/neuron-scheduler.md`) still describes power-of-two defaults.
   **Set `num_batched_tokens_buckets` explicitly.**
2. **Chunked prefill does not protect decode latency.** `has_prefill_in_running`
   hides every decode for every chunk, so a 24k prompt stalls decodes ~2.0 s at
   either 2048- or 8192-token chunks.
3. **Strict prefill priority starves decodes under bursts.** 48 simultaneous
   requests: the first request waits 3.5 s for its second token. No shipped knob
   bounds consecutive prefill steps.
4. **`max_model_len` caps concurrency at KV tokens / `max_model_len`**
   (`_max_kv_concurrent`), regardless of actual lengths. Same pool, 8k → 32k:
   cap 16 → 4, peak KV use 7%, throughput −54%.
5. **Prefix caching needs small buckets.** A hit leaves ~300 tokens that the
   default single bucket pads to 4096 (78% padding); with buckets 256..4096,
   median TTFT goes from 6.1 s to 0.42 s.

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
speculative decoding and jump-forward are not exercised. Step times are modeled,
not measured.
