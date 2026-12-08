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
| `tla/NeuronSched.tla` | TLA+ model of the shipped step policy, with `NeuronSched.cfg`. |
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

```bash
cd tla
java -cp tla2tools.jar tlc2.TLC -config NeuronSched.cfg NeuronSched   # expect BoundedDecodeStall violated
```

The model is an abstraction of the policy written by hand from the Python,
not extracted from it; TLC checks the model, not the code. With 4 requests,
2 chunks each and `StallBound = 2`, TLC finds a trace where a running decode
waits behind 3 consecutive prefill steps. Safety (`OnePrefill`, `WithinCaps`)
and liveness (`AllDone`) hold.
```

## Not covered

Async scheduling (`NeuronAsyncScheduler`), disaggregated inference connectors,
LoRA slots, structured-output grammar waiters, multimodal encoder budgets,
speculative decoding and jump-forward are not exercised. Step times are modeled,
not measured.
