# sglang-neuron scheduler lab

Drives SGLang's own scheduler (SGLang commit 43881a7, the commit sglang-neuron pins) with
sglang-neuron's scheduling hooks (sglang-neuron commit 4e24326) on a plain CPU box. The lab
uses synthetic workloads and needs no model or Neuron hardware.

What runs is the shipped code:

- the step policy: `Scheduler.get_next_batch_to_run`, `_get_new_batch_prefill_raw`,
  `update_running_batch`, `--prefill-decode-interval`
- `PrefillAdder` and `SchedulePolicy`
- `Req`, `ScheduleBatch`, the paged KV allocator, `ReqToTokenPool` and `RadixCache`
- `SchedulerBatchResultProcessor`: finish checks, KV release and radix insertion
- sglang-neuron's real hook functions, installed through SGLang's `HookRegistry`:
  - one request per prefill forward (`general_plugin._one_request_per_prefill`, `_note_chunked_request`, `_preempt_only_for_an_admitted_request`)
  - the whole-chunk prefill grid (`sglang_patches/prefill_chunk_grid`)
- the plugin's own `BucketConfig.build` for the prefill, decode-batch and decode-context buckets

What is fake:

- The model forward: each request samples EOS at its target length, so SGLang's stop-token check finishes it.
- The scheduler object. It is made with `Scheduler.__new__` and carries only the attributes the step methods read. Features the lab does not exercise are set to their off values: LoRA, HiCache, PD, DP attention, speculative decoding, grammar, mamba and multimodal. A stub raises if a code path touches one.
- Step times, which come from the shared cost model in `../common/costmodel.py`. Its constants are illustrative: the ms and tok/s are not measurements or predictions.

## Layout

| Path | What it is |
|---|---|
| `simlab/neuron_hooks.py` | Checks the plugin's md5 pins for the `PrefillAdder` targets, then registers the plugin's hook functions and applies them. |
| `simlab/harness.py` | `EngineCfg`, scheduler construction, and the loop: enqueue → `get_next_batch_to_run` → fake result → `process_batch_result_*`. |
| `simlab/workloads.py` | Burst, Poisson, chat-with-long-documents and shared-prefix workloads (same generators as the vllm lab). |
| `simlab/scenarios.py` | Scenario suite: each scenario runs config variants on one workload. |
| `simlab/metrics.py` | TTFT, ITL, worst token gap, longest decode stall, prefill padding, decode KV read waste, concurrency, KV use, retractions. |
| `tla/` | TLA+ model of the step policy, its model-checking configs, and trace validation against logged runs. |
| `simlab/trace_export.py` | Logs runs of the real scheduler as TLA+ traces. |

| `../common/models.py` | Fetches the model's `config.json` from Hugging Face by id and checks that sglang-neuron's catalog serves its architecture. |

## Models

`EngineCfg.model` (default `Qwen/Qwen3-8B`, or `SIMLAB_MODEL`) is a Hugging Face id. Only its
`config.json` is fetched. The model must be in sglang-neuron's catalog
(`sglang_neuron/models/catalog.py`); list it with `python ../common/models.py sglang sglang-neuron`.
The model gives the vocab size and context limit, and its sglang-neuron model class gives
`prefill_ladder` and `decode_context_ladder` (the graph buckets) unless `EngineCfg` sets them. A
`context_length` above the model's `max_position_embeddings` runs with a warning, since a real
launch refuses it unless `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`.

## Setup (CPU only)

```bash
git clone https://github.com/sgl-project/sglang.git && git -C sglang checkout 43881a7
git clone https://github.com/sgl-project/sglang-neuron.git && git -C sglang-neuron checkout 4e24326
python3.13 -m venv venv && . venv/bin/activate
pip install torch==2.13.0
# SGLang's import-time deps, without its GPU extras: install whatever module an import reports missing.
# This lab ran in a venv that already held vLLM 0.32 and its deps (the vllm lab's); on top of that,
# SGLang's import path asked for orjson, ipython, torchvision, gguf and vllm.
export PYTHONPATH=$PWD/sglang/python:$PWD/sglang-neuron:$PWD CUDA_VISIBLE_DEVICES=
python -m simlab.scenarios results               # all scenarios
python -m simlab.scenarios results burst         # one scenario
```

Neither package is pip-installed: both run from their source trees on `PYTHONPATH`. The
Neuron packages (`torch-neuronx`, `neuronx-cc`, `nki`) are not needed; the hooks and
`BucketConfig` import without them. A full run of every scenario takes under a minute.

## Cost model

Both labs use `../common/costmodel.py`. Its constants are illustrative: they turn the scheduler's
real decisions into a readable timeline, and come from one fit to vllm-neuron runs of Llama-3.1-8B
at TP 4 on one trn2 chip (`../bench/`) so the timelines have a realistic shape. Prefill time follows real tokens, so padding is free. Decode time is a
fixed cost plus a rate times padded batch times context read. Buckets are those of a Qwen3-8B-style
launch on one chip: TP 4 at LNC 2, page 128, segmented prefill with the KV tile ladder, and the
decode context ladder. A decode reads its padded batch times its context bucket, as sglang-neuron's
`docs/design/runtime.md` says the decode attention reads its graph's whole context. sglang-neuron
step times have not been measured. The step counts come from the scheduler.

## Charts

Drawn by `charts.py` at the repo root from `python -m simlab.scenarios results`. Times come from the shared cost model, whose constants are illustrative (see `../common/costmodel.py`).

![Findings](charts/findings.png)

![Burst of 48 requests](charts/burst_timeline.png)

Top: the default, one prefill forward per request, back to back. Bottom: `--prefill-decode-interval 1` runs a decode round after each prefill, so running requests keep getting tokens.

![Long documents among chat traffic](charts/long_prompt_timeline.png)

With `--prefill-decode-interval 1` (bottom), a decode round runs between each pair of the document's chunks, so running requests never wait more than one prefill step.

## Findings

Stalls are given in steps first: a step count comes from the scheduler alone.

1. **Prefill priority plus one request per prefill starves decodes.**
   `get_next_batch_to_run` runs a prefill batch whenever one can be built. sglang-neuron's
   `PrefillAdder` hooks make that batch one request. When 48 requests arrive together, running
   decodes wait **49 prefill steps** (3.2 s) for their next token.
2. **`--prefill-decode-interval 1` bounds the stall at one step.** This is an upstream SGLang
   option (default off), and sglang-neuron's `refuse_unserved` does not refuse it.
   - Burst: 49 steps → 1 (3.2 s → 0.11 s); throughput 840 → 834 tok/s; median TTFT 1.60 → 1.95 s.
   - 6 req/s steady: 9 steps → 1 (0.69 s → 0.13 s); throughput and TTFT unchanged.
   - It also puts a decode round between the chunks of a chunked request. With 24k documents: 66 steps → 1 (7.6 s → 0.23 s), ITL p99 2.2 s → 0.38 s, but median TTFT 2.0 → 8.3 s.

   When nothing decodes, a deferred pass is idle: no forward runs, and the loop goes round again.
3. **Bigger chunks shorten the stall but do not bound it.** A chunked request keeps the prefill
   pass to itself until its last chunk. With 24k documents the stall is 66 steps (7.6 s) at
   2048-token chunks and 25 steps (4.2 s) at 8192, because each step pays a fixed cost.
4. **`--context-length` sets the price of every decode step.** The decode graph reads its whole
   context for every padded row, and the ladder offers only the context, ½ and ¼.
   - Same ~1.75k-token traffic, 8k → 128k context: throughput 656 → 308 tok/s, and 96% of the KV that decodes read is padding.
   - 32k without the ladder costs the same as 128k with it.

   Size `--context-length` to the traffic, and give long-context traffic its own replicas.
5. **Admission reserves the `max_new_tokens` clients send.** The prefill budget holds back each
   running request's remaining `max_new_tokens`, scaled by `new_token_ratio`. Same 65k pool and
   traffic, clients asking for 6,144 tokens instead of the real ~250: peak running 51 → 36, median
   TTFT 1.77 → 5.43 s. When the pool overfills, `update_running_batch` retracts a request to the
   back of the queue; the `retraction` trace covers that path.
6. **Prefill tile padding is a mechanism, not a cost.** The plugin compiles every KV segment tile
   below the chunk, so a short prompt pads at most to 512 (40% padding at an 8192 chunk). Models
   that compile the chunk alone (`prefill_ladder = False`: GPT-OSS, Qwen3.5) pad to the chunk
   (95%). Prefill time follows real tokens, so both give 708 tok/s.
7. **Prefix caching works with the chunk grid.** A radix hit starts the chunk at the hit's page.
   Median TTFT drops from 0.97 s to 0.09 s, the same on a chunk-only model. `lpm` matched `fcfs`
   here, with 4 hot prefixes.

## Compared with the vllm lab

Both schedulers never batch prefill with decode, and both give prefill strict priority.

| | vllm-neuron | sglang-neuron |
|---|---|---|
| Bound on consecutive prefill steps | None | Upstream `--prefill-decode-interval` |
| Admission cap | KV tokens / `max_model_len` | KV budget, from the `max_new_tokens` reservation |
| Default prefill buckets | Collapse to one (no time cost) | Keep the tile ladder |
| Decode KV read | Padded batch × `max_model_len` (measured) | Padded batch × context bucket (per the plugin's design doc) |

## TLA+

`tla/SGLangNeuronSched.tla` models one pass of `get_next_batch_to_run` with the sglang-neuron hooks,
under either loop (`Overlap`):
- arrivals and admission (FCFS head, or any waiting request under other policies)
- one request per prefill, with the chunked request keeping the pass
- the running cap
- `--prefill-decode-interval` with its min-bs clearing
- KV refusal of a prefill, and retraction (to the back of the queue, then a new prefill), behind `KvRefusal`

Token counts are abstracted: each request's chunk count per prefill life is an input.

**The overlap loop** (`event_loop_overlap`, SGLang's default) launches each batch before it
processes the previous batch's result. The spec models it with a queue of launched batches whose
results are pending, and splits each pass into a launch and a process step:
- A last prefill chunk joins its request to the running batch at launch, so the next pass can decode it before its first token is processed.
- A decode pass leaves out requests whose queued result finishes them by length (`_reqs_finishing_inflight`).

Under the overlap loop the spec assumes requests finish by length, and it does not model
retraction. Two invariants are added: at most one result is in flight while planning, and a request
is decoded only after its last chunk launched.

The model is checked against the code by trace validation. `simlab/trace_export.py` logs every
event of a real run as the spec's variables, read from the scheduler's own objects, and
`SGLangNeuronSchedTrace.tla` makes TLC replay the log. TLC fails at the first step the code took
that the spec does not allow.

`tla/traces.tar.xz` holds 17 traces, each a small run aimed at one code path, so TLC replays each
in seconds. Ten run the normal loop. Seven run the overlap loop through `run_overlap` in
`simlab/harness.py`, which follows `event_loop_overlap` with SGLang's own `result_queue`. Together
they exercise every action of the spec:

| Action | Run that exercises it |
|---|---|
| Arrival, prefill, decode | burst, staggered arrivals, a long chunked prompt |
| Deferred pass | the interval |
| Clearing below min-bs | the interval with min-bs |
| Idle clear | one-token outputs with min-bs 1 |
| KV-refused admission | clients asking for 2,048 new tokens on a 4k pool |
| Retraction | `--schedule-conservativeness 0.1` on a 2.5k pool |
| Non-FCFS admission | `lpm` with shared prefixes |
| Overlap: launch, process, deferred and idle passes, finishing in flight | the `*_overlap` traces |

Running the larger scenario runs through the trace check found three gaps in the first version
of the spec, now in the model:
- admission refused by the KV budget while decodes run
- `lpm` admitting a request other than the queue head
- a retracted request prefilling a second time

| Check | Expected |
|---|---|
| `MC_default.cfg` (interval off) | `BoundedDecodeStall` (2) violated |
| `MC_interval.cfg` (interval 1) | no error, with a bound of 1 |
| `MC_minbs.cfg` (interval 1, min-bs 3) | `BoundedDecodeStall` (1) violated |
| `MC_overlap_default.cfg` (overlap loop, interval off) | `BoundedDecodeStall` (2) violated |
| `MC_overlap_interval.cfg` (overlap loop, interval 1) | no error, with a bound of 1 |
| `MC_overlap_minbs.cfg` (overlap loop, interval 1, min-bs 3) | `BoundedDecodeStall` (1) violated |
| every trace | no error |

Run both from the repo root with `TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh`.

## Not covered

- Step timing under the overlap (async) loop, the sglang-neuron default. The scenarios run the normal loop; the overlap loop is covered only by `run_overlap` and its traces.
- PD disaggregation, DP attention, HiCache, LoRA, speculative decoding, grammar and multimodal.
- The program-switch fence between prefill and decode NEFFs.

sglang-neuron step times are modeled, not measured. `../compare/` runs the same workloads through both labs.
