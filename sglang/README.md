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
- Step times, which come from the vllm lab's cost model.

## Layout

| Path | What it is |
|---|---|
| `simlab/neuron_hooks.py` | Checks the plugin's md5 pins for the `PrefillAdder` targets, then registers the plugin's hook functions and applies them. |
| `simlab/harness.py` | `EngineCfg`, `CostModel`, scheduler construction, and the loop: enqueue → `get_next_batch_to_run` → fake result → `process_batch_result_*`. |
| `simlab/workloads.py` | Burst, Poisson, chat-with-long-documents and shared-prefix workloads (same generators as the vllm lab). |
| `simlab/scenarios.py` | Scenario suite: each scenario runs config variants on one workload. |
| `simlab/metrics.py` | TTFT, ITL, worst token gap, longest decode stall, prefill padding, decode KV read waste, concurrency, KV use, retractions. |
| `simlab/build_site_data.py` | Re-runs everything and writes compact JSON for the explorer page. |
| `site/` | The explorer page (index.html + data/). |
| `tla/` | TLA+ model of the step policy, its model-checking configs, and trace validation against logged runs. |
| `simlab/trace_export.py` | Logs runs of the real scheduler as TLA+ traces. |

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
python -m simlab.build_site_data site            # regenerate the page data
```

Neither package is pip-installed: both run from their source trees on `PYTHONPATH`. The
Neuron packages (`torch-neuronx`, `neuronx-cc`, `nki`) are not needed; the hooks and
`BucketConfig` import without them. A full run of every scenario takes under a minute.

## Cost model

It is the vllm lab's cost model, unchanged: 8B parameters, bf16, 667 TFLOP/s and 2.9 TB/s per
Trn2 chip, 45% prefill MFU, 1.5 ms per step, 128 KiB of KV per token. Buckets are those of a
Qwen3-8B-style launch on one chip: TP 4 at LNC 2, page 128, segmented prefill with the KV tile
ladder, and the decode context ladder. A prefill is charged at its prefill bucket. A decode is
charged for reading its padded batch times its context bucket, as sglang-neuron's
`docs/design/runtime.md` says the decode attention reads its graph's whole context. Compare
variants rather than reading the absolute numbers.

## Charts

Drawn from `site/data` by `charts.py` at the repo root. All times come from the cost model.

![Findings](charts/findings.png)

![Burst of 48 requests](charts/burst_timeline.png)

Top: the default, one prefill forward per request, back to back. Bottom: `--prefill-decode-interval 1` runs a decode round after each prefill, so running requests keep getting tokens.

![Long documents among chat traffic](charts/long_prompt_timeline.png)

With `--prefill-decode-interval 1` (bottom), a decode round runs between each pair of the document's chunks. While it prefills, running requests get a token about every 0.3 s instead of freezing for 2 to 4.5 s, under the 0.5 s mark the chart draws as a stall.

## Findings

1. **Prefill priority plus one request per prefill starves decodes.**
   `get_next_batch_to_run` runs a prefill batch whenever one can be built. sglang-neuron's
   `PrefillAdder` hooks make that batch one request. When 48 requests arrive together, there
   are 50 prefill forwards back to back, and the first request waits 3.26 s for its second
   token.
2. **`--prefill-decode-interval 1` bounds the stall.** This is an upstream SGLang option (default
   off), and sglang-neuron's `refuse_unserved` does not refuse it.
   - Burst: the stall drops from 3.26 s to 0.11 s, throughput goes from 1,130 to 1,126 tok/s, and median TTFT rises from 1.72 s to 1.92 s.
   - 6 req/s steady: the worst token gap drops from 1.36 s to 0.15 s, and median TTFT rises from 367 ms to 571 ms.
   - It also puts a decode round between the chunks of a chunked request. With a 24k document, the stall drops from 4.49 s to 0.20 s and ITL p99 from 1.99 s to 0.30 s. Median TTFT rises from 1.63 s to 4.57 s.

   When nothing decodes, a deferred pass is idle: no forward runs, and the loop goes round again.
3. **Chunk size does not change the stall.** A chunked request keeps the prefill pass to itself
   until its last chunk. The stall is 4.49 s with 2048-token chunks and 4.46 s with 8192.
4. **`--context-length` sets the price of every decode step.** The decode graph reads its whole
   context for every padded row, and the ladder offers only the context, ½ and ¼.
   - Same ~1.75k-token traffic, 8k → 128k context: throughput drops from 798 to 413 tok/s, and 96% of the KV that decodes read is padding.
   - 32k without the ladder costs the same as 128k with it.
   - Short chat on a 32k context spends 84% of its time in decode, with 95% of the KV it reads being padding.

   Size `--context-length` to the traffic, and give long-context traffic its own replicas.
5. **Small prefill tiles come by default, unless the model prefills whole chunks.** The plugin
   compiles every KV segment tile below the chunk, so a short prompt pads at most to 512. With an
   8192 chunk, 40% of prefill compute is padding.

   Models that compile the chunk alone (`prefill_ladder = False`: GPT-OSS, Qwen3.5) pad every
   prompt to the chunk. That is 95% padding and 328 vs 906 tok/s. On those models, keep
   `--chunked-prefill-size` small: 2048 gives 773 tok/s.

   This is the opposite of vllm-neuron's default, where the buckets collapse to one size.
6. **Admission reserves the `max_new_tokens` clients send.** The prefill budget holds back each
   running request's remaining `max_new_tokens`, scaled by `new_token_ratio`. Same 65k pool and
   traffic:
   - Clients asking for 6,144 tokens instead of the real ~250: peak running drops from 49 to 36, and median TTFT rises from 225 ms to 1.47 s.
   - With exact limits, the ratio decays (to about 0.1 here) until the pool overfills and a request is retracted. It recomputes its prefill, and its worst token gap is 4.6 s.
7. **Prefix caching works with the chunk grid.** A radix hit starts the chunk at the hit's page,
   and the ~300 new tokens run in the 512 tile. Median TTFT drops from 2.79 s to 126 ms.

   On a chunk-only model, the remainder pads back to the chunk: 2.50 s. `lpm` matched `fcfs`
   here, with 4 hot prefixes.

## Compared with the vllm lab

Both schedulers never batch prefill with decode, and both give prefill strict priority.

| | vllm-neuron | sglang-neuron |
|---|---|---|
| Bound on consecutive prefill steps | None | Upstream `--prefill-decode-interval` |
| Admission cap | KV tokens / `max_model_len` | KV budget, from the `max_new_tokens` reservation |
| Default prefill buckets | Collapse to one | Keep the tile ladder |
| Decode KV charged | The real rows' contexts (lab model) | Padded batch × context bucket (per the plugin's design doc) |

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

Step times are modeled, not measured.
