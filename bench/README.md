# Bench: hardware evidence (2026-12-08)

The labs run real scheduler code on CPU with a fake model. This folder holds the runs on a real
trn2.3xlarge that check them, with the raw logs, so each claim below can be re-derived.

| Claim | Evidence | Result |
|---|---|---|
| The vllm lab's scheduler decisions match the real engine | 15 scenario variants replayed with the same workloads and configs (`vllm/*.json`, every step and request) | Same prefill step count in all 15; decode steps within 1%; buckets, padding share, max running, `max_kv_concurrent` identical. Longest stall in steps matches in 11 of 15 and is within 3 steps in the rest (arrival timing on a wall clock shifts a few steps) |
| The cost model gives realistic step times for this setup | `scripts/fit_cost.py` fits `common/costmodel.py` to 36,580 decode and 1,911 prefill steps from these runs | Decode median error 1.8%, prefill 16%. `vllm/compare_refit.md`: throughput within 5% and stall within 10% of hardware in the headline variants (in-sample, so a fit check rather than a prediction) |
| The sglang TLA+ spec allows every step the live server takes | 9 scheduler logs from a live `sglang.launch_server` (`sglang/runs/`), replayed with TLC (`sglang/traces/`) | 8 of 8 normal-loop traces pass. The one overlap-loop log predates the overlap model and fails as described below |

Limits: one model and one chip config (Llama-3.1-8B, TP 4) for timing; no sglang-neuron step
timings; the overlap-loop spec has not yet been run through TLC or against a new hardware log.

`vllm/compare.md` is the original comparison against the first, unfitted cost model. The table
under "Results against the README findings" refers to the findings as they stood then; the lab
READMEs have since been rewritten from the fitted model.

## Setup

| | |
|---|---|
| Instance | trn2.3xlarge (1 Trainium2 chip, 4 logical cores at LNC=2, 96 GB HBM), in a vllm-neuron container |
| Stack | vllm 0.32.0, vllm-neuron 0.32.0.1.4.0, torch 2.13.0, neuronx-cc 2.0.458847 (dev), nki 0.9.0b1, driver 2.x.13970 (dev) (`vllm/env_*.txt`) |
| Model | `NousResearch/Hermes-3-Llama-3.1-8B` @ 896ea440 (Llama-3.1-8B architecture: 32 layers, 8 KV heads, head_dim 128, the cost model's shape), bf16 |
| Engine | `LLM(tensor_parallel_size=4, block_size=32, num_gpu_blocks_override=cfg.num_kv_blocks, async_scheduling=False, additional_config={"neuron_config": cfg.neuron_config}, ...)`. `max_num_seqs`, `max_num_batched_tokens`, `max_model_len` and `enable_prefix_caching` come from each variant's `EngineCfg` in `vllm/simlab/scenarios.py` |
| Env | `VLLM_ENABLE_V1_MULTIPROCESSING=0` (engine core in-process, so steps can be logged), `NEURON_SKIP_EFA_AFFINITY=1` (required on a 3xlarge, which has no EFA), `HF_HUB_OFFLINE=1` |
| Scheduler code | The installed `vllm_neuron/vllm/core/scheduler.py` differs from the lab's 77f7d03 only in multimodal encoder splitting. The text path is the same |

`scripts/hw_run.py` replays one variant in wall-clock time, wraps `NeuronScheduler.schedule` to log
each step (kind, actual/padded tokens, context, measured ms, cost-model ms), and writes the lab's
result format, so `simlab.metrics.summarize` runs on it unchanged. `scripts/compare.py` builds
`vllm/compare.md`. `scripts/queue.sh` / `run.sh` are the exact run commands.

## Files

- `vllm/<scenario>__<variant>.json`: full hardware runs, with every step and request (same format as the sim's)
- `vllm/compare.md`: sim vs hardware for every metric with the original cost model, and measured vs model ms for each step shape
- `vllm/compare_refit.md` and `vllm/sim_refit/`: the same with the fitted model (`scripts/fit_cost.py`)
- `vllm/sim_index.json`: simulator summaries, re-run on the same box
- `sglang/runs/<trace>/`: one TP rank's scheduler-state log, the workload sent, and the client log; `sglang/traces/`: the TLA+ trace modules made from them
- `vllm/logs/`: run logs filtered to harness lines and errors. `queue.log` has the timings.
  Engine build (compile) times: 70 s to 1,024 s for a new shape; a cached rebuild takes 70 to 120 s

## Results against the original README findings

| # | Finding | Hardware | Verdict |
|---|---|---|---|
| 1 | Default buckets collapse to `[max_num_batched_tokens]`, and explicit buckets give 3x tok/s | The collapse is confirmed: same buckets, and padding share 0.95. But all 3 bucket_padding variants give 305 to 307 tok/s and TTFT p50 of about 22 s. The run is decode-bound (16 running × 45 ms decode steps), and an 8192-padded prefill of a ~400-token prompt takes 37 ms, not the 497 ms the model gives. The collapse is also deliberate: the `get_default_kv_segment_size_buckets` docstring says that more default buckets multiply the compile matrix and hit a 600 s compile timeout | Mechanism confirmed; the gain is not reproduced |
| 2 | Chunk size does not change the long-prompt decode stall | 2.10 s (12 chunks) vs 1.68 s (3 chunks); the sim gives 2.03 vs 2.02 s | Holds (both about 2 s) |
| 3 | A burst starves decodes, and no knob bounds it | 1.85 s stall (sim 3.54 s). `max_num_seqs=8` gives 0.50 s (sim 0.80 s). `_should_throttle_prefills` applies only to the DP engine core | Holds |
| 4 | `max_model_len` caps concurrency | Same pool and workload, 8k → 32k: cap 16 → 4 (same as the sim), peak KV use 23% → 7%, throughput 559 → 185 tok/s (−67%; sim −54%), TTFT p50 16.7 → 92.2 s. 8k → 4k: cap 16 → 32, throughput 559 → 850 tok/s (+52%; sim +23%), TTFT p50 16.7 → 4.8 s | Holds (larger effect than the sim, in both directions) |
| - | Steady load: `max_num_seqs` trades throughput for TTFT | 4 req/s: `max_num_seqs=8` gives 389 tok/s and TTFT p50 19.2 s; 32 gives 589 tok/s and 2.3 s (sim 690 / 4.8 s and 904 / 0.12 s). The cap of 8 queues requests on hardware as in the sim, but TTFT is higher everywhere because decode steps are slower | Direction holds; TTFT 4x to 19x the sim |
| 5 | Prefix caching needs small buckets | No cache vs cache with `[4096]`: 337 → 403 tok/s, TTFT p50 12.6 → 8.1 s (sim 445 → 513, 9.4 → 6.1 s). Cache with buckets 256..4096: TTFT p50 8.19 s, p99 21.0 s (sim 0.42 s, 1.62 s). Padding share drops from 0.78 to 0.36 as predicted, but padded prefill tokens cost almost no time here | The cache helps; the small-bucket gain is not reproduced |

Scheduler-level quantities match the sim exactly in every run: buckets, padding share, max
running, `max_kv_concurrent` and peak KV use (within 4%). Differences are in step times only.

## Original cost model vs measured steps (`vllm/compare.md`, last table)

These observations led to the refit in `common/costmodel.py`.


- **Decode** is 2x to 6x slower than the model (7 to 10 ms). The model's cost grows with the real
  contexts; the measured cost follows the config instead. For example, batch 16 takes 45 ms at
  `max_model_len` 32k, but 29 ms at 16k and 30 ms at batch 32 at 8k. This looks like what the
  sglang lab's finding 4 describes (the decode cost depends on the context bucket); the vllm model
  does not include it.
- **Prefill** within 1.2x of the model once there is prior context (2048 chunk at 4k to 20k
  context: 124 to 229 ms vs 133 to 191 ms). With no prior context, the time follows the real tokens,
  not the bucket: 8192-padded short prompts take 37 ms (model 497 ms), and 2048-padded ones take 54 ms (model 114 ms).
- So the hardware does not pay compute for prefill padding in this stack. The padding-waste
  metric counts tokens, not time.

## sglang: TLA+ traces from a live server

The lab's sglang `trace_suite()` workloads were sent over HTTP to a real `sglang.launch_server`
on a trn2.3xlarge. The scheduler's state was logged at the same points the lab harness logs it,
and each log was replayed with TLC against `sglang/tla/SGLangNeuronSchedTrace.tla`.

| | |
|---|---|
| Stack | sglang 43881a7, sglang-neuron 4e24326, torch 2.14.0, torch-neuronx 2.14.3.0.282, neuronx-cc 2.28.7631, nki 0.7.0, Python 3.14 (`scripts/sg_setup.sh`). sglang-neuron pins SDK 2.33.0; this is the nearest public stack, and it ran with no patches |
| Model | `Qwen/Qwen3-8B` @ b968826d, bf16, `--tp-size 4` |
| Server | `--chunked-prefill-size 512 --max-running-requests 4 --context-length 4096 --max-total-tokens 65536 --mem-fraction-static 0.6 --host 127.0.0.1`, plus each trace's flags (the lab's `trace_suite()` base config). `--disable-overlap-schedule` except where noted (`scripts/sg_trace_queue.sh`) |
| Startup | 850 s with a cold compile cache, 460 to 500 s with a warm one |
| Logging | `scripts/sgtrace/`, an SGLang plugin (entry point `sglang.srt.plugins`). It runs the lab's `Recorder` unchanged after `_add_request_to_queue` (arrive), after `process_batch_result` (prefill/decode; that function ends with `running_reqs.leave_finished()`, as the harness step does), and after a `get_next_batch_to_run` that returned no batch (idle). It installs its wrappers after SGLang applies every plugin's hooks, because sglang-neuron checks and rewrites some `Scheduler` methods during its own registration |
| Client | `scripts/sg_trace_client.py`: the lab's workloads, rids and token ids (`simlab.harness._prompt`), at their arrival times, `ignore_eos` with `max_new_tokens` = the lab's output length |
| Conversion | `scripts/sg_trace_convert.py` calls the lab's `write_trace`. It drops the server's warmup request, which finishes before the first workload request arrives |

Every TP rank logged the same sequence of states in every run, so `runs/<trace>/rank_log.jsonl`
is one rank's log. `scripts/sg_trace_check.sh` converts and replays all of them:

```
TLA2TOOLS=/path/to/tla2tools.jar bench/scripts/sg_trace_check.sh
```

| Trace | Flags | Entries / requests | TLC |
|---|---|---|---|
| burst_0 | | 57 / 12 | pass |
| arrivals_0 | | 78 / 16 | pass |
| long_prompt_0 | | 34 / 8 | pass |
| long_prompt_1 | `--prefill-decode-interval 1` | 37 / 8 | pass |
| interval_0 | `--prefill-decode-interval 2` | 98 / 12 | pass |
| interval_1 | interval 1, `--prefill-decode-interval-min-bs 3` | 64 / 12 | pass |
| idle_clear_0 | interval 1, min-bs 1, one-token outputs | 24 / 6 | pass |
| lpm_0 | `--schedule-policy lpm` | 53 / 12 | pass |
| burst_0_overlap | overlap schedule on (SGLang's default) | 59 / 12 | **fail**: the spec refuses log line 3 |

What this shows:

- With `--disable-overlap-schedule`, every step the live server took is a step the spec allows,
  in all 8 traces. The hardware interleavings differ from the sim's (real arrival timing), and
  the spec accepts them.
- The long-prompt result holds on the server. At interval 0 the 6 chunks of the 3,000-token
  prompt run back to back while decodes wait (`...APPPPDDD...`). At interval 1 prefills and
  decodes alternate (`...PDPDPD...`). The idle_clear_0 event sequence is the same as the sim's,
  idle passes included.
- Chunk counts per request match the sim (the 3,000-token prompt took 6 chunks).
- The check is not vacuous: the passing burst_0 log fails when `MaxRunning` is set to 3.

The overlap schedule was outside the spec when these runs were logged. The overlap loop launches
batch N+1 before it processes batch N's result, so the scheduler passes through states with a request
in the running batch whose prefill result has not been processed (14 of 69 logged states in
burst_0_overlap). The spec then made each prefill and decode one atomic step, which is the
`--disable-overlap-schedule` loop, so TLC refused the first such state. The safety invariants held
on every logged overlap state (at most 4 running, at most 1 chunked).

Since then the spec models the overlap loop (`Overlap = TRUE`: a queue of launched batches whose
results are pending, with separate launch and process steps), and the `sgtrace` plugin logs a
`launch` event after each `run_batch` and a `plan` event when a pass launches nothing while a result
is queued. `runs/burst_0_overlap` predates that, so it has no launch events and still fails. Rerun it
with the updated plugin (`scripts/sg_trace_queue.sh` now starts with the overlap runs).

Not run: `kv_budget_0` (the Neuron device sampler refuses `min_new_tokens`, which that trace
needs), and `retraction_0` and a second overlap trace (long_prompt_0), which were queued but did
not run before the instance was released. No sglang timing runs completed, so the sglang findings
were not compared with hardware step times. `scripts/sg_client.py` and `scripts/sg_queue.sh` are
the timing replay client and flags for that.

## TLA+

TLC 1.8.0, `./tla_check.sh`: the 4 model-check configs give their expected outcomes, and all 16
committed traces replay. The 6 vllm traces regenerated against vllm-neuron 0.32.0.1.4.0
(`python -m simlab.trace_export`) also replay. Those vllm traces come from the lab harness, which
runs the installed vllm-neuron scheduler code on CPU. The hardware vllm runs above used the same
in-process, sync-scheduling engine core, and their scheduler-level outputs match the sim exactly.
The sglang traces in `sglang/traces/` come from the live server (previous section).
