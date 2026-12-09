# Bench: hardware evidence (2026-12-08)

The labs run real scheduler code on CPU with a fake model. This folder holds the runs on a real
trn2.3xlarge that check them, with the raw logs, so each claim below can be re-derived.

| Claim | Evidence | Result |
|---|---|---|
| The vllm lab's scheduler decisions match the real engine | 15 scenario variants replayed with the same workloads and configs (`vllm/*.json`, every step and request) | Same prefill step count in all 15; decode steps within 1% of the refit sim (`vllm/sim_refit/`); buckets, padding share, max running, `max_kv_concurrent` identical. Longest stall in steps matches in 11 of 15 and is within 3 steps in the rest (arrival timing on a wall clock shifts a few steps) |
| The cost model gives realistic step times for this setup | `scripts/fit_cost.py` fits `common/costmodel.py` to 36,580 decode and 1,911 prefill steps from these runs | Decode median error 1.8%, prefill 16%. `vllm/compare_refit.md`: throughput within 5% and stall within 10% of hardware in the headline variants (in-sample, so a fit check rather than a prediction) |
| The sglang TLA+ spec allows every step the live server takes | 9 scheduler logs from a live `sglang.launch_server` (`sglang/runs/`), replayed with TLC (`sglang/traces/`) | 8 of 8 normal-loop traces pass. The one overlap-loop log predates the spec's overlap model and cannot be checked against it (below) |

Limits: one model and one chip config (Llama-3.1-8B, TP 4) for timing; no sglang-neuron step
timings. The overlap-loop spec passes TLC (`./tla_check.sh`: its 3 model-checking configs and 7 sim
traces), but no hardware log of the overlap loop has been checked against it yet.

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
`vllm/compare_refit.md` from these runs and `vllm/sim_refit/`. `scripts/queue.sh` / `run.sh` are
the exact run commands.

## Files

- `vllm/<scenario>__<variant>.json`: full hardware runs, with every step and request (same format as the sim's)
- `vllm/compare_refit.md` and `vllm/sim_refit/`: sim vs hardware for every metric, with the fitted cost model (`scripts/fit_cost.py`), and measured vs model ms for each step shape
- `sglang/runs/<trace>/`: one TP rank's scheduler-state log, the workload sent, and the client log; `sglang/traces/`: the TLA+ trace modules made from them
- `vllm/logs/`: run logs filtered to harness lines and errors. `queue.log` has the timings.
  Engine build (compile) times: 70 s to 1,024 s for a new shape; a cached rebuild takes 70 to 120 s

## Cost model refit

The first cost model ran decode 2x to 6x faster than the hardware and charged time for prefill
padding, which the hardware does not. Decode time followed `max_model_len`, not the real contexts.
`scripts/fit_cost.py` refit `common/costmodel.py` to these runs.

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
| burst_0_overlap | overlap schedule on (SGLang's default); logged before the spec modeled overlap | 59 / 12 | **fail**: no launch events, so it cannot be checked against the overlap spec |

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
were not compared with hardware step times.

## TLA+

TLC 1.8.0, `./tla_check.sh`: the 7 model-check configs (3 of them for the overlap loop) give their
expected outcomes, and all 23 committed sim traces replay (6 vllm, 17 sglang). The 6 vllm traces regenerated against vllm-neuron 0.32.0.1.4.0
(`python -m simlab.trace_export`) also replay. Those vllm traces come from the lab harness, which
runs the installed vllm-neuron scheduler code on CPU. The hardware vllm runs above used the same
in-process, sync-scheduling engine core, and their scheduler-level outputs match the sim exactly.
The sglang traces in `sglang/traces/` come from the live server (previous section).
