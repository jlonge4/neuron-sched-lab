# neuron-sched-lab

**The point:** compare vllm-neuron and sglang-neuron scheduling behavior, especially
prefill-priority decode stalls, on a plain CPU machine, without Trainium hardware or full models.

**How:** each lab runs its stack's real scheduler code with synthetic workloads and a fake token
runner. `NeuronScheduler` runs in `vllm/`; SGLang's scheduler with sglang-neuron's `PrefillAdder`
hooks runs in `sglang/`. A shared cost model turns steps into milliseconds, for comparing configs
rather than predicting absolute latency. Static charts (`charts.py`) and browser timeline explorers
(`site/`) show the runs. TLA+ models of each step policy are checked with TLC, and replayed against
logged scheduler runs (`tla_check.sh`). `bench/` holds the hardware runs that check all of it.

| Path | What it is |
|---|---|
| [`vllm/`](vllm/) | vllm-neuron 77f7d03 on vLLM 0.32: scenarios, findings, explorer, TLA+ model |
| [`sglang/`](sglang/) | sglang-neuron 4e24326 on SGLang 43881a7: the same |
| [`compare/`](compare/) | The same workloads through both stacks with matched configs |
| [`common/costmodel.py`](common/costmodel.py) | The step-time model both labs use, fitted to `bench/` |
| [`bench/`](bench/) | Hardware evidence: trn2 runs, logs, sim-vs-hardware tables, TLA+ traces from a live server |
| `charts.py` | Redraws each lab's charts from its run data (needs only matplotlib) |
| `tla_check.sh` | Model-checks both specs and replays every committed trace |

## What it shows

![Longest decode stall in steps](compare/stall_steps.png)

- Both schedulers never put prefill and decode in one step, and both give prefill strict
  priority, one request per prefill step. With matched configs on short-context traffic they take
  **the same steps**, step for step. A 48-request burst freezes running decodes for 31 prefill
  steps on both.
- They differ when admission binds. vllm-neuron caps concurrency at KV tokens / `max_model_len`;
  sglang-neuron admits against a KV budget built from clients' `max_new_tokens`.
- vllm-neuron has no option that bounds the stall. SGLang's upstream `--prefill-decode-interval 1`
  bounds it at one step, and sglang-neuron accepts it.
- Bigger prefill chunks shorten a long prompt's stall but do not bound it. Prefill padding costs
  no time on this hardware; decode context length does.

Stalls are given in steps first: a step count comes from the scheduler code alone. Each lab's
README has its full findings.

## Evidence

On a trn2.3xlarge (`bench/`):
- Every vllm lab variant was replayed on the real engine with the same workloads. The scheduler
  took the same prefill steps in all 15, with the same buckets, padding and concurrency.
- The cost model was fitted to those runs: decode within 1.8% median error, prefill 16%.
- 8 sglang scheduler logs from a live server replay through the TLA+ spec with TLC.

Limits:
- Timing is fitted to one setup (Llama-3.1-8B, TP 4, one trn2 chip). Other models need a refit
  (`bench/scripts/fit_cost.py`).
- sglang-neuron step times are not measured.
- The sglang overlap loop (its default) is modelled in TLA+ and in `run_overlap`, but those
  configs and traces have not yet been through TLC or a new hardware log.

## Run

Each lab's README has its setup. Then:

```bash
python charts.py                                              # redraw both labs' charts
python -m http.server -d vllm/site                            # explorer page
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh               # all TLA+ checks
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh traces sglang # one lab's traces
```

## Checking the TLA+ models against the code

Each lab's model is checked two ways. TLC model-checks it on small configurations, and it is
validated against logged runs of the real scheduler (trace validation). In trace validation, every
step the code took must be a step the model allows.

TLC gave the expected outcome for each of the original four model-checking configs, and every
committed normal-loop trace replayed. The three overlap-loop configs and the seven overlap traces
are newer and have not been through TLC yet. There are 23 traces (6 vllm, 17 sglang), small runs
aimed at specific code paths, so TLC replays each in seconds. Each was also replayed against a
Python transcription of the spec's step relation while it was built.
