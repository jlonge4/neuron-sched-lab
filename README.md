# neuron-sched-lab

Runs the real vllm-neuron and sglang-neuron schedulers on a CPU box, with a fake model and
synthetic traffic, to compare how they schedule the same workloads. Each scheduler has a TLA+ spec
of its step policy. TLC checks that the code only takes steps the spec allows, and `bench/` repeats
the check on Trainium2.

## How it works

1. **Simulate.** A lab drives the shipped scheduler code with a fake token runner and logs every
   step: `NeuronScheduler` in `vllm/`, and SGLang's scheduler with sglang-neuron's hooks in `sglang/`.
2. **Specify.** `vllm/tla/NeuronSched.tla` and `sglang/tla/SGLangNeuronSched.tla` model each step
   policy: admission, prefill priority, chunking, and the stall bound (sglang's
   `--prefill-decode-interval`).
3. **Check.** TLC does two things:
   - **Model checking** explores small configs for property violations. For example,
     `BoundedDecodeStall` fails on both stacks by default and holds on sglang with interval 1.
   - **Trace validation** replays logged runs against the spec, and fails at the first step the
     code took that the spec does not allow.

## Example: a burst

![48 requests at once on sglang-neuron](sglang/charts/burst_timeline.png)

By default (top), the scheduler runs one prefill after another while every running decode waits
(yellow). The spec predicts this: TLC finds a `BoundedDecodeStall` violation. With
`--prefill-decode-interval 1` (bottom), a decode round runs after each prefill, and TLC finds
no stall longer than one prefill step in any state of the checked configs.

## Proof on hardware (`bench/`)

The same workloads ran on a live sglang-neuron server on a trn2.3xlarge (Qwen3-8B, TP 4), with
the scheduler's state logged at every step. TLC replayed all 8 logs against the spec, and every
step the server took was one the spec allows. The logs show the same pattern as the chart:
at interval 0 a long prompt's chunks run back to back while decodes wait (`PPPPDDD`), and at
interval 1 they alternate (`PDPDPD`). The check is not vacuous: the same log fails once the
spec's running limit is set below the server's.

On vllm-neuron, all 15 lab scenarios were replayed on the real engine (Llama-3.1-8B, TP 4). It
took the same number of prefill steps as the sim in every run, with the same buckets and the
same admission cap.

## About the numbers

The scheduler outcomes are real: which requests each step runs, in what order, how many steps a
decode waits, and where admission and the KV pool bind. The model and its step times are fake.
The cost model (`common/costmodel.py`) uses illustrative constants to put those real steps on a
time axis, so the charts and summaries read as timelines. The ms, tok/s and latencies are not
measurements, and not predictions for any model or instance. The constants come from one
hardware fit (`bench/`) so the timelines have a realistic shape. They change step choices only
where a timed arrival falls between two steps.

## Usage

```bash
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh                # model-check + replay every trace
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh traces sglang  # one lab's traces

python -m simlab.scenarios results burst   # from vllm/ or sglang/: run a scenario
python charts.py                           # redraw charts
```

Each lab's README covers setup and findings.

## Layout

| Path | |
|---|---|
| `vllm/`, `sglang/` | Lab per stack: simulator, scenarios, TLA+ spec and traces |
| `compare/` | Same workloads through both stacks |
| `usmith/` | usmith-serve's step policy (mixed prefill + decode steps) with a step-time model from usmith's TP8 measurements |
| `bench/` | Trainium2 runs and logs |
| `common/costmodel.py` | Step-time model. Illustrative constants (see "About the numbers") |
| `common/models.py` | Resolves a Hugging Face model id against the models each stack serves |
