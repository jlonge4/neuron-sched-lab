# neuron-sched-lab

Runs the real vllm-neuron and sglang-neuron schedulers on a CPU box, with a fake model and
synthetic traffic, to compare how they schedule. The main focus is how prefill priority stalls
running decodes. Each scheduler has its own TLA+ spec, and TLC checks that the code only ever
takes steps the spec allows.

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

`bench/` holds the same checks on a trn2: hardware logs replay through the specs, and the hardware
made the same scheduling decisions as the sim.

## Usage

```bash
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh                # model-check + replay every trace
TLA2TOOLS=/path/to/tla2tools.jar ./tla_check.sh traces sglang  # one lab's traces

python -m simlab.scenarios results burst   # from vllm/ or sglang/: run a scenario
python charts.py                           # redraw charts
python -m http.server -d vllm/site         # step-through explorer
```

Each lab's README covers setup and findings.

## Layout

| Path | |
|---|---|
| `vllm/`, `sglang/` | Lab per stack: simulator, scenarios, TLA+ spec and traces, explorer |
| `compare/` | Same workloads through both stacks |
| `bench/` | Trainium2 runs and logs |
| `common/costmodel.py` | Step-time model (fitted to vllm-neuron on trn2). Times are for comparing configs; step counts don't depend on it |
