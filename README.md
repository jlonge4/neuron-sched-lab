# neuron-sched-lab

Each lab runs a Neuron serving stack's real scheduler code on a plain CPU box with
synthetic workloads. There is no model and no Neuron hardware: a fake runner
returns sampled tokens and a cost model turns each step into milliseconds. Each
lab has a scenario suite, findings, an explorer page and a TLA+ model of the step
policy.

| Directory | Stack | Scheduler code driven |
|---|---|---|
| [`vllm/`](vllm/) | vllm-neuron (77f7d03) on vLLM 0.32 | `NeuronScheduler` (vLLM V1 scheduler subclass) |
| [`sglang/`](sglang/) | sglang-neuron (4e24326) on SGLang 43881a7 | SGLang's `Scheduler` step methods and `PrefillAdder`, with sglang-neuron's own `PrefillAdder` hooks |

Both labs use the same cost model: an 8B dense model (Llama-3-8B shape) on one
Trn2 chip, so their numbers can be compared. The figures are for comparing
configurations; they are not predictions of absolute latency.

Both schedulers never put prefill and decode in one step, and both give prefill strict
priority, so a burst or a long prompt freezes running decodes on both. vllm-neuron has no
option that bounds this. SGLang's upstream `--prefill-decode-interval` does, and
sglang-neuron accepts it. Each lab's README lists its findings.
