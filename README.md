# neuron-sched-lab

Each lab runs a Neuron serving stack's real scheduler code on a plain CPU box with
synthetic workloads. There is no model and no Neuron hardware: a fake runner
returns sampled tokens and a cost model turns each step into milliseconds. Each
lab has a scenario suite, findings, an explorer page and a TLA+ model of the step
policy.

| Directory | Stack | Scheduler code driven |
|---|---|---|
| [`vllm/`](vllm/) | vllm-neuron on vLLM 0.32 | `NeuronScheduler` (vLLM V1 scheduler subclass) |
| [`sglang/`](sglang/) | sglang-neuron on SGLang | SGLang's scheduler with sglang-neuron's scheduling patches |

Both labs use the same cost model: an 8B dense model (Llama-3-8B shape) on one
Trn2 chip, so their numbers can be compared. The figures are for comparing
configurations; they are not predictions of absolute latency.
