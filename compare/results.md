- `burst`: 48 requests at once, ~1k-token prompts, ~200 output tokens; context 8,192, KV pool 262,144 tokens
- `steady_4rps`: Poisson 4 req/s for 30 s, ~1.5k-token prompts, ~250 output tokens; context 8,192, KV pool 262,144 tokens
- `steady_6rps`: Poisson 6 req/s for 30 s, ~1.5k-token prompts, ~250 output tokens; context 8,192, KV pool 262,144 tokens
- `long_docs`: Chat at 3 req/s with a 24k-token document every 12th request; context 32,768, KV pool 524,288 tokens

| Workload | Stack | Stall (steps) | Stall (s) | Out tok/s | TTFT p50 | TTFT p99 | ITL p99 | Peak running |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| burst | vllm-neuron | 31 | 1.93 | 628 | 1.60 s | 8.68 s | 180 ms | 32 |
| burst | sglang-neuron | 31 | 1.93 | 628 | 1.60 s | 8.68 s | 180 ms | 32 |
| burst | sglang-neuron, interval 1 | 1 | 0.11 | 614 | 2.11 s | 8.99 s | 138 ms | 32 |
| steady_4rps | vllm-neuron | 5 | 0.38 | 601 | 1.86 s | 8.74 s | 224 ms | 32 |
| steady_4rps | sglang-neuron | 5 | 0.38 | 601 | 1.86 s | 8.74 s | 224 ms | 32 |
| steady_4rps | sglang-neuron, interval 1 | 1 | 0.13 | 601 | 1.89 s | 8.78 s | 144 ms | 32 |
| steady_6rps | vllm-neuron | 9 | 0.71 | 706 | 11.91 s | 27.53 s | 209 ms | 32 |
| steady_6rps | sglang-neuron | 9 | 0.71 | 706 | 11.91 s | 27.53 s | 209 ms | 32 |
| steady_6rps | sglang-neuron, interval 1 | 1 | 0.13 | 705 | 11.98 s | 27.60 s | 144 ms | 32 |
| long_docs | vllm-neuron | 16 | 2.27 | 254 | 29.21 s | 69.23 s | 116 ms | 16 |
| long_docs | sglang-neuron | 22 | 2.52 | 278 | 20.54 s | 53.34 s | 237 ms | 32 |
| long_docs | sglang-neuron, interval 1 | 1 | 0.23 | 276 | 20.43 s | 54.87 s | 300 ms | 32 |
