# vllm-neuron vs sglang-neuron, same workloads

`run.py` sends the same synthetic workloads through both labs with matched settings:

| Setting | vllm-neuron | sglang-neuron |
|---|---|---|
| Running requests | `max_num_seqs=32` | `--max-running-requests 32` |
| Prefill chunk | `max_num_batched_tokens=2048` | `--chunked-prefill-size 2048` |
| Context | `max_model_len` | `--context-length` (same value) |
| KV pool | `num_kv_blocks` × 32 | `--max-total-tokens` (same tokens) |
| Prefix reuse | off | `--disable-radix-cache` |
| Model | `Qwen/Qwen3-8B` | `Qwen/Qwen3-8B` |
| Decode context read | `max_model_len` | whole context (`decode_context_ladder=False`, to match vllm-neuron) |

Both use the shared cost model (`../common/costmodel.py`), so a difference in time comes from a
difference in the steps each scheduler chose. sglang also runs with `--prefill-decode-interval 1`.

![Longest decode stall in steps](stall_steps.png)

Full numbers: [results.md](results.md).

## What it shows

1. **On short-context traffic the two schedulers take the same steps.** For `burst`,
   `steady_4rps` and `steady_6rps`, the sequence of steps (kind, prefill tokens, decode batch) is
   identical, step for step. Both run one prefill request per step and give prefill strict
   priority, and neither admission rule binds before the 32-request cap.
2. **They part when admission binds.** In `long_docs` (32k context), vllm-neuron caps
   concurrency at KV tokens / `max_model_len` = 16. sglang-neuron admits by its KV budget and runs
   32. sglang then queues more prefills back to back: the longest stall is 22 steps against 16,
   but median TTFT is 20.5 s against 29.2 s.
3. **`--prefill-decode-interval 1` bounds the stall at one step on every workload**, at a small
   throughput cost on the burst (628 → 614 tok/s). vllm-neuron has no equivalent option.

Step counts come from the scheduler code. Times come from the shared cost model, whose constants
are illustrative (`../common/costmodel.py`): they show the steps on a time axis, and are not
measurements or predictions.

## Run

```bash
# in the vllm lab's environment
python compare/run.py vllm compare/results/vllm.json
# in the sglang lab's environment
python compare/run.py sglang compare/results/sglang.json
python compare/report.py   # writes results.md and stall_steps.png
```

The sglang overlap loop (`run_overlap`) keeps no per-step records, so it is not in this
comparison.
