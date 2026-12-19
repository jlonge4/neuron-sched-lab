# hcsim: scheduler policies on the vllm-neuron hc matrix (CPU)

Drives the real `NeuronScheduler` (stock 31403d8, Fix 1 fb0ae33) through the hc bench matrix
(1024/512 at c16-c128, 8192/1024 at c1-c32), with the `vllm bench serve` closed-loop client and
step times measured on device (jlonge4/vllm-neuron combined-v1, bench/final). Model config only
(Qwen3-8B config.json from the HF cache; the scheduler does not depend on it), KV pool 12400 blocks
(397k tokens, the 0.55 cap fraction), async scheduling modelled as a 2-step admission lag.

## Calibration (sim vs measured, 18 cells)

tok/s within 1% in every cell, TPOT p90 within 2%, ITL max within 5% (c=1 host noise excluded).
TTFT p50/p90 within 6%, except Fix 1 at 8192 (sim 17-38% low). Decode and mixed step costs come
from the same runs, so the tok/s match is partly built in; the KV cap (43 running at c64/c128),
the burst waves and TTFT are not.

## Results

| policy | 1024/c64 tok/s | 1024/c128 tok/s* | 8192/c32 tok/s | worst pause 1024 / 8192 |
|---|---|---|---|---|
| stock (sim; measured 1623 / 1634 / 754) | 1637 | 1637 | 753 | 2.1 s / 12.3 s |
| Fix 1 mixed | 1702 | 1710 | 713 | 75 ms / 555 ms |
| stock graphs + interleave (+D5b) | 1730 | 1738 | 770 | 70 ms / 426 ms |
| interleave + KV admission by need (+D5b) | 2342 | 2704 | 770 | 70 ms / 426 ms |

*c128 with the KV fix runs 128 rows; D(B=128) is extrapolated from B=32/64.

Mixed step vs prefill step + one decode step (measured): 1024: +3.9 to +5.0 ms (within the
prefill-cost uncertainty); 8192: +30 to +129 ms. Packing 8 prompts per step: small tok/s gain,
pauses of 420-650 ms with mixed. Not recommended.

## Run

```bash
cd vllm && PYTHONPATH=<vllm-neuron worktree>:$PWD python hcsim/hcsim.py --arm stock|fix1 \
  --policy '{"interleave": true, "kv_by_need": true, "decode_table": "fix1"}' --out res.json
HC_BENCH_DIR=<vllm-neuron combined-v1>/bench/final python compare.py res.json   # vs measured
# results/ holds the runs behind the table above
python table.py a.json b.json
```
