# usmith scheduler lab

Runs the step policy of [usmith-serve](https://github.com/jlonge4/usmith-neuron) (`Engine::step` in
`rust/usmith-serve/src/engine.rs`, `chunked-prefill` @ 3f8b021) on a CPU, with synthetic traffic, to try
scheduling changes before spending box time on them. The other labs in this repo drive the shipped
scheduler code; usmith's scheduler is Rust, so `usmith_sim.py` is a Python copy of its policy, plus the
variants from [usmith-neuron#3](https://github.com/jlonge4/usmith-neuron/issues/3) that usmith doesn't have yet.

## Policy

1. **Mixed step:** if a prompt is waiting, something is running and a slot is free, every running request
   decodes one token and the oldest waiting prompt runs its next chunk (up to 256 tokens), in one program.
   Decode rows are padded to the largest decode bucket.
2. **Prefill step:** else, if a prompt is waiting and a slot is free, prefill the oldest prompt in the
   smallest bucket that holds it.
3. **Decode step:** else decode every running request.

Unlike vllm-neuron's `NeuronScheduler` (see `../vllm/`), prefill chunks and decodes share a step.

## About the numbers

Step times come from usmith's own TP8 measurements (Qwen3-8B, bf16, trn2.3xlarge, LNC1), listed at the top of
`usmith_sim.py`. Two inputs are extrapolated, not measured: chunk sizes other than 256 (shown under two cost
assumptions) and a 16-row decode bucket. Against `vllm bench serve` on the same build the sim is within about
5-15%. Use it to compare configurations, then confirm the winner on hardware.

## Usage

```bash
python sweep.py      # stdlib only; prints the tables in results.md
```

## Findings (2026-12-11)

1. **A 16-row batch cap is the big lever under load.** At c=16, TTFT p50 drops from 3.6 s to 0.15 s and output
   rises from 586 to 852 tok/s; Poisson chat at 2.5 req/s drops TTFT p90 from 3.0 s to 0.57 s. TPOT rises from
   13 to 18-20 ms. Because the mixed program pads decode rows to the largest bucket, B=16 needs a mixed
   program per batch size, or c=8 gets slightly worse (TTFT p50 133 -> 145 ms).
2. **A 512-token chunk beats 256** on TTFT (20-30% lower) at the cost of ITL p99 (31 -> 40-52 ms). 128 is worse
   on TTFT everywhere.
3. **Several prefills per step barely helps** with 8 slots: admission waits on a free slot, not on prefill steps.

Full tables: [results.md](results.md).
