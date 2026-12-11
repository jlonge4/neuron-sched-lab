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

## Serving law (`law.py`)

A closed form for mixed-step serving at saturation, from four step-time constants per build: decode step
`t(B) = alpha + beta*B`, and the extra time a prefill chunk adds to a step, `gamma*c + delta*c*prior`.
With `C` = the prefill time one request adds to everyone's steps:

- `TPOT ~= t(B) + B*C/O`, and output `tok/s = B*O / (TTFT + O*TPOT)` (Little's law)
- throughput is Michaelis-Menten in batch size: `tok/s ~= V*B/(K+B)`, `V = 1/(beta + C/O)`, `K = alpha/(beta + C/O)`
- best batch for a TPOT target: `B* = (tau - alpha)/(beta + C/O)`; best chunk for a worst-gap target:
  `c* ~= (L - t(B))/(gamma + delta*prior)`
- cost per turn splits into weights (`O*alpha/B`), per-user KV (`O*beta`) and prefill (`C`)

Checked against five usmith c=8 benches (three builds, including one without mixing) without fitting to them:
TPOT within +1.0 to +3.0%, output tok/s within -1.3 to +0.7%, worst token gap within 1%. TTFT adds an
M/D/1 wait for the prefill lane (one prompt's chunks at a time: `W = rho*S/(2*(1-rho))`, `rho = lambda*S`)
and lands within -5.3 to +2.8% on the mixing builds. It does not cover closed-loop refill waves (T021, all
slots freeing at once: 71% low) or the wait for a free slot once load exceeds B; use `sweep.py` for those.

Fitting a build takes two serving runs with per-step logs (c=1 and c=max batch): they give `t(1)`, `t(B)`,
and mixed steps over a range of prior lengths for `gamma` and `delta`. Add a run at a second chunk size to
split `gamma` into fixed and per-token parts, and one held-out run at a different output length to check
the fit before trusting it. Each run has thousands of steps, so one run per shape is enough; repeats of the
same config agreed within 0.3%.
For the current build at 1024 in / 256 out: V ~1,880 tok/s, K ~16 rows, B* ~22 at a 20 ms TPOT target,
c* ~520 at a 50 ms worst gap, and weight streaming is 66% of the cost of a turn at B=8.

```bash
python law.py        # tables in results.md
```

Full tables: [results.md](results.md).
