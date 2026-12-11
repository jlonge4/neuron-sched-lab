"""usmith-serve's step policy on a CPU, with a step-time model from usmith's own TP8 measurements.

Policy (mirrors `Engine::step` in rust/usmith-serve/src/engine.rs, jlonge4/usmith-neuron
`chunked-prefill` @ 3f8b021):
  1. Mixed step: if a prompt is waiting, something is running and a slot is free, every running request
     decodes one token (rows padded to the largest decode bucket) and the oldest waiting prompt runs its
     next chunk of up to `chunk` tokens. A prompt whose last chunk ran joins `running` next step.
  2. Prefill step: else, if a prompt is waiting and a slot is free, run one prefill of the oldest prompt in
     the smallest prefill bucket that holds what remains (the largest bucket otherwise).
  3. Decode step: else decode every running request, padded to a decode bucket.
`multi_prefill=True` is not in usmith (issue usmith-neuron#3): a step fills its chunk budget with the next
chunks of several waiting prompts, FCFS, while slots allow.

The step times are a model built from measurements, not predictions. Anchors (TP8 LNC1, Qwen3-8B bf16,
trn2.3xlarge; campaigns/qwen3-8b-latency STATUS and TACTICS, 2026-12-10/11):
  decode B=1 / B=8 at the 2048 and 4096 context variants: 8.82 / 10.95 and 8.96 / 13.21 ms (T033)
  mixed step (256 chunk + 8 decode rows): 29.9 ms p50 with prefix variants (T033), 36.7 ms at a fixed
    3840-position prefix (T028) -> 29.1 ms + 0.00197 ms per prior token
  prefill buckets: 1024 -> ~57 ms (c=1 TTFT 65 ms, T031), 3584 -> 214.7 ms (STATUS); 256 alone -> ~23.7 ms
Not measured, so extrapolated: chunk sizes other than 256 (`chunk_fixed_frac` splits the 256-token chunk's
cost into a fixed and a per-token part; 0 = all per token, 0.5 = half fixed) and decode buckets above 8
(linear in rows from the B=1 and B=8 points).
Checked against `vllm bench serve` on the T033 build, 1024 in / 256 out (see README.md).
"""
from __future__ import annotations

import random
import statistics
from collections import deque
from dataclasses import dataclass, field

PREFILL_BUCKETS = (256, 1024, 2048, 3584, 4096)
CTX_VARIANTS = (2048, 4096)


@dataclass
class Cost:
    decode_buckets: tuple = (1, 8)
    chunk_fixed_frac: float = 0.0
    prefix_ms_per_tok_256: float = 0.00197      # prior-context cost of a 256-token chunk, per prior token

    def decode(self, rows: int, max_pos: int) -> float:
        b = next(b for b in self.decode_buckets if b >= rows)
        ctx = next((c for c in CTX_VARIANTS if max_pos < c), CTX_VARIANTS[-1])
        one, eight = {2048: (8.82, 10.95), 4096: (8.96, 13.21)}[ctx]
        return one + (eight - one) * (b - 1) / 7

    def chunk_part(self, chunk: int, prior: int) -> float:
        base256 = 29.1 - 10.95                     # chunk share of a 256-chunk mixed step, no prefix
        f = self.chunk_fixed_frac
        return base256 * (f + (1 - f) * chunk / 256) + self.prefix_ms_per_tok_256 * prior * chunk / 256

    def mixed(self, chunk: int, prior: int, max_pos: int) -> float:
        # decode rows are padded to the largest decode bucket (one mixed program)
        return self.decode(self.decode_buckets[-1], max_pos) + self.chunk_part(chunk, prior)

    def prefill(self, bucket: int, prior: int) -> float:
        base = 23.7 if bucket <= 256 else 57.0 + (214.7 - 57.0) * (bucket - 1024) / (3584 - 1024)
        return base + self.prefix_ms_per_tok_256 * prior * bucket / 256


@dataclass
class Req:
    rid: int
    prompt: int
    out: int
    sent: float = 0.0
    prefilled: int = 0
    tokens: list = field(default_factory=list)

    @property
    def pos(self) -> int:
        return self.prompt + len(self.tokens)


def simulate(reqs, *, chunk=256, multi_prefill=False, max_running=8, cost=None, concurrency=None):
    """Closed loop with `concurrency` clients (like `vllm bench serve --max-concurrency`), or open loop
    using each request's `sent` time when `concurrency` is None. Returns (finished requests, steps)."""
    cost = cost or Cost()
    pending = deque(sorted(reqs, key=lambda r: r.sent)) if concurrency is None else deque(reqs)
    waiting: deque[Req] = deque()
    running: list[Req] = []
    done: list[Req] = []
    steps = []
    now = 0.0
    if concurrency:
        for _ in range(min(concurrency, len(pending))):
            r = pending.popleft(); r.sent = now; waiting.append(r)
    while pending or waiting or running:
        if concurrency is None:
            while pending and pending[0].sent <= now:
                waiting.append(pending.popleft())
            if not waiting and not running:
                now = pending[0].sent
                continue
        slots = max_running - len(running)
        picks = []
        if waiting and slots > 0:
            cand = list(waiting)[: (slots if multi_prefill else 1)]
            if running:                                    # mixed step
                budget = chunk
                for r in cand:
                    n = min(r.prompt - r.prefilled, budget)
                    if n <= 0:
                        break
                    picks.append((r, n)); budget -= n
                total = sum(n for _, n in picks)
                dt = cost.mixed(total, picks[0][0].prefilled, max(r.pos for r in running))
                kind = "mixed"
            else:                                          # prefill step, smallest bucket that fits
                total = 0
                for r in cand:
                    n = min(r.prompt - r.prefilled, PREFILL_BUCKETS[-1] - total)
                    if n <= 0:
                        break
                    picks.append((r, n)); total += n
                b = next((b for b in PREFILL_BUCKETS if b >= total), PREFILL_BUCKETS[-1])
                dt = cost.prefill(b, picks[0][0].prefilled)
                kind = "prefill"
        else:
            dt = cost.decode(len(running), max(r.pos for r in running))
            kind = "decode"
        now += dt
        steps.append((kind, dt))
        if kind != "prefill":
            for r in running:
                r.tokens.append(now)
        joined = []
        for r, n in picks:
            r.prefilled += n
            if r.prefilled >= r.prompt:
                r.tokens.append(now)                       # first token: the prefill's last row
                joined.append(r)
        for r in joined:
            waiting.remove(r)
        still = []
        for r in running + joined:
            if len(r.tokens) >= r.out:
                done.append(r)
                if concurrency and pending:
                    nr = pending.popleft(); nr.sent = now; waiting.append(nr)
            else:
                still.append(r)
        running = still
    return done, steps


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo = int(k); hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(done):
    ttft = [r.tokens[0] - r.sent for r in done]
    tpot = [(r.tokens[-1] - r.tokens[0]) / (len(r.tokens) - 1) for r in done if len(r.tokens) > 1]
    itl = [b - a for r in done for a, b in zip(r.tokens, r.tokens[1:])]
    span = (max(r.tokens[-1] for r in done) - min(r.sent for r in done)) / 1e3
    return dict(ttft_p50=statistics.median(ttft), ttft_p90=pct(ttft, 90),
                tpot_p50=statistics.median(tpot), tpot_p90=pct(tpot, 90),
                itl_p99=pct(itl, 99), tok_s=sum(len(r.tokens) for r in done) / span)


def closed_loop(n, isl, osl, range_ratio=0.0, seed=0):
    """Like `vllm bench serve --dataset-name random --random-range-ratio`."""
    rng = random.Random(seed)

    def j(x):
        return max(1, round(x * rng.uniform(1 - range_ratio, 1 + range_ratio)))
    return [Req(i, j(isl), j(osl)) for i in range(n)]


def open_loop(rate_per_s, duration_s, isl_mean, osl_mean, seed=0, isl_max=3500):
    """Poisson arrivals, lognormal prompt and output lengths."""
    rng = random.Random(seed)
    t, out = 0.0, []
    while t < duration_s * 1e3:
        t += rng.expovariate(rate_per_s) * 1e3
        isl = min(isl_max, max(16, int(rng.lognormvariate(0, 0.6) * isl_mean)))
        osl = max(8, int(rng.lognormvariate(0, 0.5) * osl_mean))
        out.append(Req(len(out), isl, osl, sent=t))
    return out
