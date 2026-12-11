"""A closed-form serving law for usmith's mixed prefill + decode steps, checked against usmith's benches.

Constants (per build, all from step times):
  t(B) = alpha + beta*B          decode step with B rows (linear between the measured B=1 and B=8 points)
  g    = gamma*c + delta*c*P     extra time a c-token prefill chunk adds to a step, at P prior tokens
  C(I) = sum of g over a prompt's chunks: the prefill time one request adds to everyone's steps

At saturation (B slots always busy, closed loop), with O output tokens per request:
  TPOT  solves  TPOT * (1 - B*C / (O*TPOT + TTFT)) = t(B)       (chunk time steals a share of every step)
  ~     TPOT ~= t(B) + B*C/O                                     when TTFT << O*TPOT
  tok/s = B*O / (TTFT + O*TPOT)                                  (Little's law)
  ITL_max = t(B) + g                                             (a decode step that carries a chunk)
Throughput in B is Michaelis-Menten:  tok/s ~= V*B/(K+B),  V = 1/(beta + C/O),  K = alpha/(beta + C/O).
Best batch for a TPOT target tau:  B* = (tau - alpha)/(beta + C/O).
Best chunk for a worst-gap target L:  c* = (L - t(B) - delta*c*P)/gamma  ->  c* ~= (L - t(B))/(gamma + delta*P).
Cost per turn = price * (TTFT + O*TPOT)/B ~= price * (O*alpha/B + O*beta + C).

    python usmith/law.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass

TRN2_PRICE_PER_HOUR = 2.235      # trn2.3xlarge, EC2 Capacity Block rate


@dataclass
class Build:
    name: str
    t1: float                    # decode step, B=1 (ms)
    t8: float                    # decode step, B=8 (ms)
    mixed: float | None          # mixed step: 256 chunk + 8 decode rows (ms); None = no mixing
    prefill_1024: float | None = None   # prefill-only step for a 1024 prompt, when nothing mixes (ms)
    chunk: int = 256
    delta: float = 0.00197 / 256  # prior-context cost per chunk token per prior token (T028 / T029)
    avg_prior_1024: float = 384   # mean prior over a 1024 prompt's 256-chunks (0, 256, 512, 768)

    @property
    def beta(self):
        return (self.t8 - self.t1) / 7

    @property
    def alpha(self):
        return self.t1 - self.beta

    def t(self, b):
        return self.alpha + self.beta * b

    @property
    def gamma(self):            # per chunk token, from the 256-chunk mixed step at a 1024 prompt's mean prior
        return (self.mixed - self.t8 - self.delta * 256 * self.avg_prior_1024) / 256

    def g(self, c, prior):
        return self.gamma * c + self.delta * c * prior

    def C(self, isl, c=None):
        """Prefill time one request adds to the running batch."""
        if self.mixed is None:
            return self.prefill_1024 * isl / 1024
        c = c or self.chunk
        return sum(self.g(min(c, isl - p), p) for p in range(0, isl, c))

    def ttft(self, isl, b=8, c=None):
        """No queueing: the prompt's chunks in back-to-back steps, plus one step of wait."""
        c = c or self.chunk
        if self.mixed is None:
            return self.prefill_1024 * isl / 1024 + self.t(b)
        return sum(self.t(b) + self.g(min(c, isl - p), p) for p in range(0, isl, c)) + self.t(b)

    def lane(self, isl, b=8, c=None):
        """Busy time of the prefill lane per request (one prompt's chunks, or its prefill step)."""
        return self.ttft(isl, b, c) - self.t(b)

    def ttft_queued(self, b, isl, osl, c=None):
        """Own prefill plus the wait for the prefill lane (one prompt at a time), as an M/D/1 queue:
        W = rho*S / (2*(1 - rho)), rho = lambda*S. Arrivals are treated as random, so closed-loop refill
        waves (all slots freeing at once) are not covered."""
        S, ttft = self.lane(isl, b, c), self.ttft(isl, b, c)
        for _ in range(100):
            lam = b / (ttft + osl * self.tpot(b, isl, osl, ttft=ttft, c=c))     # requests per ms
            rho = lam * S
            ttft = self.ttft(isl, b, c) + rho * S / (2 * (1 - rho))
        return ttft

    def tpot(self, b, isl, osl, ttft=None, c=None):
        ttft = self.ttft(isl, b, c) if ttft is None else ttft
        C, tb, x = self.C(isl, c), self.t(b), self.t(b)
        for _ in range(100):                                   # fixed point
            x = tb / (1 - b * C / (osl * x + ttft))
        return x

    def tok_s(self, b, isl, osl, c=None, queued=True):
        tt = self.ttft_queued(b, isl, osl, c) if queued else self.ttft(isl, b, c)
        return 1e3 * b * osl / (tt + osl * self.tpot(b, isl, osl, ttft=tt, c=c))

    def itl_max(self, b, isl, c=None):
        c = c or self.chunk
        return self.t(b) + self.g(c, min(isl - c, self.avg_prior_1024 * isl / 1024))

    def V_K(self, isl, osl):
        s = self.beta + self.C(isl) / osl
        return 1e3 / s, self.alpha / s

    def b_star(self, tau, isl, osl):
        return (tau - self.alpha) / (self.beta + self.C(isl) / osl)

    def c_star(self, L, b, isl):
        prior = self.avg_prior_1024 * isl / 1024
        return (L - self.t(b)) / (self.gamma + self.delta * prior)

    def cost_per_1k_turns(self, b, isl, osl, price_per_hour=TRN2_PRICE_PER_HOUR):
        tt = self.ttft_queued(b, isl, osl)
        ms = (tt + osl * self.tpot(b, isl, osl, ttft=tt)) / b
        parts = dict(weights=osl * self.alpha / b, per_user=osl * self.beta, prefill=self.C(isl))
        return 1e3 * price_per_hour / 3.6e6 * ms, {k: v / sum(parts.values()) for k, v in parts.items()}


# Step times are exec p50 from the server's /stats (`campaigns/qwen3-8b-latency/bench/*_stats.json`) or,
# for the context-variant build, the c=1 TPOT and the c=8 median ITL. Nothing below is fitted to the
# predicted numbers.
BUILDS = {
    # T029 prefix variants, 4096-context decode. tp8_mixedpv_c8_isl1024_stats.json; t1: mixedpv c=1 TPOT
    "pv": Build("T029 mixed + prefix variants", t1=1000 / 112.54, t8=11.845, mixed=30.169),
    # T033 2048-context decode. mixed: tp8_dc_isl1024_stats.json; t1: dc c=1 TPOT; t8: dc c=8 median ITL
    "dc": Build("T033 + decode context variants", t1=8.672, t8=10.25, mixed=29.937),
    # T021 before mixing: prefill steps pause every decode. tp8_b8_c8_isl1024_stats.json
    "b8": Build("T021 batching, no mixing", t1=1000 / 59.08, t8=16.938, mixed=None, prefill_1024=64.631),
}

# (build, isl, osl, measured TPOT ms, measured output tok/s, measured ITL p99 ms or None, measured TTFT ms, source)
MEASURED = [
    ("pv", 1024, 512, 1000 / 77.89, 609.6, None, 150.4, "bench/tp8_mixedpv_c8_isl1024_osl512_r{1,2,3}.jsonl"),
    ("pv", 1024, 256, 13.82, 542.6, 30.48, 150.7, "bench/vllmbench/tp8_pv_vllmbench_c8_osl256_r{1,2}.json"),
    ("dc", 1024, 512, 1000 / 88.56, 691.4, None, 149.2, "bench/tp8_dc_c8_isl1024_osl512_r1.jsonl"),
    ("dc", 1024, 256, 12.345, 604.6, 30.16, 149.5, "bench/vllmbench/tp8_dc_vllmbench_c8_osl256_r{1,2}.json; t8 is this run's median ITL, so TPOT here is partly in-sample"),
    ("b8", 1024, 512, 1000 / 57.39, 445.5, None, 289.8, "bench/tp8_b8_c8_isl1024_osl512.jsonl"),
]


def pct(a, b):
    return f"{100 * (a - b) / b:+.1f}%"


if __name__ == "__main__":
    print("### Law vs usmith benches (TP8 LNC1, c=8, closed loop)\n")
    print("| build | in / out | TPOT ms law / measured | tok/s law / measured | ITL p99 ms law / measured | "
          "TTFT ms law (with lane queueing) / measured | source |")
    print("|---|---|---|---|---|---|---|")
    for key, isl, osl, tpot_m, toks_m, itl_m, ttft_m, src in MEASURED:
        b = BUILDS[key]
        tt = b.ttft_queued(8, isl, osl)
        tp, ts = b.tpot(8, isl, osl, ttft=tt), b.tok_s(8, isl, osl)
        itl = f"{b.itl_max(8, isl):.1f} / {itl_m:.1f} ({pct(b.itl_max(8, isl), itl_m)})" if itl_m and b.mixed else "-"
        print(f"| {b.name} | {isl} / {osl} | {tp:.2f} / {tpot_m:.2f} ({pct(tp, tpot_m)}) | {ts:.0f} / {toks_m:.0f} "
              f"({pct(ts, toks_m)}) | {itl} | {tt:.0f} / {ttft_m:.0f} ({pct(tt, ttft_m)}) | `{src}` |")

    b = BUILDS["dc"]
    print(f"\n### What the law says about the current build ({b.name})\n")
    print(f"alpha {b.alpha:.2f} ms, beta {b.beta:.3f} ms/row, gamma {b.gamma:.4f} ms/chunk token, "
          f"C(1024) {b.C(1024):.1f} ms\n")
    print("| in / out | V (tok/s ceiling) | K (rows to half of V) | B* at TPOT 15 / 20 / 25 ms | "
          "c* at ITL 40 / 50 ms (B=8) | $ per 1k turns at B=8 / 16 | cost split at B=8 (weights / per-user / prefill) |")
    print("|---|---|---|---|---|---|---|")
    for isl, osl in ((1024, 256), (1024, 512), (3500, 512)):
        V, K = b.V_K(isl, osl)
        bs = " / ".join(f"{b.b_star(t, isl, osl):.1f}" for t in (15, 20, 25))
        cs = " / ".join(f"{b.c_star(L, 8, isl):.0f}" for L in (40, 50))
        c8, split = b.cost_per_1k_turns(8, isl, osl)
        c16, _ = b.cost_per_1k_turns(16, isl, osl)
        sp = " / ".join(f"{100 * split[k]:.0f}%" for k in ("weights", "per_user", "prefill"))
        print(f"| {isl} / {osl} | {V:.0f} | {K:.1f} | {bs} | {cs} | {c8:.3f} / {c16:.3f} | {sp} |")
    print("\nB=16 and chunks other than 256 extrapolate t(B) and gamma past the measured points. TTFT includes an "
          "M/D/1 wait for the prefill lane; closed-loop refill waves (T021, no mixing) are outside it, and so is the "
          "wait for a free slot once load exceeds B (use sweep.py there).")
