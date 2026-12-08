"""Synthetic workloads."""

from __future__ import annotations

import math
import random

from .harness import ReqSpec


def _lognormal(rng, mean, sigma, lo, hi):
    mu = math.log(mean) - sigma**2 / 2
    return int(min(hi, max(lo, rng.lognormvariate(mu, sigma))))


def burst(n=48, prompt_mean=1000, out_mean=200, seed=1):
    rng = random.Random(seed)
    return [
        ReqSpec(f"b{i}", 0.0, _lognormal(rng, prompt_mean, 0.5, 64, 7000),
                _lognormal(rng, out_mean, 0.4, 16, 1000))
        for i in range(n)
    ]


def poisson(rate_per_s=4.0, duration_s=30.0, prompt_mean=1500, out_mean=250,
            prompt_max=7000, seed=2, prefix_len=0, n_prefixes=1, out_max=1500):
    rng = random.Random(seed)
    t, out, i = 0.0, [], 0
    while t < duration_s * 1e3:
        t += rng.expovariate(rate_per_s) * 1e3
        p = _lognormal(rng, prompt_mean, 0.6, 32, prompt_max)
        spec = ReqSpec(f"p{i}", t, max(p, prefix_len + 16), _lognormal(rng, out_mean, 0.5, 16, out_max))
        if prefix_len:
            spec.prefix_id = rng.randrange(n_prefixes)
            spec.prefix_len = prefix_len
        out.append(spec)
        i += 1
    return out


def chat_with_long_docs(rate_per_s=3.0, duration_s=30.0, long_every=12, long_len=24000, seed=3):
    """Mostly short chat turns, plus a long document prompt every N requests."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for i in range(10_000):
        t += rng.expovariate(rate_per_s) * 1e3
        if t > duration_s * 1e3:
            break
        if i % long_every == long_every - 1:
            out.append(ReqSpec(f"L{i}", t, long_len, 200))
        else:
            out.append(ReqSpec(f"c{i}", t, _lognormal(rng, 400, 0.6, 32, 3000),
                               _lognormal(rng, 250, 0.5, 16, 1000)))
    return out
