"""Replay a neuron-sched-lab sglang scenario variant against a running SGLang server.

Sends each request of the lab's workload at its arrival time to /generate with token ids,
streams the output, and records per-token arrival times on the client. Writes the requests
in the lab's request format plus client-side summary metrics.

usage: python sg_client.py <lab_sglang_dir> <scenario> <variant_idx> <out.json> [--url URL] [--vocab N]
"""
import argparse
import asyncio
import json
import random
import sys
import time

import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("lab")
ap.add_argument("scenario")
ap.add_argument("variant", type=int)
ap.add_argument("out")
ap.add_argument("--url", default="http://127.0.0.1:30000")
ap.add_argument("--vocab", type=int, default=100_000)
args = ap.parse_args()
sys.path.insert(0, args.lab)
from simlab import scenarios as S  # noqa: E402

sc = {name: (desc, wl, variants) for name, desc, wl, variants in S.scenarios()}
desc, workload, variants = sc[args.scenario]
v = variants[args.variant]
label, cfg = v[0], v[1]
if len(v) > 2:
    workload = v[2]
rng = random.Random(0)


def tokens_for(s):
    pl = getattr(s, "prefix_len", 0) or 0
    if getattr(s, "prefix_id", None) is not None and pl:
        return [10_000 + s.prefix_id] * pl + [rng.randrange(1, args.vocab) for _ in range(s.prompt_len - pl)]
    return [rng.randrange(1, args.vocab) for _ in range(s.prompt_len)]


reqs = sorted(workload, key=lambda r: r.arrival_ms)
prompts = {r.rid: tokens_for(r) for r in reqs}
stats = {}


async def one(session, s, t0):
    delay = s.arrival_ms / 1e3 - (time.perf_counter() - t0)
    if delay > 0:
        await asyncio.sleep(delay)
    st = {"rid": s.rid, "arrival": (time.perf_counter() - t0) * 1e3, "prompt": s.prompt_len,
          "output": s.output_len, "first_token": None, "token_times": [], "finished": None}
    stats[s.rid] = st
    # The Neuron device sampler refuses min_new_tokens, so every request runs to max_new_tokens with ignore_eos.
    # (The lab's max_new_tokens_reservation scenario needs min_new_tokens and is not replayed here.)
    body = {"input_ids": prompts[s.rid], "stream": True,
            "sampling_params": {"max_new_tokens": s.output_len, "ignore_eos": True, "temperature": 0.0}}
    seen = 0
    async with session.post(f"{args.url}/generate", json=body) as resp:
        if resp.status != 200:
            st["error"] = f"HTTP {resp.status}: {(await resp.text())[:300]}"
            return
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            n = d.get("meta_info", {}).get("completion_tokens", seen)
            now = (time.perf_counter() - t0) * 1e3
            for _ in range(n - seen):
                st["token_times"].append(now)
            if n > seen and st["first_token"] is None:
                st["first_token"] = now
            seen = n
    st["finished"] = (time.perf_counter() - t0) * 1e3


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def main():
    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as session:
        t0 = time.perf_counter()
        await asyncio.gather(*(one(session, s, t0) for s in reqs))
    errs = [r["error"] for r in stats.values() if r.get("error")]
    if errs:
        print(f"[sg] {len(errs)} requests failed, first: {errs[0]}", flush=True)
    rs = [r for r in stats.values() if r["finished"] is not None and r["first_token"] is not None]
    if not rs:
        raise SystemExit("[sg] no request finished")
    ttft = [r["first_token"] - r["arrival"] for r in rs]
    itl, gaps = [], []
    for r in rs:
        g = [b - a for a, b in zip(r["token_times"], r["token_times"][1:])]
        itl += g
        if g:
            gaps.append(max(g))
    t1 = max(r["finished"] for r in rs)
    out_tok = sum(len(r["token_times"]) for r in rs)
    summ = {"requests_finished": len(rs), "output_tok_per_s": out_tok / (t1 / 1e3),
            "ttft_p50_ms": pct(ttft, 50), "ttft_p99_ms": pct(ttft, 99),
            "itl_p50_ms": pct(itl, 50), "itl_p99_ms": pct(itl, 99),
            "max_token_gap_max_ms": max(gaps) if gaps else None}
    json.dump({"scenario": args.scenario, "variant": args.variant, "label": label,
               "requests": list(stats.values()), "summary": summ}, open(args.out, "w"))
    print("[sg] " + args.scenario + " / " + label + " " + json.dumps(summ), flush=True)


asyncio.run(main())
