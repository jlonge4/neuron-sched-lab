"""Scenario suite: each scenario runs config variants on the same workload."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from .harness import EngineCfg, run
from .metrics import summarize
from . import workloads as W

# 8B dense on one Trn2 chip: 262k KV tokens (the vllm lab's 8192 blocks of 32), TP 4 at LNC 2
BASE = EngineCfg(chunked_prefill_size=2048, max_running_requests=64, context_length=8192,
                 max_total_tokens=262144)


def scenarios():
    yield ("burst",
           "48 requests arrive at once. Each prefill forward runs one request, and a prefill runs "
           "whenever one can be admitted, so running decodes wait until admission stops.",
           W.burst(48),
           [("default", BASE),
            ("--prefill-decode-interval 1", replace(BASE, prefill_decode_interval=1)),
            ("--prefill-decode-interval 4", replace(BASE, prefill_decode_interval=4)),
            ("--max-running-requests 8", replace(BASE, max_running_requests=8))])

    short = replace(BASE, context_length=32768, chunked_prefill_size=8192)
    yield ("bucket_padding",
           "Short chat prompts (~400 tokens). The plugin compiles every KV segment tile below the "
           "chunk, so a short prompt pads to 512, not to the chunk. A model that prefills whole "
           "chunks only (GPT-OSS's rule) pads every prompt to the chunk.",
           W.poisson(rate_per_s=6, duration_s=20, prompt_mean=400, out_mean=200, prompt_max=4000),
           [("chunk 8192, tiles 512..8192 (default)", short),
            ("chunk 8192, chunk graph only", replace(short, prefill_ladder=False)),
            ("chunk 2048, chunk graph only", replace(short, chunked_prefill_size=2048, prefill_ladder=False))])

    lng = replace(BASE, context_length=32768)
    yield ("long_prompt_chunking",
           "Chat traffic plus a 24k-token document every 12th request. A chunked request keeps the "
           "prefill pass to itself, chunk after chunk, while running decodes wait.",
           W.chat_with_long_docs(rate_per_s=3, duration_s=30),
           [("chunk 2048 (12 chunks)", lng),
            ("chunk 8192 (3 chunks)", replace(lng, chunked_prefill_size=8192)),
            ("chunk 2048 + --prefill-decode-interval 1", replace(lng, prefill_decode_interval=1))])

    dc = BASE
    yield ("decode_context",
           "Same traffic (~1.5k-token prompts, ~250 output tokens) at different --context-length. "
           "A decode graph reads its whole context for every padded row; the ladder only offers "
           "the context, its half and its quarter.",
           W.poisson(rate_per_s=4, duration_s=30, prompt_mean=1500, out_mean=250),
           [("--context-length 8192", dc),
            ("--context-length 32768", replace(dc, context_length=32768)),
            ("--context-length 131072", replace(dc, context_length=131072)),
            ("--context-length 32768, no context ladder", replace(dc, context_length=32768,
                                                                    decode_context_ladder=False))])

    kv = replace(BASE, max_total_tokens=65536)
    wl = W.poisson(rate_per_s=6, duration_s=25, prompt_mean=1200, out_mean=250, prompt_max=3000, out_max=1000)
    yield ("max_new_tokens_reservation",
           "Same 65k-token pool and traffic; only the max_new_tokens clients send changes. Admission "
           "reserves part of every running request's remaining max_new_tokens (new_token_ratio), "
           "not its real output.",
           wl,
           [("max_new_tokens = real output", kv),
            ("max_new_tokens = 2048", kv, [replace(s, max_new_tokens=2048) for s in wl]),
            ("max_new_tokens = 6144", kv, [replace(s, max_new_tokens=6144) for s in wl])])

    for rate in (2, 4, 6):
        yield (f"steady_{rate}rps",
               f"Poisson arrivals at {rate} req/s, ~1.5k-token prompts, ~250 output tokens.",
               W.poisson(rate_per_s=rate, duration_s=30, prompt_mean=1500, out_mean=250),
               [("--max-running-requests 16", replace(BASE, max_running_requests=16)),
                ("--max-running-requests 32", replace(BASE, max_running_requests=32)),
                ("--max-running-requests 64", BASE),
                ("64 + --prefill-decode-interval 1", replace(BASE, prefill_decode_interval=1))])

    pc = replace(BASE, context_length=16384, chunked_prefill_size=4096)
    yield ("prefix_caching",
           "Every request shares one of 4 system prompts (3k tokens) plus ~300 unique tokens. "
           "A radix hit starts the chunk at the hit's page; the rest runs in the smallest tile "
           "that holds it.",
           W.poisson(rate_per_s=5, duration_s=20, prompt_mean=3300, out_mean=200,
                     prompt_max=6000, prefix_len=3072, n_prefixes=4),
           [("--disable-radix-cache", replace(pc, disable_radix_cache=True)),
            ("radix cache, fcfs", pc),
            ("radix cache, lpm", replace(pc, schedule_policy="lpm")),
            ("radix cache, chunk graph only", replace(pc, prefill_ladder=False))])


def main(out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    only = set(sys.argv[2:])
    for name, desc, wl, variants in scenarios():
        if only and name not in only:
            continue
        entry = {"name": name, "description": desc, "n_requests": len(wl), "variants": []}
        for v in variants:
            label, cfg = v[0], v[1]
            vwl = v[2] if len(v) > 2 else wl
            t = time.time()
            res = run(cfg, vwl)
            summ = summarize(res)
            vid = f"{name}__{len(entry['variants'])}"
            (out / f"{vid}.json").write_text(json.dumps(res))
            entry["variants"].append({"id": vid, "label": label, "summary": summ})
            print(f"[{name}] {label}: {time.time()-t:.1f}s  "
                  f"tok/s={summ.get('output_tok_per_s',0):.0f} "
                  f"ttft_p50={summ.get('ttft_p50_ms',0):.0f} ttft_p99={summ.get('ttft_p99_ms',0):.0f} "
                  f"itl_p99={summ.get('itl_p99_ms',0):.0f} stall={summ.get('longest_decode_stall_ms',0):.0f} "
                  f"pad={summ.get('prefill_padding_waste',0):.2f} kvread_waste={summ.get('decode_kv_read_waste',0):.2f} "
                  f"maxrun={summ.get('max_running')} kv={summ.get('peak_kv_util',0):.2f} "
                  f"retract={summ.get('retractions')}", flush=True)
        index.append(entry)
        (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
