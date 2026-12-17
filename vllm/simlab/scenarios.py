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



# vllm-neuron branch mixed-fused-attn: a prefill chunk shares the step with every running decode.
# Needs that branch on PYTHONPATH (README: "Mixed batching").
MIXED = dict(long_prefill_token_threshold=2048,
             neuron_config={"num_batched_tokens_buckets": [256, 512, 1024, 2048],
                            "mixed_batching": True, "mixed_chunk_buckets": [512, 1024, 2048]})


def scenarios():
    base = EngineCfg(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=8192,
                     num_kv_blocks=8192)
    yield ("burst",
           "48 requests arrive at once. Prefill priority admits them one at a time, "
           "hiding every running decode until the batch is full.",
           W.burst(48),
           [("default (strict prefill priority)", base),
            ("max_num_seqs=8", replace(base, max_num_seqs=8)),
            ("mixed batching (chunk next to decodes)", replace(base, **MIXED))])

    short = EngineCfg(max_num_seqs=32, max_num_batched_tokens=8192, max_model_len=32768,
                      num_kv_blocks=16384)
    yield ("bucket_padding",
           "Short chat prompts on a long-context config. The default collapses the prefill "
           "buckets to [max_num_batched_tokens], so every prompt is computed at 8192 tokens.",
           W.poisson(rate_per_s=6, duration_s=20, prompt_mean=400, out_mean=200, prompt_max=4000),
           [("default buckets [8192]", short),
            ("explicit buckets 256..8192",
             replace(short, neuron_config={"num_batched_tokens_buckets": [256, 512, 1024, 2048, 4096, 8192]})),
            ("mnbt=2048 (default [2048])", replace(short, max_num_batched_tokens=2048))])

    kv = EngineCfg(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=8192,
                   num_kv_blocks=4096)
    yield ("max_model_len_admission",
           "Same KV pool (131k tokens) and workload (~1.5k-token requests). Admission caps "
           "concurrency at KV tokens / max_model_len, assuming every request can reach "
           "max_model_len.",
           W.poisson(rate_per_s=6, duration_s=25, prompt_mean=1200, out_mean=250, prompt_max=3000, out_max=1000),
           [("max_model_len=8k (cap 16)", kv),
            ("max_model_len=32k (cap 4)", replace(kv, max_model_len=32768)),
            ("max_model_len=4k (cap 32)", replace(kv, max_model_len=4096))])

    lng = EngineCfg(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=32768,
                    num_kv_blocks=16384,
                    neuron_config={"num_batched_tokens_buckets": [256, 512, 1024, 2048]})
    yield ("long_prompt_chunking",
           "Chat traffic plus a 24k-token document every 12th request. Each chunk of the long "
           "prompt hides all running decodes, so chunk count sets the decode stall.",
           W.chat_with_long_docs(rate_per_s=3, duration_s=30),
           [("mnbt=2048 (12 chunks)", lng),
            ("mnbt=8192 (3 chunks)", replace(lng, max_num_batched_tokens=8192,
                                             neuron_config={"num_batched_tokens_buckets": [256, 512, 1024, 2048, 4096, 8192]})),
            ("mnbt=2048 + mixed batching", replace(lng, **MIXED))])

    steady = EngineCfg(max_num_seqs=32, max_num_batched_tokens=2048, max_model_len=8192,
                       num_kv_blocks=8192,
                       neuron_config={"num_batched_tokens_buckets": [256, 512, 1024, 2048]})
    for rate in (2, 4, 6):
        yield (f"steady_{rate}rps",
               f"Poisson arrivals at {rate} req/s, ~1.5k-token prompts, ~250 output tokens.",
               W.poisson(rate_per_s=rate, duration_s=30, prompt_mean=1500, out_mean=250),
               [("max_num_seqs=8", replace(steady, max_num_seqs=8)),
                ("max_num_seqs=16", replace(steady, max_num_seqs=16)),
                ("max_num_seqs=32", steady)])

    pc = EngineCfg(max_num_seqs=32, max_num_batched_tokens=4096, max_model_len=16384,
                   num_kv_blocks=8192)
    pcb = {"num_batched_tokens_buckets": [256, 512, 1024, 2048, 4096]}
    yield ("prefix_caching",
           "Every request shares one of 4 system prompts (3k tokens) plus ~300 unique "
           "tokens. Prefix hits skip the shared part, but the remaining chunk is still "
           "padded to a bucket.",
           W.poisson(rate_per_s=5, duration_s=20, prompt_mean=3300, out_mean=200,
                     prompt_max=6000, prefix_len=3072, n_prefixes=4),
           [("no prefix cache", pc),
            ("prefix cache, default buckets [4096]", replace(pc, enable_prefix_caching=True)),
            ("prefix cache + buckets 256..4096", replace(pc, enable_prefix_caching=True, neuron_config=pcb))])


def main(out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index = []
    only = set(sys.argv[2:])
    for name, desc, wl, variants in scenarios():
        if only and name not in only:
            continue
        entry = {"name": name, "description": desc, "n_requests": len(wl), "variants": []}
        for label, cfg in variants:
            t = time.time()
            res = run(cfg, wl)
            summ = summarize(res)
            vid = f"{name}__{len(entry['variants'])}"
            (out / f"{vid}.json").write_text(json.dumps(res))
            entry["variants"].append({"id": vid, "label": label, "summary": summ})
            print(f"[{name}] {label}: {time.time()-t:.1f}s  "
                  f"tok/s={summ.get('output_tok_per_s',0):.0f} "
                  f"ttft_p50={summ.get('ttft_p50_ms',0):.0f} ttft_p99={summ.get('ttft_p99_ms',0):.0f} "
                  f"itl_p99={summ.get('itl_p99_ms',0):.0f} stall={summ.get('longest_decode_stall_ms',0):.0f} "
                  f"pad={summ.get('prefill_padding_waste',0):.2f} maxrun={summ.get('max_running')}",
                  flush=True)
        index.append(entry)
        (out / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
