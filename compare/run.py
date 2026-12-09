"""Run the same workloads through one lab with matched configs.

    python compare/run.py vllm   compare/results/vllm.json     # in the vllm lab's venv
    python compare/run.py sglang compare/results/sglang.json   # in the sglang lab's venv

Each lab needs its own environment (see vllm/README.md and sglang/README.md), so each runs in
its own process. compare/report.py joins the two result files.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Matched settings for both stacks. long_docs needs a 32k context for its 24k documents, and gets a
# pool twice as large (the vllm lab's long-prompt config).
RUNNING = 32            # max_num_seqs / --max-running-requests
CHUNK = 2048            # max_num_batched_tokens / --chunked-prefill-size
SHORT = (8192, 262144)  # (max_model_len / --context-length, KV pool in tokens)
LONG = (32768, 524288)

KEEP = ("output_tok_per_s", "ttft_p50_ms", "ttft_p99_ms", "itl_p99_ms", "max_token_gap_max_ms",
        "longest_decode_stall_steps", "longest_decode_stall_ms", "prefill_steps", "decode_steps",
        "max_running", "avg_decode_batch", "peak_kv_util", "requests_finished")


def workloads(W):
    return [
        ("burst", "48 requests at once, ~1k-token prompts, ~200 output tokens", SHORT, W.burst(48)),
        ("steady_4rps", "Poisson 4 req/s for 30 s, ~1.5k-token prompts, ~250 output tokens", SHORT,
         W.poisson(rate_per_s=4, duration_s=30, prompt_mean=1500, out_mean=250)),
        ("steady_6rps", "Poisson 6 req/s for 30 s, ~1.5k-token prompts, ~250 output tokens", SHORT,
         W.poisson(rate_per_s=6, duration_s=30, prompt_mean=1500, out_mean=250)),
        ("long_docs", "Chat at 3 req/s with a 24k-token document every 12th request", LONG,
         W.chat_with_long_docs(rate_per_s=3, duration_s=30)),
    ]


def variants(lab, context, kv_tokens):
    if lab == "vllm":
        from simlab.harness import EngineCfg
        base = EngineCfg(max_num_seqs=RUNNING, max_num_batched_tokens=CHUNK, max_model_len=context,
                         block_size=32, num_kv_blocks=kv_tokens // 32, enable_prefix_caching=False)
        return [("vllm-neuron", base)]
    from simlab.harness import EngineCfg
    # No decode context ladder: vllm-neuron's decode reads max_model_len, so both stacks pay the same
    # decode price. Both labs run the same model (common/models.py DEFAULT_MODEL). Radix cache off, as vllm runs without prefix caching.
    base = EngineCfg(max_running_requests=RUNNING, chunked_prefill_size=CHUNK, context_length=context,
                     max_total_tokens=kv_tokens, disable_radix_cache=True, decode_context_ladder=False)
    return [("sglang-neuron", base),
            ("sglang-neuron, interval 1", replace(base, prefill_decode_interval=1))]


def main():
    lab, out = sys.argv[1], Path(sys.argv[2])
    sys.path.insert(0, str(ROOT / lab))
    from simlab.harness import run
    from simlab.metrics import summarize
    from simlab import workloads as W

    res = {"lab": lab, "runs": []}
    for wname, wdesc, (context, kv_tokens), wl in workloads(W):
        for vname, cfg in variants(lab, context, kv_tokens):
            s = summarize(run(cfg, wl))
            assert s["requests_finished"] == len(wl), (wname, vname, s["requests_finished"], len(wl))
            res["runs"].append({"workload": wname, "description": wdesc, "stack": vname,
                                "settings": {"running": RUNNING, "chunk": CHUNK, "context": context,
                                             "kv_tokens": kv_tokens},
                                "summary": {k: s[k] for k in KEEP}})
            print(f"{wname:12s} {vname:28s} stall {s['longest_decode_stall_steps']:3d} steps "
                  f"{s['longest_decode_stall_ms']/1e3:5.2f} s  {s['output_tok_per_s']:5.0f} tok/s  "
                  f"TTFT p50 {s['ttft_p50_ms']/1e3:5.2f} s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
