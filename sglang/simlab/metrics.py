"""Summary metrics for a harness run."""

from __future__ import annotations

import statistics


def _pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarize(res: dict) -> dict:
    steps = [s for s in res["steps"] if s["kind"] != "idle"]
    reqs = [r for r in res["requests"] if r["finished"] is not None]
    if not steps or not reqs:
        return {}
    t0 = min(r["arrival"] for r in res["requests"])
    t1 = max(r["finished"] for r in reqs)
    out_tokens = sum(len(r["token_times"]) for r in reqs)

    ttft = [r["first_token"] - r["arrival"] for r in reqs]
    queue = [r["admitted"] - r["arrival"] for r in reqs if r["admitted"] is not None]
    itl, max_gap = [], []
    for r in reqs:
        tt = r["token_times"]
        gaps = [b - a for a, b in zip(tt, tt[1:])]
        itl.extend(gaps)
        if gaps:
            max_gap.append(max(gaps))
    e2e = [r["finished"] - r["arrival"] for r in reqs]

    pre = [s for s in steps if s["kind"] == "prefill"]
    dec = [s for s in steps if s["kind"] == "decode"]
    pre_actual = sum(s["actual_tokens"] for s in pre)
    pre_padded = sum(s["padded_tokens"] for s in pre)
    pre_time = sum(s["t_end"] - s["t_start"] for s in pre)
    dec_time = sum(s["t_end"] - s["t_start"] for s in dec)

    # longest run of consecutive non-decode steps while decodes existed
    # (in steps too: a count that depends on the scheduler only, not on the cost model)
    longest_stall_ms, cur = 0.0, 0.0
    longest_stall_steps, cur_steps = 0, 0
    for s in steps:
        if s["kind"] == "prefill" and s["running_decode"] > 0:
            cur += s["t_end"] - s["t_start"]
            cur_steps += 1
            longest_stall_ms = max(longest_stall_ms, cur)
            longest_stall_steps = max(longest_stall_steps, cur_steps)
        elif s["kind"] == "decode":
            cur, cur_steps = 0.0, 0

    return {
        "requests_finished": len(reqs),
        "makespan_s": (t1 - t0) / 1e3,
        "output_tok_per_s": out_tokens / ((t1 - t0) / 1e3),
        "req_per_s": len(reqs) / ((t1 - t0) / 1e3),
        "ttft_p50_ms": _pct(ttft, 50),
        "ttft_p99_ms": _pct(ttft, 99),
        "queue_p50_ms": _pct(queue, 50),
        "itl_p50_ms": _pct(itl, 50),
        "itl_p99_ms": _pct(itl, 99),
        "max_token_gap_p50_ms": _pct(max_gap, 50),
        "max_token_gap_max_ms": max(max_gap) if max_gap else None,
        "e2e_p50_ms": _pct(e2e, 50),
        "prefill_steps": len(pre),
        "decode_steps": len(dec),
        "prefill_time_share": pre_time / (pre_time + dec_time),
        "prefill_padding_waste": (pre_padded - pre_actual) / pre_padded if pre_padded else 0.0,
        "prefill_actual_tokens": pre_actual,
        "prefill_padded_tokens": pre_padded,
        "avg_decode_batch": statistics.mean(s["decode_batch"] for s in dec) if dec else 0,
        "avg_decode_batch_padded": statistics.mean(s["decode_batch_padded"] for s in dec) if dec else 0,
        "max_running": max(s["running"] for s in steps),
        "avg_running": statistics.mean(s["running"] for s in steps),
        "peak_kv_util": max(s["kv_active_tokens"] / s["kv_total_tokens"] for s in steps),
        "peak_kv_with_cache": max(s["kv_used_tokens"] / s["kv_total_tokens"] for s in steps),
        "decode_time_share": dec_time / (pre_time + dec_time),
        "decode_kv_read_waste": (1 - sum(s["decode_kv_needed"] for s in dec) / sum(s["decode_kv_read"] for s in dec)) if dec else 0.0,
        "longest_decode_stall_ms": longest_stall_ms,
        "longest_decode_stall_steps": longest_stall_steps,
        "prefill_buckets": res["buckets"]["prefill"],
        "decode_buckets": res["buckets"]["decode_bs"],
        "decode_ctx_buckets": res["buckets"]["decode_ctx"],
        "avg_decode_ctx_bucket": statistics.mean(s["ctx_bucket"] for s in dec) if dec else 0,
        "retractions": res.get("retractions", 0),
    }
