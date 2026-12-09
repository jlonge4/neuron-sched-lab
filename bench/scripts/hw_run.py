"""Replay a neuron-sched-lab vllm scenario variant on real Trainium.

Runs the real vLLM engine in-process (sync scheduling, as the lab does), feeds the
lab's workload in wall-clock time, and logs every engine step in the lab's result
format so simlab.metrics.summarize works on it. Each step also carries the lab
CostModel's prediction for the same step, to calibrate the model.

usage: python hw_run.py <lab_vllm_dir> <scenario> <variant_idx> <out.json> [--model DIR] [--tp 4]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

ap = argparse.ArgumentParser()
ap.add_argument("lab")
ap.add_argument("scenario")
ap.add_argument("variant", type=int)
ap.add_argument("out")
ap.add_argument("--model", required=True)
ap.add_argument("--tp", type=int, default=4)
ap.add_argument("--max-requests", type=int, default=0, help="truncate workload (smoke)")
ap.add_argument("--kv-blocks", type=int, default=0, help="override cfg.num_kv_blocks")
args = ap.parse_args()
sys.path.insert(0, args.lab)

from simlab import scenarios as S  # noqa: E402
from simlab.harness import CostModel  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.inputs import TokensPrompt  # noqa: E402

sc = {name: (desc, wl, variants) for name, desc, wl, variants in S.scenarios()}
desc, workload, variants = sc[args.scenario]
label, cfg = variants[args.variant]
if args.max_requests:
    workload = sorted(workload, key=lambda r: r.arrival_ms)[: args.max_requests]
kv_blocks = args.kv_blocks or cfg.num_kv_blocks
print(f"[hw] {args.scenario} / {label}: {len(workload)} requests, kv_blocks={kv_blocks}", flush=True)

t_build = time.time()
llm = LLM(
    model=args.model,
    tensor_parallel_size=args.tp,
    max_num_seqs=cfg.max_num_seqs,
    max_num_batched_tokens=cfg.max_num_batched_tokens,
    max_model_len=cfg.max_model_len,
    block_size=cfg.block_size,
    enable_prefix_caching=cfg.enable_prefix_caching,
    num_gpu_blocks_override=kv_blocks,
    additional_config={"neuron_config": dict(cfg.neuron_config)},
    async_scheduling=False,
    dtype="bfloat16",
)
build_s = time.time() - t_build
engine = llm.llm_engine
sched = engine.engine_core.engine_core.scheduler
print(f"[hw] engine built in {build_s:.0f}s; scheduler={type(sched).__name__} "
      f"buckets={list(sched.num_batched_tokens_buckets)} seqs={list(sched.num_seqs_buckets)} "
      f"max_kv_concurrent={sched._max_kv_concurrent}", flush=True)

cost = CostModel()
pool = sched.kv_cache_manager.block_pool
total_blocks = pool.num_gpu_blocks
last = {}
orig_schedule = sched.schedule


def schedule_wrapper(*a, **k):
    decodes_before = {r.request_id for r in sched.running if not sched._is_prefill_request(r)}
    out = orig_schedule(*a, **k)
    toks = dict(out.num_scheduled_tokens)
    padded = getattr(out, "num_scheduled_tokens_padded", {}) or {}
    comp = {nr.req_id: nr.num_computed_tokens for nr in out.scheduled_new_reqs}
    c = out.scheduled_cached_reqs
    if c is not None:
        for k, rid in enumerate(c.req_ids):
            comp[rid] = c.num_computed_tokens[k]
    pre, dec = [], []
    for rid in toks:
        (pre if comp.get(rid, 0) < sched._prefill_end(sched.requests[rid]) else dec).append(rid)
    ext = lambda d: {x.rsplit("-", 1)[0] if x not in stats else x: v for x, v in d.items()}  # noqa: E731
    toks, padded, comp = ext(toks), ext(padded), ext(comp)
    pre = [r.rsplit("-", 1)[0] if r not in stats else r for r in pre]
    dec = [r.rsplit("-", 1)[0] if r not in stats else r for r in dec]
    decodes_before = {r.rsplit("-", 1)[0] if r not in stats else r for r in decodes_before}
    last.clear()
    last.update(toks=toks, padded=padded, comp=comp, pre=pre, dec=dec,
                decodes_before=decodes_before, new={nr.req_id.rsplit("-", 1)[0] if nr.req_id not in stats else nr.req_id for nr in out.scheduled_new_reqs})
    return out


sched.schedule = schedule_wrapper

from simlab.harness import get_bucket_for_count  # noqa: E402

rng = random.Random(0)
pending = sorted(workload, key=lambda r: r.arrival_ms)
stats = {r.rid: {"rid": r.rid, "arrival": r.arrival_ms, "prompt": r.prompt_len, "output": r.output_len,
                 "admitted": None, "first_token": None, "token_times": [], "finished": None,
                 "prefill_steps": 0, "prefix_hit": 0} for r in workload}
ntok = {r.rid: 0 for r in workload}
steps = []
i = 0
t0 = time.perf_counter()
now_ms = lambda: (time.perf_counter() - t0) * 1e3  # noqa: E731

while True:
    while i < len(pending) and pending[i].arrival_ms <= now_ms():
        s = pending[i]
        if s.prefix_id is not None and s.prefix_len:
            tokens = [10_000 + s.prefix_id] * s.prefix_len + [rng.randrange(1, 100_000) for _ in range(s.prompt_len - s.prefix_len)]
        else:
            tokens = [rng.randrange(1, 100_000) for _ in range(s.prompt_len)]
        engine.add_request(s.rid, TokensPrompt(prompt_token_ids=tokens),
                           SamplingParams(max_tokens=s.output_len, ignore_eos=True, temperature=0.0))
        i += 1
    if not engine.has_unfinished_requests():
        if i >= len(pending):
            break
        time.sleep(max(0.0, (pending[i].arrival_ms - now_ms()) / 1e3))
        continue
    running_before = len(sched.running)
    t_start = now_ms()
    outs = engine.step()
    t_end = now_ms()
    toks, padded, comp, pre, dec = last["toks"], last["padded"], last["comp"], last["pre"], last["dec"]
    for rid in last["new"]:
        if stats[rid]["admitted"] is None:
            stats[rid]["admitted"] = t_start
            stats[rid]["prefix_hit"] = comp[rid]
    if pre:
        kind = "prefill"
        actual = sum(toks[r] for r in pre)
        ptok = sum(padded.get(r, toks[r]) for r in pre)
        ctx = comp.get(pre[0], 0)
        pred = cost.prefill_ms(actual, ctx)
        for r in pre:
            stats[r]["prefill_steps"] += 1
        db = dp = 0
    elif dec:
        kind = "decode"
        actual = db = len(dec)
        dp = ptok = get_bucket_for_count(db, sched.num_seqs_buckets)
        ctx = sum(comp.get(r, 0) for r in dec)
        pred = cost.decode_ms(dp, cfg.max_model_len)
    else:
        kind, actual, ptok, db, dp, ctx, pred = "idle", 0, 0, 0, 0, 0, cost.step_overhead_ms
    for o in outs:
        if o.request_id not in stats:
            o.request_id = o.request_id.rsplit("-", 1)[0]
        n = len(o.outputs[0].token_ids)
        for _ in range(n - ntok[o.request_id]):
            stats[o.request_id]["token_times"].append(t_end)
        if n > ntok[o.request_id] and stats[o.request_id]["first_token"] is None:
            stats[o.request_id]["first_token"] = t_end
        ntok[o.request_id] = n
        if o.finished:
            stats[o.request_id]["finished"] = t_end
    used = total_blocks - pool.get_num_free_blocks()
    steps.append(dict(step=len(steps), t_start=t_start, t_end=t_end, kind=kind, req_ids=list(toks),
                      actual_tokens=actual, padded_tokens=ptok, decode_batch=db, decode_batch_padded=dp,
                      ctx=ctx, n_prefill_reqs=len(pre), waiting=len(sched.waiting), running=len(sched.running),
                      running_decode=len(last["decodes_before"]),
                      stalled_decodes=len(last["decodes_before"] - set(dec)),
                      kv_used_blocks=used, kv_total_blocks=total_blocks,
                      measured_ms=t_end - t_start, predicted_ms=pred))
    if len(steps) % 200 == 0:
        print(f"[hw] step {len(steps)} t={t_end/1e3:.1f}s waiting={len(sched.waiting)} running={len(sched.running)}", flush=True)

res = {
    "scenario": args.scenario, "variant": args.variant, "label": label,
    "config": {"max_num_seqs": cfg.max_num_seqs, "max_num_batched_tokens": cfg.max_num_batched_tokens,
               "max_model_len": cfg.max_model_len, "num_kv_blocks": kv_blocks,
               "enable_prefix_caching": cfg.enable_prefix_caching, "neuron_config": cfg.neuron_config,
               "tp": args.tp, "model": args.model},
    "build_s": build_s,
    "buckets": {"num_batched_tokens_buckets": list(sched.num_batched_tokens_buckets),
                "num_seqs_buckets": list(sched.num_seqs_buckets)},
    "max_kv_concurrent": sched._max_kv_concurrent,
    "steps": steps, "requests": list(stats.values()),
}
with open(args.out, "w") as f:
    json.dump(res, f)
from simlab.metrics import summarize  # noqa: E402
print("[hw] summary " + json.dumps(summarize(res)), flush=True)
